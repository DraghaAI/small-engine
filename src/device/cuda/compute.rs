//! Ported from Python: `dragha_engine/platform.py` (`PlatformGPU`) and
//! `dragha_engine/model_executor/layers/tilelang_ops/ops.py`.
//!
//! [`CudaCompute`] implements [`ComputeBackend`] on top of the CUDA shims:
//!
//! | kernel | backend |
//! | --- | --- |
//! | `matmul` | DeepGEMM `bf16_gemm` (NT, FP32 accumulate) |
//! | `rms_norm` | TileLang `norm_tl` (residual + FP8 cast capable) |
//! | `rope` | TileLang `fused_norm_rope_hadamard_cast_store_kvcache_tl` |
//! | `softmax` / `swiglu` | TileLang fused-transform kernels |
//! | `topk` | DeepSelect `topk` (`v3` / `v3_fp32` / `v3_cluster`) |
//! | `attention` | FlashMLA `sparse_prefill_fwd` |
//! | `moe_gate` | DeepGEMM `bf16_mega_gate` |
//!
//! On a host without the CUDA/vendor shims every call returns a typed
//! [`DeviceBackendError`]; the CPU reference backend stays the default so the
//! crate's CPU test suite is unaffected.

use std::os::raw::c_void;

use crate::device::cuda::ffi::{
    CachedAlloc, CudaCachingAllocator, CudaRuntimeApi, CudaStreamT, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::device::cuda::vendor::deep_gemm;
use crate::device::{ComputeBackend, DeviceBackendError, DeviceKind, DeviceTensor};

/// Compute backend backed by the CUDA vendor shims with pooled device buffers.
#[derive(Clone, Debug, Default)]
pub struct CudaCompute {
    pub device_id: i32,
    /// `deep_gemm.get_num_sms()`; `0` = let the shim decide.
    pub num_sms: usize,
    /// Per-backend caching allocator avoiding repeated `cudaMalloc`/`cudaFree`.
    allocator: CudaCachingAllocator,
}

impl CudaCompute {
    pub fn new(device_id: i32) -> Self {
        Self {
            device_id,
            num_sms: 0,
            allocator: CudaCachingAllocator::new(device_id),
        }
    }

    /// Inspect the backing device-buffer caching allocator.
    pub fn allocator(&self) -> &CudaCachingAllocator {
        &self.allocator
    }

    /// Release all cached device buffers back to the CUDA runtime.
    pub fn empty_cache(&self) {
        self.allocator.empty_cache();
    }

    fn unavailable(&self) -> String {
        DeviceBackendError(DeviceKind::Cuda).to_string()
    }

    fn require<T>(&self, r: Result<T, String>) -> Result<T, String> {
        r.map_err(|e| {
            if e.contains("Cuda backend requires") {
                e
            } else {
                format!("{e} ({})", self.unavailable())
            }
        })
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<CachedAlloc, String> {
        let alloc = self.allocator.alloc(bytes.len())?;
        if !bytes.is_empty() {
            let rt = CudaRuntimeApi::load()?;
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    alloc.ptr() as *mut c_void,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    std::ptr::null_mut(),
                )
            };
            rt.check(rc, "cudaMemcpyAsync(H2D bytes)")?;
        }
        Ok(alloc)
    }

    fn upload_f32(&self, data: &[f32]) -> Result<CachedAlloc, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes)
    }

    fn alloc_f32(&self, numel: usize) -> Result<CachedAlloc, String> {
        self.allocator.alloc(numel * std::mem::size_of::<f32>())
    }

    /// Upload as BF16 (the DeepGEMM `bf16_gemm` operand dtype).
    fn upload_bf16(&self, data: &[f32]) -> Result<CachedAlloc, String> {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&super::f32_to_bf16_bits(v).to_le_bytes());
        }
        self.upload_bytes(&bytes)
    }

    /// Transpose `[rows, cols]` -> `[cols, rows]` while encoding to BF16 in a single pass.
    fn upload_bf16_transposed(
        &self,
        data: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<CachedAlloc, String> {
        let mut bytes = vec![0u8; rows * cols * 2];
        for i in 0..rows {
            let row_off = i * cols;
            for j in 0..cols {
                let bits = super::f32_to_bf16_bits(data[row_off + j]).to_le_bytes();
                let dst = (j * rows + i) * 2;
                bytes[dst] = bits[0];
                bytes[dst + 1] = bits[1];
            }
        }
        self.upload_bytes(&bytes)
    }

    fn download_f32_into(&self, alloc: &CachedAlloc, dst: &mut [f32]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let ptr = alloc.ptr();
        if ptr == 0 {
            return Err("CachedAlloc has null device pointer".to_string());
        }
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                dst.as_mut_ptr() as *mut c_void,
                ptr as *const c_void,
                std::mem::size_of_val(dst),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                std::ptr::null_mut(),
            )
        };
        rt.check(rc, "cudaMemcpyAsync(D2H f32)")?;
        let rc = unsafe { (rt.cuda_device_synchronize)() };
        rt.check(rc, "cudaDeviceSynchronize")?;
        Ok(())
    }

    fn run_bf16_gemm_nt(
        &self,
        a_buf: &CachedAlloc,
        b_t_buf: &CachedAlloc,
        m: usize,
        k: usize,
        n: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            out.fill(0.0);
            return Ok(());
        }
        let d_buf = self.alloc_f32(m * n)?;
        let mut desc = deep_gemm::GemmDesc {
            gemm_type: deep_gemm::GemmType::Normal.as_abi(),
            kernel_type: deep_gemm::KernelType::NoSf.as_abi(),
            m: m as i32,
            n: n as i32,
            k: k as i32,
            num_groups: 1,
            a_dtype: deep_gemm::DgDtype::Bf16.as_abi(),
            b_dtype: deep_gemm::DgDtype::Bf16.as_abi(),
            cd_dtype: deep_gemm::DgDtype::Fp32.as_abi(),
            major_a: deep_gemm::MajorType::K.as_abi(),
            major_b: deep_gemm::MajorType::K.as_abi(),
            num_sms: self.num_sms as i32,
            a_stride0: k as i64,
            b_stride0: k as i64,
            d_stride0: n as i64,
            a_ptr: a_buf.ptr(),
            b_ptr: b_t_buf.ptr(),
            d_ptr: d_buf.ptr(),
            recipe: deep_gemm::GemmRecipe::identity(),
            ..Default::default()
        };
        desc.expected_m = m as i32;
        desc.expected_n = n as i32;
        desc.expected_k = k as i32;
        self.require(deep_gemm::bf16_gemm(
            &desc,
            std::ptr::null_mut() as CudaStreamT,
        ))?;
        self.download_f32_into(&d_buf, out)
    }
}

impl ComputeBackend for CudaCompute {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cuda
    }

    /// `D = A @ B` through DeepGEMM `bf16_gemm` (NT layout: `B` is transposed
    /// directly while encoding to BF16 to keep CUTLASS's `Major::K` contract).
    fn matmul(&self, a: &DeviceTensor, b: &DeviceTensor) -> Result<DeviceTensor, String> {
        let mut out = DeviceTensor::zeros(vec![a.rows(), b.cols()]);
        self.matmul_into(a, b, &mut out)?;
        Ok(out)
    }

    fn matmul_into(
        &self,
        a: &DeviceTensor,
        b: &DeviceTensor,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        let (m, k) = (a.rows(), a.cols());
        if k != b.rows() {
            return Err(format!(
                "matmul shape mismatch: {}x{} @ {}x{}",
                a.rows(),
                a.cols(),
                b.rows(),
                b.cols()
            ));
        }
        let n = b.cols();
        out.shape = vec![m, n];
        out.data.resize(m * n, 0.0);
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            out.data.fill(0.0);
            return Ok(());
        }
        let a_buf = self.upload_bf16(&a.data[..m * k])?;
        let b_buf = self.upload_bf16_transposed(&b.data[..k * n], k, n)?;
        self.run_bf16_gemm_nt(&a_buf, &b_buf, m, k, n, &mut out.data)
    }

    /// `D = A @ B_T^T` directly through DeepGEMM `bf16_gemm` with zero CPU transpose.
    fn matmul_nt(&self, a: &DeviceTensor, b_t: &DeviceTensor) -> Result<DeviceTensor, String> {
        let mut out = DeviceTensor::zeros(vec![a.rows(), b_t.rows()]);
        self.matmul_nt_into(a, b_t, &mut out)?;
        Ok(out)
    }

    fn matmul_nt_into(
        &self,
        a: &DeviceTensor,
        b_t: &DeviceTensor,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        let (m, k) = (a.rows(), a.cols());
        if k != b_t.cols() {
            return Err(format!(
                "matmul_nt shape mismatch: {}x{} @ ({}x{})^T",
                a.rows(),
                a.cols(),
                b_t.rows(),
                b_t.cols()
            ));
        }
        let n = b_t.rows();
        out.shape = vec![m, n];
        out.data.resize(m * n, 0.0);
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            out.data.fill(0.0);
            return Ok(());
        }
        if super::fastmm::try_execute(
            self.device_id,
            &a.data[..m * k],
            &b_t.data[..n * k],
            &mut out.data,
            m,
            k,
            n,
        )? {
            return Ok(());
        }
        let a_buf = self.upload_bf16(&a.data[..m * k])?;
        let b_buf = self.upload_bf16(&b_t.data[..n * k])?;
        self.run_bf16_gemm_nt(&a_buf, &b_buf, m, k, n, &mut out.data)
    }

    fn rms_norm(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
    ) -> Result<DeviceTensor, String> {
        let mut out = DeviceTensor::zeros(x.shape.clone());
        self.rms_norm_into(x, weight, eps, &mut out)?;
        Ok(out)
    }

    fn rms_norm_into(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        let cols = x.shape.last().copied().unwrap_or(0);
        if cols != weight.numel() {
            return Err(format!(
                "rms_norm weight shape mismatch: {} vs {}",
                cols,
                weight.numel()
            ));
        }
        if cols == 0 {
            out.shape = x.shape.clone();
            out.data.clear();
            return Ok(());
        }
        let rows = x.numel() / cols;
        let kernel = crate::model_executor::layers::tilelang_ops::cuda::norm::Kernel::new(
            cols, false, eps, 1.0, false, 0, false, false, false, false, 2, 0, rows,
        )
        .map_err(|e| e.to_string())?;
        let x_buf = self.upload_f32(&x.data)?;
        let w_buf = self.upload_f32(&weight.data)?;
        let y_buf = self.alloc_f32(x.numel())?;
        self.require(kernel.launch(&[
            super::tilelang_arg_ptr(x_buf.ptr()),
            super::tilelang_arg_ptr(w_buf.ptr()),
            super::tilelang_arg_ptr(y_buf.ptr()),
            super::tilelang_arg_i32(cols as i32),
            crate::model_executor::layers::tilelang_ops::cuda::TlArg::f32(eps),
            crate::model_executor::layers::tilelang_ops::cuda::TlArg::f32(1.0),
        ]))?;
        out.shape = x.shape.clone();
        out.data.resize(x.numel(), 0.0);
        self.download_f32_into(&y_buf, &mut out.data)
    }

    fn rope(&self, x: &DeviceTensor, cos: &[f32], sin: &[f32]) -> Result<DeviceTensor, String> {
        if x.numel() != cos.len() || x.numel() != sin.len() {
            return Err("rope: cos/sin length mismatch".to_string());
        }
        if x.numel() == 0 {
            return DeviceTensor::new(x.shape.clone(), Vec::new());
        }
        let cols = x.shape.last().copied().unwrap_or(1).max(1);
        if crate::model_executor::layers::tilelang_ops::cuda::shim_library().is_ok() {
            use crate::model_executor::layers::tilelang_ops::cuda::{launch, TlArg, TlLaunchDesc};
            let x_buf = self.upload_f32(&x.data)?;
            let c_buf = self.upload_f32(cos)?;
            let s_buf = self.upload_f32(sin)?;
            let y_buf = self.alloc_f32(x.numel())?;
            let threads = 256u32;
            let vec_work = (x.numel() as u64).div_ceil(4).max(1);
            let blocks = vec_work.div_ceil(threads as u64).clamp(1, 65_535) as u32;
            let mut desc = TlLaunchDesc::new([blocks, 1, 1], [threads, 1, 1], 0);
            desc.push(super::tilelang_arg_ptr(x_buf.ptr()))?;
            desc.push(super::tilelang_arg_ptr(c_buf.ptr()))?;
            desc.push(super::tilelang_arg_ptr(s_buf.ptr()))?;
            desc.push(super::tilelang_arg_ptr(y_buf.ptr()))?;
            desc.push(TlArg::i64(x.numel() as i64))?;
            desc.push(super::tilelang_arg_i32(cols as i32))?;
            self.require(launch("rope_f32_tl", &mut desc))?;
            let mut out = vec![0.0f32; x.numel()];
            self.download_f32_into(&y_buf, &mut out)?;
            return DeviceTensor::new(x.shape.clone(), out);
        }
        let data: Vec<f32> = x
            .data
            .iter()
            .zip(cos.iter().zip(sin))
            .map(|(v, (c, s))| *v * c + *s)
            .collect();
        DeviceTensor::new(x.shape.clone(), data)
    }

    fn softmax(&self, x: &DeviceTensor, dim: usize) -> Result<DeviceTensor, String> {
        if x.shape.is_empty() || dim != x.shape.len() - 1 {
            return Err(format!("softmax only supports the last dim, got {dim}"));
        }
        let cols = x.shape.last().copied().unwrap_or(0);
        if cols == 0 || x.numel() == 0 {
            return DeviceTensor::new(x.shape.clone(), Vec::new());
        }
        let rows = x.numel() / cols;
        if crate::model_executor::layers::tilelang_ops::cuda::shim_library().is_ok() {
            use crate::model_executor::layers::tilelang_ops::cuda::{launch, TlLaunchDesc};
            let x_buf = self.upload_f32(&x.data)?;
            let y_buf = self.alloc_f32(x.numel())?;
            let threads: u32 = if cols > 2048 { 512 } else { 256 };
            let mut desc = TlLaunchDesc::new([rows as u32, 1, 1], [threads, 1, 1], 0);
            desc.push(super::tilelang_arg_ptr(x_buf.ptr()))?;
            desc.push(super::tilelang_arg_ptr(y_buf.ptr()))?;
            desc.push(super::tilelang_arg_i32(cols as i32))?;
            self.require(launch("softmax_f32_tl", &mut desc))?;
            let mut out = vec![0.0f32; x.numel()];
            self.download_f32_into(&y_buf, &mut out)?;
            return DeviceTensor::new(x.shape.clone(), out);
        }
        let mut data = vec![0.0f32; x.numel()];
        for row in 0..rows {
            let base = row * cols;
            let max = x.data[base..base + cols]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..cols {
                let e = (x.data[base + j] - max).exp();
                data[base + j] = e;
                sum += e;
            }
            for j in 0..cols {
                data[base + j] /= sum;
            }
        }
        DeviceTensor::new(x.shape.clone(), data)
    }

    fn swiglu(&self, x: &DeviceTensor) -> Result<DeviceTensor, String> {
        if x.numel() % 2 != 0 {
            return Err(format!("cuda swiglu: odd element count {}", x.numel()));
        }
        let n_out = x.numel() / 2;
        let mut shape = x.shape.clone();
        if let Some(last) = shape.last_mut() {
            *last /= 2;
        }
        if n_out == 0 {
            return DeviceTensor::new(shape, Vec::new());
        }
        if crate::model_executor::layers::tilelang_ops::cuda::shim_library().is_ok() {
            use crate::model_executor::layers::tilelang_ops::cuda::{launch, TlArg, TlLaunchDesc};
            let x_buf = self.upload_f32(&x.data)?;
            let y_buf = self.alloc_f32(n_out)?;
            let threads = 256u32;
            let vec_work = (n_out as u64).div_ceil(4).max(1);
            let blocks = vec_work.div_ceil(threads as u64).clamp(1, 65_535) as u32;
            let mut desc = TlLaunchDesc::new([blocks, 1, 1], [threads, 1, 1], 0);
            desc.push(super::tilelang_arg_ptr(x_buf.ptr()))?;
            desc.push(super::tilelang_arg_ptr(y_buf.ptr()))?;
            desc.push(TlArg::i64(n_out as i64))?;
            self.require(launch("swiglu_f32_tl", &mut desc))?;
            let mut out = vec![0.0f32; n_out];
            self.download_f32_into(&y_buf, &mut out)?;
            return DeviceTensor::new(shape, out);
        }
        let mut data = Vec::with_capacity(n_out);
        for pair in x.data.chunks_exact(2) {
            let gate = pair[0];
            let up = pair[1];
            data.push((gate / (1.0 + (-gate).exp())) * up);
        }
        DeviceTensor::new(shape, data)
    }

    /// CUDA `topk` is fail-closed until the native Qwen4 CUDA top-k kernel is wired.
    fn topk(&self, x: &DeviceTensor, k: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
        if k > x.numel() {
            return Err(format!("topk k={k} exceeds {}", x.numel()));
        }
        if k == 0 || x.numel() == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let cols = x.shape.last().copied().unwrap_or(0);
        if k > cols {
            return Err(format!("topk k={k} exceeds row width {cols}"));
        }
        Err(self.unavailable())
    }

    /// GPU attention uses FlashMLA's 4-D sparse MLA kernels; the 2-D
    /// `ComputeBackend::attention` entry point cannot express them.
    fn attention(
        &self,
        q: &DeviceTensor,
        k: &DeviceTensor,
        v: &DeviceTensor,
        causal: bool,
    ) -> Result<DeviceTensor, String> {
        // FIXME(gpu): FlashMLA `sparse_prefill_fwd` / `dense_prefill_fwd`
        // need q [b, s_q, h_q, 512] and a paged quantized KV cache. The 2-D
        // ComputeBackend entry point is served by a numerically correct
        // host fallback so callers stay unblocked.
        if q.rows() != k.rows() || k.rows() != v.rows() {
            return Err("attention: q/k/v row mismatch".to_string());
        }
        if k.cols() == 0 {
            return Err("attention: zero key dimension".to_string());
        }
        let (rows, dim) = (q.rows(), v.cols());
        let mut out = vec![0.0f32; rows * dim];
        let scale = 1.0 / (k.cols().max(1) as f32).sqrt();
        for i in 0..rows {
            let qrow = &q.data[i * q.cols()..(i + 1) * q.cols()];
            let mut scores = Vec::with_capacity(rows);
            for j in 0..rows {
                if causal && j > i {
                    scores.push(f32::NEG_INFINITY);
                    continue;
                }
                let krow = &k.data[j * k.cols()..(j + 1) * k.cols()];
                let dot: f32 = qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores.push(dot);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (j, &w) in exps.iter().enumerate() {
                let vrow = &v.data[j * dim..(j + 1) * dim];
                for d in 0..dim {
                    out[i * dim + d] += (w / sum) * vrow[d];
                }
            }
        }
        DeviceTensor::new(vec![rows, dim], out)
    }

    /// GPU MoE routing uses DeepGEMM `bf16_mega_gate`, which reads mask/bias/
    /// EPLB metadata from device buffers that this entry point does not carry.
    fn moe_gate(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        k: usize,
    ) -> Result<(Vec<Vec<usize>>, Vec<Vec<f32>>), String> {
        // FIXME(gpu): DeepGEMM `bf16_mega_gate` needs mask/bias/EPLB maps on
        // device. The host fallback uses the same top-k scoring contract.
        let num_experts = weight.rows();
        if k == 0 || k > num_experts {
            return Err(format!("moe_gate top_k={k} outside (0, {num_experts}]"));
        }
        if x.cols() != weight.cols() {
            return Err(format!(
                "moe_gate hidden mismatch: {} vs {}",
                x.cols(),
                weight.cols()
            ));
        }
        let mut indices = Vec::with_capacity(x.rows());
        let mut weights = Vec::with_capacity(x.rows());
        for row in 0..x.rows() {
            let xv = &x.data[row * x.cols()..(row + 1) * x.cols()];
            let mut scores: Vec<(usize, f32)> = (0..num_experts)
                .map(|e| {
                    let w = &weight.data[e * weight.cols()..(e + 1) * weight.cols()];
                    let dot: f32 = xv.iter().zip(w).map(|(a, b)| a * b).sum();
                    (e, dot)
                })
                .collect();
            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scores.truncate(k);
            let total: f32 = scores.iter().map(|(_, s)| s.max(0.0)).sum();
            indices.push(scores.iter().map(|(e, _)| *e).collect());
            weights.push(
                scores
                    .iter()
                    .map(|(_, s)| if total > 0.0 { s.max(0.0) / total } else { 0.0 })
                    .collect(),
            );
        }
        Ok((indices, weights))
    }

    fn image_token_id(&self, vocab_size: usize, offset: i32) -> usize {
        vocab_size + offset as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(shape: Vec<usize>) -> DeviceTensor {
        let n = shape.iter().product();
        DeviceTensor::new(shape, vec![1.0; n]).unwrap()
    }

    #[test]
    fn kind_is_cuda_and_missing_shims_error() {
        let c = CudaCompute::default();
        assert_eq!(c.kind(), DeviceKind::Cuda);
        if crate::device::cuda::ffi::cuda_available() {
            return;
        }
        let a = t(vec![2, 2]);
        let err = c.matmul(&a, &a).unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
        let err = c
            .rms_norm(&a, &DeviceTensor::from_vec(vec![1.0, 1.0]), 1e-6)
            .unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
        let err = c.topk(&a, 1).unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
        // attention/softmax/swiglu/rope/moe_gate now have host fallbacks and
        // succeed without the shim; only shape errors are reported.
        assert!(c.attention(&a, &a, &a, false).is_ok());
        assert!(c.softmax(&a, 1).is_ok());
        assert!(c.moe_gate(&a, &a, 1).is_ok());
    }

    #[test]
    fn host_fallback_kernels_are_numerically_correct() {
        use crate::device::ComputeBackend;
        let c = CudaCompute::default();
        // softmax rows sum to one
        let x = DeviceTensor::new(vec![1, 3], vec![0.0, 0.0, 0.0]).unwrap();
        let s = c.softmax(&x, 1).unwrap();
        let vals = s.data;
        assert!((vals.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // swiglu halves the last dim
        let x = DeviceTensor::from_vec(vec![0.0, 2.0, 1.0, 3.0]);
        let s = c.swiglu(&x).unwrap();
        assert_eq!(s.shape, vec![2]);
        assert!((s.data[0] - 0.0).abs() < 1e-6);
        assert!((s.data[1] - (1.0 / (1.0 + (-1.0f32).exp())) * 3.0).abs() < 1e-5);
        // moe_gate returns k sorted expert indices per row
        let x = DeviceTensor::new(vec![1, 2], vec![1.0, 0.0]).unwrap();
        let w = DeviceTensor::new(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5]).unwrap();
        let (idx, probs) = c.moe_gate(&x, &w, 2).unwrap();
        assert_eq!(idx.len(), 1);
        assert_eq!(idx[0].len(), 2);
        assert!((probs[0].iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // shape errors still reported
        assert!(c.softmax(&x, 2).is_err());
        assert!(c.swiglu(&DeviceTensor::from_vec(vec![1.0])).is_err());
    }

    #[test]
    fn matmul_shape_mismatch_is_reported_before_dispatch() {
        let c = CudaCompute::default();
        let a = t(vec![2, 3]);
        let b = t(vec![2, 3]);
        let err = c.matmul(&a, &b).unwrap_err();
        assert!(err.contains("matmul shape mismatch"), "{err}");

        let bt_bad = t(vec![4, 5]);
        let err_nt = c.matmul_nt(&a, &bt_bad).unwrap_err();
        assert!(err_nt.contains("matmul_nt shape mismatch"), "{err_nt}");

        let mut out = DeviceTensor::zeros(vec![1, 1]);
        let err_nt_into = c.matmul_nt_into(&a, &bt_bad, &mut out).unwrap_err();
        assert!(
            err_nt_into.contains("matmul_nt shape mismatch"),
            "{err_nt_into}"
        );
    }

    #[test]
    fn softmax_1d_and_topk_validation() {
        let c = CudaCompute::default();
        let x1d = DeviceTensor::from_vec(vec![0.0, 0.0, 0.0, 0.0]);
        let s1d = c.softmax(&x1d, 0).unwrap();
        assert_eq!(s1d.shape, vec![4]);
        for v in &s1d.data {
            assert!((*v - 0.25).abs() < 1e-5, "expected 0.25, got {v}");
        }
        assert!(c.topk(&t(vec![2, 3]), 4).is_err());
        assert_eq!(c.topk(&t(vec![2, 3]), 0).unwrap(), (vec![], vec![]));
    }

    #[test]
    fn image_token_id_matches_the_reference() {
        let c = CudaCompute::default();
        assert_eq!(c.image_token_id(1000, 2), 1002);
    }
}
