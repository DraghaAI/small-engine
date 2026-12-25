//! Unified device backends: compute, graph, communication and checkpoint I/O.
//!
//! The original DraghaEngine dispatches to CUDA / CANN kernels through
//! `dragha_engine._C`, vendored `FlashMLA`/`DeepGEMM`/`DeepEP`/`DeepSelect` and
//! TileLang ops. This module provides the Rust dispatch surface: every backend
//! is a trait with a complete CPU reference implementation. A GPU backend can
//! be plugged in per machine later without changing the model/engine code.
//!
//! `FIXME(gpu)` comments in individual modules mark the places where a
//! device-specific implementation is still required; those are wired to
//! [`ComputeBackend`] / [`GraphBackend`] / [`CommBackend`] here.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod multi_gpu_executor;
pub mod multi_gpu_plan;
pub mod offload;

use crate::perf::gemm::{gemm_nn_into, gemm_nt_into, Epilogue, GemmConfig};
use crate::perf::simd::rms_norm_rows_into;

/// Output of [`ComputeBackend::moe_gate`]: `(expert_indices_per_row, expert_weights_per_row)`.
pub type MoeGateOutput = (Vec<Vec<usize>>, Vec<Vec<f32>>);

/// Device family matching `dragha_engine/platform.py` `PlatformEnum`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceKind {
    /// Host CPU execution backend.
    #[default]
    Cpu,
    /// NVIDIA CUDA GPU backend.
    Cuda,
    /// Huawei Ascend NPU backend.
    Ascend,
}

impl DeviceKind {
    /// Returns `true` if this device kind represents a GPU or NPU accelerator.
    pub fn is_gpu(self) -> bool {
        matches!(self, DeviceKind::Cuda | DeviceKind::Ascend)
    }
}

/// Physical device handle.
pub trait Device: Send + Sync {
    /// Returns the kind of physical device represented by this handle.
    fn kind(&self) -> DeviceKind;
    /// Blocks until all previously enqueued work on this device completes.
    fn synchronize(&self) {}
}

/// CPU physical device handle.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuDevice;

impl Device for CpuDevice {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }
}

/// Minimal row-major f32 tensor used by the backend APIs.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceTensor {
    /// Tensor dimensions in row-major order.
    pub shape: Vec<usize>,
    /// Contiguous row-major `f32` buffer.
    pub data: Vec<f32>,
}

impl DeviceTensor {
    /// Creates a new tensor after verifying `shape` matches `data.len()` without overflow.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimension product overflows `usize` or does not equal `data.len()`.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, String> {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("tensor shape {shape:?} overflows usize"))?;
        if numel != data.len() {
            return Err(format!(
                "tensor shape {:?} needs {numel} values, got {}",
                shape,
                data.len()
            ));
        }
        Ok(Self { shape, data })
    }

    /// Creates a zero-initialized tensor with the given `shape`.
    ///
    /// # Panics
    ///
    /// Panics if the product of `shape` dimensions overflows `usize`.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .expect("tensor shape overflows usize");
        Self {
            shape,
            data: vec![0.0; numel],
        }
    }

    /// Wraps a 1-D vector as a `[data.len()]` tensor.
    pub fn from_vec(data: Vec<f32>) -> Self {
        Self {
            shape: vec![data.len()],
            data,
        }
    }

    /// Returns the total number of elements stored in `data`.
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Returns a cloned tensor reshaped to `shape`.
    ///
    /// # Errors
    ///
    /// Returns an error if `shape` has a different element count or overflows `usize`.
    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self, String> {
        Self::new(shape, self.data.clone())
    }

    /// Leading dimension size (`shape[0]`, or `0` if empty).
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// Second dimension size (`shape[1]`, or `1` for 0-D/1-D tensors).
    pub fn cols(&self) -> usize {
        self.shape.get(1).copied().unwrap_or(1)
    }
}

/// Validates and computes `(m, k, n, mk, kn, mn)` for `A[m, k] @ B[k, n]`.
fn validate_matmul_nn(
    a: &DeviceTensor,
    b: &DeviceTensor,
) -> Result<(usize, usize, usize, usize, usize, usize), String> {
    if a.cols() != b.rows() {
        return Err(format!(
            "matmul shape mismatch: {}x{} @ {}x{}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        ));
    }
    let (m, k, n) = (a.rows(), a.cols(), b.cols());
    let mk = m
        .checked_mul(k)
        .ok_or_else(|| "matmul: m*k dimension overflow".to_string())?;
    let kn = k
        .checked_mul(n)
        .ok_or_else(|| "matmul: k*n dimension overflow".to_string())?;
    let mn = m
        .checked_mul(n)
        .ok_or_else(|| "matmul: m*n dimension overflow".to_string())?;
    if a.data.len() < mk || b.data.len() < kn {
        return Err(format!(
            "matmul buffer too small: a={} (need {mk}), b={} (need {kn})",
            a.data.len(),
            b.data.len()
        ));
    }
    Ok((m, k, n, mk, kn, mn))
}

/// Validates and computes `(m, k, n, mk, nk, mn)` for `A[m, k] @ B_T[n, k]^T`.
fn validate_matmul_nt(
    a: &DeviceTensor,
    b_t: &DeviceTensor,
) -> Result<(usize, usize, usize, usize, usize, usize), String> {
    if a.cols() != b_t.cols() {
        return Err(format!(
            "matmul_nt shape mismatch: {}x{} @ ({}x{})^T",
            a.rows(),
            a.cols(),
            b_t.rows(),
            b_t.cols()
        ));
    }
    let (m, k, n) = (a.rows(), a.cols(), b_t.rows());
    let mk = m
        .checked_mul(k)
        .ok_or_else(|| "matmul_nt: m*k dimension overflow".to_string())?;
    let nk = n
        .checked_mul(k)
        .ok_or_else(|| "matmul_nt: n*k dimension overflow".to_string())?;
    let mn = m
        .checked_mul(n)
        .ok_or_else(|| "matmul_nt: m*n dimension overflow".to_string())?;
    if a.data.len() < mk || b_t.data.len() < nk {
        return Err(format!(
            "matmul_nt buffer too small: a={} (need {mk}), b_t={} (need {nk})",
            a.data.len(),
            b_t.data.len()
        ));
    }
    Ok((m, k, n, mk, nk, mn))
}

/// Compute backend. All methods have a CPU reference default implementation,
/// so a device backend only needs to override the kernels it accelerates.
pub trait ComputeBackend: Send + Sync {
    /// Returns the device family served by this backend.
    fn kind(&self) -> DeviceKind;

    /// Matrix multiplication `A[m, k] @ B[k, n]` returning a newly allocated `[m, n]` tensor.
    fn matmul(&self, a: &DeviceTensor, b: &DeviceTensor) -> Result<DeviceTensor, String> {
        let (m, k, n, mk, kn, mn) = validate_matmul_nn(a, b)?;
        if m == 0 || n == 0 {
            return DeviceTensor::new(vec![m, n], Vec::new());
        }
        if k == 0 {
            return DeviceTensor::new(vec![m, n], vec![0.0f32; mn]);
        }
        let mut out = vec![0.0f32; mn];
        gemm_nn_into(
            &a.data[..mk],
            &b.data[..kn],
            &mut out,
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )?;
        DeviceTensor::new(vec![m, n], out)
    }

    /// Matrix multiplication `A[m, k] @ B[k, n]` writing into `out` (reusing its buffer).
    fn matmul_into(
        &self,
        a: &DeviceTensor,
        b: &DeviceTensor,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        *out = self.matmul(a, b)?;
        Ok(())
    }

    /// Matrix multiplication with transposed right operand `A[m, k] @ B_T[n, k]^T`.
    fn matmul_nt(&self, a: &DeviceTensor, b_t: &DeviceTensor) -> Result<DeviceTensor, String> {
        let (_m, k, n, _mk, _nk, _mn) = validate_matmul_nt(a, b_t)?;
        let mut b = vec![0.0f32; k * n];
        for p in 0..k {
            for j in 0..n {
                b[p * n + j] = b_t.data[j * k + p];
            }
        }
        let b_tensor = DeviceTensor::new(vec![k, n], b)?;
        self.matmul(a, &b_tensor)
    }

    /// Matrix multiplication `A[m, k] @ B_T[n, k]^T` writing into `out` (reusing its buffer).
    fn matmul_nt_into(
        &self,
        a: &DeviceTensor,
        b_t: &DeviceTensor,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        *out = self.matmul_nt(a, b_t)?;
        Ok(())
    }

    /// Root-mean-square layer normalization over the trailing dimension.
    fn rms_norm(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
    ) -> Result<DeviceTensor, String> {
        let width = x.shape.last().copied().unwrap_or(0);
        if width != weight.numel() {
            return Err(format!(
                "rms_norm weight shape mismatch: {} vs {}",
                width,
                weight.numel()
            ));
        }
        if width == 0 {
            if x.data.is_empty() {
                return DeviceTensor::new(x.shape.clone(), Vec::new());
            }
            return Err("rms_norm width must be > 0 for non-empty tensor".to_string());
        }
        if !x.data.len().is_multiple_of(width) {
            return Err(format!(
                "rms_norm data length {} is not divisible by width {width}",
                x.data.len()
            ));
        }
        let mut out = vec![0.0f32; x.data.len()];
        rms_norm_rows_into(&x.data, &weight.data, width, eps, &mut out)?;
        DeviceTensor::new(x.shape.clone(), out)
    }

    /// Root-mean-square layer normalization writing into `out` (reusing its buffer).
    fn rms_norm_into(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        *out = self.rms_norm(x, weight, eps)?;
        Ok(())
    }

    /// Elementwise rotary position transform `x * cos + sin`.
    fn rope(&self, x: &DeviceTensor, cos: &[f32], sin: &[f32]) -> Result<DeviceTensor, String> {
        if x.numel() != cos.len() || x.numel() != sin.len() {
            return Err("rope: cos/sin length mismatch".to_string());
        }
        let out: Vec<f32> = x
            .data
            .iter()
            .zip(cos.iter().zip(sin))
            .map(|(v, (c, s))| *v * c + *s)
            .collect();
        DeviceTensor::new(x.shape.clone(), out)
    }

    /// Numerically stable softmax along the last tensor dimension.
    fn softmax(&self, x: &DeviceTensor, dim: usize) -> Result<DeviceTensor, String> {
        if x.shape.is_empty() || dim != x.shape.len() - 1 {
            return Err(format!("softmax only supports the last dim, got {dim}"));
        }
        let width = x.shape.last().copied().unwrap_or(0);
        if width == 0 {
            if x.data.is_empty() {
                return DeviceTensor::new(x.shape.clone(), Vec::new());
            }
            return Err("softmax width must be > 0 for non-empty tensor".to_string());
        }
        if x.data.is_empty() {
            return DeviceTensor::new(x.shape.clone(), Vec::new());
        }
        if !x.data.len().is_multiple_of(width) {
            return Err(format!(
                "softmax data length {} is not divisible by width {width}",
                x.data.len()
            ));
        }
        let mut out = vec![0.0f32; x.data.len()];
        for (in_row, out_row) in x.data.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            let max = in_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (dst, &src) in out_row.iter_mut().zip(in_row) {
                let e = (src - max).exp();
                *dst = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for dst in out_row.iter_mut() {
                *dst *= inv;
            }
        }
        DeviceTensor::new(x.shape.clone(), out)
    }

    /// SwiGLU activation over interleaved `(gate, up)` pairs, returning a 1-D tensor.
    fn swiglu(&self, x: &DeviceTensor) -> Result<DeviceTensor, String> {
        if !x.numel().is_multiple_of(2) {
            return Err(format!(
                "swiglu requires an even number of elements, got {}",
                x.numel()
            ));
        }
        let (pairs, _) = x.data.as_chunks::<2>();
        let out: Vec<f32> = pairs
            .iter()
            .map(|p| p[0] / (1.0 + (-p[0]).exp()) * p[1])
            .collect();
        DeviceTensor::new(vec![out.len()], out)
    }

    /// Top-`k` largest elements and their flat indices (descending value, ascending index tie-break).
    fn topk(&self, x: &DeviceTensor, k: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
        if k > x.numel() {
            return Err(format!("topk k={k} exceeds {}", x.numel()));
        }
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut order: Vec<usize> = (0..x.numel()).collect();
        if k < order.len() {
            order.select_nth_unstable_by(k - 1, |&i, &j| {
                x.data[j].total_cmp(&x.data[i]).then(i.cmp(&j))
            });
            order.truncate(k);
        }
        order.sort_by(|&i, &j| x.data[j].total_cmp(&x.data[i]).then(i.cmp(&j)));
        let values = order.iter().map(|&i| x.data[i]).collect();
        Ok((order, values))
    }

    /// Scaled dot-product attention with optional causal mask.
    fn attention(
        &self,
        q: &DeviceTensor,
        k: &DeviceTensor,
        v: &DeviceTensor,
        causal: bool,
    ) -> Result<DeviceTensor, String> {
        if q.rows() != k.rows() || k.rows() != v.rows() {
            return Err("attention: q/k/v row mismatch".to_string());
        }
        if q.cols() != k.cols() {
            return Err(format!(
                "attention: q/k col mismatch: {} vs {}",
                q.cols(),
                k.cols()
            ));
        }
        let (m, d) = (q.rows(), q.cols());
        let n = k.rows();
        let qk_len = m
            .checked_mul(d)
            .ok_or_else(|| "attention: q*d overflow".to_string())?;
        let mn = m
            .checked_mul(n)
            .ok_or_else(|| "attention: m*n overflow".to_string())?;
        let vn_len = n
            .checked_mul(v.cols())
            .ok_or_else(|| "attention: v size overflow".to_string())?;
        if q.data.len() < qk_len || k.data.len() < qk_len || v.data.len() < vn_len {
            return Err("attention: input tensor buffer smaller than 2-D extent".to_string());
        }
        if m == 0 || n == 0 {
            return DeviceTensor::new(vec![m, v.cols()], Vec::new());
        }

        let scale = 1.0 / (d.max(1) as f32).sqrt();
        let mut scores = vec![0.0f32; mn];
        for i in 0..m {
            for j in 0..n {
                if causal && j > i {
                    scores[i * n + j] = f32::NEG_INFINITY;
                    continue;
                }
                let dot: f32 = (0..d).map(|p| q.data[i * d + p] * k.data[j * d + p]).sum();
                scores[i * n + j] = dot * scale;
            }
        }
        let probs = self.softmax(&DeviceTensor::new(vec![m, n], scores)?, 1)?;
        self.matmul(&probs, v)
    }

    /// MoE gate: top-`top_k` routed experts with softmax weights.
    fn moe_gate(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        top_k: usize,
    ) -> Result<MoeGateOutput, String> {
        let logits = self.matmul(x, weight)?;
        let probs = self.softmax(&logits, 1)?;
        let cols = probs.cols();
        if cols == 0 {
            return Err("moe_gate: empty expert dimension".to_string());
        }
        if top_k > cols {
            return Err(format!("moe_gate: top_k={top_k} exceeds {cols}"));
        }
        let mut ids = Vec::with_capacity(probs.rows());
        let mut ws = Vec::with_capacity(probs.rows());
        let mut row_buf = DeviceTensor::zeros(vec![cols]);
        for row in probs.data.chunks_exact(cols) {
            row_buf.data.copy_from_slice(row);
            let (idx, val) = self.topk(&row_buf, top_k)?;
            ids.push(idx);
            ws.push(val);
        }
        Ok((ids, ws))
    }

    /// Image special-token id (`vocab_size + offset`, where `offset: i32`).
    fn image_token_id(&self, vocab_size: usize, offset: i32) -> usize {
        vocab_size + offset as usize
    }
}

/// CPU implementation of [`ComputeBackend`] backed by SIMD and persistent-pool GEMM kernels.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuCompute;

impl ComputeBackend for CpuCompute {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn matmul_into(
        &self,
        a: &DeviceTensor,
        b: &DeviceTensor,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        let (m, k, n, mk, kn, mn) = validate_matmul_nn(a, b)?;
        out.shape.clear();
        out.shape.push(m);
        out.shape.push(n);
        if m == 0 || n == 0 {
            out.data.clear();
            return Ok(());
        }
        out.data.resize(mn, 0.0);
        if k == 0 {
            out.data.fill(0.0);
            return Ok(());
        }
        gemm_nn_into(
            &a.data[..mk],
            &b.data[..kn],
            &mut out.data[..mn],
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )?;
        Ok(())
    }

    fn matmul_nt(&self, a: &DeviceTensor, b_t: &DeviceTensor) -> Result<DeviceTensor, String> {
        let (m, k, n, mk, nk, mn) = validate_matmul_nt(a, b_t)?;
        if m == 0 || n == 0 {
            return DeviceTensor::new(vec![m, n], Vec::new());
        }
        if k == 0 {
            return DeviceTensor::new(vec![m, n], vec![0.0f32; mn]);
        }
        let mut out = vec![0.0f32; mn];
        gemm_nt_into(
            &a.data[..mk],
            &b_t.data[..nk],
            &mut out,
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )?;
        DeviceTensor::new(vec![m, n], out)
    }

    fn matmul_nt_into(
        &self,
        a: &DeviceTensor,
        b_t: &DeviceTensor,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        let (m, k, n, mk, nk, mn) = validate_matmul_nt(a, b_t)?;
        out.shape.clear();
        out.shape.push(m);
        out.shape.push(n);
        if m == 0 || n == 0 {
            out.data.clear();
            return Ok(());
        }
        out.data.resize(mn, 0.0);
        if k == 0 {
            out.data.fill(0.0);
            return Ok(());
        }
        gemm_nt_into(
            &a.data[..mk],
            &b_t.data[..nk],
            &mut out.data[..mn],
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )?;
        Ok(())
    }

    fn rms_norm_into(
        &self,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
        out: &mut DeviceTensor,
    ) -> Result<(), String> {
        let width = x.shape.last().copied().unwrap_or(0);
        if width != weight.numel() {
            return Err(format!(
                "rms_norm weight shape mismatch: {} vs {}",
                width,
                weight.numel()
            ));
        }
        if width == 0 {
            if x.data.is_empty() {
                out.shape.clone_from(&x.shape);
                out.data.clear();
                return Ok(());
            }
            return Err("rms_norm width must be > 0 for non-empty tensor".to_string());
        }
        if !x.data.len().is_multiple_of(width) {
            return Err(format!(
                "rms_norm data length {} is not divisible by width {width}",
                x.data.len()
            ));
        }
        out.shape.clone_from(&x.shape);
        out.data.resize(x.data.len(), 0.0);
        rms_norm_rows_into(&x.data, &weight.data, width, eps, &mut out.data)?;
        Ok(())
    }
}

/// Error returned by a device backend that needs a GPU toolchain/vendor SDK.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBackendError(pub DeviceKind);

impl std::fmt::Display for DeviceBackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} backend requires the GPU toolchain and vendor SDK",
            self.0
        )
    }
}
impl std::error::Error for DeviceBackendError {}

/// Typed accelerator backend placeholder. GPU kernels are not compiled into
/// this CPU build; every kernel call returns [`DeviceBackendError`] until a
/// matching CUDA/CANN implementation is linked in the GPU phase.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcceleratorCompute(pub DeviceKind);

impl ComputeBackend for AcceleratorCompute {
    fn kind(&self) -> DeviceKind {
        self.0
    }
    fn matmul(&self, _a: &DeviceTensor, _b: &DeviceTensor) -> Result<DeviceTensor, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn matmul_into(
        &self,
        _a: &DeviceTensor,
        _b: &DeviceTensor,
        _out: &mut DeviceTensor,
    ) -> Result<(), String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn matmul_nt(&self, _a: &DeviceTensor, _b_t: &DeviceTensor) -> Result<DeviceTensor, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn matmul_nt_into(
        &self,
        _a: &DeviceTensor,
        _b_t: &DeviceTensor,
        _out: &mut DeviceTensor,
    ) -> Result<(), String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn rms_norm(
        &self,
        _x: &DeviceTensor,
        _w: &DeviceTensor,
        _eps: f32,
    ) -> Result<DeviceTensor, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn rms_norm_into(
        &self,
        _x: &DeviceTensor,
        _w: &DeviceTensor,
        _eps: f32,
        _out: &mut DeviceTensor,
    ) -> Result<(), String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn rope(&self, _x: &DeviceTensor, _cos: &[f32], _sin: &[f32]) -> Result<DeviceTensor, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn softmax(&self, _x: &DeviceTensor, _dim: usize) -> Result<DeviceTensor, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn swiglu(&self, _x: &DeviceTensor) -> Result<DeviceTensor, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn topk(&self, _x: &DeviceTensor, _k: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn attention(
        &self,
        _q: &DeviceTensor,
        _k: &DeviceTensor,
        _v: &DeviceTensor,
        _causal: bool,
    ) -> Result<DeviceTensor, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn moe_gate(
        &self,
        _x: &DeviceTensor,
        _w: &DeviceTensor,
        _k: usize,
    ) -> Result<MoeGateOutput, String> {
        Err(DeviceBackendError(self.0).to_string())
    }
    fn image_token_id(&self, vocab_size: usize, offset: i32) -> usize {
        vocab_size + offset as usize
    }
}

/// Type alias for the placeholder CUDA compute backend when `cuda` feature is off.
pub type CudaCompute = AcceleratorCompute;
/// Type alias for the placeholder Ascend compute backend.
pub type AscendCompute = AcceleratorCompute;

/// CUDA-graph style command recording. CPU backend replays recorded ops.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphOp {
    /// Fill `tensor` with constant `value`.
    Fill {
        /// Target tensor handle.
        tensor: usize,
        /// Scalar fill value.
        value: f32,
    },
    /// Elementwise `out = a + b`.
    Add {
        /// Destination tensor handle.
        out: usize,
        /// Left operand tensor handle.
        a: usize,
        /// Right operand tensor handle.
        b: usize,
    },
    /// Elementwise `out = a * b`.
    Mul {
        /// Destination tensor handle.
        out: usize,
        /// Left operand tensor handle.
        a: usize,
        /// Right operand tensor handle.
        b: usize,
    },
    /// No-operation marker.
    Noop,
}

/// Opaque handle to a captured computation graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphHandle(pub usize);

/// Graph capture and replay backend abstraction.
pub trait GraphBackend: Send + Sync {
    /// Returns the device kind associated with this graph backend.
    fn kind(&self) -> DeviceKind;
    /// Begins recording subsequent operations into a new graph.
    fn begin_capture(&mut self);
    /// Finalizes the active recording and returns a replayable [`GraphHandle`].
    fn end_capture(&mut self, name: &str) -> Result<GraphHandle, String>;
    /// Returns `true` if a capture session is currently active.
    fn is_capturing(&self) -> bool;
    /// Registers `tensor` with the graph runtime and returns its integer handle.
    fn register_tensor(&mut self, tensor: DeviceTensor) -> usize;
    /// Executes the recorded graph identified by `handle`.
    fn replay(&mut self, handle: GraphHandle) -> Result<(), String>;
    /// Releases resources associated with `handle`.
    fn destroy(&mut self, handle: GraphHandle);
}

/// CPU graph capture and replay implementation.
#[derive(Debug, Default)]
pub struct CpuGraph {
    tensors: HashMap<usize, DeviceTensor>,
    graphs: HashMap<usize, Vec<GraphOp>>,
    recording: Vec<GraphOp>,
    capturing: bool,
    next_tensor: usize,
    next_graph: usize,
}

impl CpuGraph {
    fn record(&mut self, op: GraphOp) -> Result<(), String> {
        if !self.capturing {
            return Err("not capturing".to_string());
        }
        self.recording.push(op);
        Ok(())
    }

    /// Records a constant fill operation into the active graph capture.
    pub fn fill(&mut self, tensor: usize, value: f32) -> Result<(), String> {
        self.record(GraphOp::Fill { tensor, value })
    }

    /// Records an elementwise addition `out = a + b` into the active graph capture.
    pub fn add(&mut self, out: usize, a: usize, b: usize) -> Result<(), String> {
        self.record(GraphOp::Add { out, a, b })
    }

    /// Records an elementwise multiplication `out = a * b` into the active graph capture.
    pub fn mul(&mut self, out: usize, a: usize, b: usize) -> Result<(), String> {
        self.record(GraphOp::Mul { out, a, b })
    }

    /// Returns a reference to a registered tensor by handle.
    pub fn tensor(&self, id: usize) -> Option<&DeviceTensor> {
        self.tensors.get(&id)
    }
}

fn replay_binary_op(
    tensors: &mut HashMap<usize, DeviceTensor>,
    out: usize,
    a: usize,
    b: usize,
    op_name: &str,
    f: impl Fn(f32, f32) -> f32,
) -> Result<(), String> {
    if out != a && out != b {
        let len_a = tensors.get(&a).ok_or("unknown tensor a")?.data.len();
        let len_b = tensors.get(&b).ok_or("unknown tensor b")?.data.len();
        if len_a != len_b {
            return Err(format!("{op_name} shape mismatch"));
        }
        let len_out = tensors.get(&out).ok_or("unknown out tensor")?.data.len();
        if len_out != len_a {
            return Err(format!(
                "{op_name} output shape mismatch: expected {len_a}, got {len_out}"
            ));
        }
        let mut t_out = tensors.remove(&out).ok_or("unknown out tensor")?;
        let ta = &tensors[&a].data;
        let tb = &tensors[&b].data;
        for (o, (&x, &y)) in t_out.data.iter_mut().zip(ta.iter().zip(tb)) {
            *o = f(x, y);
        }
        tensors.insert(out, t_out);
        return Ok(());
    }

    let len_a = tensors.get(&a).ok_or("unknown tensor a")?.data.len();
    let len_b = tensors.get(&b).ok_or("unknown tensor b")?.data.len();
    if len_a != len_b {
        return Err(format!("{op_name} shape mismatch"));
    }
    let len_out = tensors.get(&out).ok_or("unknown out tensor")?.data.len();
    if len_out != len_a {
        return Err(format!(
            "{op_name} output shape mismatch: expected {len_a}, got {len_out}"
        ));
    }
    let a_data = tensors.get(&a).ok_or("unknown tensor a")?.data.clone();
    let b_data = tensors.get(&b).ok_or("unknown tensor b")?.data.clone();
    let t = tensors.get_mut(&out).ok_or("unknown out tensor")?;
    for (o, (x, y)) in t.data.iter_mut().zip(a_data.iter().zip(&b_data)) {
        *o = f(*x, *y);
    }
    Ok(())
}

impl GraphBackend for CpuGraph {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }
    fn begin_capture(&mut self) {
        self.recording.clear();
        self.capturing = true;
    }
    fn end_capture(&mut self, _name: &str) -> Result<GraphHandle, String> {
        if !self.capturing {
            return Err("not capturing".to_string());
        }
        let id = self.next_graph;
        self.next_graph += 1;
        self.graphs.insert(id, std::mem::take(&mut self.recording));
        self.capturing = false;
        Ok(GraphHandle(id))
    }
    fn is_capturing(&self) -> bool {
        self.capturing
    }
    fn register_tensor(&mut self, tensor: DeviceTensor) -> usize {
        let id = self.next_tensor;
        self.next_tensor += 1;
        self.tensors.insert(id, tensor);
        id
    }
    fn replay(&mut self, handle: GraphHandle) -> Result<(), String> {
        let ops = self.graphs.get(&handle.0).ok_or("unknown graph")?;
        for op in ops {
            match *op {
                GraphOp::Fill { tensor, value } => {
                    let t = self.tensors.get_mut(&tensor).ok_or("unknown tensor")?;
                    t.data.fill(value);
                }
                GraphOp::Add { out, a, b } => {
                    replay_binary_op(&mut self.tensors, out, a, b, "add", |x, y| x + y)?;
                }
                GraphOp::Mul { out, a, b } => {
                    replay_binary_op(&mut self.tensors, out, a, b, "mul", |x, y| x * y)?;
                }
                GraphOp::Noop => {}
            }
        }
        Ok(())
    }
    fn destroy(&mut self, handle: GraphHandle) {
        self.graphs.remove(&handle.0);
    }
}

/// Collective reduction operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// Elementwise sum across ranks.
    Sum,
    /// Elementwise minimum across ranks.
    Min,
    /// Elementwise maximum across ranks.
    Max,
}

/// Process-group abstraction replacing `torch::c10d` / NCCL / HCCL.
pub trait CommBackend: Send + Sync {
    /// Returns the device kind backing collective operations.
    fn kind(&self) -> DeviceKind;
    /// Returns this process's rank within the communicator (`0` for single-rank).
    fn rank(&self) -> usize {
        0
    }
    /// Returns total number of ranks in the communicator (`1` for single-rank).
    fn world_size(&self) -> usize {
        1
    }
    /// Performs an in-place all-reduce of `data` using `op`.
    fn all_reduce(&self, data: &mut [f32], op: ReduceOp) {
        let _ = (data, op); // single rank is identity
    }
    /// Broadcasts `data` from `src` rank to all ranks.
    fn broadcast(&self, data: &mut [f32], src: usize) {
        assert_eq!(src, 0, "single-rank broadcast source must be 0");
        let _ = data;
    }
    /// Gathers `data` from all ranks onto `dst` rank.
    fn gather(&self, data: &[f32], dst: usize) -> Option<Vec<Vec<f32>>> {
        assert_eq!(dst, 0, "single-rank gather destination must be 0");
        Some(vec![data.to_vec()])
    }
    /// Synchronizes all ranks at a collective barrier.
    fn barrier(&self) {}
}

/// Single-rank CPU no-op collective communication backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuComm;

impl CommBackend for CpuComm {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }
}

/// Checkpoint backend. `DummyCheckpoint` covers profiling/warmup (`load_format="dummy"`);
/// `IndexedCheckpoint` reads a safetensors-style JSON index + binary shard.
pub trait CheckpointBackend: Send + Sync {
    /// Loads a named tensor from the checkpoint if present.
    fn load(&self, name: &str) -> Option<DeviceTensor>;
    /// Returns `true` if `name` exists in the checkpoint.
    fn contains(&self, name: &str) -> bool {
        self.load(name).is_some()
    }
}

/// Deterministic zero-filled checkpoint stub used for dummy/warmup model loads.
#[derive(Clone, Copy, Debug, Default)]
pub struct DummyCheckpoint;

impl CheckpointBackend for DummyCheckpoint {
    fn load(&self, name: &str) -> Option<DeviceTensor> {
        // Stable pseudo-shape from the name so repeated loads agree.
        let n = name.bytes().fold(17usize, |acc, b| {
            acc.wrapping_mul(31).wrapping_add(b as usize)
        }) % 64
            + 1;
        Some(DeviceTensor::zeros(vec![n]))
    }
}

/// `IndexedCheckpoint`: JSON map `{"tensor.name": {"shape":[...], "offset":n, "length":m}}`
/// plus a little-endian f32 shard. Mirrors the HF safetensors index layout.
pub struct IndexedCheckpoint {
    entries: HashMap<String, (Vec<usize>, usize, usize)>,
    shard: Arc<Vec<u8>>,
}

impl IndexedCheckpoint {
    /// Loads an indexed checkpoint from a JSON index file and little-endian `f32` shard file.
    ///
    /// # Errors
    ///
    /// Returns an error if either file cannot be read or the JSON index schema is invalid.
    pub fn from_files(
        index_path: &std::path::Path,
        shard_path: &std::path::Path,
    ) -> Result<Self, String> {
        let text = std::fs::read_to_string(index_path).map_err(|e| e.to_string())?;
        let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let mut entries = HashMap::new();
        for (name, v) in json.as_object().ok_or("index must be a JSON object")? {
            let shape = v
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or("missing shape")?
                .iter()
                .filter_map(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .collect::<Vec<_>>();
            let offset = v
                .get("offset")
                .and_then(serde_json::Value::as_u64)
                .ok_or("missing offset")? as usize;
            let length = v
                .get("length")
                .and_then(serde_json::Value::as_u64)
                .ok_or("missing length")? as usize;
            entries.insert(name.clone(), (shape, offset, length));
        }
        let shard = std::fs::read(shard_path).map_err(|e| e.to_string())?;
        Ok(Self {
            entries,
            shard: Arc::new(shard),
        })
    }
}

impl CheckpointBackend for IndexedCheckpoint {
    fn load(&self, name: &str) -> Option<DeviceTensor> {
        let (shape, offset, length) = self.entries.get(name)?;
        let byte_len = length.checked_mul(4)?;
        let end = offset.checked_add(byte_len)?;
        let bytes = self.shard.get(*offset..end)?;
        let (chunks, _) = bytes.as_chunks::<4>();
        let data = chunks
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<_>>();
        DeviceTensor::new(shape.clone(), data).ok()
    }
}

/// Bundle of backends used by the engine. Swap the boxes to move to a GPU host.
pub struct DeviceRuntime {
    /// Physical device handle.
    pub device: Box<dyn Device>,
    /// Compute kernel backend.
    pub compute: Box<dyn ComputeBackend>,
    /// Graph capture/replay backend.
    pub graph: Box<dyn GraphBackend>,
    /// Collective communication backend.
    pub comm: Box<dyn CommBackend>,
    /// Weight checkpoint loader backend.
    pub checkpoint: Box<dyn CheckpointBackend>,
}

impl Default for DeviceRuntime {
    fn default() -> Self {
        Self::cpu()
    }
}

impl DeviceRuntime {
    /// Constructs a runtime wired to all CPU reference backends.
    pub fn cpu() -> Self {
        Self {
            device: Box::new(CpuDevice),
            compute: Box::new(CpuCompute),
            graph: Box::new(CpuGraph::default()),
            comm: Box::new(CpuComm),
            checkpoint: Box::new(DummyCheckpoint),
        }
    }

    /// Returns the active [`DeviceKind`] of this runtime.
    pub fn kind(&self) -> DeviceKind {
        self.device.kind()
    }

    /// Build a runtime for the requested device. CPU is fully functional;
    /// accelerator kinds return typed [`DeviceBackendError`] from kernel calls
    /// until their device crates are linked in the GPU phase.
    pub fn for_kind(kind: DeviceKind) -> Self {
        match kind {
            DeviceKind::Cpu => Self::cpu(),
            DeviceKind::Cuda | DeviceKind::Ascend => Self {
                device: Box::new(AcceleratorDevice(kind)),
                compute: Box::new(AcceleratorCompute(kind)),
                graph: Box::new(CpuGraph::default()),
                comm: Box::new(CpuComm),
                checkpoint: Box::new(DummyCheckpoint),
            },
        }
    }
}

/// Placeholder physical device handle for GPU/NPU accelerators.
#[derive(Clone, Copy, Debug)]
pub struct AcceleratorDevice(pub DeviceKind);

impl Device for AcceleratorDevice {
    fn kind(&self) -> DeviceKind {
        self.0
    }
    fn synchronize(&self) {
        // Device sync must be implemented with the CUDA/HCCL runtime.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_reference_kernels() {
        let b = CpuCompute;
        let a = DeviceTensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let w = DeviceTensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(b.matmul(&a, &w).unwrap().data, a.data);
        let x = DeviceTensor::new(vec![2, 2], vec![3.0, 4.0, 0.0, 0.0]).unwrap();
        let norm = b
            .rms_norm(&x, &DeviceTensor::from_vec(vec![1.0, 1.0]), 1e-6)
            .unwrap();
        // RMS norm divides by sqrt(mean(x^2) + eps) = sqrt(12.5).
        assert!((norm.data[0] - 0.848528).abs() < 1e-5);
        assert_eq!(b.topk(&x, 1).unwrap().0, vec![1]);
        let sw = b.swiglu(&DeviceTensor::from_vec(vec![0.0, 2.0])).unwrap();
        assert_eq!(sw.data, vec![0.0]);
        assert_eq!(b.image_token_id(1000, 2), 1002);
    }

    #[test]
    fn matmul_into_and_matmul_nt_into_reuse_buffers() {
        let cpu = CpuCompute;
        let a = DeviceTensor::new(vec![3, 4], (1..=12).map(|v| v as f32).collect()).unwrap();
        let b_nn =
            DeviceTensor::new(vec![4, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0]).unwrap();
        let mut out = DeviceTensor::zeros(vec![3, 2]);
        let cap_before = out.data.capacity();
        cpu.matmul_into(&a, &b_nn, &mut out).unwrap();
        assert_eq!(out.shape, vec![3, 2]);
        assert_eq!(out.data.capacity(), cap_before);
        let expected = cpu.matmul(&a, &b_nn).unwrap();
        assert_eq!(out.data, expected.data);

        // b_t is [2, 4] (transpose of b_nn)
        let b_t =
            DeviceTensor::new(vec![2, 4], vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 2.0]).unwrap();
        let nt_out = cpu.matmul_nt(&a, &b_t).unwrap();
        assert_eq!(nt_out.data, expected.data);
        cpu.matmul_nt_into(&a, &b_t, &mut out).unwrap();
        assert_eq!(out.data, expected.data);

        // rms_norm_into reuses buffer
        let x =
            DeviceTensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 2.0]).unwrap();
        let w = DeviceTensor::from_vec(vec![1.0; 4]);
        let mut norm_out = DeviceTensor::zeros(vec![2, 4]);
        cpu.rms_norm_into(&x, &w, 1e-6, &mut norm_out).unwrap();
        let norm_ref = cpu.rms_norm(&x, &w, 1e-6).unwrap();
        for (g, r) in norm_out.data.iter().zip(&norm_ref.data) {
            assert!((g - r).abs() < 1e-5);
        }
    }

    #[test]
    fn edge_cases_and_validation_return_err_without_panicking() {
        let cpu = CpuCompute;
        assert!(DeviceTensor::new(vec![usize::MAX, 2], vec![]).is_err());

        let empty_shape = DeviceTensor {
            shape: vec![],
            data: vec![],
        };
        assert!(cpu.softmax(&empty_shape, 0).is_err());

        let zero_cols = DeviceTensor::zeros(vec![2, 0]);
        assert_eq!(cpu.softmax(&zero_cols, 1).unwrap().data, Vec::<f32>::new());
        assert_eq!(
            cpu.rms_norm(&zero_cols, &DeviceTensor::zeros(vec![0]), 1e-5)
                .unwrap()
                .data,
            Vec::<f32>::new()
        );

        let odd = DeviceTensor::from_vec(vec![1.0, 2.0, 3.0]);
        assert!(cpu.swiglu(&odd).is_err());

        let vals = DeviceTensor::from_vec(vec![2.0, 3.0, 3.0, 1.0]);
        assert_eq!(cpu.topk(&vals, 0).unwrap(), (Vec::new(), Vec::new()));
        let (idx, top_v) = cpu.topk(&vals, 2).unwrap();
        assert_eq!(idx, vec![1, 2]);
        assert_eq!(top_v, vec![3.0, 3.0]);

        let q = DeviceTensor::zeros(vec![2, 3]);
        let k_bad_col = DeviceTensor::zeros(vec![2, 4]);
        let v = DeviceTensor::zeros(vec![2, 3]);
        assert!(cpu.attention(&q, &k_bad_col, &v, false).is_err());
    }

    #[test]
    fn graph_capture_and_replay() {
        let mut g = CpuGraph::default();
        let a = g.register_tensor(DeviceTensor::from_vec(vec![1.0, 2.0]));
        let b = g.register_tensor(DeviceTensor::from_vec(vec![10.0, 20.0]));
        let out = g.register_tensor(DeviceTensor::zeros(vec![2]));
        g.begin_capture();
        g.add(out, a, b).unwrap();
        let h = g.end_capture("test").unwrap();
        assert!(!g.is_capturing());
        g.replay(h).unwrap();
        assert_eq!(g.tensor(out).unwrap().data, vec![11.0, 22.0]);
        g.destroy(h);
        assert!(g.replay(h).is_err());
    }

    #[test]
    fn accelerator_runtime_reports_typed_backend_error() {
        let rt = DeviceRuntime::for_kind(DeviceKind::Cuda);
        assert_eq!(rt.kind(), DeviceKind::Cuda);
        let a = DeviceTensor::from_vec(vec![1.0, 2.0]);
        let err = rt.compute.matmul(&a, &a).unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
        assert!(DeviceKind::Ascend.is_gpu());
        assert!(rt.compute.matmul_nt(&a, &a).is_err());
        assert!(rt
            .compute
            .rms_norm_into(&a, &a, 1e-5, &mut a.clone())
            .is_err());
    }

    #[test]
    fn comm_is_single_rank_identity() {
        let c = CpuComm;
        assert_eq!(c.rank(), 0);
        assert_eq!(c.world_size(), 1);
        let mut v = vec![1.0, 2.0];
        c.all_reduce(&mut v, ReduceOp::Sum);
        assert_eq!(v, vec![1.0, 2.0]);
        assert_eq!(c.gather(&v, 0), Some(vec![vec![1.0, 2.0]]));
    }

    #[test]
    fn checkpoint_dummy_and_indexed() {
        let d = DummyCheckpoint.load("x");
        assert!(d.is_some());
        let dir =
            std::env::temp_dir().join(format!("dragha_engine-device-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let idx = dir.join("index.json");
        let shard = dir.join("model.bin");
        std::fs::write(&idx, r#"{"w":{"shape":[2,2],"offset":0,"length":4}}"#).unwrap();
        let mut bytes = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&shard, bytes).unwrap();
        let ckpt = IndexedCheckpoint::from_files(&idx, &shard).unwrap();
        let t = ckpt.load("w").unwrap();
        assert_eq!(t.shape, vec![2, 2]);
        assert_eq!(t.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(!ckpt.contains("missing"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn softmax_and_rms_norm_use_trailing_dimension_for_1d_and_3d_tensors() {
        let cpu = CpuCompute;

        // 1-D [4] softmax over dim=0 should normalize all 4 elements to sum=1.0.
        let x1 = DeviceTensor::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let s1 = cpu.softmax(&x1, 0).unwrap();
        assert_eq!(s1.shape, vec![4]);
        let sum1: f32 = s1.data.iter().sum();
        assert!((sum1 - 1.0).abs() < 1e-5, "1D softmax sum={sum1}");
        assert!(s1.data[3] > s1.data[2] && s1.data[2] > s1.data[1] && s1.data[1] > s1.data[0]);

        // 3-D [2, 3, 4] softmax over dim=2 should normalize each of the 6 length-4 slices.
        let data3: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25).collect();
        let x3 = DeviceTensor::new(vec![2, 3, 4], data3.clone()).unwrap();
        let s3 = cpu.softmax(&x3, 2).unwrap();
        assert_eq!(s3.shape, vec![2, 3, 4]);
        for row in s3.data.as_chunks::<4>().0 {
            let row_sum: f32 = row.iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-5, "3D row sum={row_sum}");
        }

        // 1-D [4] and 3-D [2, 3, 4] rms_norm and rms_norm_into should use weight len 4.
        let w = DeviceTensor::from_vec(vec![1.0, 2.0, 0.5, 1.5]);
        let r1 = cpu.rms_norm(&x1, &w, 1e-5).unwrap();
        let mut r1_into = DeviceTensor::zeros(vec![4]);
        cpu.rms_norm_into(&x1, &w, 1e-5, &mut r1_into).unwrap();
        assert_eq!(r1.shape, vec![4]);
        for (a, b) in r1.data.iter().zip(&r1_into.data) {
            assert!((a - b).abs() < 1e-5);
        }

        let r3 = cpu.rms_norm(&x3, &w, 1e-5).unwrap();
        let mut r3_into = DeviceTensor::zeros(vec![2, 3, 4]);
        cpu.rms_norm_into(&x3, &w, 1e-5, &mut r3_into).unwrap();
        assert_eq!(r3.shape, vec![2, 3, 4]);
        let x2_equiv = DeviceTensor::new(vec![6, 4], data3).unwrap();
        let r2_ref = cpu.rms_norm(&x2_equiv, &w, 1e-5).unwrap();
        for (a, b) in r3.data.iter().zip(&r2_ref.data) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in r3_into.data.iter().zip(&r2_ref.data) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn graph_replay_rejects_output_length_mismatch() {
        let mut g = CpuGraph::default();
        let a = g.register_tensor(DeviceTensor::from_vec(vec![1.0, 2.0, 3.0]));
        let b = g.register_tensor(DeviceTensor::from_vec(vec![4.0, 5.0, 6.0]));
        let bad_out = g.register_tensor(DeviceTensor::zeros(vec![2]));
        g.begin_capture();
        g.add(bad_out, a, b).unwrap();
        let h = g.end_capture("bad_out").unwrap();
        let err = g.replay(h).unwrap_err();
        assert!(err.contains("output shape mismatch"), "{err}");
        // Verify output tensor was not dropped or partially overwritten on error.
        assert_eq!(g.tensor(bad_out).unwrap().data, vec![0.0, 0.0]);
    }
}
