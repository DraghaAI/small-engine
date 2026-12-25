//! SM120 FP8/MXFP8 MoE numeric validation.
//!
//! Covers token-count boundaries relevant to FP8 MoE dispatch (Regime A/B
//! threshold, BM16/BM32/BM64/BM128 selector ranges, prefill BM64 guard) using
//! the public named FFI exports of libdragha_engine_gemm_moe:
//!   - qwen_moe_fp8_workspace_bytes
//!   - qwen_moe_fp8_forward          (contiguous weight buffers)
//!   - qwen_moe_fp8_forward_ptrs     (per-expert pointer tables)
//!
//! The small-shape matrix runs every boundary token count against a
//! deterministic F32 CPU reference and compares contiguous vs pointer-table
//! outputs. The full Qwen4-35B-A3B shape (H=2048, I=512, experts=256, topk=8)
//! runs the same boundary counts, comparing contiguous vs pointer-table
//! outputs for every token and checking an F32 reference/cosine on a sampled
//! token per case.
//!
//! Run on an SM120 GPU with:
//!   DRAGHAENGINE_CUDA_SHIM_DIR=build/release/cuda_shims //!   cargo test --release --features cuda --test sm120_moe_validation -- --test-threads=1
//!
//! Dispatch environment:
//!   The C++ shim reads DRAGHAENGINE_* dispatch flags once into static variables
//!   on first use. Set dispatch env vars in the process environment before
//!   starting this test binary (do not toggle them from inside a test). Run
//!   this test once for the baseline shim/default env and again for the
//!   candidate shim/env (e.g. any future BK128 candidate env switch, or the
//!   existing DRAGHAENGINE_MOE_FP8_PREFILL_BM64, DRAGHAENGINE_MOE_FP8_BM16,
//!   DRAGHAENGINE_PREFILL_MOE_TILE, DRAGHAENGINE_MOE_SCATTER_F4 knobs). Because the
//!   same public qwen_moe_fp8_forward/_ptrs API dispatches to whichever
//!   kernel the env selects, these token boundaries exercise the selected
//!   BK128/BM64/BM16 regime without naming private kernels.
//!
//! CPU hosts / missing shim directory:
//!   Following tests/qwen4_cuda_math.rs, each GPU test prints an explicit SKIP
//!   line and returns when DRAGHAENGINE_CUDA_SHIM_DIR is unset or no CUDA device
//!   is available. Without --features cuda only the boundary-matrix contract
//!   test runs.

/// Boundary token counts for the SM120 MoE dispatch validation matrix.
/// Includes the user-required set 1,8,9,12,48,256,4095,4096,4101,6175,6176,8192
/// plus 255 (immediately below the avg_tok_per_exp < 8 BM16 cutoff at 256).
const SM120_MOE_TOKEN_BOUNDARIES: &[usize] = &[
    1, 8, 9, 12, 48, 255, 256, 4095, 4096, 4101, 6175, 6176, 8192,
];

#[test]
fn sm120_moe_validation_boundary_matrix_is_explicit() {
    for required in [1usize, 8, 9, 12, 48, 256, 4095, 4096, 4101, 6175, 6176, 8192] {
        assert!(
            SM120_MOE_TOKEN_BOUNDARIES.contains(&required),
            "missing required token boundary {required}"
        );
    }
    assert!(SM120_MOE_TOKEN_BOUNDARIES.contains(&255));
    assert!(SM120_MOE_TOKEN_BOUNDARIES.windows(2).all(|w| w[0] < w[1]));
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::SM120_MOE_TOKEN_BOUNDARIES;
    use dragha_engine::device::cuda::ffi::cached_library;
    use dragha_engine::device::cuda::CudaBuffer;
    use std::os::raw::{c_char, c_void};

    type Stream = *mut c_void;
    type LastError = unsafe extern "C" fn() -> *const c_char;
    const NULL: *mut c_void = std::ptr::null_mut();

    fn require_gpu(test_name: &str) -> bool {
        if std::env::var_os("DRAGHAENGINE_CUDA_SHIM_DIR").is_none() {
            eprintln!(
                "SKIP {test_name}: DRAGHAENGINE_CUDA_SHIM_DIR is not set; run on an SM120 GPU with --features cuda"
            );
            return false;
        }
        if !dragha_engine::device::cuda::ffi::cuda_available() {
            eprintln!(
                "SKIP {test_name}: CUDA device unavailable (DRAGHAENGINE_CUDA_SHIM_DIR was set)"
            );
            return false;
        }
        true
    }

    fn c_prefix(name: &str) -> String {
        name.strip_prefix("dragha_engine_")
            .map(|rest| format!("qwen_{rest}"))
            .unwrap_or_else(|| name.to_string())
    }

    fn sym<T: Copy>(name: &str, symbol: &str) -> T {
        unsafe {
            cached_library(name, &[format!("lib{name}.so").as_str()])
                .expect("library")
                .symbol(symbol)
                .expect("symbol")
        }
    }

    fn init(name: &str) {
        let f = sym::<unsafe extern "C" fn(i32) -> i32>(name, &format!("{}_init", c_prefix(name)));
        let status = unsafe { f(0) };
        if status != 0 {
            err(name, status);
        }
    }

    fn err(lib: &str, status: i32) {
        if status != 0 {
            let f = sym::<LastError>(lib, &format!("{}_last_error", c_prefix(lib)));
            let p = unsafe { f() };
            panic!(
                "{lib}: status {status}: {}",
                if p.is_null() {
                    "null".into()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(p).to_string_lossy() }
                }
            );
        }
    }

    fn ptr<T>(b: &CudaBuffer) -> *const T {
        b.ptr as usize as *const T
    }

    fn mptr<T>(b: &CudaBuffer) -> *mut T {
        b.ptr as usize as *mut T
    }

    fn upload<T: Copy>(v: &[T]) -> CudaBuffer {
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
        };
        CudaBuffer::from_host_bytes(bytes).expect("H2D")
    }

    fn upload_zeroed(bytes: usize) -> CudaBuffer {
        let zeros = vec![0u8; bytes];
        CudaBuffer::from_host_bytes(&zeros).expect("zero H2D")
    }

    fn download<T: Copy>(n: usize, b: &CudaBuffer) -> Vec<T> {
        let bytes = b.to_host_bytes().expect("D2H");
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), n) }.to_vec()
    }

    fn bf(x: f32) -> u16 {
        let u = x.to_bits();
        ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
    }

    fn fb(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f32) -> f32 {
        x * sigmoid(x)
    }

    fn fp8_lut() -> [f32; 256] {
        let mut lut = [0.0f32; 256];
        for (b, slot) in lut.iter_mut().enumerate() {
            let x = b as u8;
            let sign = if (x & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((x >> 3) & 0x0f) as i32;
            let mant = (x & 0x07) as f32;
            *slot = if (x & 0x7f) == 0x7f {
                f32::NAN
            } else if exp == 0 {
                sign * (mant / 8.0) * 2.0f32.powi(-6)
            } else {
                sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
            };
        }
        lut
    }

    type WsBytesFn = unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut i64) -> i32;
    type MoeFp8Fn = unsafe extern "C" fn(
        *const c_void,
        *const u8,
        *const f32,
        *const u8,
        *const f32,
        *const i32,
        *const f32,
        *mut c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        Stream,
    ) -> i32;
    type MoeFp8PtrsFn = unsafe extern "C" fn(
        *const c_void,
        *const *const u8,
        *const *const f32,
        *const *const u8,
        *const *const f32,
        *const i32,
        *const f32,
        *mut c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        Stream,
    ) -> i32;

    struct MoeApi {
        lib: &'static str,
        run_ws: WsBytesFn,
        run_fwd: MoeFp8Fn,
        run_ptrs: MoeFp8PtrsFn,
    }

    impl MoeApi {
        fn load() -> Self {
            let lib = "dragha_engine_gemm_moe";
            init(lib);
            Self {
                lib,
                run_ws: sym::<WsBytesFn>(lib, "qwen_moe_fp8_workspace_bytes"),
                run_fwd: sym::<MoeFp8Fn>(lib, "qwen_moe_fp8_forward"),
                run_ptrs: sym::<MoeFp8PtrsFn>(lib, "qwen_moe_fp8_forward_ptrs"),
            }
        }
    }

    fn weight_template(rows: usize, cols: usize, salt: usize) -> Vec<u8> {
        let count = rows.checked_mul(cols).expect("weight shape overflow");
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mag = 0x28u8
                + ((i.wrapping_mul(13).wrapping_add(5).wrapping_add(salt)) % 20) as u8;
            let sgn = if ((i.wrapping_mul(7).wrapping_add(3).wrapping_add(salt)) & 1) != 0 {
                0x80u8
            } else {
                0u8
            };
            out.push(sgn | mag);
        }
        out
    }

    fn rotated_repeat(template: &[u8], experts: usize) -> Vec<u8> {
        let stride = template.len();
        assert!(stride > 0);
        let mut out = vec![0u8; stride * experts];
        for e in 0..experts {
            let cut = (e.wrapping_mul(97)) % stride;
            let (head, tail) = template.split_at(cut);
            let dst = &mut out[e * stride..(e + 1) * stride];
            dst[..tail.len()].copy_from_slice(tail);
            dst[tail.len()..].copy_from_slice(head);
        }
        out
    }

    struct HostWeights {
        hidden: usize,
        inter: usize,
        num_experts: usize,
        top_k: usize,
        w13_stride: usize,
        w2_stride: usize,
        w13_sf_stride: usize,
        w2_sf_stride: usize,
        w13_fp8: Vec<u8>,
        w13_sf: Vec<f32>,
        w2_fp8: Vec<u8>,
        w2_sf: Vec<f32>,
    }

    impl HostWeights {
        fn new(hidden: usize, inter: usize, num_experts: usize, top_k: usize) -> Self {
            assert_eq!(hidden % 128, 0, "hidden must be a multiple of 128");
            assert_eq!(inter % 128, 0, "inter must be a multiple of 128");
            assert!(top_k > 0 && top_k <= num_experts);
            let w13_stride = (2 * inter) * hidden;
            let w2_stride = hidden * inter;
            let w13_nb = (2 * inter) / 128;
            let w13_kb = hidden / 128;
            let w2_nb = hidden / 128;
            let w2_kb = inter / 128;
            let w13_sf_stride = w13_nb * w13_kb;
            let w2_sf_stride = w2_nb * w2_kb;
            let w13_tmpl = weight_template(2 * inter, hidden, 0);
            let w2_tmpl = weight_template(hidden, inter, 17);
            let w13_fp8 = rotated_repeat(&w13_tmpl, num_experts);
            let w2_fp8 = rotated_repeat(&w2_tmpl, num_experts);
            let w13_sf = (0..num_experts * w13_sf_stride)
                .map(|i| 0.03 + ((i * 5 + 1) % 7) as f32 * 0.008)
                .collect();
            let w2_sf = (0..num_experts * w2_sf_stride)
                .map(|i| 0.03 + ((i * 3 + 2) % 7) as f32 * 0.007)
                .collect();
            Self {
                hidden,
                inter,
                num_experts,
                top_k,
                w13_stride,
                w2_stride,
                w13_sf_stride,
                w2_sf_stride,
                w13_fp8,
                w13_sf,
                w2_fp8,
                w2_sf,
            }
        }

        fn topk_for(&self, tokens: usize) -> (Vec<i32>, Vec<f32>) {
            let total = tokens * self.top_k;
            let mut idx = Vec::with_capacity(total);
            let mut w = Vec::with_capacity(total);
            for t in 0..tokens {
                for s in 0..self.top_k {
                    let e = ((t * 7 + s * 13 + 1) % self.num_experts) as i32;
                    idx.push(e);
                    w.push(0.25 + ((t + s) % 5) as f32 * 0.1);
                }
            }
            (idx, w)
        }
    }

    struct GpuWeights {
        w13_d: CudaBuffer,
        w13_sf_d: CudaBuffer,
        w2_d: CudaBuffer,
        w2_sf_d: CudaBuffer,
        w13_ptrs_d: CudaBuffer,
        w13_sf_ptrs_d: CudaBuffer,
        w2_ptrs_d: CudaBuffer,
        w2_sf_ptrs_d: CudaBuffer,
    }

    impl GpuWeights {
        fn upload(h: &HostWeights) -> Self {
            let w13_d = upload(&h.w13_fp8);
            let w13_sf_d = upload(&h.w13_sf);
            let w2_d = upload(&h.w2_fp8);
            let w2_sf_d = upload(&h.w2_sf);
            let w13_base = w13_d.ptr as u64;
            let w13_sf_base = w13_sf_d.ptr as u64;
            let w2_base = w2_d.ptr as u64;
            let w2_sf_base = w2_sf_d.ptr as u64;
            let w13_ptrs: Vec<u64> = (0..h.num_experts)
                .map(|e| w13_base + (e * h.w13_stride) as u64)
                .collect();
            let w13_sf_ptrs: Vec<u64> = (0..h.num_experts)
                .map(|e| w13_sf_base + (e * h.w13_sf_stride * 4) as u64)
                .collect();
            let w2_ptrs: Vec<u64> = (0..h.num_experts)
                .map(|e| w2_base + (e * h.w2_stride) as u64)
                .collect();
            let w2_sf_ptrs: Vec<u64> = (0..h.num_experts)
                .map(|e| w2_sf_base + (e * h.w2_sf_stride * 4) as u64)
                .collect();
            Self {
                w13_d,
                w13_sf_d,
                w2_d,
                w2_sf_d,
                w13_ptrs_d: upload(&w13_ptrs),
                w13_sf_ptrs_d: upload(&w13_sf_ptrs),
                w2_ptrs_d: upload(&w2_ptrs),
                w2_sf_ptrs_d: upload(&w2_sf_ptrs),
            }
        }
    }

    fn gen_bf16_input(len: usize, salt: usize) -> Vec<u16> {
        (0..len)
            .map(|i| {
                let v = (((i.wrapping_add(salt).wrapping_mul(19) + 7) % 41) as f32 - 20.0) * 0.04;
                bf(v)
            })
            .collect()
    }

    fn gen_f32_input(len: usize, salt: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i.wrapping_add(salt).wrapping_mul(19) + 7) % 41) as f32 - 20.0) * 0.04)
            .collect()
    }

    fn reference_token(
        h: &HostWeights,
        lut: &[f32; 256],
        x_row: &[f32],
        topk_idx: &[i32],
        topk_w: &[f32],
        token: usize,
    ) -> Vec<f32> {
        let hidden = h.hidden;
        let inter = h.inter;
        let w13_kb = hidden / 128;
        let w2_kb = inter / 128;
        let mut out = vec![0.0f32; hidden];
        for s in 0..h.top_k {
            let p = token * h.top_k + s;
            let e_i32 = topk_idx[p];
            let rw = topk_w[p];
            if e_i32 < 0 || (e_i32 as usize) >= h.num_experts || rw == 0.0 {
                continue;
            }
            let e = e_i32 as usize;
            let mut mid = vec![0.0f32; inter];
            for n in 0..inter {
                let g_nb = n / 128;
                let u_nb = (inter + n) / 128;
                let mut g_sum = 0.0f32;
                let mut u_sum = 0.0f32;
                for kb in 0..w13_kb {
                    let sg = h.w13_sf[e * h.w13_sf_stride + g_nb * w13_kb + kb];
                    let su = h.w13_sf[e * h.w13_sf_stride + u_nb * w13_kb + kb];
                    let mut gp = 0.0f32;
                    let mut up = 0.0f32;
                    let k0 = kb * 128;
                    let g_base = e * h.w13_stride + n * hidden + k0;
                    let u_base = e * h.w13_stride + (inter + n) * hidden + k0;
                    for j in 0..128 {
                        let xv = x_row[k0 + j];
                        gp += xv * lut[h.w13_fp8[g_base + j] as usize];
                        up += xv * lut[h.w13_fp8[u_base + j] as usize];
                    }
                    g_sum += gp * sg;
                    u_sum += up * su;
                }
                mid[n] = silu(g_sum) * u_sum;
            }
            for hh in 0..hidden {
                let h_nb = hh / 128;
                let mut y_sum = 0.0f32;
                for kb in 0..w2_kb {
                    let s2 = h.w2_sf[e * h.w2_sf_stride + h_nb * w2_kb + kb];
                    let mut yp = 0.0f32;
                    let k0 = kb * 128;
                    let w2_base = e * h.w2_stride + hh * inter + k0;
                    for j in 0..128 {
                        yp += mid[k0 + j] * lut[h.w2_fp8[w2_base + j] as usize];
                    }
                    y_sum += yp * s2;
                }
                out[hh] += y_sum * rw;
            }
        }
        out
    }

    fn assert_f32_close(a: &[f32], b: &[f32], tol: f32, ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut max_at = 0usize;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "{ctx}: non-finite output at index {i}: {x} vs {y}"
            );
            let diff = (x - y).abs();
            if diff > max_diff {
                max_diff = diff;
                max_at = i;
            }
        }
        assert!(
            max_diff <= tol,
            "{ctx}: contiguous vs pointer-table max abs diff {max_diff} at {max_at} (tol {tol})"
        );
    }

    fn assert_bf16_close(a: &[u16], b: &[u16], tol: f32, ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut max_at = 0usize;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let fx = fb(x);
            let fy = fb(y);
            assert!(
                fx.is_finite() && fy.is_finite(),
                "{ctx}: non-finite bf16 output at index {i}: {fx} vs {fy}"
            );
            let diff = (fx - fy).abs();
            if diff > max_diff {
                max_diff = diff;
                max_at = i;
            }
        }
        assert!(
            max_diff <= tol,
            "{ctx}: contiguous vs pointer-table max abs diff {max_diff} at {max_at} (tol {tol})"
        );
    }

    fn cosine_f32(got: &[f32], reference: &[f32]) -> (f64, f32) {
        assert_eq!(got.len(), reference.len());
        let mut dot = 0.0f64;
        let mut nrm_a = 0.0f64;
        let mut nrm_b = 0.0f64;
        let mut max_abs = 0.0f32;
        for (i, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
            assert!(g.is_finite(), "non-finite f32 output at index {i}: {g}");
            assert!(r.is_finite(), "non-finite reference at index {i}: {r}");
            let gd = g as f64;
            let rd = r as f64;
            dot += gd * rd;
            nrm_a += gd * gd;
            nrm_b += rd * rd;
            max_abs = max_abs.max((g - r).abs());
        }
        let cos = dot / (nrm_a.sqrt() * nrm_b.sqrt()).max(1e-12);
        (cos, max_abs)
    }

    fn cosine_bf16(got: &[u16], reference: &[f32]) -> (f64, f32) {
        assert_eq!(got.len(), reference.len());
        let mut dot = 0.0f64;
        let mut nrm_a = 0.0f64;
        let mut nrm_b = 0.0f64;
        let mut max_abs = 0.0f32;
        for (i, (&gb, &r)) in got.iter().zip(reference.iter()).enumerate() {
            let g = fb(gb);
            assert!(g.is_finite(), "non-finite bf16 output at index {i}: {g}");
            assert!(r.is_finite(), "non-finite reference at index {i}: {r}");
            let gd = g as f64;
            let rd = r as f64;
            dot += gd * rd;
            nrm_a += gd * gd;
            nrm_b += rd * rd;
            max_abs = max_abs.max((g - r).abs());
        }
        let cos = dot / (nrm_a.sqrt() * nrm_b.sqrt()).max(1e-12);
        (cos, max_abs)
    }

    fn check_case(
        api: &MoeApi,
        host: &HostWeights,
        gpu: &GpuWeights,
        lut: &[f32; 256],
        label: &str,
        tokens: usize,
        act_fp32: bool,
        out_fp32: bool,
        x_bf16: Option<&[u16]>,
        x_f32: Option<&[f32]>,
        sample_tokens: &[usize],
    ) {
        let hidden = host.hidden;
        let inter = host.inter;
        let out_len = tokens * hidden;
        let x_d = if act_fp32 {
            let x = x_f32.expect("x_f32 required for act_fp32 case");
            assert_eq!(x.len(), out_len);
            upload(x)
        } else {
            let x = x_bf16.expect("x_bf16 required for bf16 activation case");
            assert_eq!(x.len(), out_len);
            upload(x)
        };
        let (topk_idx, topk_w) = host.topk_for(tokens);
        let idx_d = upload(&topk_idx);
        let rw_d = upload(&topk_w);
        let mut ws_bytes_i64 = 0i64;
        err(api.lib, unsafe {
            (api.run_ws)(
                tokens as i32,
                hidden as i32,
                inter as i32,
                host.num_experts as i32,
                host.top_k as i32,
                &mut ws_bytes_i64,
            )
        });
        assert!(ws_bytes_i64 > 0, "{label}: invalid workspace bytes {ws_bytes_i64}");
        let ws_bytes = ws_bytes_i64 as usize;
        let ws_d = CudaBuffer::alloc_bytes(ws_bytes).expect("workspace alloc");
        let out_bytes = out_len * if out_fp32 { 4 } else { 2 };
        let out_contig_d = upload_zeroed(out_bytes);
        let out_ptrs_d = upload_zeroed(out_bytes);
        err(api.lib, unsafe {
            (api.run_fwd)(
                ptr::<c_void>(&x_d),
                ptr::<u8>(&gpu.w13_d),
                ptr::<f32>(&gpu.w13_sf_d),
                ptr::<u8>(&gpu.w2_d),
                ptr::<f32>(&gpu.w2_sf_d),
                ptr::<i32>(&idx_d),
                ptr::<f32>(&rw_d),
                mptr::<c_void>(&out_contig_d),
                tokens as i32,
                hidden as i32,
                inter as i32,
                host.num_experts as i32,
                host.top_k as i32,
                act_fp32 as i32,
                out_fp32 as i32,
                ws_d.ptr as *mut c_void,
                ws_bytes,
                NULL,
            )
        });
        err(api.lib, unsafe {
            (api.run_ptrs)(
                ptr::<c_void>(&x_d),
                ptr::<*const u8>(&gpu.w13_ptrs_d),
                ptr::<*const f32>(&gpu.w13_sf_ptrs_d),
                ptr::<*const u8>(&gpu.w2_ptrs_d),
                ptr::<*const f32>(&gpu.w2_sf_ptrs_d),
                ptr::<i32>(&idx_d),
                ptr::<f32>(&rw_d),
                mptr::<c_void>(&out_ptrs_d),
                tokens as i32,
                hidden as i32,
                inter as i32,
                host.num_experts as i32,
                host.top_k as i32,
                act_fp32 as i32,
                out_fp32 as i32,
                ws_d.ptr as *mut c_void,
                ws_bytes,
                NULL,
            )
        });
        let ctx = format!(
            "{label} tokens={tokens} H={hidden} I={inter} E={} topk={} act_fp32={act_fp32} out_fp32={out_fp32}",
            host.num_experts, host.top_k
        );
        if out_fp32 {
            let contig = download::<f32>(out_len, &out_contig_d);
            let ptrs = download::<f32>(out_len, &out_ptrs_d);
            assert_f32_close(&contig, &ptrs, 2e-3, &ctx);
            for &t in sample_tokens {
                assert!(t < tokens, "{ctx}: sample token {t} out of range");
                let x_row: Vec<f32> = if act_fp32 {
                    x_f32.unwrap()[t * hidden..(t + 1) * hidden].to_vec()
                } else {
                    x_bf16.unwrap()[t * hidden..(t + 1) * hidden]
                        .iter()
                        .map(|&v| fb(v))
                        .collect()
                };
                let reference =
                    reference_token(host, lut, &x_row, &topk_idx, &topk_w, t);
                let (cos, max_abs) =
                    cosine_f32(&contig[t * hidden..(t + 1) * hidden], &reference);
                // The CPU reference omits kernel/quantization details; baseline
                // and candidate kernels are also compared end-to-end separately.
                assert!(
                    cos > 0.99,
                    "{ctx} token={t}: FP32 output cosine too low: cos={cos:.6} max_abs={max_abs:.5}"
                );
                eprintln!(
                    "[sm120_moe] {ctx} sample_token={t} cos={cos:.6} max_abs={max_abs:.5}"
                );
            }
        } else {
            let contig = download::<u16>(out_len, &out_contig_d);
            let ptrs = download::<u16>(out_len, &out_ptrs_d);
            assert_bf16_close(&contig, &ptrs, 2e-3, &ctx);
            for &t in sample_tokens {
                assert!(t < tokens, "{ctx}: sample token {t} out of range");
                let x_row: Vec<f32> = if act_fp32 {
                    x_f32.unwrap()[t * hidden..(t + 1) * hidden].to_vec()
                } else {
                    x_bf16.unwrap()[t * hidden..(t + 1) * hidden]
                        .iter()
                        .map(|&v| fb(v))
                        .collect()
                };
                let reference =
                    reference_token(host, lut, &x_row, &topk_idx, &topk_w, t);
                let (cos, max_abs) =
                    cosine_bf16(&contig[t * hidden..(t + 1) * hidden], &reference);
                // A valid baseline path also measures ~0.994 cosine against the
                // CPU reference on some sampled tokens, so this is a sanity bound.
                assert!(
                    cos > 0.99,
                    "{ctx} token={t}: BF16 output cosine too low: cos={cos:.6} max_abs={max_abs:.5}"
                );
                eprintln!(
                    "[sm120_moe] {ctx} sample_token={t} cos={cos:.6} max_abs={max_abs:.5}"
                );
            }
        }
    }

    fn sample_indices(tokens: usize, desired: &[usize]) -> Vec<usize> {
        let mut out = Vec::new();
        for &t in desired {
            let t = t.min(tokens - 1);
            if !out.contains(&t) {
                out.push(t);
            }
        }
        out
    }

    #[test]
    fn sm120_moe_fp8_small_shape_token_boundaries_match_reference_and_ptrs() {
        let test_name = "sm120_moe_fp8_small_shape_token_boundaries_match_reference_and_ptrs";
        if !require_gpu(test_name) {
            return;
        }
        let api = MoeApi::load();
        let lut = fp8_lut();
        let hidden = 256usize;
        let inter = 128usize;
        let experts = 16usize;
        let top_k = 4usize;
        let host = HostWeights::new(hidden, inter, experts, top_k);
        let gpu = GpuWeights::upload(&host);
        let max_tokens = *SM120_MOE_TOKEN_BOUNDARIES.iter().max().unwrap();
        let x_all = gen_bf16_input(max_tokens * hidden, 0);
        for &tokens in SM120_MOE_TOKEN_BOUNDARIES {
            let samples = sample_indices(tokens, &[0, tokens / 2, tokens - 1]);
            check_case(
                &api,
                &host,
                &gpu,
                &lut,
                test_name,
                tokens,
                false,
                false,
                Some(&x_all[..tokens * hidden]),
                None,
                &samples,
            );
        }
    }

    #[test]
    fn sm120_moe_fp8_qwen4_shape_token_boundaries_contig_vs_ptrs_and_reference() {
        let test_name =
            "sm120_moe_fp8_qwen4_shape_token_boundaries_contig_vs_ptrs_and_reference";
        if !require_gpu(test_name) {
            return;
        }
        let api = MoeApi::load();
        let lut = fp8_lut();
        // Exact Qwen4-35B-A3B routed MoE dimensions.
        let hidden = 2048usize;
        let inter = 512usize;
        let experts = 256usize;
        let top_k = 8usize;
        let host = HostWeights::new(hidden, inter, experts, top_k);
        let gpu = GpuWeights::upload(&host);
        let max_tokens = *SM120_MOE_TOKEN_BOUNDARIES.iter().max().unwrap();
        let x_all = gen_bf16_input(max_tokens * hidden, 0);
        for &tokens in SM120_MOE_TOKEN_BOUNDARIES {
            let sample = [tokens / 2];
            check_case(
                &api,
                &host,
                &gpu,
                &lut,
                test_name,
                tokens,
                false,
                false,
                Some(&x_all[..tokens * hidden]),
                None,
                &sample,
            );
        }
    }

    #[test]
    fn sm120_moe_fp8_activation_output_modes_match_reference_small() {
        let test_name = "sm120_moe_fp8_activation_output_modes_match_reference_small";
        if !require_gpu(test_name) {
            return;
        }
        let api = MoeApi::load();
        let lut = fp8_lut();
        let hidden = 256usize;
        let inter = 128usize;
        let experts = 16usize;
        let top_k = 4usize;
        let host = HostWeights::new(hidden, inter, experts, top_k);
        let gpu = GpuWeights::upload(&host);
        let max_tokens = 48usize;
        let x_bf16 = gen_bf16_input(max_tokens * hidden, 3);
        let x_f32 = gen_f32_input(max_tokens * hidden, 3);
        for &tokens in &[1usize, 9, 48] {
            let samples = sample_indices(tokens, &[0, tokens / 2, tokens - 1]);
            for (act_fp32, out_fp32) in [
                (false, false),
                (true, false),
                (false, true),
                (true, true),
            ] {
                check_case(
                    &api,
                    &host,
                    &gpu,
                    &lut,
                    test_name,
                    tokens,
                    act_fp32,
                    out_fp32,
                    Some(&x_bf16[..tokens * hidden]),
                    Some(&x_f32[..tokens * hidden]),
                    &samples,
                );
            }
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn sm120_moe_validation_requires_cuda_feature() {
    // CPU builds remain total and do not pretend to have validated the device.
}
