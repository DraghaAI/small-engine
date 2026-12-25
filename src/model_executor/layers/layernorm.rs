//! Root mean square normalization (RMSNorm), CPU reference implementation.
//!
//! Ported from Python: `dragha_engine-src/dragha_engine/model_executor/layers/layernorm.py`
//! (`RMSNorm`). Original header: "Derived from vLLM; modified by Qwen4."
//!
//! Computes `x -> w * x / sqrt(E[x^2] + eps)` where `w` is the learned weight,
//! normalizing per row of width `hidden_size` over the last dimension.
//! See https://arxiv.org/abs/1910.07467.
//!
//! # What was NOT ported (GPU-only in the original)
//!
//! The Python `RMSNorm.forward` delegates to the tilelang kernel
//! `dragha_engine.model_executor.layers.tilelang_ops.norm.norm`. On top of plain
//! RMSNorm that kernel offers GPU-only extras which this CPU port omits:
//!
//! * **fp8 output**: `fmt`/`num_per_channels`/`round_sf`/`use_packed_ue8m0`/
//!   `use_tma_aligned_col_major_sf`, `extra_sf_layout`/`extra_sf_out`/
//!   `extra_sf_block_m`, `return_bf16`, and the preallocated `out` buffer.
//!   Output here is always `f32` (equivalent to `fmt == ""`, no fp8 cast;
//!   the original `use_fp8` flag is dropped). The `out_scale` multiplier is
//!   kept (applied to the output).
//! * **`get_fp8_cast_params`** (from `linear.py`): returns fp8 scale-factor
//!   layout knobs for the tilelang `norm` / `tile_kernels.quant` kernels
//!   (`fmt="e4m3"`, `num_per_channels=32`, `round_sf`, `use_packed_ue8m0`,
//!   `use_tma_aligned_col_major_sf`). GPU-only; this CPU port does not cast
//!   to fp8. See [`crate::model_executor::layers::linear::get_fp8_cast_params`].
//!
//! # FP32 output
//!
//! The original tilelang `norm` runs statistics in FP32 (`"float"`) and can
//! emit FP32 output; this port is pure `f32` throughout. As in `norm`, a
//! residual is added first (`x = x + residual`), then normalization statistics
//! are computed on the updated value, and `residual_out = x + residual` is
//! returned alongside the normalized output when residual is used.

/// Default variance epsilon (Python `eps: float = 1e-6`).
pub const DEFAULT_EPS: f32 = 1e-6;

/// Default output scale (Python `out_scale: float = 1.0`).
pub const DEFAULT_OUT_SCALE: f32 = 1.0;

/// Root mean square normalization.
///
/// Ported from `RMSNorm` in `layernorm.py`.
///
/// Python signature:
/// `RMSNorm(hidden_size, eps=1e-6, weight=None, out_scale=1.0, ...)`.
/// `weight=None` defaults to `torch.ones(hidden_size)`.
/// (Rust has no default arguments, so `new` takes `eps`, `weight`, and
/// `out_scale` explicitly; use [`RMSNorm::with_defaults`] for the Python
/// defaults. The Python `use_fp8` flag is GPU-only and not ported.)
#[derive(Clone, Debug)]
pub struct RMSNorm {
    /// Width of the last dimension being normalized (`hidden_size`).
    pub hidden_size: usize,
    /// Variance epsilon added inside the square root (`variance_epsilon`).
    pub variance_epsilon: f32,
    /// Learned per-channel weight, shape `(hidden_size,)`; `None` -> ones.
    pub weight: Vec<f32>,
    /// Output scale multiplier applied after normalization (`out_scale`).
    pub out_scale: f32,
}

impl RMSNorm {
    /// `RMSNorm::new(hidden_size, eps, weight, out_scale)`.
    ///
    /// `weight = None` -> `vec![1.0; hidden_size]` (Python `weight=None`).
    /// Panics if `weight` is `Some` and its length != `hidden_size`.
    pub fn new(hidden_size: usize, eps: f32, weight: Option<Vec<f32>>, out_scale: f32) -> Self {
        let weight = match weight {
            Some(w) => {
                assert_eq!(
                    w.len(),
                    hidden_size,
                    "weight shape must be (hidden_size,) = ({hidden_size},)"
                );
                w
            }
            None => vec![1.0; hidden_size],
        };
        Self {
            hidden_size,
            variance_epsilon: eps,
            weight,
            out_scale,
        }
    }

    /// Python defaults: `eps=1e-6`, `weight=None`, `out_scale=1.0`.
    pub fn with_defaults(hidden_size: usize) -> Self {
        Self::new(hidden_size, DEFAULT_EPS, None, DEFAULT_OUT_SCALE)
    }

    /// CPU forward: `x -> w * x / sqrt(mean(x^2) + eps)`, per row.
    ///
    /// `x` is a flat row-major buffer whose length is a multiple of
    /// `hidden_size`; each contiguous row of `hidden_size` elements is
    /// normalized independently (original `x` shape `[B, d]` or `[B, M, d]`).
    ///
    /// If `residual` is `Some`, it must have the same length as `x`; it is
    /// added first (`x = x + residual`) before normalization, matching the
    /// tilelang `norm` kernel ("residual 先以 x.dtype 相加，再转 float32 做
    /// norm 统计"). Only the normalized output is returned here; use
    /// [`RMSNorm::forward_residual`] to also get the updated residual.
    pub fn forward(&self, x: &[f32], residual: Option<&[f32]>) -> Vec<f32> {
        self.run_inner(x, residual, None)
    }

    /// Fused residual + RMSNorm, returning `(out, residual_out)`.
    ///
    /// `x = x + residual` first; `out = w * x / sqrt(mean(x^2) + eps) * out_scale`
    /// is computed on the updated `x`; `residual_out` is the updated residual
    /// (`x + residual`, original shape/dtype, here `f32`). Matches `norm`
    /// returning `(out, residual_out)` when `residual is not None`.
    pub fn forward_residual(&self, x: &[f32], residual: &[f32]) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(x.len(), residual.len(), "residual shape must match x");
        let mut residual_out = vec![0.0f32; x.len()];
        let out = self.run_inner(x, Some(residual), Some(&mut residual_out));
        (out, residual_out)
    }

    /// Core normalization pass; writes `x + residual` into `residual_out` only when provided.
    fn run_inner(
        &self,
        x: &[f32],
        residual: Option<&[f32]>,
        mut residual_out: Option<&mut [f32]>,
    ) -> Vec<f32> {
        assert!(self.hidden_size > 0, "hidden_size must be > 0");
        assert_eq!(
            x.len() % self.hidden_size,
            0,
            "x length {} is not a multiple of hidden_size {}",
            x.len(),
            self.hidden_size
        );
        if let Some(r) = residual {
            assert_eq!(x.len(), r.len(), "residual shape must match x");
        }
        if let Some(ro) = residual_out.as_deref() {
            assert_eq!(x.len(), ro.len(), "residual_out shape must match x");
        }

        let hidden = self.hidden_size;
        let n_rows = x.len() / hidden;
        let mut out = vec![0.0f32; x.len()];

        for row in 0..n_rows {
            let base = row * hidden;
            // Working row: x + residual (added in x.dtype, here f32), then
            // converted to float32 for the norm statistics.
            // Store xj in `out` during pass 1 so pass 2 avoids recomputing `x + residual`.
            let mut sum_sq = 0.0f32;
            for j in 0..hidden {
                let xj = x[base + j] + residual.map_or(0.0, |r| r[base + j]);
                out[base + j] = xj;
                if let Some(ro) = residual_out.as_deref_mut() {
                    ro[base + j] = xj;
                }
                sum_sq += xj * xj;
            }
            // mean(x^2) over the row, then rsqrt(mean + eps).
            let mean_sq = sum_sq / hidden as f32;
            let inv_rms = 1.0f32 / (mean_sq + self.variance_epsilon).sqrt();

            for j in 0..hidden {
                // x -> w * x / sqrt(mean(x^2) + eps), scaled by out_scale.
                out[base + j] = self.weight[j] * out[base + j] * inv_rms * self.out_scale;
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, tol: f32) {
        assert!((a - b).abs() <= tol, "{a} vs {b}");
    }

    #[test]
    fn defaults_weight_ones_eps_and_out_scale() {
        let n = RMSNorm::with_defaults(4);
        assert_eq!(n.hidden_size, 4);
        assert_eq!(n.variance_epsilon, 1e-6);
        assert_eq!(n.out_scale, 1.0);
        assert_eq!(n.weight, vec![1.0; 4]);
    }

    #[test]
    fn explicit_weight_and_out_scale() {
        let n = RMSNorm::new(2, 1e-5, Some(vec![2.0, 0.5]), 3.0);
        assert_eq!(n.weight, vec![2.0, 0.5]);
        assert_eq!(n.variance_epsilon, 1e-5);
        assert_eq!(n.out_scale, 3.0);
    }

    #[test]
    fn rms_norm_math_per_row() {
        // hidden_size=2, two rows. weight ones, eps tiny, out_scale 1.
        let n = RMSNorm::new(2, 1e-12, None, 1.0);
        let x = [3.0f32, 4.0, 1.0, 0.0];
        let out = n.forward(&x, None);
        // row0: mean sq = (9+16)/2 = 12.5; rms = sqrt(12.5)
        let r0 = 12.5f32.sqrt();
        approx(out[0], 3.0 / r0, 1e-5);
        approx(out[1], 4.0 / r0, 1e-5);
        // row1: mean sq = (1+0)/2 = 0.5; rms = sqrt(0.5)
        let r1 = 0.5f32.sqrt();
        approx(out[2], 1.0 / r1, 1e-5);
        approx(out[3], 0.0, 1e-5);
    }

    #[test]
    fn weight_scaling_and_out_scale() {
        let n = RMSNorm::new(2, 0.0, Some(vec![2.0, 4.0]), 0.5);
        let out = n.forward(&[1.0, 1.0], None);
        // mean sq = 1; rms = 1; out = w * x * out_scale
        approx(out[0], 2.0 * 0.5, 1e-6);
        approx(out[1], 4.0 * 0.5, 1e-6);
    }

    #[test]
    fn eps_added_inside_sqrt() {
        // x all zeros -> out 0 regardless of eps; check eps prevents div-by-zero.
        let n = RMSNorm::new(3, 1e-6, None, 1.0);
        let out = n.forward(&[0.0, 0.0, 0.0], None);
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn residual_added_first_and_updated_residual_returned() {
        let n = RMSNorm::new(2, 1e-12, None, 1.0);
        let x = [1.0f32, 1.0];
        let r = [1.0f32, 3.0];
        // updated = [2, 4]; mean sq = (4+16)/2 = 10; rms = sqrt(10)
        let (out, res_out) = n.forward_residual(&x, &r);
        let rms = 10.0f32.sqrt();
        approx(out[0], 2.0 / rms, 1e-5);
        approx(out[1], 4.0 / rms, 1e-5);
        assert_eq!(res_out, vec![2.0, 4.0]);

        // `forward` with residual matches forward_residual().0
        let out_only = n.forward(&x, Some(&r));
        approx(out_only[0], out[0], 1e-6);
        approx(out_only[1], out[1], 1e-6);
    }

    #[test]
    fn residual_matches_manual_add() {
        let n = RMSNorm::new(4, 1e-6, Some(vec![1.5, 0.5, 2.0, 1.0]), 1.0);
        let x = [0.5f32, -1.0, 2.0, 0.25];
        let r = [0.25f32, 0.5, -1.0, 1.0];
        let (_, res_out) = n.forward_residual(&x, &r);
        let mut manual = x.to_vec();
        for (m, rv) in manual.iter_mut().zip(r.iter()) {
            *m += *rv;
        }
        assert_eq!(res_out, manual);
        // norm of (x+residual) equals norm computed on `manual`
        let with_res = n.forward(&x, Some(&r));
        let direct = n.forward(&manual, None);
        for (a, b) in with_res.iter().zip(direct.iter()) {
            approx(*a, *b, 1e-5);
        }
    }

    #[test]
    fn multi_row_with_residual() {
        let n = RMSNorm::with_defaults(2);
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let r = [0.5f32, 0.5, 0.5, 0.5];
        let (out, res_out) = n.forward_residual(&x, &r);
        assert_eq!(out.len(), 4);
        assert_eq!(res_out, vec![1.5, 2.5, 3.5, 4.5]);
    }

    #[test]
    #[should_panic]
    fn weight_length_mismatch_panics() {
        let _ = RMSNorm::new(4, 1e-6, Some(vec![1.0; 3]), 1.0);
    }

    #[test]
    #[should_panic]
    fn non_multiple_length_panics() {
        let n = RMSNorm::with_defaults(4);
        let _ = n.forward(&[1.0, 2.0, 3.0], None);
    }
}
