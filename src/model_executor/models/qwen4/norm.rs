//! Qwen4 RMSNorm variants (plan §2.2 item 1, `eps = 1e-6`).
//!
//! - `qwen4_rmsnorm`: zero-centered `(1 + w) * rms(x)`, optionally grouped.
//!   Used for `hc_norm`, `q_norm`, `k_norm`, `indexer.{q,k}_layernorm`,
//!   `ple.norm_{query,key,conv}`.
//! - `qwen4_rmsnorm_gated`: NO `+1.0`; cast-then-multiply by `w`, then
//!   `* sigmoid(z)`. Used ONLY in `linear_attn.norm` (`head_v_dim = 128`).
//!
//! Grouping reshapes the last dim to `[.., num_groups, group]` and normalizes
//! each group independently in `f64`, casting back to `f32` (BF16 on the
//! accelerator path; `f32` here for the CPU reference).


/// Zero-centered RMSNorm: `out = (x * rsqrt(mean(x^2) + eps)) * (1 + w)`.
///
/// `x` and `weight` must share length. When `group_size` is `Some(g)`,
/// `x.len() % g == 0` and each contiguous chunk of `g` is normalized
/// independently; `None` normalizes the whole slice as one group.
pub fn qwen4_rmsnorm(x: &[f32], weight: &[f32], eps: f32, group_size: Option<usize>) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "x and weight must match");
    assert!(!x.is_empty(), "x must be non-empty");
    let dim = x.len();
    let g = group_size.unwrap_or(dim);
    assert!(g > 0 && dim % g == 0, "dim must be divisible by group_size");
    let eps64 = eps as f64;
    let mut out = vec![0.0f32; dim];
    for start in (0..dim).step_by(g) {
        let mut sum = 0.0f64;
        for i in 0..g {
            let v = x[start + i] as f64;
            sum += v * v;
        }
        let mean = sum / g as f64;
        let rsqrt = 1.0 / (mean + eps64).sqrt();
        for i in 0..g {
            let normed = x[start + i] as f64 * rsqrt;
            out[start + i] = (normed * (1.0 + weight[start + i] as f64)) as f32;
        }
    }
    out
}

/// Gated RMSNorm for `linear_attn.norm` (plan §2.2 item 1, second variant).
///
/// `y = (x * rsqrt(mean(x^2) + eps)) [as f32] * w`, then
/// `out = y * sigmoid(z)`. NO `+1.0`, and `output_gate_type == "sigmoid"`
/// (NOT SiLU). Callers pass per-`head_v_dim (=128)` slices.
pub fn qwen4_rmsnorm_gated(x: &[f32], z: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), z.len(), "x and z must match");
    assert_eq!(x.len(), weight.len(), "x and weight must match");
    assert!(!x.is_empty(), "x must be non-empty");
    let mut sum = 0.0f64;
    for v in x {
        let f = *v as f64;
        sum += f * f;
    }
    let mean = sum / x.len() as f64;
    let rsqrt = 1.0 / (mean + eps as f64).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for ((xv, zv), wv) in x.iter().zip(z.iter()).zip(weight.iter()) {
        let normed_f32 = (*xv as f64 * rsqrt) as f32;
        out.push(normed_f32 * *wv * super::act::sigmoid(*zv));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_weight_gives_identity_scaled_rms() {
        // (1 + 0) * rms → out = x * rsqrt(mean(x^2) + eps).
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![0.0f32; 4];
        let out = qwen4_rmsnorm(&x, &w, 1e-6, None);
        let mean = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        let rsqrt = 1.0 / (mean + 1e-6f64).sqrt();
        for (o, v) in out.iter().zip(x.iter()) {
            let expected = (*v as f64 * rsqrt) as f32;
            assert!((*o - expected).abs() < 1e-5, "{o} vs {expected}");
        }
    }

    #[test]
    fn grouped_equals_ungrouped_when_group_is_dim() {
        let x = vec![0.5f32, -1.5, 2.0, 0.25];
        let w = vec![0.1f32, -0.2, 0.3, 0.0];
        let a = qwen4_rmsnorm(&x, &w, 1e-6, None);
        let b = qwen4_rmsnorm(&x, &w, 1e-6, Some(4));
        assert_eq!(a.len(), b.len());
        for (av, bv) in a.iter().zip(b.iter()) {
            assert!((av - bv).abs() < 1e-6);
        }
    }

    #[test]
    fn gated_sigmoid_zero_halves_output() {
        // sigmoid(0) = 0.5 → out = 0.5 * w * rms(x).
        let x = vec![2.0f32, 2.0];
        let z = vec![0.0f32, 0.0];
        let w = vec![1.0f32, 1.0];
        let out = qwen4_rmsnorm_gated(&x, &z, &w, 1e-6);
        for o in out {
            assert!((o - 0.5).abs() < 1e-5, "{o}");
        }
    }

    #[test]
    fn eps_guards_all_zero_input() {
        let x = vec![0.0f32; 8];
        let w = vec![0.0f32; 8];
        let out = qwen4_rmsnorm(&x, &w, 1e-6, Some(4));
        assert!(out.iter().all(|v| *v == 0.0));
        let g = qwen4_rmsnorm_gated(&x, &vec![0.0; 8], &vec![1.0; 8], 1e-6);
        assert!(g.iter().all(|v| *v == 0.0));
    }
}
