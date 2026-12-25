//! MoE routing + SwiGLU reference (plan §2.2 item 6).
//!
//! `logits = x @ W_gate^T [T, 256]` → `softmax_f32` → `top8` → renormalize
//! (`norm_topk_prob = true`). Routed experts use
//! `down(silu(gate) * up)`; the shared expert scales by
//! `sigmoid(x @ shared_gate^T)`.

use super::act::{sigmoid, silu};

/// Softmax + top-`k` with `norm_topk_prob` renormalization.
///
/// Returns `(indices, weights)` with weights summing to 1.
pub fn softmax_topk(logits: &[f32], topk: usize) -> (Vec<usize>, Vec<f32>) {
    assert!(!logits.is_empty() && topk > 0);
    assert!(topk <= logits.len());
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (*v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|e| e / sum).collect();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(topk);
    let wsum: f32 = idx.iter().map(|&i| probs[i]).sum();
    let weights: Vec<f32> = idx.iter().map(|&i| probs[i] / wsum).collect();
    (idx, weights)
}

/// SwiGLU: `silu(gate_proj(x)) * up_proj(x)`.
///
/// `gate`/`up: [inter]` precomputed per expert; returns `[inter]`.
pub fn swiglu_gate_up(x_row: &[f32], gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    let _ = x_row;
    gate.iter()
        .zip(up.iter())
        .map(|(g, u)| silu(*g) * *u)
        .collect()
}

/// Shared-expert gate scale: `sigmoid(dot(x_row, gate_w))`.
pub fn shared_gate_scale(x_row: &[f32], gate_w: &[f32]) -> f32 {
    assert_eq!(x_row.len(), gate_w.len());
    let dot: f32 = x_row.iter().zip(gate_w.iter()).map(|(a, b)| a * b).sum();
    sigmoid(dot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_renormalizes_to_one_and_picks_max() {
        let logits = vec![1.0f32, 3.0, 2.0, 0.5];
        let (idx, w) = softmax_topk(&logits, 2);
        // Top-2 are experts 1 (3.0) and 2 (2.0).
        assert_eq!(idx, vec![1, 2]);
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(w[0] > w[1]);
    }

    #[test]
    fn silu_zero_gates_and_sigmoid_zero_halves() {
        let gate = vec![0.0f32, 1.0];
        let up = vec![5.0f32, 5.0];
        let out = swiglu_gate_up(&[0.0, 0.0], &gate, &up);
        assert_eq!(out[0], 0.0);
        assert!((out[1] - silu(1.0) * 5.0).abs() < 1e-6);
        assert!((shared_gate_scale(&[0.0, 0.0], &[1.0, 1.0]) - 0.5).abs() < 1e-6);
    }
}
