//! Shared scalar activations for the Qwen4 CPU reference (plan §2.2).
//!
//! `sigmoid` is used by Hyper-Connections (`w_mix`, `inj`), Gated DeltaNet
//! (`beta`), QSA gating, MoE shared experts and PLE gating. `silu` is used
//! by Hyper-Connections (`W_down` output), GDN conv activation and MoE
//! SwiGLU. All math is `f32`, matching the plan's FP32 reference.

/// Logistic sigmoid: `1 / (1 + exp(-x))`.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU / Swish: `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_zero_is_half() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn silu_zero_is_zero() {
        assert_eq!(silu(0.0), 0.0);
    }

    #[test]
    fn silu_one_matches_reference() {
        // silu(1) = 1 / (1 + e^-1) ≈ 0.7310586.
        assert!((silu(1.0) - 0.7310586).abs() < 1e-5);
    }
}
