//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/common.py
//!
//! Constants and small integer helpers shared by TileLang operators. Device
//! quantization kernels are unavailable here; only the typed metadata and the
//! CPU-safe arithmetic have counterparts. FIXME(gpu): the FP4/FP8 scale bounds
//! are recorded for backend dispatch but no device quantizer consumes them.

/// `FP4_AMAX_MARGIN = 6.0 * (2**-126)` (smallest normal f32 times six).
pub const FP4_AMAX_MARGIN: f32 = 6.0 * f32::from_bits(0x0080_0000);
/// `FLOAT4_E2M1_MAX`.
pub const FLOAT4_E2M1_MAX: f32 = 6.0;
/// `FP8_AMAX_MARGIN`.
pub const FP8_AMAX_MARGIN: f32 = 1e-4;
/// `FLOAT8E4M3_MAX`.
pub const FLOAT8E4M3_MAX: f32 = 448.0;
/// `FLOAT8E4M3_MIN_POSITIVE = 2**-9`.
pub const FLOAT8E4M3_MIN_POSITIVE: f32 = 0.001_953_125;
/// `DRAFT_POS_HASH_MUL`: per-step offset mixed into MTP sample positions.
pub const DRAFT_POS_HASH_MUL: i32 = 10_000_019;
/// `DRAFT_PROB_PENALTY`: rejection-sampling draft distribution penalty.
pub const DRAFT_PROB_PENALTY: f32 = 5e-5;
/// `REJECTION_MAX_MASS`: upper bound on quantized row mass so `Zp * Zq <= 9e18` fits in `i64`.
pub const REJECTION_MAX_MASS: i64 = 3_000_000_000;

/// Python `x & (x - 1) == 0`; note that the bit trick reports `0` as true.
pub fn is_power_of_two(x: i64) -> bool {
    x & x.wrapping_sub(1) == 0
}

/// Python `(x + align - 1) // align` for positive `align`.
///
/// Rust integer division truncates toward zero, while Python floor division
/// does not; the remainder correction restores Python semantics for negative
/// dividends too.
pub fn ceil_div(x: i64, align: i64) -> i64 {
    assert!(align > 0, "ceil_div requires a positive alignment");
    let q = x / align;
    let r = x % align;
    if r > 0 {
        q + 1
    } else {
        q
    }
}

/// Python `ceil_div(x, align) * align`.
pub fn align(x: i64, align_by: i64) -> i64 {
    ceil_div(x, align_by) * align_by
}

/// Python `customized_finfo_amax`: `(amax, -exp_bias, max_exp_value)`.
///
/// Example: E4M3 returns `(448.0, -7, 8)` and E2M1 returns `(4.0, -1, 2)`.
pub fn customized_finfo_amax(exp_bits: u32, man_bits: u32) -> (f32, i32, i32) {
    assert!(exp_bits >= 2 && exp_bits < 63, "exp_bits out of range");
    assert!(man_bits < 63, "man_bits out of range");
    let exp_bits_u64 = exp_bits as u64;
    let man_bits_u64 = man_bits as u64;
    let exp_bias = (1u64 << (exp_bits_u64 - 1)) - 1;
    let max_exp_value = (1u64 << exp_bits_u64) - 1 - exp_bias;
    let max_man_value = (1u64 << man_bits_u64) - 2;
    let max_exp_value_fp32 = (1u64 << max_exp_value) as f32;
    let max_man_value_fp32 = 1.0 + max_man_value as f32 / (1u64 << man_bits_u64) as f32;
    (
        max_exp_value_fp32 * max_man_value_fp32,
        -(exp_bias as i32),
        max_exp_value as i32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_of_two_matches_python_bit_trick() {
        assert!(is_power_of_two(0));
        assert!(is_power_of_two(1));
        assert!(is_power_of_two(2));
        assert!(is_power_of_two(1024));
        assert!(!is_power_of_two(3));
        assert!(!is_power_of_two(6));
        assert!(!is_power_of_two(-1));
    }

    #[test]
    fn ceil_div_and_align_match_python_floor_division() {
        assert_eq!(ceil_div(0, 4), 0);
        assert_eq!(ceil_div(1, 4), 1);
        assert_eq!(ceil_div(4, 4), 1);
        assert_eq!(ceil_div(5, 4), 2);
        assert_eq!(ceil_div(-1, 4), 0);
        assert_eq!(ceil_div(-4, 4), -1);
        assert_eq!(ceil_div(-5, 4), -1);
        assert_eq!(align(0, 16), 0);
        assert_eq!(align(1, 16), 16);
        assert_eq!(align(17, 16), 32);
        assert_eq!(align(-1, 16), 0);
    }

    #[test]
    fn finfo_amax_matches_float_formats() {
        assert_eq!(customized_finfo_amax(4, 3), (448.0, -7, 8));
        assert_eq!(customized_finfo_amax(2, 1), (4.0, -1, 2));
    }

    #[test]
    fn constants_match_existing_sampler_constants() {
        assert_eq!(
            DRAFT_POS_HASH_MUL,
            crate::model_executor::layers::sampler_utils::DRAFT_POS_HASH_MUL
        );
        assert_eq!(
            DRAFT_PROB_PENALTY,
            crate::model_executor::layers::sampler_utils::DRAFT_PROB_PENALTY
        );
        assert_eq!(FLOAT4_E2M1_MAX, 6.0);
        assert_eq!(FLOAT8E4M3_MAX, 448.0);
        assert_eq!(FLOAT8E4M3_MIN_POSITIVE, 0.001_953_125);
        assert!(FP4_AMAX_MARGIN > 0.0);
        assert!(FP8_AMAX_MARGIN > 0.0);
    }
}
