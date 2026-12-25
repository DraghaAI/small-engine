//! Exact power-of-two prescaling helpers for FastMM levels.
//!
//! The paper's prescaling is folded into the fused top-level passes. Applying
//! it as standalone operand rewrites is deliberately not exposed here: plan
//! execution must preserve a single-read top pass and call `should_apply`
//! before modifying any data.

/// Exponent of the largest finite nonzero magnitude in `values`.
///
/// The result is the unbiased exponent of the largest power of two not greater
/// than the absolute maximum. Zero-only or non-finite slices return `None`.
pub fn max_power_of_two_exponent(values: &[f32]) -> Option<i32> {
    let mut max = 0.0f32;
    for &v in values {
        if !v.is_finite() {
            return None;
        }
        max = max.max(v.abs());
    }
    if max == 0.0 {
        return None;
    }
    let bits = max.to_bits();
    let exp_bits = ((bits >> 23) & 0xff) as i32;
    if exp_bits != 0 {
        Some(exp_bits - 127)
    } else {
        let fraction = bits & 0x7f_ffff;
        let leading = 31 - fraction.leading_zeros() as i32;
        Some(leading - 149)
    }
}

/// Multiply a finite f32 by `2^exponent`, preserving exactness when the result
/// remains representable. Returns `None` for overflow to infinity.
pub fn scale_pow2(value: f32, exponent: i32) -> Option<f32> {
    if !value.is_finite() {
        return None;
    }
    if value == 0.0 {
        return Some(value);
    }
    let scaled = (value as f64) * 2.0f64.powi(exponent);
    if !scaled.is_finite() || scaled.abs() > f32::MAX as f64 {
        return None;
    }
    let result = scaled as f32;
    if result.is_finite() {
        Some(result)
    } else {
        None
    }
}

/// Outside row/column and inner-dimension exponent scales.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrescaleFactors {
    /// Row exponents applied to A as `2^-row[i]`.
    pub row: Vec<i32>,
    /// Column exponents applied to B as `2^-col[j]`.
    pub col: Vec<i32>,
    /// Inner exponents applied to A columns and inversely to B rows.
    pub inner: Vec<i32>,
}

/// Whether a prescale is warranted. The paper notes that applying factors to
/// well-scaled f32 inputs can worsen max-norm error, so a range under two
/// exponents is treated as no-op.
pub fn should_apply(factors: &PrescaleFactors) -> bool {
    let exponents = factors.row.iter().chain(&factors.col).chain(&factors.inner);
    let mut min = i32::MAX;
    let mut max = i32::MIN;
    for &e in exponents {
        min = min.min(e);
        max = max.max(e);
    }
    min != i32::MAX && max.saturating_sub(min) >= 2
}

/// Compute exact row and column scale exponents for row-major `A[m,k]` and
/// `B[n,k]` (`B` is supplied as the transposed RHS to an NT GEMM).
///
/// The caller folds these into the top-level L/R/P passes and supplies the
/// inner balancing exponents separately once it has formed scheme blocks.
pub fn compute_outer_factors(
    a: &[f32],
    b_nt: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(Vec<i32>, Vec<i32>), String> {
    if a.len() != m.checked_mul(k).ok_or("A shape overflow")? {
        return Err("prescale: A shape mismatch".into());
    }
    if b_nt.len() != n.checked_mul(k).ok_or("B shape overflow")? {
        return Err("prescale: B shape mismatch".into());
    }
    let mut row = Vec::with_capacity(m);
    for r in 0..m {
        let start = r * k;
        let slice = &a[start..start + k];
        if slice.iter().any(|v| !v.is_finite()) {
            return Err("prescale: A contains non-finite values".into());
        }
        let e = max_power_of_two_exponent(slice).unwrap_or(0);
        row.push(e);
    }
    let mut col = Vec::with_capacity(n);
    for c in 0..n {
        let mut max = 0.0f32;
        for q in 0..k {
            let value = b_nt[c * k + q];
            if !value.is_finite() {
                return Err("prescale: B contains non-finite values".into());
            }
            max = max.max(value.abs());
        }
        col.push(max_power_of_two_exponent(&[max]).unwrap_or(0));
    }
    Ok((row, col))
}
