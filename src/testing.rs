//! Ported from Python: `dragha_engine/testing.py`.
//!
//! The original operates on `torch.Tensor`; this CPU port operates on plain
//! `&[f64]` slices. Elements are already `f64` (Python upcasts with
//! `.double()`); callers with `f32`/integer data convert first. Shape becomes
//! slice length, so "same shape" means "same length". [`cal_diff`] panics if
//! lengths differ after the `torch.equal` fast path, mirroring `torch`'s
//! broadcast error. No tensor type exists in this crate.
//!
//! `torch.equal(x, y)` semantics are preserved: same length and element-wise
//! `==`, with `NaN != NaN`, so any `NaN` disables the exact-equality fast
//! path. Non-finite replacement (`x[~x.isfinite()] = 0`) happens on copies,
//! as in Python (`x.clone()`); inputs are `&[f64]` and never mutated.

/// Default `eps` for [`assert_close`] (Python `eps: float = 1e-4`).
pub const DEFAULT_EPS: f64 = 1e-4;

/// `torch.equal` for `f64` slices: same length, element-wise `==`, `NaN != NaN`.
fn slices_equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(p, q)| p == q)
}

/// `cal_diff(x, y) -> (cos_diff, rmse, chebyshev_dis, kl)`.
///
/// * `cos_diff = 1 - 2 * (x·y).sum() / max((x·x + y·y).sum(), 1e-12)`
/// * `rmse = sqrt(mean((x - y)^2))`
/// * `chebyshev_dis = max(|x - y|)` (`max` over all elements)
/// * `kl = mean((exp(x - y) - 1) - (x - y))`
///
/// If `x` and `y` are exactly equal (`torch.equal`), returns `(0, 0, 0, 0)`.
/// Statistics are accumulated in `f64`. `mean` over an empty tensor is `NaN`
/// (as in torch); two empty slices are equal and return `(0, 0, 0, 0)`.
/// Panics if `x.len() != y.len()` (torch would raise on broadcast).
pub fn cal_diff(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64) {
    if slices_equal(x, y) {
        return (0.0, 0.0, 0.0, 0.0);
    }
    assert_eq!(
        x.len(),
        y.len(),
        "cal_diff: x and y must have the same length"
    );

    let n = x.len();
    let mut sum_sq = 0.0f64; // sum (x-y)^2
    let mut dot = 0.0f64; // sum x*y
    let mut xx_plus_yy = 0.0f64; // sum (x*x + y*y)
    let mut max_abs = 0.0f64; // max |x-y|
    let mut kl_sum = 0.0f64; // sum ((exp(x-y)-1) - (x-y))

    for i in 0..n {
        let d = x[i] - y[i];
        sum_sq += d * d;
        dot += x[i] * y[i];
        xx_plus_yy += x[i] * x[i] + y[i] * y[i];
        // torch `max` propagates NaN; Rust `f64::max` would drop it. Accumulate.
        let ad = d.abs();
        if ad.is_nan() {
            max_abs = f64::NAN;
        } else if max_abs.is_nan() {
            // stays NaN
        } else if ad > max_abs {
            max_abs = ad;
        }
        kl_sum += (d.exp() - 1.0) - d;
    }

    let n_f = n as f64;
    let rmse = if n == 0 {
        f64::NAN
    } else {
        (sum_sq / n_f).sqrt()
    };
    // Python `max(sum, 1e-12)`: keeps NaN if sum is NaN; `f64::max` would not.
    let cos_den = if xx_plus_yy.is_nan() {
        f64::NAN
    } else if xx_plus_yy > 1e-12 {
        xx_plus_yy
    } else {
        1e-12
    };
    let cos_diff = 1.0 - 2.0 * dot / cos_den;
    let kl = if n == 0 { f64::NAN } else { kl_sum / n_f };

    (cos_diff, rmse, max_abs, kl)
}

#[inline]
fn clean_non_finite(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn cal_diff_clean(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64) {
    if x.iter()
        .zip(y.iter())
        .all(|(&a, &b)| clean_non_finite(a) == clean_non_finite(b))
    {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let n = x.len();
    let mut sum_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut xx_plus_yy = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut kl_sum = 0.0f64;

    for i in 0..n {
        let xi = clean_non_finite(x[i]);
        let yi = clean_non_finite(y[i]);
        let d = xi - yi;
        sum_sq += d * d;
        dot += xi * yi;
        xx_plus_yy += xi * xi + yi * yi;
        let ad = d.abs();
        if ad > max_abs {
            max_abs = ad;
        }
        kl_sum += (d.exp() - 1.0) - d;
    }

    let n_f = n as f64;
    let rmse = (sum_sq / n_f).sqrt();
    let cos_den = xx_plus_yy.max(1e-12);
    let cos_diff = 1.0 - 2.0 * dot / cos_den;
    let kl = kl_sum / n_f;
    (cos_diff, rmse, max_abs, kl)
}

/// `assert_close(x, y, name, eps=1e-4)`.
///
/// * asserts `x.len() == y.len()` (Python `x.shape == y.shape`),
/// * asserts no `NaN` in either input (`not x.isnan().any()`, checked **before**
///   non-finite cleanup; `±inf` is allowed),
/// * treats non-finite values (`±inf`) as `0` without heap allocations,
/// * computes [`cal_diff`], prints `name: cos_diff=..., rmse=...,
///   chebyshev_dis=..., kl=...`, and asserts `cos_diff < eps`.
///
/// Like Python `assert`, violations panic with the same diagnostic message.
pub fn assert_close(x: &[f64], y: &[f64], name: &str, eps: f64) {
    assert!(
        x.len() == y.len(),
        "x.shape={:?}, y.shape={:?}",
        x.len(),
        y.len()
    );
    let mut all_finite = true;
    for &v in x.iter().chain(y.iter()) {
        assert!(!v.is_nan(), "{name}: NaN in input");
        if !v.is_finite() {
            all_finite = false;
        }
    }

    let (cos_diff, rmse, chebyshev_dis, kl) = if all_finite {
        cal_diff(x, y)
    } else {
        cal_diff_clean(x, y)
    };
    println!("{name}: cos_diff={cos_diff}, rmse={rmse}, chebyshev_dis={chebyshev_dis}, kl={kl}");
    assert!(
        cos_diff < eps,
        "{name}: cos_diff={cos_diff}, rmse={rmse}, chebyshev_dis={chebyshev_dis}, kl={kl}"
    );
}

/// `assert_close` with `eps = `[`DEFAULT_EPS`].
pub fn assert_close_default(x: &[f64], y: &[f64], name: &str) {
    assert_close(x, y, name, DEFAULT_EPS);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_is_zero() {
        let x = [1.0, -2.0, 3.5, 0.0];
        assert_eq!(cal_diff(&x, &x), (0.0, 0.0, 0.0, 0.0));
        let empty: [f64; 0] = [];
        assert_eq!(cal_diff(&empty, &empty), (0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn known_values() {
        let x = [1.0, 2.0, 3.0];
        let y = [1.0, 2.0, 4.0];
        let (cos_diff, rmse, cheb, kl) = cal_diff(&x, &y);
        let n: f64 = 3.0;
        // d = [0, 0, -1]
        assert!((rmse - (1.0 / n).sqrt()).abs() < 1e-12, "rmse={rmse}");
        assert!((cheb - 1.0).abs() < 1e-12, "cheb={cheb}");
        // dot=17, xx+yy=35
        assert!(
            (cos_diff - (1.0 - 2.0 * 17.0 / 35.0)).abs() < 1e-12,
            "cos_diff={cos_diff}"
        );
        // kl terms: (e^0-1) + (e^0-1) + ((e^-1 -1) +1) = e^-1 - 1... careful:
        // (exp(d)-1)-d for d=-1 -> (1/e - 1) + 1 = 1/e ; plus two zeros.
        assert!(
            (kl - (1.0 / std::f64::consts::E) / n).abs() < 1e-12,
            "kl={kl}"
        );
    }

    #[test]
    fn nan_disables_equality_but_cal_diff_matches_torch() {
        // torch.equal with NaN -> false; then ops propagate NaN.
        let x = [f64::NAN];
        let y = [f64::NAN];
        let (cos_diff, rmse, cheb, kl) = cal_diff(&x, &y);
        assert!(cos_diff.is_nan() && rmse.is_nan() && cheb.is_nan() && kl.is_nan());
    }

    #[test]
    fn assert_close_passes_and_cleans_inf() {
        // inf is allowed (not NaN), then replaced with 0 on copies.
        assert_close(&[1.0, 2.0, f64::INFINITY], &[1.0, 2.0, 0.0], "t", 1e-4);
        assert_close(&[f64::NEG_INFINITY], &[0.0], "t", 1e-4);
        assert_close_default(&[1.0, 1.0], &[1.0, 1.0], "t");
    }

    #[test]
    #[should_panic]
    fn assert_close_rejects_length_mismatch() {
        assert_close(&[1.0, 2.0], &[1.0], "t", 1e-4);
    }

    #[test]
    #[should_panic]
    fn assert_close_rejects_nan() {
        assert_close(&[f64::NAN], &[0.0], "t", 1e-4);
    }

    #[test]
    #[should_panic]
    fn assert_close_rejects_large_cos_diff() {
        assert_close(&[1.0, 0.0], &[0.0, 1.0], "t", 1e-4);
    }

    #[test]
    #[should_panic]
    fn cal_diff_rejects_length_mismatch() {
        let _ = cal_diff(&[1.0, 2.0], &[1.0]);
    }
}
