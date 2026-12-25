//! SIMD-accelerated elementwise, reduction, activation, and RoPE helpers for CPU compute kernels.
//!
//! Provides AVX2 + FMA implementations gated behind runtime feature detection
//! (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`) with
//! portable scalar fallbacks.

use crate::dtype::FP8_E4M3_LUT;
use crate::perf::pool::{in_pool, parallel_for_range};

/// Raw mutable pointer wrapper for writing strictly disjoint slices across pool workers.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: Callers guarantee every worker writes strictly disjoint index ranges.
unsafe impl Send for SendMutPtr {}
// SAFETY: Disjoint index ranges are never aliased across workers.
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Computes row-wise RMS normalization `out = (x / sqrt(mean(x^2) + eps)) * weight`
/// across contiguous rows of `width` elements.
///
/// Automatically dispatches across the persistent worker pool when
/// `rows >= 16 && rows * width >= 32_768`.
///
/// # Errors
///
/// Returns an error if `width == 0`, `weight.len() != width`, `x.len() != out.len()`,
/// or `x.len()` is not a multiple of `width`.
pub fn rms_norm_rows_into(
    x: &[f32],
    weight: &[f32],
    width: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), String> {
    if weight.len() != width {
        return Err(format!(
            "rms_norm weight shape mismatch: {width} vs {}",
            weight.len()
        ));
    }
    if x.len() != out.len() {
        return Err(format!(
            "rms_norm output length mismatch: {} vs {}",
            x.len(),
            out.len()
        ));
    }
    if width == 0 {
        if x.is_empty() {
            return Ok(());
        }
        return Err("rms_norm width must be > 0 for non-empty tensor".to_string());
    }
    if !x.len().is_multiple_of(width) {
        return Err(format!(
            "rms_norm data length {} is not divisible by width {width}",
            x.len()
        ));
    }

    let rows = x.len() / width;
    if rows == 0 {
        return Ok(());
    }

    let use_avx2 = has_avx2_fma();
    if !in_pool() && rows >= 16 && rows.saturating_mul(width) >= 32_768 {
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        parallel_for_range(rows, 4, 0, |r_range| {
            let start = r_range.start * width;
            let len = (r_range.end - r_range.start) * width;
            let x_sub = &x[start..start + len];
            // SAFETY: `r_range` partitions `0..rows` into strictly disjoint row slices.
            let out_sub = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(start), len) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: Runtime detection verified AVX2+FMA and slice lengths match `width`.
                unsafe {
                    rms_norm_rows_avx2(x_sub, weight, width, eps, out_sub);
                }
                return;
            }
            rms_norm_rows_scalar(x_sub, weight, width, eps, out_sub);
        });
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Runtime feature detection verified AVX2 and FMA support.
        unsafe {
            rms_norm_rows_avx2(x, weight, width, eps, out);
        }
        return Ok(());
    }

    rms_norm_rows_scalar(x, weight, width, eps, out);
    Ok(())
}

/// Portable scalar two-pass RMS normalization over `[rows, width]` slices.
pub(crate) fn rms_norm_rows_scalar(
    x: &[f32],
    weight: &[f32],
    width: usize,
    eps: f32,
    out: &mut [f32],
) {
    if width == 0 || x.is_empty() {
        return;
    }
    let inv_width = 1.0 / (width as f32);
    for (in_row, out_row) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut s4 = 0.0f32;
        let mut s5 = 0.0f32;
        let mut s6 = 0.0f32;
        let mut s7 = 0.0f32;
        let mut j = 0usize;
        while j + 8 <= width {
            let v0 = in_row[j];
            let v1 = in_row[j + 1];
            let v2 = in_row[j + 2];
            let v3 = in_row[j + 3];
            let v4 = in_row[j + 4];
            let v5 = in_row[j + 5];
            let v6 = in_row[j + 6];
            let v7 = in_row[j + 7];
            s0 += v0 * v0;
            s1 += v1 * v1;
            s2 += v2 * v2;
            s3 += v3 * v3;
            s4 += v4 * v4;
            s5 += v5 * v5;
            s6 += v6 * v6;
            s7 += v7 * v7;
            j += 8;
        }
        let mut ss = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        while j < width {
            let v = in_row[j];
            ss += v * v;
            j += 1;
        }
        let scale = 1.0 / (ss * inv_width + eps).sqrt();
        for ((dst, &src), &w) in out_row.iter_mut().zip(in_row).zip(weight) {
            *dst = (src * scale) * w;
        }
    }
}

/// Horizontal sum of 8 floats in a `__m256`.
///
/// # Safety
///
/// Caller must ensure AVX2 support on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo128 = _mm256_castps256_ps128(v);
    let hi128 = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Horizontal maximum of 8 floats in a `__m256`.
///
/// # Safety
///
/// Caller must ensure AVX2 support on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo128 = _mm256_castps256_ps128(v);
    let hi128 = _mm256_extractf128_ps(v, 1);
    let max128 = _mm_max_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(max128);
    let maxs = _mm_max_ps(max128, shuf);
    let shuf2 = _mm_movehl_ps(maxs, maxs);
    _mm_cvtss_f32(_mm_max_ss(maxs, shuf2))
}

/// Fast, ~1-ULP accurate AVX2+FMA `exp(x)` for 8 packed `f32` lanes.
///
/// Uses Cody-Waite range reduction `x = n * ln(2) + r` (`|r| <= ln(2)/2`) with a
/// degree-6 Taylor/Horner polynomial and bit-exact `2^n` reconstruction.
/// Values below `-87.33654` flush cleanly to `0.0` (including `-inf`).
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp256_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let vmin = _mm256_set1_ps(-87.336_55_f32);
    let vmax = _mm256_set1_ps(88.0_f32);
    let xc = _mm256_max_ps(_mm256_min_ps(x, vmax), vmin);

    let inv_ln2 = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let n_f = _mm256_round_ps(
        _mm256_mul_ps(xc, inv_ln2),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );

    // Cody-Waite split of ln(2): ln2_hi has exact upper 16 mantissa bits.
    let ln2_hi = _mm256_set1_ps(0.693_145_75_f32);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6_f32);
    let r = _mm256_fnmadd_ps(n_f, ln2_lo, _mm256_fnmadd_ps(n_f, ln2_hi, xc));

    // Degree-6 Horner polynomial for exp(r) on [-ln(2)/2, ln(2)/2] (< 1.5e-7 rel err).
    let c6 = _mm256_set1_ps(1.0 / 720.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);

    let p = _mm256_fmadd_ps(c6, r, c5);
    let p = _mm256_fmadd_ps(p, r, c4);
    let p = _mm256_fmadd_ps(p, r, c3);
    let p = _mm256_fmadd_ps(p, r, c2);
    let p = _mm256_fmadd_ps(p, r, c1);
    let p = _mm256_fmadd_ps(p, r, c1);

    let n_i = _mm256_cvtps_epi32(n_f);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(n_i, _mm256_set1_epi32(127)),
        23,
    ));
    let res = _mm256_mul_ps(p, pow2n);

    // Flush true underflows (including -inf) to 0.0 without masking NaNs.
    let underflow_mask = _mm256_cmp_ps(x, vmin, _CMP_LT_OQ);
    _mm256_blendv_ps(res, _mm256_setzero_ps(), underflow_mask)
}

/// AVX2 + FMA two-pass RMS normalization over `[rows, width]` slices.
///
/// Sum-of-squares is 4× unrolled (32 floats/iter) and normalize+scale is 2×
/// unrolled (16 floats/iter).
///
/// # Safety
///
/// Caller must ensure the CPU supports `avx2` and `fma` target features,
/// `width > 0`, `weight.len() == width`, `x.len() == out.len()`, and
/// `x.len() % width == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_rows_avx2(x: &[f32], weight: &[f32], width: usize, eps: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;

    if width == 0 || x.is_empty() {
        return;
    }
    let inv_width = 1.0 / (width as f32);
    let w_ptr = weight.as_ptr();

    for (in_row, out_row) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let in_ptr = in_row.as_ptr();
        let out_ptr = out_row.as_mut_ptr();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 32 <= width {
            // SAFETY: `j + 32 <= width` keeps all four 8-float loads in bounds.
            unsafe {
                let v0 = _mm256_loadu_ps(in_ptr.add(j));
                let v1 = _mm256_loadu_ps(in_ptr.add(j + 8));
                let v2 = _mm256_loadu_ps(in_ptr.add(j + 16));
                let v3 = _mm256_loadu_ps(in_ptr.add(j + 24));
                acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                acc1 = _mm256_fmadd_ps(v1, v1, acc1);
                acc2 = _mm256_fmadd_ps(v2, v2, acc2);
                acc3 = _mm256_fmadd_ps(v3, v3, acc3);
            }
            j += 32;
        }
        while j + 16 <= width {
            // SAFETY: `j + 16 <= width` ensures both 8-float loads are in bounds of `in_row`.
            unsafe {
                let v0 = _mm256_loadu_ps(in_ptr.add(j));
                let v1 = _mm256_loadu_ps(in_ptr.add(j + 8));
                acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            }
            j += 16;
        }
        while j + 8 <= width {
            // SAFETY: `j + 8 <= width` ensures the 8-float load is in bounds of `in_row`.
            unsafe {
                let v0 = _mm256_loadu_ps(in_ptr.add(j));
                acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            }
            j += 8;
        }

        let sum256 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        // SAFETY: AVX2 is active in this target_feature function.
        let mut ss = unsafe { hsum256_ps(sum256) };

        while j < width {
            let v = in_row[j];
            ss += v * v;
            j += 1;
        }

        let scale = 1.0 / (ss * inv_width + eps).sqrt();
        let vscale = _mm256_set1_ps(scale);

        let mut k = 0usize;
        // 2x unrolled normalize + scale pass (16 floats/iter).
        while k + 16 <= width {
            // SAFETY: `k + 16 <= width` keeps all 16-float slice accesses in bounds.
            unsafe {
                let vx0 = _mm256_loadu_ps(in_ptr.add(k));
                let vw0 = _mm256_loadu_ps(w_ptr.add(k));
                let vx1 = _mm256_loadu_ps(in_ptr.add(k + 8));
                let vw1 = _mm256_loadu_ps(w_ptr.add(k + 8));
                let vout0 = _mm256_mul_ps(_mm256_mul_ps(vx0, vscale), vw0);
                let vout1 = _mm256_mul_ps(_mm256_mul_ps(vx1, vscale), vw1);
                _mm256_storeu_ps(out_ptr.add(k), vout0);
                _mm256_storeu_ps(out_ptr.add(k + 8), vout1);
            }
            k += 16;
        }
        while k + 8 <= width {
            // SAFETY: `k + 8 <= width` ensures all three 8-float slice accesses are in bounds.
            unsafe {
                let vx = _mm256_loadu_ps(in_ptr.add(k));
                let vw = _mm256_loadu_ps(w_ptr.add(k));
                let vout = _mm256_mul_ps(_mm256_mul_ps(vx, vscale), vw);
                _mm256_storeu_ps(out_ptr.add(k), vout);
            }
            k += 8;
        }
        while k < width {
            out_row[k] = (in_row[k] * scale) * weight[k];
            k += 1;
        }
    }
}

/// Computes the inner product `sum_i a[i] * b[i]` using 4× unrolled AVX2+FMA
/// (32 floats/iter) with a portable 8-way scalar fallback.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32 length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime feature detection verified AVX2+FMA and `a.len() == b.len()`.
        return unsafe { dot_f32_avx2(a, b) };
    }
    dot_f32_scalar(a, b)
}

#[inline]
pub(crate) fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut i = 0usize;
    while i + 8 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
        i += 8;
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

/// 4× unrolled AVX2+FMA dot product (32 floats/iter).
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma` and `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` keeps all four 8-float loads in bounds for `a` and `b`.
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 16)),
                _mm256_loadu_ps(bp.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 24)),
                _mm256_loadu_ps(bp.add(i + 24)),
                acc3,
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps both 8-float loads in bounds.
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        }
        i += 8;
    }

    let sum256 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    // SAFETY: AVX2 is active.
    let mut acc = unsafe { hsum256_ps(sum256) };
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

/// Computes `dst[i] += scale * src[i]` using 4× unrolled AVX2+FMA (32 floats/iter)
/// with a portable scalar fallback.
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    assert_eq!(
        dst.len(),
        src.len(),
        "axpy_f32 length mismatch: {} vs {}",
        dst.len(),
        src.len()
    );
    if dst.is_empty() || scale == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime detection verified AVX2+FMA and `dst.len() == src.len()`.
        unsafe {
            axpy_f32_avx2(dst, src, scale);
        }
        return;
    }
    axpy_f32_scalar(dst, src, scale);
}

#[inline]
pub(crate) fn axpy_f32_scalar(dst: &mut [f32], src: &[f32], scale: f32) {
    if scale == 0.0 {
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += scale * s;
    }
}

/// 4× unrolled AVX2+FMA `dst[i] += scale * src[i]`.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma` and `dst.len() == src.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;

    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` keeps all 32-float loads/stores in bounds.
        unsafe {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let d1 = _mm256_loadu_ps(dp.add(i + 8));
            let d2 = _mm256_loadu_ps(dp.add(i + 16));
            let d3 = _mm256_loadu_ps(dp.add(i + 24));
            let s0 = _mm256_loadu_ps(sp.add(i));
            let s1 = _mm256_loadu_ps(sp.add(i + 8));
            let s2 = _mm256_loadu_ps(sp.add(i + 16));
            let s3 = _mm256_loadu_ps(sp.add(i + 24));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, s0, d0));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(vs, s1, d1));
            _mm256_storeu_ps(dp.add(i + 16), _mm256_fmadd_ps(vs, s2, d2));
            _mm256_storeu_ps(dp.add(i + 24), _mm256_fmadd_ps(vs, s3, d3));
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let s0 = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, s0, d0));
        }
        i += 8;
    }
    while i < n {
        dst[i] += scale * src[i];
        i += 1;
    }
}

/// Scales `dst[i] *= scale` in place using 4× unrolled AVX2 (32 floats/iter)
/// with a portable scalar fallback.
#[inline]
pub fn scale_inplace_f32(dst: &mut [f32], scale: f32) {
    if dst.is_empty() || scale == 1.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime detection verified AVX2+FMA.
        unsafe {
            scale_inplace_f32_avx2(dst, scale);
        }
        return;
    }
    scale_inplace_f32_scalar(dst, scale);
}

#[inline]
pub(crate) fn scale_inplace_f32_scalar(dst: &mut [f32], scale: f32) {
    for v in dst.iter_mut() {
        *v *= scale;
    }
}

/// 4× unrolled AVX2 `dst[i] *= scale`.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_inplace_f32_avx2(dst: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;

    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        unsafe {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), vs);
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(dp.add(i + 8)), vs);
            let v2 = _mm256_mul_ps(_mm256_loadu_ps(dp.add(i + 16)), vs);
            let v3 = _mm256_mul_ps(_mm256_loadu_ps(dp.add(i + 24)), vs);
            _mm256_storeu_ps(dp.add(i), v0);
            _mm256_storeu_ps(dp.add(i + 8), v1);
            _mm256_storeu_ps(dp.add(i + 16), v2);
            _mm256_storeu_ps(dp.add(i + 24), v3);
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), vs);
            _mm256_storeu_ps(dp.add(i), v0);
        }
        i += 8;
    }
    while i < n {
        dst[i] *= scale;
        i += 1;
    }
}

/// Adds `bias[0..width]` to every row of `data` (`[rows, width]`) in place
/// using 4× unrolled AVX2 with a portable scalar fallback.
pub fn add_bias_rows_inplace_f32(data: &mut [f32], bias: &[f32], width: usize) {
    assert_eq!(
        bias.len(),
        width,
        "add_bias_rows_inplace_f32 bias mismatch: {} vs {width}",
        bias.len()
    );
    if width == 0 || data.is_empty() {
        assert!(
            data.is_empty(),
            "add_bias_rows_inplace_f32 width must be > 0 for non-empty data"
        );
        return;
    }
    assert!(
        data.len().is_multiple_of(width),
        "add_bias_rows_inplace_f32 data length {} not divisible by width {width}",
        data.len()
    );

    let rows = data.len() / width;
    let use_avx2 = has_avx2_fma();
    if !in_pool() && rows >= 32 && data.len() >= 65_536 {
        let ptr = SendMutPtr(data.as_mut_ptr());
        parallel_for_range(rows, 8, 0, |r_range| {
            let start = r_range.start * width;
            let len = (r_range.end - r_range.start) * width;
            // SAFETY: `r_range` partitions `0..rows` disjointly.
            let sub = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(start), len) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2 verified; `sub.len() % width == 0` and `bias.len() == width`.
                unsafe {
                    add_bias_rows_inplace_avx2(sub, bias, width);
                }
                return;
            }
            add_bias_rows_inplace_scalar(sub, bias, width);
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: AVX2 verified.
        unsafe {
            add_bias_rows_inplace_avx2(data, bias, width);
        }
        return;
    }
    add_bias_rows_inplace_scalar(data, bias, width);
}

pub(crate) fn add_bias_rows_inplace_scalar(data: &mut [f32], bias: &[f32], width: usize) {
    if width == 0 || data.is_empty() {
        return;
    }
    for row in data.chunks_exact_mut(width) {
        for (d, &b) in row.iter_mut().zip(bias) {
            *d += b;
        }
    }
}

/// 4× unrolled AVX2 row-wise bias addition.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2`, `bias.len() == width`, and `data.len() % width == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_bias_rows_inplace_avx2(data: &mut [f32], bias: &[f32], width: usize) {
    use std::arch::x86_64::*;

    let bp = bias.as_ptr();
    for row in data.chunks_exact_mut(width) {
        let dp = row.as_mut_ptr();
        let mut j = 0usize;
        while j + 32 <= width {
            // SAFETY: `j + 32 <= width`.
            unsafe {
                let v0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(j)), _mm256_loadu_ps(bp.add(j)));
                let v1 = _mm256_add_ps(
                    _mm256_loadu_ps(dp.add(j + 8)),
                    _mm256_loadu_ps(bp.add(j + 8)),
                );
                let v2 = _mm256_add_ps(
                    _mm256_loadu_ps(dp.add(j + 16)),
                    _mm256_loadu_ps(bp.add(j + 16)),
                );
                let v3 = _mm256_add_ps(
                    _mm256_loadu_ps(dp.add(j + 24)),
                    _mm256_loadu_ps(bp.add(j + 24)),
                );
                _mm256_storeu_ps(dp.add(j), v0);
                _mm256_storeu_ps(dp.add(j + 8), v1);
                _mm256_storeu_ps(dp.add(j + 16), v2);
                _mm256_storeu_ps(dp.add(j + 24), v3);
            }
            j += 32;
        }
        while j + 8 <= width {
            // SAFETY: `j + 8 <= width`.
            unsafe {
                let v0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(j)), _mm256_loadu_ps(bp.add(j)));
                _mm256_storeu_ps(dp.add(j), v0);
            }
            j += 8;
        }
        while j < width {
            row[j] += bias[j];
            j += 1;
        }
    }
}

/// Computes numerically stable softmax `row[i] = exp(row[i] - max) / sum(exp(row - max))`
/// in place using AVX2+FMA max reduction, vectorized fast `exp`, sum, and reciprocal scale.
#[inline]
pub fn softmax_inplace_f32(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime detection verified AVX2+FMA.
        unsafe {
            softmax_inplace_f32_avx2(row);
        }
        return;
    }
    softmax_inplace_f32_scalar(row);
}

pub(crate) fn softmax_inplace_f32_scalar(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// AVX2+FMA in-place softmax.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_inplace_f32_avx2(row: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = row.len();
    let ptr = row.as_mut_ptr();

    // Pass 1: 2x unrolled AVX2 max reduction.
    let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmax1 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(ptr.add(i + 8)));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
        }
        i += 8;
    }
    // SAFETY: AVX2 active.
    let mut max_val = unsafe { hmax256_ps(_mm256_max_ps(vmax0, vmax1)) };
    while i < n {
        let v = row[i];
        if v > max_val {
            max_val = v;
        }
        i += 1;
    }

    // Pass 2: 2x unrolled exp(x - max) + sum.
    let vmax = _mm256_set1_ps(max_val);
    let mut vsum0 = _mm256_setzero_ps();
    let mut vsum1 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 16 <= n {
        // SAFETY: `j + 16 <= n` and AVX2+FMA is active.
        unsafe {
            let e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmax));
            let e1 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j + 8)), vmax));
            _mm256_storeu_ps(ptr.add(j), e0);
            _mm256_storeu_ps(ptr.add(j + 8), e1);
            vsum0 = _mm256_add_ps(vsum0, e0);
            vsum1 = _mm256_add_ps(vsum1, e1);
        }
        j += 16;
    }
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` and AVX2+FMA is active.
        unsafe {
            let e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmax));
            _mm256_storeu_ps(ptr.add(j), e0);
            vsum0 = _mm256_add_ps(vsum0, e0);
        }
        j += 8;
    }
    // SAFETY: AVX2 active.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(vsum0, vsum1)) };
    while j < n {
        let e = (row[j] - max_val).exp();
        row[j] = e;
        sum += e;
        j += 1;
    }

    // Pass 3: reciprocal scale (4x unrolled AVX2).
    let inv = 1.0 / sum;
    // SAFETY: AVX2 active.
    unsafe {
        scale_inplace_f32_avx2(row, inv);
    }
}

/// Computes row-wise SwiGLU activation: splits each row of `gate_up` (`[rows, 2 * inter]`)
/// into `gate = row[0..inter]` and `up = row[inter..2*inter]`, writing
/// `silu(gate) * up` into `out` (`[rows, inter]`).
pub fn swiglu_rows_into(gate_up: &[f32], inter: usize, out: &mut [f32]) {
    if inter == 0 || out.is_empty() {
        assert!(
            out.is_empty() && gate_up.is_empty(),
            "swiglu_rows_into: inter=0 requires empty buffers"
        );
        return;
    }
    assert!(
        out.len().is_multiple_of(inter),
        "swiglu_rows_into output length {} not divisible by inter {inter}",
        out.len()
    );
    let rows = out.len() / inter;
    let row_in = inter
        .checked_mul(2)
        .expect("swiglu_rows_into: 2*inter overflow");
    assert_eq!(
        gate_up.len(),
        rows.checked_mul(row_in)
            .expect("swiglu_rows_into: rows*2*inter overflow"),
        "swiglu_rows_into gate_up shape mismatch"
    );

    let use_avx2 = has_avx2_fma();
    if !in_pool() && rows >= 16 && out.len() >= 32_768 {
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        parallel_for_range(rows, 4, 0, |r_range| {
            let in_start = r_range.start * row_in;
            let in_len = (r_range.end - r_range.start) * row_in;
            let out_start = r_range.start * inter;
            let out_len = (r_range.end - r_range.start) * inter;
            let gu_sub = &gate_up[in_start..in_start + in_len];
            // SAFETY: `r_range` partitions `0..rows` into strictly disjoint slices.
            let out_sub =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(out_start), out_len) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2+FMA verified and sub-slice lengths match `inter`.
                unsafe {
                    swiglu_rows_avx2(gu_sub, inter, out_sub);
                }
                return;
            }
            swiglu_rows_scalar(gu_sub, inter, out_sub);
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Runtime detection verified AVX2+FMA.
        unsafe {
            swiglu_rows_avx2(gate_up, inter, out);
        }
        return;
    }
    swiglu_rows_scalar(gate_up, inter, out);
}

pub(crate) fn swiglu_rows_scalar(gate_up: &[f32], inter: usize, out: &mut [f32]) {
    if inter == 0 || out.is_empty() {
        return;
    }
    let row_in = 2 * inter;
    for (gu_row, dst_row) in gate_up
        .chunks_exact(row_in)
        .zip(out.chunks_exact_mut(inter))
    {
        let gate = &gu_row[..inter];
        let up = &gu_row[inter..];
        for ((d, &g), &u) in dst_row.iter_mut().zip(gate).zip(up) {
            let silu = g / (1.0 + (-g).exp());
            *d = silu * u;
        }
    }
}

/// 2× unrolled AVX2+FMA row-wise SwiGLU (`silu(gate) * up`).
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `inter > 0`,
/// `out.len() % inter == 0`, and `gate_up.len() == (out.len() / inter) * 2 * inter`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_rows_avx2(gate_up: &[f32], inter: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;

    let row_in = 2 * inter;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let neg_limit = _mm256_set1_ps(-87.336_55_f32);

    for (gu_row, dst_row) in gate_up
        .chunks_exact(row_in)
        .zip(out.chunks_exact_mut(inter))
    {
        let gp = gu_row.as_ptr();
        // SAFETY: `gu_row.len() == 2 * inter`.
        let up = unsafe { gp.add(inter) };
        let dp = dst_row.as_mut_ptr();

        let mut j = 0usize;
        while j + 16 <= inter {
            // SAFETY: `j + 16 <= inter` keeps all 16-float reads/writes in bounds.
            unsafe {
                let g0 = _mm256_loadu_ps(gp.add(j));
                let g1 = _mm256_loadu_ps(gp.add(j + 8));
                let u0 = _mm256_loadu_ps(up.add(j));
                let u1 = _mm256_loadu_ps(up.add(j + 8));

                // Clamp -g so exp(-g) stays finite; extreme negative g flushes silu(g) to 0.
                let ng0 = _mm256_sub_ps(zero, g0);
                let ng1 = _mm256_sub_ps(zero, g1);
                let e0 = exp256_ps(ng0);
                let e1 = exp256_ps(ng1);

                let s0 = _mm256_div_ps(g0, _mm256_add_ps(one, e0));
                let s1 = _mm256_div_ps(g1, _mm256_add_ps(one, e1));

                let mask0 = _mm256_cmp_ps(g0, neg_limit, _CMP_LT_OQ);
                let mask1 = _mm256_cmp_ps(g1, neg_limit, _CMP_LT_OQ);
                let s0 = _mm256_blendv_ps(s0, zero, mask0);
                let s1 = _mm256_blendv_ps(s1, zero, mask1);

                _mm256_storeu_ps(dp.add(j), _mm256_mul_ps(s0, u0));
                _mm256_storeu_ps(dp.add(j + 8), _mm256_mul_ps(s1, u1));
            }
            j += 16;
        }
        while j + 8 <= inter {
            // SAFETY: `j + 8 <= inter`.
            unsafe {
                let g0 = _mm256_loadu_ps(gp.add(j));
                let u0 = _mm256_loadu_ps(up.add(j));
                let e0 = exp256_ps(_mm256_sub_ps(zero, g0));
                let s0 = _mm256_div_ps(g0, _mm256_add_ps(one, e0));
                let mask0 = _mm256_cmp_ps(g0, neg_limit, _CMP_LT_OQ);
                let s0 = _mm256_blendv_ps(s0, zero, mask0);
                _mm256_storeu_ps(dp.add(j), _mm256_mul_ps(s0, u0));
            }
            j += 8;
        }
        while j < inter {
            let g = gu_row[j];
            let u = gu_row[inter + j];
            dst_row[j] = (g / (1.0 + (-g).exp())) * u;
            j += 1;
        }
    }
}

/// Zero-allocation in-place RoPE directly on the trailing `rope_dim` channels of
/// `data` shaped `[rows, heads, head_dim]` (row-major).
///
/// `cos_sin_cache` is `[max_pos, rope_dim]` where each row stores
/// `[cos[0..rope_dim/2], sin[0..rope_dim/2]]`.
///
/// - `is_neox == true`: split halves (`(x[i], x[i + half])`).
/// - `is_neox == false`: interleaved pairs (`(x[2*i], x[2*i + 1])`).
/// - `conjugate == true`: negates `sin` (inverse rotation).
#[allow(clippy::too_many_arguments)]
pub fn rope_trailing_inplace_f32(
    data: &mut [f32],
    positions: &[usize],
    cos_sin_cache: &[f32],
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    is_neox: bool,
    conjugate: bool,
) {
    let rows = positions.len();
    let expected = rows
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(head_dim))
        .expect("rope_trailing_inplace_f32: shape overflow");
    assert_eq!(
        data.len(),
        expected,
        "rope_trailing_inplace_f32 data shape mismatch: {} vs {expected}",
        data.len()
    );
    assert!(
        rope_dim <= head_dim,
        "rope_trailing_inplace_f32: rope_dim ({rope_dim}) > head_dim ({head_dim})"
    );
    if rope_dim == 0 || rows == 0 || heads == 0 {
        return;
    }
    assert!(
        rope_dim.is_multiple_of(2),
        "rope_trailing_inplace_f32: rope_dim ({rope_dim}) must be even"
    );

    let max_pos = cos_sin_cache.len() / rope_dim;
    for &pos in positions {
        assert!(
            pos < max_pos,
            "rope_trailing_inplace_f32: position {pos} exceeds cos_sin_cache capacity ({max_pos} rows)"
        );
    }

    let use_avx2 = has_avx2_fma();
    let row_stride = heads * head_dim;
    if !in_pool() && rows >= 16 && rows.saturating_mul(heads).saturating_mul(rope_dim) >= 32_768 {
        let ptr = SendMutPtr(data.as_mut_ptr());
        parallel_for_range(rows, 4, 0, |r_range| {
            let start = r_range.start * row_stride;
            let len = (r_range.end - r_range.start) * row_stride;
            let pos_sub = &positions[r_range.start..r_range.end];
            // SAFETY: `r_range` partitions `0..rows` into strictly disjoint slices.
            let data_sub = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(start), len) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2+FMA verified and all positions/bounds pre-validated.
                unsafe {
                    rope_trailing_inplace_avx2(
                        data_sub,
                        pos_sub,
                        cos_sin_cache,
                        heads,
                        head_dim,
                        rope_dim,
                        is_neox,
                        conjugate,
                    );
                }
                return;
            }
            rope_trailing_inplace_scalar(
                data_sub,
                pos_sub,
                cos_sin_cache,
                heads,
                head_dim,
                rope_dim,
                is_neox,
                conjugate,
            );
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Runtime detection verified AVX2+FMA and all bounds validated above.
        unsafe {
            rope_trailing_inplace_avx2(
                data,
                positions,
                cos_sin_cache,
                heads,
                head_dim,
                rope_dim,
                is_neox,
                conjugate,
            );
        }
        return;
    }

    rope_trailing_inplace_scalar(
        data,
        positions,
        cos_sin_cache,
        heads,
        head_dim,
        rope_dim,
        is_neox,
        conjugate,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rope_trailing_inplace_scalar(
    data: &mut [f32],
    positions: &[usize],
    cos_sin_cache: &[f32],
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    is_neox: bool,
    conjugate: bool,
) {
    if rope_dim == 0 || positions.is_empty() || heads == 0 {
        return;
    }
    let half = rope_dim / 2;
    let offset = head_dim - rope_dim;
    let sin_sign = if conjugate { -1.0f32 } else { 1.0f32 };

    for (r, &pos) in positions.iter().enumerate() {
        let cache_base = pos * rope_dim;
        let cos = &cos_sin_cache[cache_base..cache_base + half];
        let sin = &cos_sin_cache[cache_base + half..cache_base + rope_dim];
        for h in 0..heads {
            let base = (r * heads + h) * head_dim + offset;
            if is_neox {
                for i in 0..half {
                    let x1 = data[base + i];
                    let x2 = data[base + half + i];
                    let c = cos[i];
                    let s = sin_sign * sin[i];
                    data[base + i] = x1 * c - s * x2;
                    data[base + half + i] = x2 * c + s * x1;
                }
            } else {
                for i in 0..half {
                    let x1 = data[base + 2 * i];
                    let x2 = data[base + 2 * i + 1];
                    let c = cos[i];
                    let s = sin_sign * sin[i];
                    data[base + 2 * i] = x1 * c - s * x2;
                    data[base + 2 * i + 1] = x2 * c + s * x1;
                }
            }
        }
    }
}

/// AVX2+FMA in-place trailing RoPE for both NeoX (split-half) and interleaved layouts.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `rope_dim > 0`, `rope_dim % 2 == 0`,
/// `rope_dim <= head_dim`, `data.len() == positions.len() * heads * head_dim`, and every
/// `pos * rope_dim + rope_dim <= cos_sin_cache.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_trailing_inplace_avx2(
    data: &mut [f32],
    positions: &[usize],
    cos_sin_cache: &[f32],
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    is_neox: bool,
    conjugate: bool,
) {
    use std::arch::x86_64::*;

    let half = rope_dim / 2;
    let offset = head_dim - rope_dim;
    let sin_sign = if conjugate { -1.0f32 } else { 1.0f32 };
    let vsign = _mm256_set1_ps(sin_sign);
    let vsign128 = _mm_set1_ps(sin_sign);
    let data_ptr = data.as_mut_ptr();
    let cache_ptr = cos_sin_cache.as_ptr();

    for (r, &pos) in positions.iter().enumerate() {
        // SAFETY: Caller validated `pos * rope_dim + rope_dim <= cos_sin_cache.len()`.
        let (cos_ptr, sin_ptr) = unsafe {
            let base = cache_ptr.add(pos * rope_dim);
            (base, base.add(half))
        };

        for h in 0..heads {
            // SAFETY: `r < positions.len()`, `h < heads`, `offset + rope_dim == head_dim`.
            let ptr = unsafe { data_ptr.add((r * heads + h) * head_dim + offset) };

            if is_neox {
                let mut i = 0usize;
                while i + 8 <= half {
                    // SAFETY: `i + 8 <= half` keeps `ptr[i..i+8]`, `ptr[half+i..half+i+8]`,
                    // `cos_ptr[i..i+8]`, and `sin_ptr[i..i+8]` in bounds.
                    unsafe {
                        let vx1 = _mm256_loadu_ps(ptr.add(i));
                        let vx2 = _mm256_loadu_ps(ptr.add(half + i));
                        let vc = _mm256_loadu_ps(cos_ptr.add(i));
                        let vs = _mm256_mul_ps(_mm256_loadu_ps(sin_ptr.add(i)), vsign);
                        let out1 = _mm256_fnmadd_ps(vs, vx2, _mm256_mul_ps(vx1, vc));
                        let out2 = _mm256_fmadd_ps(vs, vx1, _mm256_mul_ps(vx2, vc));
                        _mm256_storeu_ps(ptr.add(i), out1);
                        _mm256_storeu_ps(ptr.add(half + i), out2);
                    }
                    i += 8;
                }
                while i < half {
                    // SAFETY: `i < half`.
                    unsafe {
                        let x1 = *ptr.add(i);
                        let x2 = *ptr.add(half + i);
                        let c = *cos_ptr.add(i);
                        let s = sin_sign * *sin_ptr.add(i);
                        *ptr.add(i) = x1 * c - s * x2;
                        *ptr.add(half + i) = x2 * c + s * x1;
                    }
                    i += 1;
                }
            } else {
                // Interleaved pairs: `[x1_0, x2_0, x1_1, x2_1, ...]`.
                // `fmaddsub(v, c_dup, v_swap * s_dup)` computes:
                //   even lanes: x1 * c - x2 * s
                //   odd  lanes: x2 * c + x1 * s
                let mut i = 0usize;
                while i + 8 <= half {
                    // SAFETY: `i + 8 <= half` => `2*i + 16 <= rope_dim`.
                    unsafe {
                        let vc = _mm256_loadu_ps(cos_ptr.add(i));
                        let vs = _mm256_mul_ps(_mm256_loadu_ps(sin_ptr.add(i)), vsign);

                        let c_lo = _mm256_unpacklo_ps(vc, vc);
                        let c_hi = _mm256_unpackhi_ps(vc, vc);
                        let c03 = _mm256_permute2f128_ps(c_lo, c_hi, 0x20);
                        let c47 = _mm256_permute2f128_ps(c_lo, c_hi, 0x31);

                        let s_lo = _mm256_unpacklo_ps(vs, vs);
                        let s_hi = _mm256_unpackhi_ps(vs, vs);
                        let s03 = _mm256_permute2f128_ps(s_lo, s_hi, 0x20);
                        let s47 = _mm256_permute2f128_ps(s_lo, s_hi, 0x31);

                        let p0 = ptr.add(2 * i);
                        let v0 = _mm256_loadu_ps(p0);
                        let v0_swap = _mm256_permute_ps(v0, 0xB1);
                        let out0 = _mm256_fmaddsub_ps(v0, c03, _mm256_mul_ps(v0_swap, s03));
                        _mm256_storeu_ps(p0, out0);

                        let p1 = p0.add(8);
                        let v1 = _mm256_loadu_ps(p1);
                        let v1_swap = _mm256_permute_ps(v1, 0xB1);
                        let out1 = _mm256_fmaddsub_ps(v1, c47, _mm256_mul_ps(v1_swap, s47));
                        _mm256_storeu_ps(p1, out1);
                    }
                    i += 8;
                }
                while i + 4 <= half {
                    // SAFETY: `i + 4 <= half` => `2*i + 8 <= rope_dim`.
                    unsafe {
                        let vc4 = _mm_loadu_ps(cos_ptr.add(i));
                        let vs4 = _mm_mul_ps(_mm_loadu_ps(sin_ptr.add(i)), vsign128);
                        let c03 = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_unpacklo_ps(vc4, vc4)),
                            _mm_unpackhi_ps(vc4, vc4),
                            1,
                        );
                        let s03 = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_unpacklo_ps(vs4, vs4)),
                            _mm_unpackhi_ps(vs4, vs4),
                            1,
                        );
                        let p0 = ptr.add(2 * i);
                        let v0 = _mm256_loadu_ps(p0);
                        let v0_swap = _mm256_permute_ps(v0, 0xB1);
                        let out0 = _mm256_fmaddsub_ps(v0, c03, _mm256_mul_ps(v0_swap, s03));
                        _mm256_storeu_ps(p0, out0);
                    }
                    i += 4;
                }
                while i < half {
                    // SAFETY: `i < half` => `2*i + 1 < rope_dim`.
                    unsafe {
                        let x1 = *ptr.add(2 * i);
                        let x2 = *ptr.add(2 * i + 1);
                        let c = *cos_ptr.add(i);
                        let s = sin_sign * *sin_ptr.add(i);
                        *ptr.add(2 * i) = x1 * c - s * x2;
                        *ptr.add(2 * i + 1) = x2 * c + s * x1;
                    }
                    i += 1;
                }
            }
        }
    }
}

/// Computes four inner products `[q0·k, q1·k, q2·k, q3·k]` reading `k` once per
/// vector lane, using 2× unrolled AVX2+FMA with a portable scalar fallback.
#[inline]
pub fn dot4_f32(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> [f32; 4] {
    let n = k.len();
    debug_assert_eq!(q0.len(), n);
    debug_assert_eq!(q1.len(), n);
    debug_assert_eq!(q2.len(), n);
    debug_assert_eq!(q3.len(), n);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime detection verified AVX2+FMA and lengths match `k.len()`.
        return unsafe { dot4_f32_avx2(q0, q1, q2, q3, k) };
    }
    [
        dot_f32_scalar(q0, k),
        dot_f32_scalar(q1, k),
        dot_f32_scalar(q2, k),
        dot_f32_scalar(q3, k),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_f32_avx2(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;

    let n = k.len();
    let kp = k.as_ptr();
    let p0 = q0.as_ptr();
    let p1 = q1.as_ptr();
    let p2 = q2.as_ptr();
    let p3 = q3.as_ptr();

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let vk0 = _mm256_loadu_ps(kp.add(i));
            let vk1 = _mm256_loadu_ps(kp.add(i + 8));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), vk0, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i + 8)), vk1, b0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), vk0, a1);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i + 8)), vk1, b1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i)), vk0, a2);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i + 8)), vk1, b2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i)), vk0, a3);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i + 8)), vk1, b3);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let vk = _mm256_loadu_ps(kp.add(i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), vk, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), vk, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i)), vk, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i)), vk, a3);
        }
        i += 8;
    }

    // SAFETY: AVX2 active.
    let mut s0 = unsafe { hsum256_ps(_mm256_add_ps(a0, b0)) };
    let mut s1 = unsafe { hsum256_ps(_mm256_add_ps(a1, b1)) };
    let mut s2 = unsafe { hsum256_ps(_mm256_add_ps(a2, b2)) };
    let mut s3 = unsafe { hsum256_ps(_mm256_add_ps(a3, b3)) };
    while i < n {
        let kv = k[i];
        s0 += q0[i] * kv;
        s1 += q1[i] * kv;
        s2 += q2[i] * kv;
        s3 += q3[i] * kv;
        i += 1;
    }
    [s0, s1, s2, s3]
}

/// Accumulates `o_r[i] += w_r * v[i]` across 4 output rows simultaneously,
/// reading `v` once per vector lane.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn axpy4_f32(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    v: &[f32],
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
) {
    let n = v.len();
    debug_assert_eq!(o0.len(), n);
    debug_assert_eq!(o1.len(), n);
    debug_assert_eq!(o2.len(), n);
    debug_assert_eq!(o3.len(), n);
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime detection verified AVX2+FMA and lengths match `v.len()`.
        unsafe {
            axpy4_f32_avx2(o0, o1, o2, o3, v, w0, w1, w2, w3);
        }
        return;
    }
    axpy_f32_scalar(o0, v, w0);
    axpy_f32_scalar(o1, v, w1);
    axpy_f32_scalar(o2, v, w2);
    axpy_f32_scalar(o3, v, w3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy4_f32_avx2(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    v: &[f32],
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
) {
    use std::arch::x86_64::*;

    let n = v.len();
    let vp = v.as_ptr();
    let p0 = o0.as_mut_ptr();
    let p1 = o1.as_mut_ptr();
    let p2 = o2.as_mut_ptr();
    let p3 = o3.as_mut_ptr();
    let vw0 = _mm256_set1_ps(w0);
    let vw1 = _mm256_set1_ps(w1);
    let vw2 = _mm256_set1_ps(w2);
    let vw3 = _mm256_set1_ps(w3);

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let vv0 = _mm256_loadu_ps(vp.add(i));
            let vv1 = _mm256_loadu_ps(vp.add(i + 8));
            _mm256_storeu_ps(
                p0.add(i),
                _mm256_fmadd_ps(vw0, vv0, _mm256_loadu_ps(p0.add(i))),
            );
            _mm256_storeu_ps(
                p0.add(i + 8),
                _mm256_fmadd_ps(vw0, vv1, _mm256_loadu_ps(p0.add(i + 8))),
            );
            _mm256_storeu_ps(
                p1.add(i),
                _mm256_fmadd_ps(vw1, vv0, _mm256_loadu_ps(p1.add(i))),
            );
            _mm256_storeu_ps(
                p1.add(i + 8),
                _mm256_fmadd_ps(vw1, vv1, _mm256_loadu_ps(p1.add(i + 8))),
            );
            _mm256_storeu_ps(
                p2.add(i),
                _mm256_fmadd_ps(vw2, vv0, _mm256_loadu_ps(p2.add(i))),
            );
            _mm256_storeu_ps(
                p2.add(i + 8),
                _mm256_fmadd_ps(vw2, vv1, _mm256_loadu_ps(p2.add(i + 8))),
            );
            _mm256_storeu_ps(
                p3.add(i),
                _mm256_fmadd_ps(vw3, vv0, _mm256_loadu_ps(p3.add(i))),
            );
            _mm256_storeu_ps(
                p3.add(i + 8),
                _mm256_fmadd_ps(vw3, vv1, _mm256_loadu_ps(p3.add(i + 8))),
            );
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let vv = _mm256_loadu_ps(vp.add(i));
            _mm256_storeu_ps(
                p0.add(i),
                _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(p0.add(i))),
            );
            _mm256_storeu_ps(
                p1.add(i),
                _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(p1.add(i))),
            );
            _mm256_storeu_ps(
                p2.add(i),
                _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(p2.add(i))),
            );
            _mm256_storeu_ps(
                p3.add(i),
                _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(p3.add(i))),
            );
        }
        i += 8;
    }
    while i < n {
        let vv = v[i];
        o0[i] += w0 * vv;
        o1[i] += w1 * vv;
        o2[i] += w2 * vv;
        o3[i] += w3 * vv;
        i += 1;
    }
}

/// Vectorized online-softmax tile update for FlashAttention:
/// computes `m_new = max(*m, max(scores))`, turns `scores[i]` into
/// `exp(scores[i] - m_new)`, updates `*l = *l * alpha + sum(scores)` and `*m = m_new`,
/// returning `Some(alpha)` (the rescale factor to apply to the prior output accumulator
/// when `*l_prev > 0`, or `1.0` when `*l_prev == 0`). Returns `None` if `m_new` is non-finite.
#[inline]
pub fn flash_online_softmax_tile_f32(scores: &mut [f32], m: &mut f32, l: &mut f32) -> Option<f32> {
    if scores.is_empty() {
        return Some(1.0);
    }
    let mut tile_max = f32::NEG_INFINITY;
    for &s in scores.iter() {
        if s.is_nan() {
            *m = f32::NAN;
            *l = f32::NAN;
            return None;
        }
        if s > tile_max {
            tile_max = s;
        }
    }
    let m_new = m.max(tile_max);
    if !m_new.is_finite() {
        if tile_max.is_nan() || (tile_max.is_infinite() && tile_max > 0.0) {
            *m = tile_max;
            *l = f32::NAN;
        }
        return None;
    }
    let alpha = if *l > 0.0 {
        let a = (*m - m_new).exp();
        *l *= a;
        a
    } else {
        1.0
    };

    #[cfg(target_arch = "x86_64")]
    let tile_sum = if has_avx2_fma() {
        // SAFETY: Runtime detection verified AVX2+FMA.
        unsafe { flash_exp_sum_avx2(scores, m_new) }
    } else {
        flash_exp_sum_scalar(scores, m_new)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let tile_sum = flash_exp_sum_scalar(scores, m_new);

    *l += tile_sum;
    *m = m_new;
    Some(alpha)
}

#[inline]
fn flash_exp_sum_scalar(scores: &mut [f32], m_new: f32) -> f32 {
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        let w = (*s - m_new).exp();
        *s = w;
        sum += w;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn flash_exp_sum_avx2(scores: &mut [f32], m_new: f32) -> f32 {
    use std::arch::x86_64::*;

    let n = scores.len();
    let ptr = scores.as_mut_ptr();
    let vm = _mm256_set1_ps(m_new);
    let mut vsum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vm));
            _mm256_storeu_ps(ptr.add(i), e);
            vsum = _mm256_add_ps(vsum, e);
        }
        i += 8;
    }
    // SAFETY: AVX2 active.
    let mut sum = unsafe { hsum256_ps(vsum) };
    while i < n {
        let w = (scores[i] - m_new).exp();
        scores[i] = w;
        sum += w;
        i += 1;
    }
    sum
}

/// Computes `dst[i] = src[i] - log(sum_j exp(src[j]))` using AVX2+FMA `exp256_ps`
/// when available and finite, falling back cleanly for empty or `-inf`/`NaN` rows.
pub fn log_softmax_into_f32(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && src.len() >= 16 {
        // SAFETY: Runtime detection verified AVX2+FMA and `src.len() == dst.len()`.
        if unsafe { log_softmax_into_avx2(src, dst) } {
            return;
        }
    }
    let m = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        dst.fill(f32::NAN);
        return;
    }
    let sum: f32 = src.iter().map(|&x| (x - m).exp()).sum();
    let lse = m + sum.ln();
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s - lse;
    }
}

/// In-place `row[i] -= log(sum_j exp(row[j]))` using AVX2+FMA when finite.
pub fn log_softmax_inplace_f32(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && row.len() >= 16 {
        // SAFETY: Runtime detection verified AVX2+FMA; `sp` and `dp` may alias
        // because pass 3 reads `sp[k]` and writes `dp[k]` elementwise in lockstep.
        if unsafe { log_softmax_inplace_avx2(row) } {
            return;
        }
    }
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        row.fill(f32::NAN);
        return;
    }
    let sum: f32 = row.iter().map(|&x| (x - m).exp()).sum();
    let lse = m + sum.ln();
    for v in row.iter_mut() {
        *v -= lse;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_softmax_inplace_avx2(row: &mut [f32]) -> bool {
    use std::arch::x86_64::*;

    let n = row.len();
    let ptr = row.as_mut_ptr();

    let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmax1 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(ptr.add(i + 8)));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
        }
        i += 8;
    }
    // SAFETY: AVX2 active.
    let mut max_val = unsafe { hmax256_ps(_mm256_max_ps(vmax0, vmax1)) };
    while i < n {
        if row[i] > max_val {
            max_val = row[i];
        }
        i += 1;
    }
    if !max_val.is_finite() {
        return false;
    }

    let vmax = _mm256_set1_ps(max_val);
    let mut vsum0 = _mm256_setzero_ps();
    let mut vsum1 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 16 <= n {
        // SAFETY: `j + 16 <= n`.
        unsafe {
            let e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmax));
            let e1 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j + 8)), vmax));
            vsum0 = _mm256_add_ps(vsum0, e0);
            vsum1 = _mm256_add_ps(vsum1, e1);
        }
        j += 16;
    }
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n`.
        unsafe {
            let e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmax));
            vsum0 = _mm256_add_ps(vsum0, e0);
        }
        j += 8;
    }
    // SAFETY: AVX2 active.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(vsum0, vsum1)) };
    while j < n {
        sum += (row[j] - max_val).exp();
        j += 1;
    }
    let lse = max_val + sum.ln();
    let vlse = _mm256_set1_ps(lse);
    let mut k = 0usize;
    while k + 16 <= n {
        // SAFETY: `k + 16 <= n`.
        unsafe {
            _mm256_storeu_ps(ptr.add(k), _mm256_sub_ps(_mm256_loadu_ps(ptr.add(k)), vlse));
            _mm256_storeu_ps(
                ptr.add(k + 8),
                _mm256_sub_ps(_mm256_loadu_ps(ptr.add(k + 8)), vlse),
            );
        }
        k += 16;
    }
    while k + 8 <= n {
        // SAFETY: `k + 8 <= n`.
        unsafe {
            _mm256_storeu_ps(ptr.add(k), _mm256_sub_ps(_mm256_loadu_ps(ptr.add(k)), vlse));
        }
        k += 8;
    }
    while k < n {
        row[k] -= lse;
        k += 1;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_softmax_into_avx2(src: &[f32], dst: &mut [f32]) -> bool {
    use std::arch::x86_64::*;

    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();

    let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmax1 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(sp.add(i)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(sp.add(i + 8)));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(sp.add(i)));
        }
        i += 8;
    }
    // SAFETY: AVX2 active.
    let mut max_val = unsafe { hmax256_ps(_mm256_max_ps(vmax0, vmax1)) };
    while i < n {
        if src[i] > max_val {
            max_val = src[i];
        }
        i += 1;
    }
    if !max_val.is_finite() {
        return false;
    }

    let vmax = _mm256_set1_ps(max_val);
    let mut vsum0 = _mm256_setzero_ps();
    let mut vsum1 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 16 <= n {
        // SAFETY: `j + 16 <= n`.
        unsafe {
            let e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), vmax));
            let e1 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sp.add(j + 8)), vmax));
            vsum0 = _mm256_add_ps(vsum0, e0);
            vsum1 = _mm256_add_ps(vsum1, e1);
        }
        j += 16;
    }
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n`.
        unsafe {
            let e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), vmax));
            vsum0 = _mm256_add_ps(vsum0, e0);
        }
        j += 8;
    }
    // SAFETY: AVX2 active.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(vsum0, vsum1)) };
    while j < n {
        sum += (src[j] - max_val).exp();
        j += 1;
    }
    let lse = max_val + sum.ln();
    let vlse = _mm256_set1_ps(lse);
    let mut k = 0usize;
    while k + 16 <= n {
        // SAFETY: `k + 16 <= n`.
        unsafe {
            _mm256_storeu_ps(dp.add(k), _mm256_sub_ps(_mm256_loadu_ps(sp.add(k)), vlse));
            _mm256_storeu_ps(
                dp.add(k + 8),
                _mm256_sub_ps(_mm256_loadu_ps(sp.add(k + 8)), vlse),
            );
        }
        k += 16;
    }
    while k + 8 <= n {
        // SAFETY: `k + 8 <= n`.
        unsafe {
            _mm256_storeu_ps(dp.add(k), _mm256_sub_ps(_mm256_loadu_ps(sp.add(k)), vlse));
        }
        k += 8;
    }
    while k < n {
        dst[k] = src[k] - lse;
        k += 1;
    }
    true
}

/// Vectorized `dst[i] = exp(src[i])` using AVX2+FMA `exp256_ps`.
pub fn exp_slice_into_f32(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && src.len() >= 16 {
        // SAFETY: Runtime detection verified AVX2+FMA and `src.len() == dst.len()`.
        unsafe {
            exp_slice_into_avx2(src, dst);
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s.exp();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_slice_into_avx2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            _mm256_storeu_ps(dp.add(i), exp256_ps(_mm256_loadu_ps(sp.add(i))));
            _mm256_storeu_ps(dp.add(i + 8), exp256_ps(_mm256_loadu_ps(sp.add(i + 8))));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            _mm256_storeu_ps(dp.add(i), exp256_ps(_mm256_loadu_ps(sp.add(i))));
        }
        i += 8;
    }
    while i < n {
        dst[i] = src[i].exp();
        i += 1;
    }
}

/// Block size (`128 x 128`) for FP8 E4M3 block-scaled dot products and matvecs.
pub const FP8_E4M3_BLOCK_SIZE: usize = 128;

/// Computes a `[128, 128]` block-scaled FP8 E4M3 dot product:
/// `sum_{b} block_scales[b] * sum_{j in block b} FP8_E4M3_LUT[weights_fp8[j]] * act[j]`.
///
/// Uses a 256-entry `.rodata` FP8->F32 lookup table and AVX2+FMA when available,
/// with a portable scalar FMA fallback.
///
/// # Panics
///
/// Panics if `act.len() != weights_fp8.len()` or `block_scales.len() < act.len().div_ceil(128)`.
#[inline]
pub fn dot_fp8_e4m3_block128(act: &[f32], weights_fp8: &[u8], block_scales: &[f32]) -> f32 {
    assert_eq!(
        act.len(),
        weights_fp8.len(),
        "dot_fp8_e4m3_block128 length mismatch: {} vs {}",
        act.len(),
        weights_fp8.len()
    );
    if act.is_empty() {
        return 0.0;
    }
    let blocks = act.len().div_ceil(FP8_E4M3_BLOCK_SIZE);
    assert!(
        block_scales.len() >= blocks,
        "dot_fp8_e4m3_block128 scale length {} < required {blocks}",
        block_scales.len()
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: Runtime detection verified AVX2+FMA, `act.len() == weights_fp8.len()`,
        // and `block_scales.len() >= act.len().div_ceil(128)`.
        return unsafe { dot_fp8_e4m3_block128_avx2(act, weights_fp8, block_scales) };
    }
    dot_fp8_e4m3_block128_scalar(act, weights_fp8, block_scales)
}

#[inline]
pub(crate) fn dot_fp8_e4m3_block128_scalar(
    act: &[f32],
    weights_fp8: &[u8],
    block_scales: &[f32],
) -> f32 {
    let lut = &FP8_E4M3_LUT;
    let mut total = 0.0f32;
    for (b, (a_blk, w_blk)) in act
        .chunks(FP8_E4M3_BLOCK_SIZE)
        .zip(weights_fp8.chunks(FP8_E4M3_BLOCK_SIZE))
        .enumerate()
    {
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut i = 0usize;
        let n = a_blk.len();
        while i + 4 <= n {
            s0 = lut[w_blk[i] as usize].mul_add(a_blk[i], s0);
            s1 = lut[w_blk[i + 1] as usize].mul_add(a_blk[i + 1], s1);
            s2 = lut[w_blk[i + 2] as usize].mul_add(a_blk[i + 2], s2);
            s3 = lut[w_blk[i + 3] as usize].mul_add(a_blk[i + 3], s3);
            i += 4;
        }
        let mut block_sum = (s0 + s1) + (s2 + s3);
        while i < n {
            block_sum = lut[w_blk[i] as usize].mul_add(a_blk[i], block_sum);
            i += 1;
        }
        total = block_sum.mul_add(block_scales[b], total);
    }
    total
}

/// AVX2+FMA `[128, 128]` block-scaled FP8 E4M3 dot product using the 256-entry LUT.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `act.len() == weights_fp8.len()`,
/// and `block_scales.len() >= act.len().div_ceil(128)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_fp8_e4m3_block128_avx2(
    act: &[f32],
    weights_fp8: &[u8],
    block_scales: &[f32],
) -> f32 {
    use std::arch::x86_64::*;

    let lut = &FP8_E4M3_LUT;
    let n = act.len();
    let ap = act.as_ptr();
    let wp = weights_fp8.as_ptr();
    let mut total_vec = _mm256_setzero_ps();
    let mut total_tail = 0.0f32;

    let mut offset = 0usize;
    let mut block_idx = 0usize;
    while offset < n {
        let block_end = (offset + FP8_E4M3_BLOCK_SIZE).min(n);
        let scale = block_scales[block_idx];
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        let mut i = offset;
        while i + 16 <= block_end {
            // SAFETY: `i + 16 <= block_end <= n`, and each weight byte indexes `lut[0..256]`.
            unsafe {
                let w0 = _mm256_setr_ps(
                    *lut.get_unchecked(*wp.add(i) as usize),
                    *lut.get_unchecked(*wp.add(i + 1) as usize),
                    *lut.get_unchecked(*wp.add(i + 2) as usize),
                    *lut.get_unchecked(*wp.add(i + 3) as usize),
                    *lut.get_unchecked(*wp.add(i + 4) as usize),
                    *lut.get_unchecked(*wp.add(i + 5) as usize),
                    *lut.get_unchecked(*wp.add(i + 6) as usize),
                    *lut.get_unchecked(*wp.add(i + 7) as usize),
                );
                let w1 = _mm256_setr_ps(
                    *lut.get_unchecked(*wp.add(i + 8) as usize),
                    *lut.get_unchecked(*wp.add(i + 9) as usize),
                    *lut.get_unchecked(*wp.add(i + 10) as usize),
                    *lut.get_unchecked(*wp.add(i + 11) as usize),
                    *lut.get_unchecked(*wp.add(i + 12) as usize),
                    *lut.get_unchecked(*wp.add(i + 13) as usize),
                    *lut.get_unchecked(*wp.add(i + 14) as usize),
                    *lut.get_unchecked(*wp.add(i + 15) as usize),
                );
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(ap.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(ap.add(i + 8)), acc1);
            }
            i += 16;
        }
        while i + 8 <= block_end {
            // SAFETY: `i + 8 <= block_end <= n`.
            unsafe {
                let w0 = _mm256_setr_ps(
                    *lut.get_unchecked(*wp.add(i) as usize),
                    *lut.get_unchecked(*wp.add(i + 1) as usize),
                    *lut.get_unchecked(*wp.add(i + 2) as usize),
                    *lut.get_unchecked(*wp.add(i + 3) as usize),
                    *lut.get_unchecked(*wp.add(i + 4) as usize),
                    *lut.get_unchecked(*wp.add(i + 5) as usize),
                    *lut.get_unchecked(*wp.add(i + 6) as usize),
                    *lut.get_unchecked(*wp.add(i + 7) as usize),
                );
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(ap.add(i)), acc0);
            }
            i += 8;
        }

        let block_vec = _mm256_add_ps(acc0, acc1);
        total_vec = _mm256_fmadd_ps(block_vec, _mm256_set1_ps(scale), total_vec);

        let mut tail_sum = 0.0f32;
        while i < block_end {
            // SAFETY: `i < block_end <= n`.
            unsafe {
                tail_sum = (*lut.get_unchecked(*wp.add(i) as usize)).mul_add(*ap.add(i), tail_sum);
            }
            i += 1;
        }
        if tail_sum != 0.0 {
            total_tail = tail_sum.mul_add(scale, total_tail);
        }

        offset = block_end;
        block_idx += 1;
    }

    // SAFETY: AVX2 is active.
    unsafe { hsum256_ps(total_vec) + total_tail }
}

/// Computes `out = W * act` where `W` is `[n, k]` row-major FP8 E4M3 with
/// `[ceil(n/128), ceil(k/128)]` FP32 block scales (`weight_scale_inv`).
pub fn matvec_fp8_e4m3_block128_into(
    act: &[f32],
    weights_fp8: &[u8],
    weight_scale_inv: &[f32],
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if act.len() != k {
        return Err(format!(
            "matvec_fp8_e4m3_block128 activation length {} != k ({k})",
            act.len()
        ));
    }
    if out.len() != n {
        return Err(format!(
            "matvec_fp8_e4m3_block128 output length {} != n ({n})",
            out.len()
        ));
    }
    let expected_weights = n
        .checked_mul(k)
        .ok_or_else(|| "matvec_fp8_e4m3_block128 weight size overflow".to_string())?;
    if weights_fp8.len() != expected_weights {
        return Err(format!(
            "matvec_fp8_e4m3_block128 weights length {} != {expected_weights}",
            weights_fp8.len()
        ));
    }
    if n == 0 || k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let scale_rows = n.div_ceil(FP8_E4M3_BLOCK_SIZE);
    let scale_cols = k.div_ceil(FP8_E4M3_BLOCK_SIZE);
    let expected_scales = scale_rows
        .checked_mul(scale_cols)
        .ok_or_else(|| "matvec_fp8_e4m3_block128 scale size overflow".to_string())?;
    if weight_scale_inv.len() != expected_scales {
        return Err(format!(
            "matvec_fp8_e4m3_block128 scales length {} != {expected_scales}",
            weight_scale_inv.len()
        ));
    }

    let use_avx2 = has_avx2_fma();
    if !in_pool() && n >= 16 && n.saturating_mul(k) >= 32_768 {
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        parallel_for_range(n, 4, 0, |r_range| {
            // SAFETY: `r_range` partitions `0..n` into strictly disjoint output elements.
            let out_sub = unsafe {
                std::slice::from_raw_parts_mut(
                    out_ptr.get().add(r_range.start),
                    r_range.end - r_range.start,
                )
            };
            for (local_r, dst) in out_sub.iter_mut().enumerate() {
                let row = r_range.start + local_r;
                let w_row = &weights_fp8[row * k..(row + 1) * k];
                let s_row_idx = row / FP8_E4M3_BLOCK_SIZE;
                let s_row = &weight_scale_inv[s_row_idx * scale_cols..(s_row_idx + 1) * scale_cols];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: Runtime detection verified AVX2+FMA and lengths match `k` / `scale_cols`.
                    *dst = unsafe { dot_fp8_e4m3_block128_avx2(act, w_row, s_row) };
                    continue;
                }
                *dst = dot_fp8_e4m3_block128_scalar(act, w_row, s_row);
            }
        });
        return Ok(());
    }

    for (row, dst) in out.iter_mut().enumerate() {
        let w_row = &weights_fp8[row * k..(row + 1) * k];
        let s_row_idx = row / FP8_E4M3_BLOCK_SIZE;
        let s_row = &weight_scale_inv[s_row_idx * scale_cols..(s_row_idx + 1) * scale_cols];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: Runtime detection verified AVX2+FMA and lengths match `k` / `scale_cols`.
            *dst = unsafe { dot_fp8_e4m3_block128_avx2(act, w_row, s_row) };
            continue;
        }
        *dst = dot_fp8_e4m3_block128_scalar(act, w_row, s_row);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn matvec_fp8_e4m3_block128_scalar(
    act: &[f32],
    weights_fp8: &[u8],
    weight_scale_inv: &[f32],
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    if n == 0 || k == 0 {
        out.fill(0.0);
        return;
    }
    let scale_cols = k.div_ceil(FP8_E4M3_BLOCK_SIZE);
    for (row, dst) in out.iter_mut().enumerate() {
        let w_row = &weights_fp8[row * k..(row + 1) * k];
        let s_row_idx = row / FP8_E4M3_BLOCK_SIZE;
        let s_row = &weight_scale_inv[s_row_idx * scale_cols..(s_row_idx + 1) * scale_cols];
        *dst = dot_fp8_e4m3_block128_scalar(act, w_row, s_row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "idx={i}: got {a} vs want {b}"
            );
        }
    }

    #[test]
    fn rms_norm_simd_matches_scalar_across_ragged_widths() {
        for width in [1usize, 3, 7, 8, 15, 16, 33, 127, 256] {
            let rows = 5;
            let x: Vec<f32> = (0..rows * width)
                .map(|i| ((i * 19 % 41) as f32) * 0.1 - 2.0)
                .collect();
            let w: Vec<f32> = (0..width).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
            let mut out_simd = vec![0.0f32; rows * width];
            let mut out_scalar = vec![0.0f32; rows * width];

            rms_norm_rows_into(&x, &w, width, 1e-5, &mut out_simd).unwrap();
            rms_norm_rows_scalar(&x, &w, width, 1e-5, &mut out_scalar);

            assert_close(&out_simd, &out_scalar, 1e-5);
        }
    }

    #[test]
    fn rms_norm_parallel_path_matches_scalar() {
        let rows = 64;
        let width = 768;
        let x: Vec<f32> = (0..rows * width)
            .map(|i| ((i * 23 % 59) as f32) * 0.05 - 1.4)
            .collect();
        let w: Vec<f32> = (0..width).map(|i| 0.75 + (i % 13) as f32 * 0.03).collect();
        let mut out_par = vec![0.0f32; rows * width];
        let mut out_scalar = vec![0.0f32; rows * width];

        rms_norm_rows_into(&x, &w, width, 1e-5, &mut out_par).unwrap();
        rms_norm_rows_scalar(&x, &w, width, 1e-5, &mut out_scalar);

        assert_close(&out_par, &out_scalar, 1e-5);
    }

    #[test]
    fn rms_norm_rejects_mismatched_inputs() {
        let mut out = vec![0.0f32; 4];
        assert!(rms_norm_rows_into(&[1.0; 4], &[1.0; 3], 4, 1e-5, &mut out).is_err());
        assert!(rms_norm_rows_into(&[1.0; 5], &[1.0; 4], 4, 1e-5, &mut [0.0; 5]).is_err());
        assert!(rms_norm_rows_into(&[1.0; 4], &[], 0, 1e-5, &mut out).is_err());
    }

    #[test]
    fn dot_f32_simd_matches_scalar_across_lengths() {
        for n in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 128, 259, 1024] {
            let a: Vec<f32> = (0..n)
                .map(|i| ((i * 17 % 43) as f32) * 0.05 - 1.0)
                .collect();
            let b: Vec<f32> = (0..n)
                .map(|i| ((i * 29 % 37) as f32) * 0.05 - 0.9)
                .collect();
            let got = dot_f32(&a, &b);
            let want = dot_f32_scalar(&a, &b);
            assert!(
                (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "n={n}: got {got} vs want {want}"
            );
        }
    }

    #[test]
    fn axpy_f32_simd_matches_scalar_across_lengths() {
        for n in [0usize, 1, 7, 8, 15, 31, 32, 33, 65, 257] {
            let src: Vec<f32> = (0..n).map(|i| ((i * 11 % 31) as f32) * 0.1 - 1.5).collect();
            let mut dst_simd: Vec<f32> = (0..n).map(|i| (i % 19) as f32 * 0.25 - 2.0).collect();
            let mut dst_scalar = dst_simd.clone();
            axpy_f32(&mut dst_simd, &src, -0.375);
            axpy_f32_scalar(&mut dst_scalar, &src, -0.375);
            assert_close(&dst_simd, &dst_scalar, 1e-5);
        }
    }

    #[test]
    fn scale_inplace_f32_simd_matches_scalar() {
        for n in [0usize, 1, 7, 8, 16, 31, 32, 37, 130] {
            let mut simd: Vec<f32> = (0..n).map(|i| ((i * 13 % 29) as f32) * 0.2 - 2.5).collect();
            let mut scalar = simd.clone();
            scale_inplace_f32(&mut simd, 0.125);
            scale_inplace_f32_scalar(&mut scalar, 0.125);
            assert_close(&simd, &scalar, 1e-6);
        }
    }

    #[test]
    fn add_bias_rows_inplace_simd_matches_scalar() {
        for (rows, width) in [(1, 1), (3, 7), (5, 33), (8, 128), (48, 1536)] {
            let mut simd: Vec<f32> = (0..rows * width)
                .map(|i| ((i * 7 % 41) as f32) * 0.1 - 2.0)
                .collect();
            let mut scalar = simd.clone();
            let bias: Vec<f32> = (0..width)
                .map(|j| ((j * 13 % 23) as f32) * 0.05 - 0.5)
                .collect();
            add_bias_rows_inplace_f32(&mut simd, &bias, width);
            add_bias_rows_inplace_scalar(&mut scalar, &bias, width);
            assert_close(&simd, &scalar, 1e-6);
        }
    }

    #[test]
    fn softmax_inplace_simd_matches_scalar_including_masked_values() {
        for n in [1usize, 3, 7, 8, 15, 16, 17, 33, 64, 129, 512] {
            let mut simd: Vec<f32> = (0..n)
                .map(|i| {
                    if i % 11 == 0 && n > 1 {
                        f32::NEG_INFINITY
                    } else if i % 7 == 0 {
                        -200.0
                    } else {
                        ((i * 19 % 53) as f32) * 0.2 - 5.0
                    }
                })
                .collect();
            let mut scalar = simd.clone();
            softmax_inplace_f32(&mut simd);
            softmax_inplace_f32_scalar(&mut scalar);
            assert_close(&simd, &scalar, 1e-5);
            let sum: f32 = simd.iter().sum();
            assert!((sum - 1.0).abs() <= 1e-5, "n={n}: sum={sum}");
        }
    }

    #[test]
    fn swiglu_rows_simd_matches_scalar_including_extremes_and_parallel() {
        for (rows, inter) in [(1, 1), (3, 7), (4, 15), (5, 16), (6, 33), (32, 1024)] {
            let gate_up: Vec<f32> = (0..rows * 2 * inter)
                .map(|i| {
                    if i % 97 == 0 {
                        -120.0
                    } else if i % 89 == 0 {
                        95.0
                    } else {
                        ((i * 17 % 61) as f32) * 0.15 - 4.5
                    }
                })
                .collect();
            let mut out_simd = vec![0.0f32; rows * inter];
            let mut out_scalar = vec![0.0f32; rows * inter];
            swiglu_rows_into(&gate_up, inter, &mut out_simd);
            swiglu_rows_scalar(&gate_up, inter, &mut out_scalar);
            assert_close(&out_simd, &out_scalar, 1e-5);
        }
    }

    #[test]
    fn rope_trailing_inplace_simd_matches_scalar_for_neox_interleaved_and_conjugate() {
        let max_pos = 128usize;
        for &(rows, heads, head_dim, rope_dim) in &[
            (2usize, 3usize, 16usize, 8usize),
            (3, 4, 24, 14),
            (4, 2, 64, 32),
            (5, 3, 96, 64),
            (24, 16, 128, 64), // triggers parallel path
        ] {
            let half = rope_dim / 2;
            let mut cache = vec![0.0f32; max_pos * rope_dim];
            for pos in 0..max_pos {
                for i in 0..half {
                    let freq = 1.0f32 / 10000.0f32.powf((2 * i) as f32 / rope_dim as f32);
                    let angle = pos as f32 * freq;
                    cache[pos * rope_dim + i] = angle.cos();
                    cache[pos * rope_dim + half + i] = angle.sin();
                }
            }
            let positions: Vec<usize> = (0..rows).map(|r| (r * 5 + 3) % max_pos).collect();
            let base_data: Vec<f32> = (0..rows * heads * head_dim)
                .map(|i| ((i * 23 % 71) as f32) * 0.05 - 1.7)
                .collect();

            for is_neox in [true, false] {
                for conjugate in [false, true] {
                    let mut simd = base_data.clone();
                    let mut scalar = base_data.clone();
                    rope_trailing_inplace_f32(
                        &mut simd, &positions, &cache, heads, head_dim, rope_dim, is_neox,
                        conjugate,
                    );
                    rope_trailing_inplace_scalar(
                        &mut scalar,
                        &positions,
                        &cache,
                        heads,
                        head_dim,
                        rope_dim,
                        is_neox,
                        conjugate,
                    );
                    assert_close(&simd, &scalar, 1e-5);

                    // Non-rope leading channels must remain untouched.
                    let offset = head_dim - rope_dim;
                    for r in 0..rows {
                        for h in 0..heads {
                            let start = (r * heads + h) * head_dim;
                            assert_eq!(
                                &simd[start..start + offset],
                                &base_data[start..start + offset]
                            );
                        }
                    }

                    // Applying conjugate after forward must round-trip to original.
                    if !conjugate {
                        let mut roundtrip = simd.clone();
                        rope_trailing_inplace_f32(
                            &mut roundtrip,
                            &positions,
                            &cache,
                            heads,
                            head_dim,
                            rope_dim,
                            is_neox,
                            true,
                        );
                        assert_close(&roundtrip, &base_data, 1e-4);
                    }
                }
            }
        }
    }

    fn finite_fp8_byte(seed: usize) -> u8 {
        // Avoid FP8 E4M3 NaN encodings (0x7F and 0xFF).
        let b = (seed & 0xFF) as u8;
        if (b & 0x7F) == 0x7F {
            b ^ 0x01
        } else {
            b
        }
    }

    #[test]
    fn dot_fp8_e4m3_block128_simd_matches_scalar_and_reference() {
        for n in [0usize, 1, 7, 8, 15, 16, 31, 127, 128, 129, 256, 513, 2048] {
            let act: Vec<f32> = (0..n)
                .map(|i| ((i * 19 % 47) as f32) * 0.05 - 1.1)
                .collect();
            let weights: Vec<u8> = (0..n).map(|i| finite_fp8_byte(i * 37 + 5)).collect();
            let num_blocks = n.div_ceil(FP8_E4M3_BLOCK_SIZE);
            let scales: Vec<f32> = (0..num_blocks)
                .map(|b| 0.25 + (b as f32) * 0.125)
                .collect();

            let got = dot_fp8_e4m3_block128(&act, &weights, &scales);
            let want = dot_fp8_e4m3_block128_scalar(&act, &weights, &scales);
            assert!(
                (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "n={n}: got {got} vs want {want}"
            );

            let ref_f32: f32 = act
                .iter()
                .zip(weights.iter())
                .enumerate()
                .map(|(i, (&a, &w))| a * FP8_E4M3_LUT[w as usize] * scales[i / 128])
                .sum();
            assert!(
                (got - ref_f32).abs() <= 1e-3 * (1.0 + ref_f32.abs()),
                "n={n}: got {got} vs ref_f32 {ref_f32}"
            );
        }
    }

    #[test]
    fn matvec_fp8_e4m3_block128_simd_matches_scalar_and_validates_shapes() {
        for &(n, k) in &[
            (0usize, 128usize),
            (1, 1),
            (3, 130),
            (129, 257),
            (256, 512), // triggers parallel path
        ] {
            let act: Vec<f32> = (0..k)
                .map(|i| ((i * 13 % 41) as f32) * 0.04 - 0.8)
                .collect();
            let weights: Vec<u8> = (0..n * k).map(|i| finite_fp8_byte(i * 29 + 11)).collect();
            let scale_rows = n.div_ceil(FP8_E4M3_BLOCK_SIZE);
            let scale_cols = k.div_ceil(FP8_E4M3_BLOCK_SIZE);
            let scales: Vec<f32> = (0..scale_rows * scale_cols)
                .map(|i| 0.5 + ((i % 9) as f32) * 0.1)
                .collect();

            let mut out_simd = vec![0.0f32; n];
            let mut out_scalar = vec![0.0f32; n];
            matvec_fp8_e4m3_block128_into(&act, &weights, &scales, n, k, &mut out_simd).unwrap();
            matvec_fp8_e4m3_block128_scalar(&act, &weights, &scales, n, k, &mut out_scalar);
            assert_close(&out_simd, &out_scalar, 1e-4);
        }

        let mut out = vec![0.0f32; 2];
        assert!(matvec_fp8_e4m3_block128_into(&[1.0; 3], &[0; 8], &[1.0], 2, 4, &mut out).is_err());
        assert!(matvec_fp8_e4m3_block128_into(&[1.0; 4], &[0; 7], &[1.0], 2, 4, &mut out).is_err());
        assert!(
            matvec_fp8_e4m3_block128_into(&[1.0; 4], &[0; 8], &[1.0, 1.0], 2, 4, &mut out).is_err()
        );
    }
}
