//! Ported from C++: `include/cutlass/gemm/device/gemm.h`,
//! `include/cutlass/gemm/kernel/gemm_universal.hpp`,
//! `include/cutlass/epilogue/threadblock/*` (`NVIDIA/cutlass`).
//!
//! A CUTLASS-structured `D = alpha * (A @ B^T) + beta * C` (and `A @ B`) for
//! the crate's `f32` reference math. Everything the GPU gets from hardware is
//! replaced by an equivalent CPU mechanism:
//!
//! | CUTLASS mechanism | CPU mechanism here |
//! | --- | --- |
//! | threadblock tile in shared memory | L1-resident packed `6x16` panels in TLS scratch |
//! | warp/instruction tiling | AVX2+FMA `6x16` micro-kernel (`12` YMM accumulators) + scalar fallback |
//! | Stream-K / split-K | [`StreamKScheduler`] work units + single-pass partial reduction |
//! | predicated global iterators | [`TileScheduler::tile_extent`] edge masking |
//! | epilogue linear combination + fused activation | [`Epilogue`] |
//! | persistent threadblocks | [`crate::perf::pool`] persistent worker pool |
//!
//! [`gemm_nt_into`] and [`gemm_nn_into`] are zero-allocation entry points;
//! [`gemm_nt`] and [`gemm_nn`] preserve backward compatibility; and
//! [`gemm_nt_naive`] is the unblocked baseline used by `examples/cutlass_perf.rs`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::perf::pool::{in_pool, parallel_for, parallel_for_range, parallel_workers};
use crate::perf::swizzle::Swizzle;
use crate::perf::tiling::{StreamKScheduler, TileScheduler, TileShape, WorkUnit};

/// Fused epilogue: `D = relu(alpha * Acc + beta * C + bias)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Epilogue<'a> {
    /// Multiplicative scale applied to the matrix product (`alpha * Acc`).
    pub alpha: f32,
    /// Multiplicative scale applied to the residual matrix (`beta * C`).
    pub beta: f32,
    /// Per-column bias (`[N]`), applied before the activation.
    pub bias: Option<&'a [f32]>,
    /// Whether to clamp negative outputs to `0.0` after bias addition.
    pub relu: bool,
}

impl Default for Epilogue<'_> {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 0.0,
            bias: None,
            relu: false,
        }
    }
}

impl<'a> Epilogue<'a> {
    /// Creates an epilogue with `alpha = 1.0`, `beta`, no bias, and no ReLU.
    pub fn with_beta(beta: f32) -> Self {
        Self {
            beta,
            ..Default::default()
        }
    }

    /// Evaluates `relu(alpha * acc + beta * c + bias)` for one output element.
    #[inline]
    pub fn apply(&self, acc: f32, c: f32, bias: f32) -> f32 {
        let mut v = self.alpha * acc + self.beta * c + bias;
        if self.relu && v < 0.0 {
            v = 0.0;
        }
        v
    }

    #[inline]
    fn is_identity(&self) -> bool {
        self.alpha == 1.0 && self.beta == 0.0 && self.bias.is_none() && !self.relu
    }
}

/// Mainloop configuration (`cutlass::gemm::GemmUniversal` parameters).
#[derive(Clone, Copy, Debug)]
pub struct GemmConfig {
    /// Threadblock / warp / instruction tile hierarchy and pipeline depth.
    pub tile: TileShape,
    /// Worker threads (threadblocks). `0` = `available_parallelism()`.
    pub num_threads: usize,
    /// Force split-K factor; `0` = derive from the tile/worker ratio.
    pub splits: usize,
    /// Swizzle applied to GPU-style shared-memory layouts (ignored by the
    /// contiguous CPU packed kernels for SIMD efficiency).
    pub swizzle: Swizzle,
}

impl Default for GemmConfig {
    fn default() -> Self {
        Self {
            tile: TileShape::l1_resident(),
            num_threads: 0,
            splits: 0,
            swizzle: Swizzle::b64(),
        }
    }
}

impl GemmConfig {
    /// Resolves `num_threads` (`0` expands to `std::thread::available_parallelism()`).
    pub fn resolved_threads(&self) -> usize {
        if self.num_threads > 0 {
            self.num_threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        }
    }
}

/// Shape / decomposition report for one GEMM invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmStats {
    /// Output rows `M`.
    pub m: usize,
    /// Output columns `N`.
    pub n: usize,
    /// Inner contraction dimension `K`.
    pub k: usize,
    /// Number of output tiles in the `(M, N)` grid.
    pub tiles: usize,
    /// Split-K factor used.
    pub splits: usize,
    /// Number of `BK`-sized K-iterations per tile.
    pub k_iters: usize,
    /// Configured pipeline stage count.
    pub stages: usize,
    /// Worker threads utilized for this call.
    pub threads: usize,
    /// Configured shared-memory equivalent footprint in bytes.
    pub shared_memory_bytes: usize,
}

impl GemmStats {
    /// How well the work divides across workers (`1.0` = perfectly balanced).
    pub fn load_balance(&self) -> f32 {
        let units = self.tiles * self.splits;
        if units == 0 {
            return 0.0;
        }
        let per = (units as f32 / self.threads as f32).ceil();
        if per <= 0.0 {
            return 1.0;
        }
        (units as f32 / (per * self.threads as f32)).min(1.0)
    }
}

/// Matrix operand layout along the right-hand side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RhsLayout {
    /// `B` is `[n, k]` row-major (`A @ B^T`).
    Nt,
    /// `B` is `[k, n]` row-major (`A @ B`).
    Nn,
}

/// Per-thread reusable scratch buffers for zero-allocation blocked GEMM.
#[derive(Default)]
struct GemmScratch {
    a_packed: Vec<f32>,
    b_packed: Vec<f32>,
    acc: Vec<f32>,
}

/// Per-thread reusable coordinator buffers for split-K GEMM work units and partials.
#[derive(Default)]
struct SplitKScratch {
    units: Vec<WorkUnit>,
    partials: Vec<f32>,
    tile_ranges: Vec<(usize, usize)>,
}

thread_local! {
    static GEMM_SCRATCH: RefCell<GemmScratch> = RefCell::new(GemmScratch::default());
    static SPLIT_K_SCRATCH: RefCell<SplitKScratch> = RefCell::new(SplitKScratch::default());
    static BLIS_B_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_gemm_scratch<R>(f: impl FnOnce(&mut GemmScratch) -> R) -> R {
    GEMM_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => f(&mut guard),
        Err(_) => {
            let mut fallback = GemmScratch::default();
            f(&mut fallback)
        }
    })
}

#[inline]
fn with_split_k_scratch<R>(f: impl FnOnce(&mut SplitKScratch) -> R) -> R {
    SPLIT_K_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => f(&mut guard),
        Err(_) => {
            let mut fallback = SplitKScratch::default();
            f(&mut fallback)
        }
    })
}

#[inline]
fn with_blis_b_scratch<R>(f: impl FnOnce(&mut Vec<f32>) -> R) -> R {
    BLIS_B_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => f(&mut guard),
        Err(_) => {
            let mut fallback = Vec::new();
            f(&mut fallback)
        }
    })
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

/// Raw mutable pointer wrapper so pool workers can share disjoint regions of
/// output/partial buffers without `Send`/`Sync` friction.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: Every worker accesses strictly disjoint element ranges of `SendMutPtr`
// assigned by atomic work indices or partitioned column ranges.
unsafe impl Send for SendMutPtr {}
// SAFETY: Disjoint regions are never aliased across threads.
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Zero-allocation decode/GEMV micro-kernel for small GEMMs (`D = A @ B^T (+ C)`).
///
/// Uses AVX2+FMA `m x 4`-row dot products (and parallelizes across `n` via the
/// persistent pool for large GEMV shapes such as `1x512x2048`), with a portable
/// 8-wide scalar fallback.
///
/// `a` is `[m,k]`, `b` is `[n,k]`, `d` is `[m,n]`, `c` is optional `[m,n]`.
#[inline]
pub fn gemm_nt_micro(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) {
    let mk = m.checked_mul(k).expect("micro: m*k overflow");
    let nk = n.checked_mul(k).expect("micro: n*k overflow");
    let mn = m.checked_mul(n).expect("micro: m*n overflow");
    assert_eq!(a.len(), mk, "micro: A shape mismatch");
    assert_eq!(b.len(), nk, "micro: B shape mismatch");
    assert_eq!(d.len(), mn, "micro: D shape mismatch");
    if let Some(cv) = c {
        assert_eq!(cv.len(), mn, "micro: C shape mismatch");
    }
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        match c {
            Some(cv) => d.copy_from_slice(cv),
            None => d.fill(0.0),
        }
        return;
    }
    gemm_nt_micro_epilogue_impl(a, b, d, c, m, k, n, Epilogue::default(), true);
}

#[allow(clippy::too_many_arguments)]
fn gemm_nt_micro_epilogue_impl(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue<'_>,
    add_c_raw: bool,
) -> usize {
    let use_avx2 = has_avx2_fma();
    let work = m.saturating_mul(n).saturating_mul(k);
    let parallelize =
        !in_pool() && ((n >= 64 && k >= 512 && work >= 65_536) || (n >= 256 && work >= 262_144));
    let d_ptr = SendMutPtr(d.as_mut_ptr());

    let run_range = |j_range: std::ops::Range<usize>| {
        // SAFETY: `j_range` partitions `0..n` into disjoint column ranges, and
        // `m * n == d.len()`. Each worker only writes `d[i * n + j_range]`.
        let d_raw = d_ptr.get();
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `has_avx2_fma()` confirmed AVX2 and FMA support; all slice
            // bounds and disjointness of `j_range` were validated by caller.
            unsafe {
                gemm_nt_micro_range_avx2(
                    a,
                    b,
                    d_raw,
                    c,
                    m,
                    k,
                    n,
                    j_range.start,
                    j_range.end,
                    &epilogue,
                    add_c_raw,
                );
            }
            return;
        }
        // SAFETY: `j_range` is within `0..n` and disjoint from all other workers.
        unsafe {
            gemm_nt_micro_range_scalar(
                a,
                b,
                d_raw,
                c,
                m,
                k,
                n,
                j_range.start,
                j_range.end,
                &epilogue,
                add_c_raw,
            );
        }
    };

    if parallelize {
        let grain = if n >= 256 { 64 } else { 16 };
        parallel_for_range(n, grain, 0, run_range);
        crate::perf::pool::pool_threads().min(n.div_ceil(grain))
    } else {
        run_range(0..n);
        1
    }
}

/// Writes one output element in `gemm_nt_micro` with optional residual/epilogue fusion.
///
/// # Safety
///
/// Caller must ensure `d_raw` points to a valid `[m, n]` buffer with `idx < m * n`,
/// `d_raw.add(idx)` is exclusively owned by this thread, `c` (if `Some` and read)
/// has length `> idx`, and `epi.bias` (if `Some`) has length `> col`.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_nt_micro_elem(
    d_raw: *mut f32,
    c: Option<&[f32]>,
    idx: usize,
    col: usize,
    acc: f32,
    epi: &Epilogue<'_>,
    add_c_raw: bool,
) {
    let val = if add_c_raw {
        match c {
            Some(cv) => acc + cv[idx],
            None => acc,
        }
    } else if epi.is_identity() {
        acc
    } else {
        let cv = if epi.beta != 0.0 {
            c.map(|s| s[idx]).unwrap_or(0.0)
        } else {
            0.0
        };
        let bias = epi.bias.map(|b| b[col]).unwrap_or(0.0);
        epi.apply(acc, cv, bias)
    };
    // SAFETY: `idx < m * n == d.len()`, and `col` belongs exclusively to this
    // thread's disjoint `j_range`.
    unsafe {
        *d_raw.add(idx) = val;
    }
}

/// Scalar `gemm_nt_micro` kernel over columns `j_start..j_end`.
///
/// # Safety
///
/// Caller must ensure `a.len() >= m * k`, `b.len() >= n * k`, `j_start <= j_end <= n`,
/// `d_raw` points to an `[m, n]` buffer whose columns `j_start..j_end` across all `m`
/// rows are exclusively owned by this thread, `c` (if `Some`) has length `>= m * n`,
/// and `epi.bias` (if `Some`) has length `>= j_end`.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_micro_range_scalar(
    a: &[f32],
    b: &[f32],
    d_raw: *mut f32,
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    j_start: usize,
    j_end: usize,
    epi: &Epilogue<'_>,
    add_c_raw: bool,
) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in j_start..j_end {
            let b_row = &b[j * k..(j + 1) * k];
            let (mut acc0, mut acc1, mut acc2, mut acc3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut acc4, mut acc5, mut acc6, mut acc7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut p = 0usize;
            while p + 8 <= k {
                acc0 += a_row[p] * b_row[p];
                acc1 += a_row[p + 1] * b_row[p + 1];
                acc2 += a_row[p + 2] * b_row[p + 2];
                acc3 += a_row[p + 3] * b_row[p + 3];
                acc4 += a_row[p + 4] * b_row[p + 4];
                acc5 += a_row[p + 5] * b_row[p + 5];
                acc6 += a_row[p + 6] * b_row[p + 6];
                acc7 += a_row[p + 7] * b_row[p + 7];
                p += 8;
            }
            let mut acc = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
            while p < k {
                acc += a_row[p] * b_row[p];
                p += 1;
            }
            // SAFETY: `i * n + j` is unique to `(i, j)` in `j_start..j_end`.
            unsafe {
                write_nt_micro_elem(d_raw, c, i * n + j, j, acc, epi, add_c_raw);
            }
        }
    }
}

/// Horizontal sum of 8 packed floats in a `__m256`.
///
/// # Safety
///
/// Caller must ensure AVX2 support on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Horizontal sum of 4 `__m256` accumulators into a single `__m128` `[sum0, sum1, sum2, sum3]`.
///
/// # Safety
///
/// Caller must ensure AVX2 support on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_4_ps(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let h01 = _mm256_hadd_ps(v0, v1);
    let h23 = _mm256_hadd_ps(v2, v3);
    let h0123 = _mm256_hadd_ps(h01, h23);
    _mm_add_ps(
        _mm256_castps256_ps128(h0123),
        _mm256_extractf128_ps(h0123, 1),
    )
}

/// Applies vectorized 4-wide SSE/FMA epilogue and stores 4 contiguous outputs at
/// `d_raw[row_base + col .. +4]`.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `row_base + col + 4 <= m * n`,
/// `d_raw.add(row_base + col)` has 4 uniquely owned writable floats, `c` (if read)
/// has length `>= row_base + col + 4`, and `epi.bias` (if `Some`) has length `>= col + 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn store_nt_micro_vec4_avx2(
    d_raw: *mut f32,
    c: Option<&[f32]>,
    row_base: usize,
    col: usize,
    mut v: std::arch::x86_64::__m128,
    epi: &Epilogue<'_>,
    add_c_raw: bool,
) {
    use std::arch::x86_64::*;

    // SAFETY: Caller guarantees 4 in-bounds elements at `row_base + col` and `col`.
    unsafe {
        if add_c_raw {
            if let Some(cv) = c {
                v = _mm_add_ps(v, _mm_loadu_ps(cv.as_ptr().add(row_base + col)));
            }
        } else if !epi.is_identity() {
            if epi.alpha != 1.0 {
                v = _mm_mul_ps(v, _mm_set1_ps(epi.alpha));
            }
            if epi.beta != 0.0 {
                if let Some(cv) = c {
                    let vc = _mm_loadu_ps(cv.as_ptr().add(row_base + col));
                    v = _mm_fmadd_ps(_mm_set1_ps(epi.beta), vc, v);
                }
            }
            if let Some(bias) = epi.bias {
                v = _mm_add_ps(v, _mm_loadu_ps(bias.as_ptr().add(col)));
            }
            if epi.relu {
                v = _mm_max_ps(v, _mm_setzero_ps());
            }
        }
        _mm_storeu_ps(d_raw.add(row_base + col), v);
    }
}

/// Applies vectorized 8-wide AVX2+FMA epilogue to `v` and stores at `d_ptr`.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `d_ptr` has 8 writable floats,
/// `c_ptr` (if `Some`) has 8 readable floats, and `bias_ptr` (if `Some`) has 8 readable floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn store_epilogue_vec8_avx2(
    d_ptr: *mut f32,
    c_ptr: Option<*const f32>,
    bias_ptr: Option<*const f32>,
    mut v: std::arch::x86_64::__m256,
    epi: &Epilogue<'_>,
) {
    use std::arch::x86_64::*;

    // SAFETY: Caller guarantees 8-float bounds on all provided pointers.
    unsafe {
        if !epi.is_identity() {
            if epi.alpha != 1.0 {
                v = _mm256_mul_ps(v, _mm256_set1_ps(epi.alpha));
            }
            if epi.beta != 0.0 {
                if let Some(cp) = c_ptr {
                    v = _mm256_fmadd_ps(_mm256_set1_ps(epi.beta), _mm256_loadu_ps(cp), v);
                }
            }
            if let Some(bp) = bias_ptr {
                v = _mm256_add_ps(v, _mm256_loadu_ps(bp));
            }
            if epi.relu {
                v = _mm256_max_ps(v, _mm256_setzero_ps());
            }
        }
        _mm256_storeu_ps(d_ptr, v);
    }
}

/// 4× K-unrolled AVX2+FMA single-row GEMV (`1 x k @ [j_start..j_end, k]^T`),
/// sweeping 4 output columns simultaneously per K-pass and reusing the single `A`
/// vector in registers with vectorized 4-wide epilogue.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `a_row.len() == k`,
/// `b.len() == n * k`, `j_start <= j_end <= n`, and `d_raw[row_idx * n + j_start..j_end]`
/// is uniquely owned by this thread.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_micro_row1_avx2(
    a_row: &[f32],
    b: &[f32],
    d_raw: *mut f32,
    c: Option<&[f32]>,
    row_idx: usize,
    k: usize,
    n: usize,
    j_start: usize,
    j_end: usize,
    epi: &Epilogue<'_>,
    add_c_raw: bool,
) {
    use std::arch::x86_64::*;

    let a_ptr = a_row.as_ptr();
    let b_base = b.as_ptr();
    let row_base = row_idx * n;
    let mut j = j_start;

    while j + 4 <= j_end {
        // SAFETY: `j + 3 < n` and `b.len() == n * k`.
        let (bp0, bp1, bp2, bp3) = unsafe {
            (
                b_base.add(j * k),
                b_base.add((j + 1) * k),
                b_base.add((j + 2) * k),
                b_base.add((j + 3) * k),
            )
        };
        let mut c0a = _mm256_setzero_ps();
        let mut c0b = _mm256_setzero_ps();
        let mut c1a = _mm256_setzero_ps();
        let mut c1b = _mm256_setzero_ps();
        let mut c2a = _mm256_setzero_ps();
        let mut c2b = _mm256_setzero_ps();
        let mut c3a = _mm256_setzero_ps();
        let mut c3b = _mm256_setzero_ps();

        let mut p = 0usize;
        // 4x K-unrolled (32 floats/iter) reusing A across 4 B rows with L1 prefetch.
        while p + 32 <= k {
            // SAFETY: `p + 32 <= k` keeps all four 8-float chunks in bounds.
            unsafe {
                _mm_prefetch(bp0.add(p + 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(bp1.add(p + 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(bp2.add(p + 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(bp3.add(p + 64) as *const i8, _MM_HINT_T0);

                let va0 = _mm256_loadu_ps(a_ptr.add(p));
                let va1 = _mm256_loadu_ps(a_ptr.add(p + 8));
                c0a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp0.add(p)), c0a);
                c0b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp0.add(p + 8)), c0b);
                c1a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp1.add(p)), c1a);
                c1b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp1.add(p + 8)), c1b);
                c2a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp2.add(p)), c2a);
                c2b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp2.add(p + 8)), c2b);
                c3a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp3.add(p)), c3a);
                c3b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp3.add(p + 8)), c3b);

                let va2 = _mm256_loadu_ps(a_ptr.add(p + 16));
                let va3 = _mm256_loadu_ps(a_ptr.add(p + 24));
                c0a = _mm256_fmadd_ps(va2, _mm256_loadu_ps(bp0.add(p + 16)), c0a);
                c0b = _mm256_fmadd_ps(va3, _mm256_loadu_ps(bp0.add(p + 24)), c0b);
                c1a = _mm256_fmadd_ps(va2, _mm256_loadu_ps(bp1.add(p + 16)), c1a);
                c1b = _mm256_fmadd_ps(va3, _mm256_loadu_ps(bp1.add(p + 24)), c1b);
                c2a = _mm256_fmadd_ps(va2, _mm256_loadu_ps(bp2.add(p + 16)), c2a);
                c2b = _mm256_fmadd_ps(va3, _mm256_loadu_ps(bp2.add(p + 24)), c2b);
                c3a = _mm256_fmadd_ps(va2, _mm256_loadu_ps(bp3.add(p + 16)), c3a);
                c3b = _mm256_fmadd_ps(va3, _mm256_loadu_ps(bp3.add(p + 24)), c3b);
            }
            p += 32;
        }
        while p + 16 <= k {
            // SAFETY: `p + 16 <= k`.
            unsafe {
                let va0 = _mm256_loadu_ps(a_ptr.add(p));
                let va1 = _mm256_loadu_ps(a_ptr.add(p + 8));
                c0a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp0.add(p)), c0a);
                c0b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp0.add(p + 8)), c0b);
                c1a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp1.add(p)), c1a);
                c1b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp1.add(p + 8)), c1b);
                c2a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp2.add(p)), c2a);
                c2b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp2.add(p + 8)), c2b);
                c3a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp3.add(p)), c3a);
                c3b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(bp3.add(p + 8)), c3b);
            }
            p += 16;
        }
        while p + 8 <= k {
            // SAFETY: `p + 8 <= k`.
            unsafe {
                let va0 = _mm256_loadu_ps(a_ptr.add(p));
                c0a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp0.add(p)), c0a);
                c1a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp1.add(p)), c1a);
                c2a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp2.add(p)), c2a);
                c3a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(bp3.add(p)), c3a);
            }
            p += 8;
        }

        // SAFETY: AVX2 active.
        let mut vsum = unsafe {
            hsum256_4_ps(
                _mm256_add_ps(c0a, c0b),
                _mm256_add_ps(c1a, c1b),
                _mm256_add_ps(c2a, c2b),
                _mm256_add_ps(c3a, c3b),
            )
        };
        if p < k {
            let (mut t0, mut t1, mut t2, mut t3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let bs0 = &b[j * k..(j + 1) * k];
            let bs1 = &b[(j + 1) * k..(j + 2) * k];
            let bs2 = &b[(j + 2) * k..(j + 3) * k];
            let bs3 = &b[(j + 3) * k..(j + 4) * k];
            while p < k {
                let av = a_row[p];
                t0 += av * bs0[p];
                t1 += av * bs1[p];
                t2 += av * bs2[p];
                t3 += av * bs3[p];
                p += 1;
            }
            let tail_arr = [t0, t1, t2, t3];
            // SAFETY: `tail_arr` is a 4-float stack array.
            vsum = _mm_add_ps(vsum, unsafe { _mm_loadu_ps(tail_arr.as_ptr()) });
        }

        // SAFETY: Disjoint 4-column output slice `(row_idx, j..j+4)`.
        unsafe {
            store_nt_micro_vec4_avx2(d_raw, c, row_base, j, vsum, epi, add_c_raw);
        }
        j += 4;
    }

    while j < j_end {
        let b_row = &b[j * k..(j + 1) * k];
        let bp = b_row.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut p = 0usize;
        while p + 32 <= k {
            // SAFETY: `p + 32 <= k`.
            unsafe {
                s0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(p)),
                    _mm256_loadu_ps(bp.add(p)),
                    s0,
                );
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(p + 8)),
                    _mm256_loadu_ps(bp.add(p + 8)),
                    s1,
                );
                s2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(p + 16)),
                    _mm256_loadu_ps(bp.add(p + 16)),
                    s2,
                );
                s3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(p + 24)),
                    _mm256_loadu_ps(bp.add(p + 24)),
                    s3,
                );
            }
            p += 32;
        }
        while p + 8 <= k {
            // SAFETY: `p + 8 <= k`.
            unsafe {
                s0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(p)),
                    _mm256_loadu_ps(bp.add(p)),
                    s0,
                );
            }
            p += 8;
        }
        // SAFETY: AVX2 active.
        let mut sum =
            unsafe { hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3))) };
        while p < k {
            sum += a_row[p] * b_row[p];
            p += 1;
        }
        // SAFETY: Disjoint `(row_idx, j)`.
        unsafe {
            write_nt_micro_elem(d_raw, c, row_base + j, j, sum, epi, add_c_raw);
        }
        j += 1;
    }
}

/// 2× K-unrolled AVX2+FMA multi-row strip (`2 <= strip <= 4`) kernel reusing `B` loads
/// across all `strip` rows of `A`, with vectorized epilogue.
///
/// Uses 4 output columns when `strip <= 3` (`<= 12` YMM accs) and 3 output columns
/// when `strip == 4` (`12` YMM accs) to stay strictly within 16 YMM registers with zero spills.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `2 <= strip <= 4`,
/// `(row0 + strip) * k <= a.len()`, `b.len() == n * k`, `j_start <= j_end <= n`,
/// and columns `j_start..j_end` for rows `row0..row0+strip` in `d_raw` are uniquely owned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_micro_strip_avx2(
    a: &[f32],
    b: &[f32],
    d_raw: *mut f32,
    c: Option<&[f32]>,
    row0: usize,
    strip: usize,
    k: usize,
    n: usize,
    j_start: usize,
    j_end: usize,
    epi: &Epilogue<'_>,
    add_c_raw: bool,
) {
    use std::arch::x86_64::*;

    debug_assert!((2..=4).contains(&strip));
    let a_base = a.as_ptr();
    let b_base = b.as_ptr();
    let mut j = j_start;

    if strip <= 3 {
        // 4 B columns x (2 or 3) A rows = 8 or 12 YMM accumulators, 2x K-unrolled.
        while j + 4 <= j_end {
            // SAFETY: `j + 3 < n` and `b.len() == n * k`.
            let (bp0, bp1, bp2, bp3) = unsafe {
                (
                    b_base.add(j * k),
                    b_base.add((j + 1) * k),
                    b_base.add((j + 2) * k),
                    b_base.add((j + 3) * k),
                )
            };
            let mut acc = [[_mm256_setzero_ps(); 4]; 3];
            let mut p = 0usize;
            while p + 16 <= k {
                // SAFETY: `p + 16 <= k` and `row0 + r < m`.
                unsafe {
                    _mm_prefetch(bp0.add(p + 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(bp1.add(p + 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(bp2.add(p + 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(bp3.add(p + 64) as *const i8, _MM_HINT_T0);

                    let vb0a = _mm256_loadu_ps(bp0.add(p));
                    let vb1a = _mm256_loadu_ps(bp1.add(p));
                    let vb2a = _mm256_loadu_ps(bp2.add(p));
                    let vb3a = _mm256_loadu_ps(bp3.add(p));
                    for (r, acc_row) in acc.iter_mut().enumerate().take(strip) {
                        let va = _mm256_loadu_ps(a_base.add((row0 + r) * k + p));
                        acc_row[0] = _mm256_fmadd_ps(va, vb0a, acc_row[0]);
                        acc_row[1] = _mm256_fmadd_ps(va, vb1a, acc_row[1]);
                        acc_row[2] = _mm256_fmadd_ps(va, vb2a, acc_row[2]);
                        acc_row[3] = _mm256_fmadd_ps(va, vb3a, acc_row[3]);
                    }

                    let vb0b = _mm256_loadu_ps(bp0.add(p + 8));
                    let vb1b = _mm256_loadu_ps(bp1.add(p + 8));
                    let vb2b = _mm256_loadu_ps(bp2.add(p + 8));
                    let vb3b = _mm256_loadu_ps(bp3.add(p + 8));
                    for (r, acc_row) in acc.iter_mut().enumerate().take(strip) {
                        let va = _mm256_loadu_ps(a_base.add((row0 + r) * k + p + 8));
                        acc_row[0] = _mm256_fmadd_ps(va, vb0b, acc_row[0]);
                        acc_row[1] = _mm256_fmadd_ps(va, vb1b, acc_row[1]);
                        acc_row[2] = _mm256_fmadd_ps(va, vb2b, acc_row[2]);
                        acc_row[3] = _mm256_fmadd_ps(va, vb3b, acc_row[3]);
                    }
                }
                p += 16;
            }
            while p + 8 <= k {
                // SAFETY: `p + 8 <= k`.
                unsafe {
                    let vb0 = _mm256_loadu_ps(bp0.add(p));
                    let vb1 = _mm256_loadu_ps(bp1.add(p));
                    let vb2 = _mm256_loadu_ps(bp2.add(p));
                    let vb3 = _mm256_loadu_ps(bp3.add(p));
                    for (r, acc_row) in acc.iter_mut().enumerate().take(strip) {
                        let va = _mm256_loadu_ps(a_base.add((row0 + r) * k + p));
                        acc_row[0] = _mm256_fmadd_ps(va, vb0, acc_row[0]);
                        acc_row[1] = _mm256_fmadd_ps(va, vb1, acc_row[1]);
                        acc_row[2] = _mm256_fmadd_ps(va, vb2, acc_row[2]);
                        acc_row[3] = _mm256_fmadd_ps(va, vb3, acc_row[3]);
                    }
                }
                p += 8;
            }

            let mut tail = [[0.0f32; 4]; 3];
            if p < k {
                let bs0 = &b[j * k..(j + 1) * k];
                let bs1 = &b[(j + 1) * k..(j + 2) * k];
                let bs2 = &b[(j + 2) * k..(j + 3) * k];
                let bs3 = &b[(j + 3) * k..(j + 4) * k];
                for (r, tail_row) in tail.iter_mut().enumerate().take(strip) {
                    let a_row = &a[(row0 + r) * k..(row0 + r + 1) * k];
                    let mut t = p;
                    while t < k {
                        let av = a_row[t];
                        tail_row[0] += av * bs0[t];
                        tail_row[1] += av * bs1[t];
                        tail_row[2] += av * bs2[t];
                        tail_row[3] += av * bs3[t];
                        t += 1;
                    }
                }
            }

            for r in 0..strip {
                // SAFETY: AVX2 active; writes to disjoint 4-column slice `(row0 + r, j..j+4)`.
                unsafe {
                    let mut vsum = hsum256_4_ps(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                    if p < k {
                        vsum = _mm_add_ps(vsum, _mm_loadu_ps(tail[r].as_ptr()));
                    }
                    store_nt_micro_vec4_avx2(d_raw, c, (row0 + r) * n, j, vsum, epi, add_c_raw);
                }
            }
            j += 4;
        }
    } else {
        // strip == 4: 3 B columns x 4 A rows = 12 YMM accumulators, 2x K-unrolled.
        while j + 3 <= j_end {
            // SAFETY: `j + 2 < n` and `b.len() == n * k`.
            let (bp0, bp1, bp2) = unsafe {
                (
                    b_base.add(j * k),
                    b_base.add((j + 1) * k),
                    b_base.add((j + 2) * k),
                )
            };
            let mut acc = [[_mm256_setzero_ps(); 3]; 4];
            let mut p = 0usize;
            while p + 16 <= k {
                // SAFETY: `p + 16 <= k` and `row0 + 3 < m`.
                unsafe {
                    _mm_prefetch(bp0.add(p + 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(bp1.add(p + 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(bp2.add(p + 64) as *const i8, _MM_HINT_T0);

                    let vb0a = _mm256_loadu_ps(bp0.add(p));
                    let vb1a = _mm256_loadu_ps(bp1.add(p));
                    let vb2a = _mm256_loadu_ps(bp2.add(p));
                    for (r, acc_row) in acc.iter_mut().enumerate() {
                        let va = _mm256_loadu_ps(a_base.add((row0 + r) * k + p));
                        acc_row[0] = _mm256_fmadd_ps(va, vb0a, acc_row[0]);
                        acc_row[1] = _mm256_fmadd_ps(va, vb1a, acc_row[1]);
                        acc_row[2] = _mm256_fmadd_ps(va, vb2a, acc_row[2]);
                    }

                    let vb0b = _mm256_loadu_ps(bp0.add(p + 8));
                    let vb1b = _mm256_loadu_ps(bp1.add(p + 8));
                    let vb2b = _mm256_loadu_ps(bp2.add(p + 8));
                    for (r, acc_row) in acc.iter_mut().enumerate() {
                        let va = _mm256_loadu_ps(a_base.add((row0 + r) * k + p + 8));
                        acc_row[0] = _mm256_fmadd_ps(va, vb0b, acc_row[0]);
                        acc_row[1] = _mm256_fmadd_ps(va, vb1b, acc_row[1]);
                        acc_row[2] = _mm256_fmadd_ps(va, vb2b, acc_row[2]);
                    }
                }
                p += 16;
            }
            while p + 8 <= k {
                // SAFETY: `p + 8 <= k`.
                unsafe {
                    let vb0 = _mm256_loadu_ps(bp0.add(p));
                    let vb1 = _mm256_loadu_ps(bp1.add(p));
                    let vb2 = _mm256_loadu_ps(bp2.add(p));
                    for (r, acc_row) in acc.iter_mut().enumerate() {
                        let va = _mm256_loadu_ps(a_base.add((row0 + r) * k + p));
                        acc_row[0] = _mm256_fmadd_ps(va, vb0, acc_row[0]);
                        acc_row[1] = _mm256_fmadd_ps(va, vb1, acc_row[1]);
                        acc_row[2] = _mm256_fmadd_ps(va, vb2, acc_row[2]);
                    }
                }
                p += 8;
            }

            let mut tail = [[0.0f32; 4]; 4];
            if p < k {
                let bs0 = &b[j * k..(j + 1) * k];
                let bs1 = &b[(j + 1) * k..(j + 2) * k];
                let bs2 = &b[(j + 2) * k..(j + 3) * k];
                for (r, tail_row) in tail.iter_mut().enumerate() {
                    let a_row = &a[(row0 + r) * k..(row0 + r + 1) * k];
                    let mut t = p;
                    while t < k {
                        let av = a_row[t];
                        tail_row[0] += av * bs0[t];
                        tail_row[1] += av * bs1[t];
                        tail_row[2] += av * bs2[t];
                        t += 1;
                    }
                }
            }

            let zero = _mm256_setzero_ps();
            for r in 0..4 {
                // SAFETY: AVX2 active; writes to disjoint 3-column slice `(row0 + r, j..j+3)`.
                unsafe {
                    let mut vsum = hsum256_4_ps(acc[r][0], acc[r][1], acc[r][2], zero);
                    if p < k {
                        vsum = _mm_add_ps(vsum, _mm_loadu_ps(tail[r].as_ptr()));
                    }
                    let mut vals = [0.0f32; 4];
                    _mm_storeu_ps(vals.as_mut_ptr(), vsum);
                    let rb = (row0 + r) * n;
                    write_nt_micro_elem(d_raw, c, rb + j, j, vals[0], epi, add_c_raw);
                    write_nt_micro_elem(d_raw, c, rb + j + 1, j + 1, vals[1], epi, add_c_raw);
                    write_nt_micro_elem(d_raw, c, rb + j + 2, j + 2, vals[2], epi, add_c_raw);
                }
            }
            j += 3;
        }
    }

    // Remainder columns (< 4 or < 3): load B once across all `strip` rows of A.
    while j < j_end {
        let b_row = &b[j * k..(j + 1) * k];
        let bp = b_row.as_ptr();
        let mut s = [_mm256_setzero_ps(); 4];
        let mut p = 0usize;
        while p + 16 <= k {
            // SAFETY: `p + 16 <= k`.
            unsafe {
                let vb0 = _mm256_loadu_ps(bp.add(p));
                let vb1 = _mm256_loadu_ps(bp.add(p + 8));
                for (r, sr) in s.iter_mut().enumerate().take(strip) {
                    let ap = a_base.add((row0 + r) * k + p);
                    *sr = _mm256_fmadd_ps(_mm256_loadu_ps(ap), vb0, *sr);
                    *sr = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(8)), vb1, *sr);
                }
            }
            p += 16;
        }
        while p + 8 <= k {
            // SAFETY: `p + 8 <= k`.
            unsafe {
                let vb0 = _mm256_loadu_ps(bp.add(p));
                for (r, sr) in s.iter_mut().enumerate().take(strip) {
                    *sr =
                        _mm256_fmadd_ps(_mm256_loadu_ps(a_base.add((row0 + r) * k + p)), vb0, *sr);
                }
            }
            p += 8;
        }
        for (r, &sr) in s.iter().enumerate().take(strip) {
            // SAFETY: AVX2 active; scalar tail within `k`.
            let mut sum = unsafe { hsum256_ps(sr) };
            let a_row = &a[(row0 + r) * k..(row0 + r + 1) * k];
            let mut t = p;
            while t < k {
                sum += a_row[t] * b_row[t];
                t += 1;
            }
            // SAFETY: Disjoint `(row0 + r, j)`.
            unsafe {
                write_nt_micro_elem(d_raw, c, (row0 + r) * n + j, j, sum, epi, add_c_raw);
            }
        }
        j += 1;
    }
}

/// AVX2 + FMA `gemm_nt_micro` kernel over `j_start..j_end`.
///
/// - `m == 1`: 4× K-unrolled single-row GEMV across 4 output columns simultaneously.
/// - `2 <= m <= 4`: 2× K-unrolled multi-row strip reusing `B` loads across all rows.
/// - `m > 4`: tiles across `m` in strips of 4 so `B` is loaded once per 4 rows of `A`.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `a.len() == m * k`,
/// `b.len() == n * k`, `j_start <= j_end <= n`, `d_raw` points to a valid
/// `[m * n]` buffer where columns `j_start..j_end` are uniquely owned by this call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_micro_range_avx2(
    a: &[f32],
    b: &[f32],
    d_raw: *mut f32,
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    j_start: usize,
    j_end: usize,
    epi: &Epilogue<'_>,
    add_c_raw: bool,
) {
    let mut row0 = 0usize;
    while row0 < m {
        let strip = (m - row0).min(4);
        if strip == 1 {
            // SAFETY: `row0 < m` and all preconditions forwarded from caller.
            unsafe {
                gemm_nt_micro_row1_avx2(
                    &a[row0 * k..(row0 + 1) * k],
                    b,
                    d_raw,
                    c,
                    row0,
                    k,
                    n,
                    j_start,
                    j_end,
                    epi,
                    add_c_raw,
                );
            }
        } else {
            // SAFETY: `2 <= strip <= 4` and `row0 + strip <= m`.
            unsafe {
                gemm_nt_micro_strip_avx2(
                    a, b, d_raw, c, row0, strip, k, n, j_start, j_end, epi, add_c_raw,
                );
            }
        }
        row0 += strip;
    }
}

/// Zero-allocation decode/GEMV micro-kernel for a **standard row-major** right
/// operand: `A[m,k] @ B[k,n] -> D[m,n]`.
///
/// Iterates `i` (`m`-chunk) outer, `p` (`k`) middle, and `j` (`n`) inner so `B`
/// is streamed with unit stride into AVX2+FMA vector accumulators (with scalar
/// fallback). Tolerates `a.len() >= m * k`, `b.len() >= k * n`, `d.len() >= m * n`
/// for higher-rank `DeviceTensor` prefixes.
#[inline]
pub fn gemm_nn_micro(a: &[f32], b: &[f32], d: &mut [f32], m: usize, k: usize, n: usize) {
    let mk = m.checked_mul(k).expect("nn micro: m*k overflow");
    let kn = k.checked_mul(n).expect("nn micro: k*n overflow");
    let mn = m.checked_mul(n).expect("nn micro: m*n overflow");
    // Higher-rank tensors may carry more elements than the 2-D view used by
    // `ComputeBackend::matmul`. Mirror that tolerance here.
    assert!(a.len() >= mk, "nn micro: A shape mismatch");
    assert!(b.len() >= kn, "nn micro: B shape mismatch");
    assert!(d.len() >= mn, "nn micro: D shape mismatch");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        d[..mn].fill(0.0);
        return;
    }
    gemm_nn_micro_epilogue_impl(
        &a[..mk],
        &b[..kn],
        &mut d[..mn],
        None,
        m,
        k,
        n,
        Epilogue::default(),
    );
}

#[allow(clippy::too_many_arguments)]
fn gemm_nn_micro_epilogue_impl(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue<'_>,
) -> usize {
    let use_avx2 = has_avx2_fma();
    let work = m.saturating_mul(k).saturating_mul(n);
    let parallelize = !in_pool() && n >= 256 && work >= 262_144;
    let d_ptr = SendMutPtr(d.as_mut_ptr());

    let run_range = |j_range: std::ops::Range<usize>| {
        let d_raw = d_ptr.get();
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `has_avx2_fma()` verified AVX2+FMA; `j_range` partitions `0..n`.
            unsafe {
                gemm_nn_micro_range_avx2(
                    a,
                    b,
                    d_raw,
                    c,
                    m,
                    k,
                    n,
                    j_range.start,
                    j_range.end,
                    &epilogue,
                );
            }
            return;
        }
        // SAFETY: `j_range` partitions `0..n` disjointly across threads.
        unsafe {
            gemm_nn_micro_range_scalar(
                a,
                b,
                d_raw,
                c,
                m,
                k,
                n,
                j_range.start,
                j_range.end,
                &epilogue,
            );
        }
    };

    if parallelize {
        // 48-element grain aligns cleanly with 6xYMM register blocks.
        let chunks = n.div_ceil(48);
        let threads = crate::perf::pool::pool_threads().min(chunks);
        let blocks_per_task = (chunks / (threads * 4)).max(2);
        let grain = blocks_per_task * 48;
        parallel_for_range(n, grain, threads, run_range);
        threads
    } else {
        run_range(0..n);
        1
    }
}

/// Writes one output element in `gemm_nn_micro` with optional epilogue fusion.
///
/// # Safety
///
/// Caller must ensure `d_raw` points to a valid `[m, n]` buffer with `row_base + col < m * n`,
/// `d_raw.add(row_base + col)` is exclusively owned by this thread, `c` (if `Some` and
/// `epi.beta != 0.0`) has length `> row_base + col`, and `epi.bias` (if `Some`) has
/// length `> col`.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn store_nn_micro_scalar(
    d_raw: *mut f32,
    c: Option<&[f32]>,
    row_base: usize,
    col: usize,
    acc: f32,
    epi: &Epilogue<'_>,
) {
    let idx = row_base + col;
    let val = if epi.is_identity() {
        acc
    } else {
        let cv = if epi.beta != 0.0 {
            c.map(|s| s[idx]).unwrap_or(0.0)
        } else {
            0.0
        };
        let bias = epi.bias.map(|b| b[col]).unwrap_or(0.0);
        epi.apply(acc, cv, bias)
    };
    // SAFETY: `idx < m * n` and `col` is exclusively owned by this thread.
    unsafe {
        *d_raw.add(idx) = val;
    }
}

/// Scalar `gemm_nn_micro` kernel over columns `j_start..j_end` (`i` outer, `p` middle, `j` inner).
///
/// # Safety
///
/// Caller must ensure `a.len() >= m * k`, `b.len() >= k * n`, `j_start <= j_end <= n`,
/// `d_raw` points to an `[m, n]` buffer whose columns `j_start..j_end` across all `m`
/// rows are exclusively owned by this thread, `c` (if `Some` and `epi.beta != 0.0`)
/// has length `>= m * n`, and `epi.bias` (if `Some`) has length `>= j_end`.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nn_micro_range_scalar(
    a: &[f32],
    b: &[f32],
    d_raw: *mut f32,
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    j_start: usize,
    j_end: usize,
    epi: &Epilogue<'_>,
) {
    // Loop order: `i` outer, `p` middle, `j` inner inside 48-col L1 chunks.
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let mut j0 = j_start;
        while j0 < j_end {
            let cols = (j_end - j0).min(48);
            let mut acc = [0.0f32; 48];
            for (p, &av) in a_row.iter().enumerate() {
                let b_slice = &b[p * n + j0..p * n + j0 + cols];
                for (dst, &bv) in acc[..cols].iter_mut().zip(b_slice) {
                    *dst += av * bv;
                }
            }
            let row_base = i * n;
            for (off, &val) in acc[..cols].iter().enumerate() {
                // SAFETY: `j0 + off` is within `j_start..j_end`, disjoint per thread.
                unsafe {
                    store_nn_micro_scalar(d_raw, c, row_base, j0 + off, val, epi);
                }
            }
            j0 += cols;
        }
    }
}

/// AVX2 + FMA `gemm_nn_micro` kernel over `j_start..j_end` (`i` outer, `p` middle, `j` inner).
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `a.len() >= m * k`,
/// `b.len() >= k * n`, `j_start <= j_end <= n`, and columns `j_start..j_end`
/// in `d_raw` (`[m, n]`) are disjoint across concurrent threads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nn_micro_range_avx2(
    a: &[f32],
    b: &[f32],
    d_raw: *mut f32,
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    j_start: usize,
    j_end: usize,
    epi: &Epilogue<'_>,
) {
    use std::arch::x86_64::*;

    let mut i = 0usize;
    // Process pairs of A rows together over 48-col (6 YMM) chunks -> 12 YMM accumulators,
    // cutting B loads in half for m >= 2.
    while i + 2 <= m {
        let a0_ptr = a[i * k..].as_ptr();
        let a1_ptr = a[(i + 1) * k..].as_ptr();
        let mut j = j_start;
        while j + 48 <= j_end {
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c04 = _mm256_setzero_ps();
            let mut c05 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();
            let mut c14 = _mm256_setzero_ps();
            let mut c15 = _mm256_setzero_ps();
            for p in 0..k {
                // SAFETY: `p < k` and `j + 48 <= n` keep all loads within `a` and `b`.
                unsafe {
                    let va0 = _mm256_broadcast_ss(&*a0_ptr.add(p));
                    let va1 = _mm256_broadcast_ss(&*a1_ptr.add(p));
                    let bp = b.as_ptr().add(p * n + j);
                    let vb0 = _mm256_loadu_ps(bp);
                    let vb1 = _mm256_loadu_ps(bp.add(8));
                    let vb2 = _mm256_loadu_ps(bp.add(16));
                    let vb3 = _mm256_loadu_ps(bp.add(24));
                    let vb4 = _mm256_loadu_ps(bp.add(32));
                    let vb5 = _mm256_loadu_ps(bp.add(40));
                    c00 = _mm256_fmadd_ps(va0, vb0, c00);
                    c01 = _mm256_fmadd_ps(va0, vb1, c01);
                    c02 = _mm256_fmadd_ps(va0, vb2, c02);
                    c03 = _mm256_fmadd_ps(va0, vb3, c03);
                    c04 = _mm256_fmadd_ps(va0, vb4, c04);
                    c05 = _mm256_fmadd_ps(va0, vb5, c05);
                    c10 = _mm256_fmadd_ps(va1, vb0, c10);
                    c11 = _mm256_fmadd_ps(va1, vb1, c11);
                    c12 = _mm256_fmadd_ps(va1, vb2, c12);
                    c13 = _mm256_fmadd_ps(va1, vb3, c13);
                    c14 = _mm256_fmadd_ps(va1, vb4, c14);
                    c15 = _mm256_fmadd_ps(va1, vb5, c15);
                }
            }
            if epi.is_identity() {
                // SAFETY: `j + 48 <= n` and `i + 1 < m`; writes are disjoint.
                unsafe {
                    let dp0 = d_raw.add(i * n + j);
                    let dp1 = d_raw.add((i + 1) * n + j);
                    _mm256_storeu_ps(dp0, c00);
                    _mm256_storeu_ps(dp0.add(8), c01);
                    _mm256_storeu_ps(dp0.add(16), c02);
                    _mm256_storeu_ps(dp0.add(24), c03);
                    _mm256_storeu_ps(dp0.add(32), c04);
                    _mm256_storeu_ps(dp0.add(40), c05);
                    _mm256_storeu_ps(dp1, c10);
                    _mm256_storeu_ps(dp1.add(8), c11);
                    _mm256_storeu_ps(dp1.add(16), c12);
                    _mm256_storeu_ps(dp1.add(24), c13);
                    _mm256_storeu_ps(dp1.add(32), c14);
                    _mm256_storeu_ps(dp1.add(40), c15);
                }
            } else {
                // SAFETY: `j + 48 <= n` and `i + 1 < m`; vectorized AVX2 epilogue.
                unsafe {
                    let dp0 = d_raw.add(i * n + j);
                    let dp1 = d_raw.add((i + 1) * n + j);
                    let cp0 = if epi.beta != 0.0 {
                        c.map(|cv| cv.as_ptr().add(i * n + j))
                    } else {
                        None
                    };
                    let cp1 = if epi.beta != 0.0 {
                        c.map(|cv| cv.as_ptr().add((i + 1) * n + j))
                    } else {
                        None
                    };
                    let bp = epi.bias.map(|bs| bs.as_ptr().add(j));
                    let v0s = [c00, c01, c02, c03, c04, c05];
                    let v1s = [c10, c11, c12, c13, c14, c15];
                    for (blk, (&v0, &v1)) in v0s.iter().zip(&v1s).enumerate() {
                        let off = blk * 8;
                        store_epilogue_vec8_avx2(
                            dp0.add(off),
                            cp0.map(|p| p.add(off)),
                            bp.map(|p| p.add(off)),
                            v0,
                            epi,
                        );
                        store_epilogue_vec8_avx2(
                            dp1.add(off),
                            cp1.map(|p| p.add(off)),
                            bp.map(|p| p.add(off)),
                            v1,
                            epi,
                        );
                    }
                }
            }
            j += 48;
        }
        // Tail columns (< 48) for rows i and i+1
        if j < j_end {
            // SAFETY: Disjoint column range `j..j_end`.
            unsafe {
                gemm_nn_micro_tail_avx2(a, b, d_raw, c, i, k, n, j, j_end, epi);
                gemm_nn_micro_tail_avx2(a, b, d_raw, c, i + 1, k, n, j, j_end, epi);
            }
        }
        i += 2;
    }

    while i < m {
        let a_ptr = a[i * k..].as_ptr();
        let mut j = j_start;
        while j + 48 <= j_end {
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();
            let mut c4 = _mm256_setzero_ps();
            let mut c5 = _mm256_setzero_ps();
            for p in 0..k {
                // SAFETY: `p < k` and `j + 48 <= n`.
                unsafe {
                    let va = _mm256_broadcast_ss(&*a_ptr.add(p));
                    let bp = b.as_ptr().add(p * n + j);
                    c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp), c0);
                    c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp.add(8)), c1);
                    c2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp.add(16)), c2);
                    c3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp.add(24)), c3);
                    c4 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp.add(32)), c4);
                    c5 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp.add(40)), c5);
                }
            }
            if epi.is_identity() {
                // SAFETY: Disjoint `j..j+48`.
                unsafe {
                    let dp = d_raw.add(i * n + j);
                    _mm256_storeu_ps(dp, c0);
                    _mm256_storeu_ps(dp.add(8), c1);
                    _mm256_storeu_ps(dp.add(16), c2);
                    _mm256_storeu_ps(dp.add(24), c3);
                    _mm256_storeu_ps(dp.add(32), c4);
                    _mm256_storeu_ps(dp.add(40), c5);
                }
            } else {
                // SAFETY: Disjoint `j..j+48`; vectorized AVX2 epilogue.
                unsafe {
                    let dp = d_raw.add(i * n + j);
                    let cp = if epi.beta != 0.0 {
                        c.map(|cv| cv.as_ptr().add(i * n + j))
                    } else {
                        None
                    };
                    let bp = epi.bias.map(|bs| bs.as_ptr().add(j));
                    let vs = [c0, c1, c2, c3, c4, c5];
                    for (blk, &v) in vs.iter().enumerate() {
                        let off = blk * 8;
                        store_epilogue_vec8_avx2(
                            dp.add(off),
                            cp.map(|p| p.add(off)),
                            bp.map(|p| p.add(off)),
                            v,
                            epi,
                        );
                    }
                }
            }
            j += 48;
        }
        if j < j_end {
            // SAFETY: Disjoint `j..j_end`.
            unsafe {
                gemm_nn_micro_tail_avx2(a, b, d_raw, c, i, k, n, j, j_end, epi);
            }
        }
        i += 1;
    }
}

/// Tail handler (< 48 cols) for a single row `i` in `gemm_nn_micro_range_avx2`.
///
/// # Safety
///
/// Same preconditions as [`gemm_nn_micro_range_avx2`] for row `i` and `j_start..j_end`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nn_micro_tail_avx2(
    a: &[f32],
    b: &[f32],
    d_raw: *mut f32,
    c: Option<&[f32]>,
    i: usize,
    k: usize,
    n: usize,
    mut j: usize,
    j_end: usize,
    epi: &Epilogue<'_>,
) {
    use std::arch::x86_64::*;

    let a_ptr = a[i * k..].as_ptr();
    while j + 8 <= j_end {
        let mut c0 = _mm256_setzero_ps();
        for p in 0..k {
            // SAFETY: `p < k` and `j + 8 <= n`.
            unsafe {
                let va = _mm256_broadcast_ss(&*a_ptr.add(p));
                let vb = _mm256_loadu_ps(b.as_ptr().add(p * n + j));
                c0 = _mm256_fmadd_ps(va, vb, c0);
            }
        }
        // SAFETY: `j + 8 <= n`; vectorized AVX2 epilogue.
        unsafe {
            let cp = if epi.beta != 0.0 {
                c.map(|cv| cv.as_ptr().add(i * n + j))
            } else {
                None
            };
            let bp = epi.bias.map(|bs| bs.as_ptr().add(j));
            store_epilogue_vec8_avx2(d_raw.add(i * n + j), cp, bp, c0, epi);
        }
        j += 8;
    }
    if j < j_end {
        let rem = j_end - j;
        let mut acc = [0.0f32; 8];
        let a_row = &a[i * k..(i + 1) * k];
        for (p, &av) in a_row.iter().enumerate() {
            let b_slice = &b[p * n + j..p * n + j + rem];
            for (dst, &bv) in acc[..rem].iter_mut().zip(b_slice) {
                *dst += av * bv;
            }
        }
        for (off, &v) in acc[..rem].iter().enumerate() {
            // SAFETY: Disjoint `j + off`.
            unsafe {
                store_nn_micro_scalar(d_raw, c, i * n, j + off, v, epi);
            }
        }
    }
}

/// `true` when a GEMM is small enough that the micro-kernel beats the tiled
/// multi-threaded path (decode shapes and anything below 192³).
#[inline]
pub const fn use_micro_kernel(m: usize, k: usize, n: usize) -> bool {
    const THRESHOLD: usize = 192 * 192 * 192;
    m <= 4 || m.saturating_mul(k).saturating_mul(n) < THRESHOLD
}

/// Baseline: unblocked `D = A @ B^T (+ C)`. Every `d[i][j]` streams all of A
/// and B, so this is `O(m*n*k)` with no reuse — the "before" number.
pub fn gemm_nt_naive(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) {
    assert_eq!(a.len(), m * k, "naive: A shape mismatch");
    assert_eq!(b.len(), n * k, "naive: B shape mismatch");
    assert_eq!(d.len(), m * n, "naive: D shape mismatch");
    if let Some(cv) = c {
        assert_eq!(cv.len(), m * n, "naive: C shape mismatch");
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[j * k + p];
            }
            if let Some(cv) = c {
                acc += cv[i * n + j];
            }
            d[i * n + j] = acc;
        }
    }
}

/// Zero-allocation CUTLASS-structured `D = alpha * (A @ B^T) + beta * C (+ bias, relu)`.
///
/// `a` is `[m, k]` (K-major), `b` is `[n, k]` (K-major, i.e. `B^T` on the right),
/// `d` is `[m, n]`, `c` is the optional `[m, n]` residual matrix.
///
/// # Errors
///
/// Returns an error if any dimension product overflows `usize`, if `a`/`b`/`c`/`d`/`bias`
/// slice lengths do not match `[m, k]`, `[n, k]`, `[m, n]`, `[n]`, or if `cfg.tile` is invalid.
#[allow(clippy::too_many_arguments)]
pub fn gemm_nt_into(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue<'_>,
    cfg: GemmConfig,
) -> Result<GemmStats, String> {
    gemm_impl(a, b, d, c, m, k, n, epilogue, cfg, RhsLayout::Nt)
}

/// Zero-allocation CUTLASS-structured `D = alpha * (A @ B) + beta * C (+ bias, relu)`.
///
/// `a` is `[m, k]` (row-major), `b` is `[k, n]` (row-major), `d` is `[m, n]`,
/// `c` is the optional `[m, n]` residual matrix.
///
/// # Errors
///
/// Returns an error if any dimension product overflows `usize`, if `a`/`b`/`c`/`d`/`bias`
/// slice lengths do not match `[m, k]`, `[k, n]`, `[m, n]`, `[n]`, or if `cfg.tile` is invalid.
#[allow(clippy::too_many_arguments)]
pub fn gemm_nn_into(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue<'_>,
    cfg: GemmConfig,
) -> Result<GemmStats, String> {
    gemm_impl(a, b, d, c, m, k, n, epilogue, cfg, RhsLayout::Nn)
}

/// CUTLASS-structured `D = alpha * (A @ B^T) + beta * C` (delegates to [`gemm_nt_into`]).
///
/// # Errors
///
/// Same validation errors as [`gemm_nt_into`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_nt(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue<'_>,
    cfg: GemmConfig,
) -> Result<GemmStats, String> {
    gemm_nt_into(a, b, d, c, m, k, n, epilogue, cfg)
}

/// CUTLASS-structured `D = alpha * (A @ B) + beta * C` (delegates to [`gemm_nn_into`]).
///
/// # Errors
///
/// Same validation errors as [`gemm_nn_into`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_nn(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue<'_>,
    cfg: GemmConfig,
) -> Result<GemmStats, String> {
    gemm_nn_into(a, b, d, c, m, k, n, epilogue, cfg)
}

#[allow(clippy::too_many_arguments)]
fn gemm_impl(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    epilogue: Epilogue<'_>,
    cfg: GemmConfig,
    layout: RhsLayout,
) -> Result<GemmStats, String> {
    let label = match layout {
        RhsLayout::Nt => "gemm_nt",
        RhsLayout::Nn => "gemm_nn",
    };
    let mk = m
        .checked_mul(k)
        .ok_or_else(|| format!("{label}: m*k overflow"))?;
    let kn = k
        .checked_mul(n)
        .ok_or_else(|| format!("{label}: k*n overflow"))?;
    let mn = m
        .checked_mul(n)
        .ok_or_else(|| format!("{label}: m*n overflow"))?;

    if d.len() != mn {
        return Err(format!(
            "{label}: D shape mismatch (expected {mn}, got {})",
            d.len()
        ));
    }
    if let Some(cv) = c {
        if cv.len() != mn {
            return Err(format!(
                "{label}: C shape mismatch (expected {mn}, got {})",
                cv.len()
            ));
        }
    }
    if let Some(bias) = epilogue.bias {
        if bias.len() != n {
            return Err(format!(
                "{label}: bias shape mismatch (expected {n}, got {})",
                bias.len()
            ));
        }
    }
    cfg.tile.validate()?;

    if m == 0 || n == 0 {
        return Ok(GemmStats {
            m,
            n,
            k,
            tiles: 0,
            splits: 0,
            k_iters: 0,
            stages: cfg.tile.stages,
            threads: cfg.resolved_threads(),
            shared_memory_bytes: 0,
        });
    }

    if a.len() != mk {
        return Err(format!(
            "{label}: A shape mismatch (expected {mk}, got {})",
            a.len()
        ));
    }
    if b.len() != kn {
        return Err(format!(
            "{label}: B shape mismatch (expected {kn}, got {})",
            b.len()
        ));
    }

    let (bm, bn, bk) = cfg.tile.threadblock;
    let scheduler = TileScheduler::new(m, n, bm, bn)?;
    let tiles = scheduler.num_tiles().max(1);

    if k == 0 {
        if epilogue.beta == 0.0 && epilogue.bias.is_none() {
            d.fill(0.0);
        } else {
            for i in 0..m {
                let row_base = i * n;
                let c_row = if epilogue.beta != 0.0 {
                    c.map(|cv| &cv[row_base..row_base + n])
                } else {
                    None
                };
                for j in 0..n {
                    let cv = c_row.map(|cr| cr[j]).unwrap_or(0.0);
                    let bv = epilogue.bias.map(|b| b[j]).unwrap_or(0.0);
                    d[row_base + j] = epilogue.apply(0.0, cv, bv);
                }
            }
        }
        return Ok(GemmStats {
            m,
            n,
            k: 0,
            tiles,
            splits: 1,
            k_iters: 0,
            stages: cfg.tile.stages,
            threads: 1,
            shared_memory_bytes: cfg.tile.shared_memory_bytes(),
        });
    }

    let k_iters = k.div_ceil(bk).max(1);

    let work = m.saturating_mul(k).saturating_mul(n);
    // Adaptive micro-kernel fast path for decode/skinny or L2-resident small
    // shapes (<= 128^3) when explicit split-K was not requested.
    if cfg.splits <= 1 && (m <= 4 || work <= 128 * 128 * 128) {
        let used_threads = match layout {
            RhsLayout::Nt => gemm_nt_micro_epilogue_impl(a, b, d, c, m, k, n, epilogue, false),
            RhsLayout::Nn => gemm_nn_micro_epilogue_impl(a, b, d, c, m, k, n, epilogue),
        };
        return Ok(GemmStats {
            m,
            n,
            k,
            tiles,
            splits: 1,
            k_iters,
            stages: cfg.tile.stages,
            threads: used_threads,
            shared_memory_bytes: cfg.tile.shared_memory_bytes(),
        });
    }

    let req_threads = if (cfg.splits <= 1 && work <= 128 * 128 * 128) || in_pool() {
        1
    } else {
        cfg.resolved_threads()
            .min(crate::perf::pool::pool_threads())
            .min(tiles * k_iters)
            .max(1)
    };

    let min_iters_per_split = 2 * cfg.tile.stages;
    let splits = if cfg.splits > 0 {
        cfg.splits.min(k_iters).max(1)
    } else if tiles < req_threads && k_iters >= min_iters_per_split {
        (req_threads / tiles).clamp(1, k_iters)
    } else {
        1
    };

    let acc_elems = bm * bn;
    let use_avx2 = has_avx2_fma();
    let d_ptr = SendMutPtr(d.as_mut_ptr());
    let kc_limit = if acc_elems <= 64 * 64 { 128 } else { 64 };

    if splits == 1 {
        // BLIS-style L2/L3 macro-blocking:
        //   jc loop (NC = 512) -> pc loop (KC = 256) -> pack B ONCE into L3-resident
        //   shared buffer -> parallel compute over disjoint (mc, nc_sub) blocks where
        //   each worker packs A[mc, kc] ONCE and reuses it across all B panels,
        //   accumulating directly into `d` and fusing vectorized AVX2 epilogue on the
        //   final K block while the output rectangle is still hot in cache.
        const BLIS_NC: usize = 512;
        const BLIS_KC: usize = 256;

        with_blis_b_scratch(|b_packed_buf| {
            let mut jc = 0usize;
            while jc < n {
                let nc = (n - jc).min(BLIS_NC);
                let n_panels_total = nc.div_ceil(16);
                let mut pc = 0usize;
                while pc < k {
                    let kc = (k - pc).min(BLIS_KC);
                    let first_k = pc == 0;
                    let last_k = pc + kc >= k;
                    let b_need = n_panels_total * kc * 16;
                    if b_packed_buf.len() < b_need {
                        b_packed_buf.resize(b_need, 0.0);
                    }

                    // Pack B ONCE for this (jc, pc) macro-block (parallelized for large B blocks).
                    if req_threads > 1 && n_panels_total >= 8 && nc * kc >= 16_384 {
                        let b_dst_ptr = SendMutPtr(b_packed_buf.as_mut_ptr());
                        parallel_for_range(n_panels_total, 2, req_threads, |np_range| {
                            let c0 = np_range.start * 16;
                            let sub_cols = (np_range.end * 16).min(nc) - c0;
                            let sub_panels = np_range.end - np_range.start;
                            let dst_off = np_range.start * kc * 16;
                            // SAFETY: `np_range` partitions `0..n_panels_total` disjointly.
                            let dst_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    b_dst_ptr.get().add(dst_off),
                                    sub_panels * kc * 16,
                                )
                            };
                            match layout {
                                RhsLayout::Nt => pack_b_nt_panels(
                                    b,
                                    k,
                                    jc + c0,
                                    pc,
                                    sub_cols,
                                    kc,
                                    use_avx2,
                                    dst_slice,
                                ),
                                RhsLayout::Nn => {
                                    pack_b_nn_panels(b, n, jc + c0, pc, sub_cols, kc, dst_slice)
                                }
                            }
                        });
                    } else {
                        match layout {
                            RhsLayout::Nt => pack_b_nt_panels(
                                b,
                                k,
                                jc,
                                pc,
                                nc,
                                kc,
                                use_avx2,
                                &mut b_packed_buf[..b_need],
                            ),
                            RhsLayout::Nn => {
                                pack_b_nn_panels(b, n, jc, pc, nc, kc, &mut b_packed_buf[..b_need])
                            }
                        }
                    }

                    // Choose (mc, sub_n_panels) so A_packed fits in L2 and all threads stay busy.
                    let (mc, sub_n_panels) = if req_threads <= 1 {
                        (72usize, n_panels_total)
                    } else if m >= req_threads * 18 {
                        let target = (m / (req_threads * 2)).clamp(18, 72);
                        (target.div_ceil(6) * 6, n_panels_total)
                    } else {
                        let m_mc = if m >= 12 {
                            (m.div_ceil(2)).div_ceil(6) * 6
                        } else {
                            m
                        };
                        let m_blocks_tmp = m.div_ceil(m_mc.max(1));
                        let target_n_chunks = req_threads.div_ceil(m_blocks_tmp).max(1);
                        let snp = n_panels_total.div_ceil(target_n_chunks).max(1);
                        (m_mc.max(1), snp)
                    };

                    let m_blocks = m.div_ceil(mc);
                    let n_blocks = n_panels_total.div_ceil(sub_n_panels);
                    let total_blocks = m_blocks * n_blocks;
                    let b_shared: &[f32] = &b_packed_buf[..b_need];
                    let cursor = AtomicUsize::new(0);

                    let compute_worker = |_wid: usize| {
                        with_gemm_scratch(|scratch| loop {
                            let blk = cursor.fetch_add(1, Ordering::Relaxed);
                            if blk >= total_blocks {
                                break;
                            }
                            let mi = blk / n_blocks;
                            let ni = blk % n_blocks;
                            let m0 = mi * mc;
                            let rows = (m - m0).min(mc);
                            let np0 = ni * sub_n_panels;
                            let np_cnt = (n_panels_total - np0).min(sub_n_panels);
                            let col_off = np0 * 16;
                            let n0 = jc + col_off;
                            let cols = (nc - col_off).min(np_cnt * 16);
                            if rows == 0 || cols == 0 {
                                continue;
                            }

                            let m_panels = rows.div_ceil(6);
                            let a_need = m_panels * kc * 6;
                            if scratch.a_packed.len() < a_need {
                                scratch.a_packed.resize(a_need, 0.0);
                            }
                            pack_a_panels(
                                a,
                                k,
                                m0,
                                pc,
                                rows,
                                kc,
                                use_avx2,
                                &mut scratch.a_packed[..a_need],
                            );

                            let b_sub = &b_shared[np0 * kc * 16..(np0 + np_cnt) * kc * 16];
                            // SAFETY: Each `(mi, ni)` maps to a strictly disjoint `[m0..m0+rows, n0..n0+cols]`
                            // rectangle inside `d`. Using raw `*mut f32` avoids overlapping `&mut [f32]` slices.
                            unsafe {
                                let d_sub_ptr = d_ptr.get().add(m0 * n + n0);
                                compute_6x16_panels_ptr(
                                    rows,
                                    cols,
                                    kc,
                                    &scratch.a_packed[..a_need],
                                    b_sub,
                                    d_sub_ptr,
                                    n,
                                    first_k,
                                    use_avx2,
                                );
                                if last_k && !epilogue.is_identity() {
                                    apply_epilogue_inplace(
                                        d_sub_ptr, rows, cols, m0, n0, n, c, &epilogue, use_avx2,
                                    );
                                }
                            }
                        });
                    };

                    if req_threads > 1 && total_blocks > 1 {
                        parallel_workers(req_threads.min(total_blocks), compute_worker);
                    } else {
                        compute_worker(0);
                    }

                    pc += kc;
                }
                jc += nc;
            }
        });
    } else {
        let stream_k = StreamKScheduler::new(tiles, k_iters, tiles * splits)?;
        with_split_k_scratch(|split_k| {
            stream_k.work_units_into(&scheduler, &mut split_k.units);
            let num_units = split_k.units.len();
            let total_partials = num_units * acc_elems;
            split_k.partials.resize(total_partials, 0.0);
            let partials_ptr = SendMutPtr(split_k.partials.as_mut_ptr());
            let units_slice: &[WorkUnit] = &split_k.units;
            let cursor = AtomicUsize::new(0);

            let worker_fn = |_wid: usize| {
                with_gemm_scratch(|ws| {
                    ws.acc.resize(acc_elems, 0.0);
                    loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= num_units {
                            break;
                        }
                        let unit = units_slice[idx];
                        let (rows, cols) = scheduler.tile_extent(unit.tile_idx);
                        if rows == 0 || cols == 0 {
                            continue;
                        }
                        let m0 = unit.m_tile * bm;
                        let n0 = unit.n_tile * bn;
                        let k_start = unit.k_begin * bk;
                        let k_stop = (unit.k_end * bk).min(k);
                        if k_start >= k_stop {
                            ws.acc[..acc_elems].fill(0.0);
                        } else {
                            run_blocked_k_range(
                                a, b, m, k, n, m0, n0, rows, cols, bn, k_start, k_stop, kc_limit,
                                layout, use_avx2, ws,
                            );
                        }
                        let base = idx * acc_elems;
                        // SAFETY: `idx < num_units` owns disjoint slice `[base..base+acc_elems]`
                        // inside `split_k.partials`, which outlives `parallel_workers`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                ws.acc.as_ptr(),
                                partials_ptr.get().add(base),
                                acc_elems,
                            );
                        }
                    }
                });
            };

            if req_threads > 1 && num_units > 1 {
                parallel_workers(req_threads.min(num_units), worker_fn);
            } else {
                worker_fn(0);
            }

            // Build per-tile monotonic ranges so Split-K reduction runs in parallel
            // across output tiles with AVX2 vector accumulation.
            split_k.tile_ranges.clear();
            let mut u_idx = 0usize;
            while u_idx < num_units {
                let tile = units_slice[u_idx].tile_idx;
                let start = u_idx;
                u_idx += 1;
                while u_idx < num_units && units_slice[u_idx].tile_idx == tile {
                    u_idx += 1;
                }
                split_k.tile_ranges.push((start, u_idx));
            }

            let tile_ranges: &[(usize, usize)] = &split_k.tile_ranges;
            let partials_slice: &[f32] = &split_k.partials;
            let reduce_tile = |range_idx: usize| {
                let (u_start, u_end) = tile_ranges[range_idx];
                let tile = units_slice[u_start].tile_idx;
                let (mt, nt) = scheduler.tile_coord(tile);
                let (rows, cols) = scheduler.tile_extent(tile);
                let (m0, n0) = (mt * bm, nt * bn);
                with_gemm_scratch(|ws| {
                    ws.acc.resize(acc_elems, 0.0);
                    let acc_buf = &mut ws.acc[..acc_elems];
                    let first_base = u_start * acc_elems;
                    acc_buf.copy_from_slice(&partials_slice[first_base..first_base + acc_elems]);
                    for u in (u_start + 1)..u_end {
                        let base = u * acc_elems;
                        add_slices_f32(acc_buf, &partials_slice[base..base + acc_elems], use_avx2);
                    }
                    // SAFETY: Each `tile` owns disjoint `[m0..m0+rows, n0..n0+cols]` in `d`.
                    unsafe {
                        write_tile(
                            acc_buf, bn, rows, cols, m0, n0, n, c, d_ptr, &epilogue, use_avx2,
                        );
                    }
                });
            };

            if req_threads > 1 && tile_ranges.len() > 1 {
                parallel_for(tile_ranges.len(), req_threads, reduce_tile);
            } else {
                for r in 0..tile_ranges.len() {
                    reduce_tile(r);
                }
            }
        });
    }

    Ok(GemmStats {
        m,
        n,
        k,
        tiles,
        splits,
        k_iters,
        stages: cfg.tile.stages,
        threads: req_threads,
        shared_memory_bytes: cfg.tile.shared_memory_bytes(),
    })
}

/// Vectorized `dst[i] += src[i]` used by parallel Split-K reduction.
#[inline]
fn add_slices_f32(dst: &mut [f32], src: &[f32], use_avx2: bool) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: `use_avx2` verified AVX2+FMA and `dst.len() == src.len()`.
        unsafe {
            add_slices_f32_avx2(dst, src);
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// 4× unrolled AVX2 `dst[i] += src[i]` (32 floats/iter).
///
/// # Safety
///
/// Caller must ensure AVX2 support and `dst.len() == src.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_slices_f32_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;

    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        unsafe {
            let v0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i)));
            let v1 = _mm256_add_ps(
                _mm256_loadu_ps(dp.add(i + 8)),
                _mm256_loadu_ps(sp.add(i + 8)),
            );
            let v2 = _mm256_add_ps(
                _mm256_loadu_ps(dp.add(i + 16)),
                _mm256_loadu_ps(sp.add(i + 16)),
            );
            let v3 = _mm256_add_ps(
                _mm256_loadu_ps(dp.add(i + 24)),
                _mm256_loadu_ps(sp.add(i + 24)),
            );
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
            let v0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i)));
            _mm256_storeu_ps(dp.add(i), v0);
        }
        i += 8;
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_blocked_k_range(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    m0: usize,
    n0: usize,
    rows: usize,
    cols: usize,
    bn: usize,
    k_start: usize,
    k_stop: usize,
    kc_limit: usize,
    layout: RhsLayout,
    use_avx2: bool,
    scratch: &mut GemmScratch,
) {
    let _ = m;
    let m_panels = rows.div_ceil(6);
    let n_panels = cols.div_ceil(16);
    let acc_slice = &mut scratch.acc[..rows * bn];
    let mut kk = k_start;
    let mut first_k = true;

    while kk < k_stop {
        let kc = (k_stop - kk).min(kc_limit);
        let a_need = m_panels * kc * 6;
        let b_need = n_panels * kc * 16;
        if scratch.a_packed.len() < a_need {
            scratch.a_packed.resize(a_need, 0.0);
        }
        if scratch.b_packed.len() < b_need {
            scratch.b_packed.resize(b_need, 0.0);
        }

        pack_a_panels(
            a,
            k,
            m0,
            kk,
            rows,
            kc,
            use_avx2,
            &mut scratch.a_packed[..a_need],
        );
        match layout {
            RhsLayout::Nt => pack_b_nt_panels(
                b,
                k,
                n0,
                kk,
                cols,
                kc,
                use_avx2,
                &mut scratch.b_packed[..b_need],
            ),
            RhsLayout::Nn => {
                pack_b_nn_panels(b, n, n0, kk, cols, kc, &mut scratch.b_packed[..b_need])
            }
        }

        compute_6x16_panels(
            rows,
            cols,
            kc,
            &scratch.a_packed[..a_need],
            &scratch.b_packed[..b_need],
            acc_slice,
            bn,
            first_k,
            use_avx2,
        );

        first_k = false;
        kk += kc;
    }
}

/// Packs `A[m0..m0+rows, kk..kk+kc]` into contiguous `[ceil(rows/6), kc, 6]` panels.
///
/// Uses AVX2 6×8 vectorized loads and SSE/AVX transpose with software prefetching
/// for full 6-row panels when `use_avx2` is enabled.
#[allow(clippy::too_many_arguments)]
fn pack_a_panels(
    a: &[f32],
    k: usize,
    m0: usize,
    kk: usize,
    rows: usize,
    kc: usize,
    use_avx2: bool,
    dst: &mut [f32],
) {
    let m_panels = rows.div_ceil(6);
    for mp in 0..m_panels {
        let r0 = mp * 6;
        let rm = (rows - r0).min(6);
        let panel = &mut dst[mp * kc * 6..(mp + 1) * kc * 6];
        if rm == 6 {
            let mut p = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: `use_avx2` verified AVX2, `rm == 6`, and `m0 + r0 + 5 < m`.
                unsafe {
                    let base = a.as_ptr().add((m0 + r0) * k + kk);
                    let dst_ptr = panel.as_mut_ptr();
                    while p + 8 <= kc {
                        pack_a_6x8_avx2(base.add(p), k, dst_ptr.add(p * 6));
                        p += 8;
                    }
                    while p + 4 <= kc {
                        pack_a_6x4_avx2(base.add(p), k, dst_ptr.add(p * 6));
                        p += 4;
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = use_avx2;

            if p < kc {
                let a0 = &a[(m0 + r0) * k + kk..];
                let a1 = &a[(m0 + r0 + 1) * k + kk..];
                let a2 = &a[(m0 + r0 + 2) * k + kk..];
                let a3 = &a[(m0 + r0 + 3) * k + kk..];
                let a4 = &a[(m0 + r0 + 4) * k + kk..];
                let a5 = &a[(m0 + r0 + 5) * k + kk..];
                while p < kc {
                    let o = p * 6;
                    panel[o] = a0[p];
                    panel[o + 1] = a1[p];
                    panel[o + 2] = a2[p];
                    panel[o + 3] = a3[p];
                    panel[o + 4] = a4[p];
                    panel[o + 5] = a5[p];
                    p += 1;
                }
            }
        } else {
            for p in 0..kc {
                let o = p * 6;
                for r in 0..rm {
                    panel[o + r] = a[(m0 + r0 + r) * k + kk + p];
                }
                for r in rm..6 {
                    panel[o + r] = 0.0;
                }
            }
        }
    }
}

/// Transposes a 6×4 block from 6 row-major source rows into contiguous `[4, 6]` `dst`.
///
/// # Safety
///
/// Caller must ensure AVX2 support and `dst` has at least `24` writable floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_6x4_transposed(
    r0: std::arch::x86_64::__m128,
    r1: std::arch::x86_64::__m128,
    r2: std::arch::x86_64::__m128,
    r3: std::arch::x86_64::__m128,
    r4: std::arch::x86_64::__m128,
    r5: std::arch::x86_64::__m128,
    dst: *mut f32,
) {
    use std::arch::x86_64::*;

    let t0 = _mm_unpacklo_ps(r0, r1);
    let t1 = _mm_unpackhi_ps(r0, r1);
    let t2 = _mm_unpacklo_ps(r2, r3);
    let t3 = _mm_unpackhi_ps(r2, r3);

    let c0 = _mm_movelh_ps(t0, t2);
    let c1 = _mm_movehl_ps(t2, t0);
    let c2 = _mm_movelh_ps(t1, t3);
    let c3 = _mm_movehl_ps(t3, t1);

    let t4 = _mm_castps_si128(_mm_unpacklo_ps(r4, r5));
    let t5 = _mm_castps_si128(_mm_unpackhi_ps(r4, r5));

    // SAFETY: Caller guarantees `dst` has at least 24 writable floats.
    unsafe {
        _mm_storeu_ps(dst, c0);
        _mm_storel_epi64(dst.add(4) as *mut __m128i, t4);

        _mm_storeu_ps(dst.add(6), c1);
        _mm_storel_epi64(dst.add(10) as *mut __m128i, _mm_srli_si128::<8>(t4));

        _mm_storeu_ps(dst.add(12), c2);
        _mm_storel_epi64(dst.add(16) as *mut __m128i, t5);

        _mm_storeu_ps(dst.add(18), c3);
        _mm_storel_epi64(dst.add(22) as *mut __m128i, _mm_srli_si128::<8>(t5));
    }
}

/// Packs 6 rows × 8 columns of `A` (row stride `k`) into `[8, 6]` contiguous floats using
/// AVX2 8-wide loads and software prefetching.
///
/// # Safety
///
/// Caller must ensure AVX2 support, `src` has 6 readable rows of `>= 8` floats at stride `k`,
/// and `dst` has `>= 48` writable floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_a_6x8_avx2(src: *const f32, k: usize, dst: *mut f32) {
    use std::arch::x86_64::*;

    // SAFETY: Caller guarantees 6x8 source bounds and 48-float destination bounds.
    unsafe {
        let s0 = src;
        let s1 = src.add(k);
        let s2 = src.add(2 * k);
        let s3 = src.add(3 * k);
        let s4 = src.add(4 * k);
        let s5 = src.add(5 * k);

        _mm_prefetch(s0.add(32) as *const i8, _MM_HINT_T0);
        _mm_prefetch(s1.add(32) as *const i8, _MM_HINT_T0);
        _mm_prefetch(s2.add(32) as *const i8, _MM_HINT_T0);
        _mm_prefetch(s3.add(32) as *const i8, _MM_HINT_T0);
        _mm_prefetch(s4.add(32) as *const i8, _MM_HINT_T0);
        _mm_prefetch(s5.add(32) as *const i8, _MM_HINT_T0);

        let r0 = _mm256_loadu_ps(s0);
        let r1 = _mm256_loadu_ps(s1);
        let r2 = _mm256_loadu_ps(s2);
        let r3 = _mm256_loadu_ps(s3);
        let r4 = _mm256_loadu_ps(s4);
        let r5 = _mm256_loadu_ps(s5);

        store_6x4_transposed(
            _mm256_castps256_ps128(r0),
            _mm256_castps256_ps128(r1),
            _mm256_castps256_ps128(r2),
            _mm256_castps256_ps128(r3),
            _mm256_castps256_ps128(r4),
            _mm256_castps256_ps128(r5),
            dst,
        );
        store_6x4_transposed(
            _mm256_extractf128_ps(r0, 1),
            _mm256_extractf128_ps(r1, 1),
            _mm256_extractf128_ps(r2, 1),
            _mm256_extractf128_ps(r3, 1),
            _mm256_extractf128_ps(r4, 1),
            _mm256_extractf128_ps(r5, 1),
            dst.add(24),
        );
    }
}

/// Packs 6 rows × 4 columns of `A` (row stride `k`) into `[4, 6]` contiguous floats.
///
/// # Safety
///
/// Caller must ensure AVX2 support, `src` has 6 readable rows of `>= 4` floats at stride `k`,
/// and `dst` has `>= 24` writable floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_a_6x4_avx2(src: *const f32, k: usize, dst: *mut f32) {
    use std::arch::x86_64::*;

    // SAFETY: Caller guarantees 6x4 source bounds and 24-float destination bounds.
    unsafe {
        store_6x4_transposed(
            _mm_loadu_ps(src),
            _mm_loadu_ps(src.add(k)),
            _mm_loadu_ps(src.add(2 * k)),
            _mm_loadu_ps(src.add(3 * k)),
            _mm_loadu_ps(src.add(4 * k)),
            _mm_loadu_ps(src.add(5 * k)),
            dst,
        );
    }
}

/// Packs `B^T[n0..n0+cols, kk..kk+kc]` (`B` is `[n, k]` row-major) into
/// contiguous `[ceil(cols/16), kc, 16]` panels.
#[allow(clippy::too_many_arguments)]
fn pack_b_nt_panels(
    b: &[f32],
    k: usize,
    n0: usize,
    kk: usize,
    cols: usize,
    kc: usize,
    use_avx2: bool,
    dst: &mut [f32],
) {
    let n_panels = cols.div_ceil(16);
    for np in 0..n_panels {
        let c0 = np * 16;
        let cn = (cols - c0).min(16);
        let panel = &mut dst[np * kc * 16..(np + 1) * kc * 16];
        if cn == 16 {
            let mut p = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                while p + 8 <= kc {
                    // SAFETY: `use_avx2` verified AVX2+FMA; `p + 8 <= kc` and `cn == 16`
                    // guarantee all 16 rows x 8 cols of `B` and `panel[p*16..(p+8)*16]` are in bounds.
                    unsafe {
                        transpose_16x8_nt_avx2(
                            b.as_ptr().add((n0 + c0) * k + kk + p),
                            k,
                            panel.as_mut_ptr().add(p * 16),
                        );
                    }
                    p += 8;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = use_avx2;

            while p < kc {
                let o = p * 16;
                for j in 0..16 {
                    panel[o + j] = b[(n0 + c0 + j) * k + kk + p];
                }
                p += 1;
            }
        } else {
            for p in 0..kc {
                let o = p * 16;
                for j in 0..cn {
                    panel[o + j] = b[(n0 + c0 + j) * k + kk + p];
                }
                panel[o + cn..o + 16].fill(0.0);
            }
        }
    }
}

/// Transposes two `8x8` blocks (`16` rows x `8` contiguous `k` columns) from `src`
/// (row stride `k`) into contiguous `[8, 16]` `dst` using AVX2.
///
/// # Safety
///
/// Caller must ensure AVX2 is supported, `src` has at least `16` rows of `>= 8`
/// elements separated by stride `k`, and `dst` has at least `128` writable floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_16x8_nt_avx2(src: *const f32, k: usize, dst: *mut f32) {
    use std::arch::x86_64::*;

    // SAFETY: Caller guarantees 16x8 reads at `src` and 128-float writes at `dst`.
    unsafe {
        for half in 0..2 {
            let s = src.add(half * 8 * k);
            let r0 = _mm256_loadu_ps(s);
            let r1 = _mm256_loadu_ps(s.add(k));
            let r2 = _mm256_loadu_ps(s.add(2 * k));
            let r3 = _mm256_loadu_ps(s.add(3 * k));
            let r4 = _mm256_loadu_ps(s.add(4 * k));
            let r5 = _mm256_loadu_ps(s.add(5 * k));
            let r6 = _mm256_loadu_ps(s.add(6 * k));
            let r7 = _mm256_loadu_ps(s.add(7 * k));

            let t0 = _mm256_unpacklo_ps(r0, r1);
            let t1 = _mm256_unpackhi_ps(r0, r1);
            let t2 = _mm256_unpacklo_ps(r2, r3);
            let t3 = _mm256_unpackhi_ps(r2, r3);
            let t4 = _mm256_unpacklo_ps(r4, r5);
            let t5 = _mm256_unpackhi_ps(r4, r5);
            let t6 = _mm256_unpacklo_ps(r6, r7);
            let t7 = _mm256_unpackhi_ps(r6, r7);

            let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

            let d = dst.add(half * 8);
            _mm256_storeu_ps(d, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(d.add(16), _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(d.add(32), _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(d.add(48), _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(d.add(64), _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(d.add(80), _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(d.add(96), _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(d.add(112), _mm256_permute2f128_ps(s3, s7, 0x31));
        }
    }
}

/// Packs `B[kk..kk+kc, n0..n0+cols]` (`B` is `[k, n]` row-major) into
/// contiguous `[ceil(cols/16), kc, 16]` panels.
fn pack_b_nn_panels(
    b: &[f32],
    n: usize,
    n0: usize,
    kk: usize,
    cols: usize,
    kc: usize,
    dst: &mut [f32],
) {
    let n_panels = cols.div_ceil(16);
    for np in 0..n_panels {
        let c0 = np * 16;
        let cn = (cols - c0).min(16);
        let panel = &mut dst[np * kc * 16..(np + 1) * kc * 16];
        if cn == 16 {
            for p in 0..kc {
                let src_off = (kk + p) * n + n0 + c0;
                panel[p * 16..(p + 1) * 16].copy_from_slice(&b[src_off..src_off + 16]);
            }
        } else {
            for p in 0..kc {
                let src_off = (kk + p) * n + n0 + c0;
                let o = p * 16;
                panel[o..o + cn].copy_from_slice(&b[src_off..src_off + cn]);
                panel[o + cn..o + 16].fill(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_6x16_panels(
    rows: usize,
    cols: usize,
    kc: usize,
    a_packed: &[f32],
    b_packed: &[f32],
    acc: &mut [f32],
    acc_stride: usize,
    first_k: bool,
    use_avx2: bool,
) {
    debug_assert!(rows == 0 || (rows - 1) * acc_stride + cols <= acc.len());
    // SAFETY: `acc` is exclusively borrowed and covers `[rows, cols]` at stride `acc_stride`.
    unsafe {
        compute_6x16_panels_ptr(
            rows,
            cols,
            kc,
            a_packed,
            b_packed,
            acc.as_mut_ptr(),
            acc_stride,
            first_k,
            use_avx2,
        );
    }
}

/// Pointer-based `6x16` panel sweep writing into a disjoint `[rows, cols]` rectangle
/// starting at `acc_ptr` with row stride `acc_stride`.
///
/// # Safety
///
/// Caller must ensure `a_packed.len() >= ceil(rows/6) * kc * 6`,
/// `b_packed.len() >= ceil(cols/16) * kc * 16`, and every element
/// `acc_ptr.add(r * acc_stride + c)` for `r in 0..rows, c in 0..cols` is valid
/// and uniquely owned by this thread.
#[allow(clippy::too_many_arguments)]
unsafe fn compute_6x16_panels_ptr(
    rows: usize,
    cols: usize,
    kc: usize,
    a_packed: &[f32],
    b_packed: &[f32],
    acc_ptr: *mut f32,
    acc_stride: usize,
    first_k: bool,
    use_avx2: bool,
) {
    let m_panels = rows.div_ceil(6);
    let n_panels = cols.div_ceil(16);

    for np in 0..n_panels {
        let c0 = np * 16;
        let cn = (cols - c0).min(16);
        let bp = &b_packed[np * kc * 16..(np + 1) * kc * 16];
        for mp in 0..m_panels {
            let r0 = mp * 6;
            let rm = (rows - r0).min(6);
            let ap = &a_packed[mp * kc * 6..(mp + 1) * kc * 6];
            if rm == 6 && cn == 16 {
                // SAFETY: `r0 + 5 < rows`, `c0 + 16 <= cols`, and rectangle is uniquely owned.
                let sub_ptr = unsafe { acc_ptr.add(r0 * acc_stride + c0) };
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2+FMA verified; `ap` has `kc*6`, `bp` has `kc*16`,
                    // and `sub_ptr` owns `6` rows of `16` at stride `acc_stride`.
                    unsafe {
                        kernel_6x16_avx2(kc, ap, bp, sub_ptr, acc_stride, first_k);
                    }
                    continue;
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = use_avx2;
                // SAFETY: `sub_ptr` owns `6` rows of `16` at stride `acc_stride`.
                unsafe {
                    kernel_6x16_scalar_ptr(kc, ap, bp, sub_ptr, acc_stride, first_k);
                }
            } else {
                let mut edge = [0.0f32; 6 * 16];
                if !first_k {
                    for r in 0..rm {
                        // SAFETY: `(r0 + r, c0..c0+cn)` is within `[rows, cols]`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                acc_ptr.add((r0 + r) * acc_stride + c0),
                                edge.as_mut_ptr().add(r * 16),
                                cn,
                            );
                        }
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2+FMA verified; `edge` is a 6x16 stack buffer with stride 16.
                    unsafe {
                        kernel_6x16_avx2(kc, ap, bp, edge.as_mut_ptr(), 16, first_k);
                    }
                } else {
                    // SAFETY: `edge` is a 6x16 stack buffer with stride 16.
                    unsafe {
                        kernel_6x16_scalar_ptr(kc, ap, bp, edge.as_mut_ptr(), 16, first_k);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                // SAFETY: `edge` is a 6x16 stack buffer with stride 16.
                unsafe {
                    kernel_6x16_scalar_ptr(kc, ap, bp, edge.as_mut_ptr(), 16, first_k);
                }

                for r in 0..rm {
                    // SAFETY: `(r0 + r, c0..c0+cn)` is within `[rows, cols]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            edge.as_ptr().add(r * 16),
                            acc_ptr.add((r0 + r) * acc_stride + c0),
                            cn,
                        );
                    }
                }
            }
        }
    }
}

/// 2× K-unrolled AVX2 + FMA `6x16` micro-kernel using 12 YMM accumulators, 2 B loads,
/// 6 A broadcasts, and software prefetching on `a_ptr` / `b_ptr`.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `ap.len() >= kc * 6`,
/// `bp.len() >= kc * 16`, and `acc_ptr` owns 6 rows of 16 floats at row stride `acc_stride`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_6x16_avx2(
    kc: usize,
    ap: &[f32],
    bp: &[f32],
    acc_ptr: *mut f32,
    acc_stride: usize,
    first_k: bool,
) {
    use std::arch::x86_64::*;

    debug_assert!(ap.len() >= kc * 6);
    debug_assert!(bp.len() >= kc * 16);

    let mut c00: __m256;
    let mut c01: __m256;
    let mut c10: __m256;
    let mut c11: __m256;
    let mut c20: __m256;
    let mut c21: __m256;
    let mut c30: __m256;
    let mut c31: __m256;
    let mut c40: __m256;
    let mut c41: __m256;
    let mut c50: __m256;
    let mut c51: __m256;

    if first_k {
        c00 = _mm256_setzero_ps();
        c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps();
        c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps();
        c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps();
        c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps();
        c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps();
        c51 = _mm256_setzero_ps();
    } else {
        // SAFETY: Caller guarantees 6 rows of 16 readable floats at stride `acc_stride`.
        unsafe {
            c00 = _mm256_loadu_ps(acc_ptr);
            c01 = _mm256_loadu_ps(acc_ptr.add(8));
            c10 = _mm256_loadu_ps(acc_ptr.add(acc_stride));
            c11 = _mm256_loadu_ps(acc_ptr.add(acc_stride + 8));
            c20 = _mm256_loadu_ps(acc_ptr.add(2 * acc_stride));
            c21 = _mm256_loadu_ps(acc_ptr.add(2 * acc_stride + 8));
            c30 = _mm256_loadu_ps(acc_ptr.add(3 * acc_stride));
            c31 = _mm256_loadu_ps(acc_ptr.add(3 * acc_stride + 8));
            c40 = _mm256_loadu_ps(acc_ptr.add(4 * acc_stride));
            c41 = _mm256_loadu_ps(acc_ptr.add(4 * acc_stride + 8));
            c50 = _mm256_loadu_ps(acc_ptr.add(5 * acc_stride));
            c51 = _mm256_loadu_ps(acc_ptr.add(5 * acc_stride + 8));
        }
    }

    let mut a_ptr = ap.as_ptr();
    let mut b_ptr = bp.as_ptr();
    let pairs = kc / 2;
    for _ in 0..pairs {
        // SAFETY: `2 * pairs <= kc`, `ap.len() >= kc * 6`, and `bp.len() >= kc * 16`.
        unsafe {
            _mm_prefetch(a_ptr.add(48) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b_ptr.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b_ptr.add(144) as *const i8, _MM_HINT_T0);

            // K step 0
            let b0 = _mm256_loadu_ps(b_ptr);
            let b1 = _mm256_loadu_ps(b_ptr.add(8));

            let a0 = _mm256_broadcast_ss(&*a_ptr);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*a_ptr.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*a_ptr.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*a_ptr.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*a_ptr.add(4));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);

            let a5 = _mm256_broadcast_ss(&*a_ptr.add(5));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);

            // K step 1
            let b0 = _mm256_loadu_ps(b_ptr.add(16));
            let b1 = _mm256_loadu_ps(b_ptr.add(24));

            let a0 = _mm256_broadcast_ss(&*a_ptr.add(6));
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*a_ptr.add(7));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*a_ptr.add(8));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*a_ptr.add(9));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*a_ptr.add(10));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);

            let a5 = _mm256_broadcast_ss(&*a_ptr.add(11));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);

            a_ptr = a_ptr.add(12);
            b_ptr = b_ptr.add(32);
        }
    }

    if (kc & 1) != 0 {
        // SAFETY: Final odd K step is within `ap` and `bp`.
        unsafe {
            let b0 = _mm256_loadu_ps(b_ptr);
            let b1 = _mm256_loadu_ps(b_ptr.add(8));

            let a0 = _mm256_broadcast_ss(&*a_ptr);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*a_ptr.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*a_ptr.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*a_ptr.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*a_ptr.add(4));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);

            let a5 = _mm256_broadcast_ss(&*a_ptr.add(5));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);
        }
    }

    // SAFETY: Caller guarantees 6 rows of 16 writable floats at stride `acc_stride`.
    unsafe {
        _mm256_storeu_ps(acc_ptr, c00);
        _mm256_storeu_ps(acc_ptr.add(8), c01);
        _mm256_storeu_ps(acc_ptr.add(acc_stride), c10);
        _mm256_storeu_ps(acc_ptr.add(acc_stride + 8), c11);
        _mm256_storeu_ps(acc_ptr.add(2 * acc_stride), c20);
        _mm256_storeu_ps(acc_ptr.add(2 * acc_stride + 8), c21);
        _mm256_storeu_ps(acc_ptr.add(3 * acc_stride), c30);
        _mm256_storeu_ps(acc_ptr.add(3 * acc_stride + 8), c31);
        _mm256_storeu_ps(acc_ptr.add(4 * acc_stride), c40);
        _mm256_storeu_ps(acc_ptr.add(4 * acc_stride + 8), c41);
        _mm256_storeu_ps(acc_ptr.add(5 * acc_stride), c50);
        _mm256_storeu_ps(acc_ptr.add(5 * acc_stride + 8), c51);
    }
}

/// Portable scalar fallback matching [`kernel_6x16_avx2`] on the exact same
/// contiguous packed panels.
///
/// # Safety
///
/// Caller must ensure `ap.len() >= kc * 6`, `bp.len() >= kc * 16`, and `acc_ptr`
/// owns 6 rows of 16 floats at row stride `acc_stride`.
unsafe fn kernel_6x16_scalar_ptr(
    kc: usize,
    ap: &[f32],
    bp: &[f32],
    acc_ptr: *mut f32,
    acc_stride: usize,
    first_k: bool,
) {
    let mut reg = [[0.0f32; 16]; 6];
    if !first_k {
        for (r, reg_row) in reg.iter_mut().enumerate() {
            // SAFETY: Caller guarantees 6 rows of 16 floats at stride `acc_stride`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    acc_ptr.add(r * acc_stride),
                    reg_row.as_mut_ptr(),
                    16,
                );
            }
        }
    }
    for p in 0..kc {
        let ao = p * 6;
        let bo = p * 16;
        let b_row = &bp[bo..bo + 16];
        for r in 0..6 {
            let av = ap[ao + r];
            for (dst, &bv) in reg[r].iter_mut().zip(b_row) {
                *dst += av * bv;
            }
        }
    }
    for (r, reg_row) in reg.iter().enumerate() {
        // SAFETY: Caller guarantees 6 rows of 16 writable floats at stride `acc_stride`.
        unsafe {
            std::ptr::copy_nonoverlapping(reg_row.as_ptr(), acc_ptr.add(r * acc_stride), 16);
        }
    }
}

/// Vectorized AVX2+FMA epilogue on a single contiguous row of `cols` elements.
///
/// Supports both out-of-place (`acc_ptr != dst_ptr`) and in-place (`acc_ptr == dst_ptr`)
/// execution, fusing `alpha`, `beta * C`, `bias`, and `relu` at 16 floats/iter.
///
/// # Safety
///
/// Caller must ensure CPU supports `avx2` and `fma`, `acc_ptr` has `cols` readable floats,
/// `dst_ptr` has `cols` writable floats, `c_ptr` (if `Some`) has `cols` readable floats,
/// and `bias_ptr` (if `Some`) has `cols` readable floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_epilogue_row_avx2(
    acc_ptr: *const f32,
    dst_ptr: *mut f32,
    c_ptr: Option<*const f32>,
    bias_ptr: Option<*const f32>,
    cols: usize,
    epi: &Epilogue<'_>,
) {
    use std::arch::x86_64::*;

    let valpha = _mm256_set1_ps(epi.alpha);
    let vbeta = _mm256_set1_ps(epi.beta);
    let vzero = _mm256_setzero_ps();
    let has_alpha = epi.alpha != 1.0;
    let has_c = epi.beta != 0.0 && c_ptr.is_some();

    let mut j = 0usize;
    while j + 16 <= cols {
        // SAFETY: `j + 16 <= cols` keeps all 16-float accesses in bounds.
        unsafe {
            let mut v0 = _mm256_loadu_ps(acc_ptr.add(j));
            let mut v1 = _mm256_loadu_ps(acc_ptr.add(j + 8));
            if has_alpha {
                v0 = _mm256_mul_ps(v0, valpha);
                v1 = _mm256_mul_ps(v1, valpha);
            }
            if has_c {
                if let Some(cp) = c_ptr {
                    v0 = _mm256_fmadd_ps(vbeta, _mm256_loadu_ps(cp.add(j)), v0);
                    v1 = _mm256_fmadd_ps(vbeta, _mm256_loadu_ps(cp.add(j + 8)), v1);
                }
            }
            if let Some(bp) = bias_ptr {
                v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bp.add(j)));
                v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bp.add(j + 8)));
            }
            if epi.relu {
                v0 = _mm256_max_ps(v0, vzero);
                v1 = _mm256_max_ps(v1, vzero);
            }
            _mm256_storeu_ps(dst_ptr.add(j), v0);
            _mm256_storeu_ps(dst_ptr.add(j + 8), v1);
        }
        j += 16;
    }
    while j + 8 <= cols {
        // SAFETY: `j + 8 <= cols`.
        unsafe {
            let mut v0 = _mm256_loadu_ps(acc_ptr.add(j));
            if has_alpha {
                v0 = _mm256_mul_ps(v0, valpha);
            }
            if has_c {
                if let Some(cp) = c_ptr {
                    v0 = _mm256_fmadd_ps(vbeta, _mm256_loadu_ps(cp.add(j)), v0);
                }
            }
            if let Some(bp) = bias_ptr {
                v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bp.add(j)));
            }
            if epi.relu {
                v0 = _mm256_max_ps(v0, vzero);
            }
            _mm256_storeu_ps(dst_ptr.add(j), v0);
        }
        j += 8;
    }
    while j < cols {
        // SAFETY: `j < cols`.
        unsafe {
            let acc_v = *acc_ptr.add(j);
            let c_v = if has_c {
                c_ptr.map(|cp| *cp.add(j)).unwrap_or(0.0)
            } else {
                0.0
            };
            let bias_v = bias_ptr.map(|bp| *bp.add(j)).unwrap_or(0.0);
            *dst_ptr.add(j) = epi.apply(acc_v, c_v, bias_v);
        }
        j += 1;
    }
}

/// Applies non-identity `Epilogue` in place over a `[rows, cols]` rectangle in `d`
/// (starting at `d_sub_ptr`, row stride `n`), using AVX2 when available.
///
/// # Safety
///
/// Caller must ensure `d_sub_ptr` owns `[rows, cols]` at stride `n`, `c` (if `Some` and
/// `epi.beta != 0.0`) has length `>= (m0 + rows) * n`, and `epi.bias` (if `Some`) has
/// length `>= n0 + cols`.
#[allow(clippy::too_many_arguments)]
unsafe fn apply_epilogue_inplace(
    d_sub_ptr: *mut f32,
    rows: usize,
    cols: usize,
    m0: usize,
    n0: usize,
    n: usize,
    c: Option<&[f32]>,
    epi: &Epilogue<'_>,
    use_avx2: bool,
) {
    let bias_ptr = epi.bias.map(|b| {
        // SAFETY: `n0 + cols <= b.len()`.
        unsafe { b.as_ptr().add(n0) }
    });
    for i in 0..rows {
        // SAFETY: Row `i` in `[0..rows]` is exclusively owned.
        let d_row_ptr = unsafe { d_sub_ptr.add(i * n) };
        let c_ptr = if epi.beta != 0.0 {
            c.map(|cv| {
                // SAFETY: `(m0 + i) * n + n0 + cols <= cv.len()`.
                unsafe { cv.as_ptr().add((m0 + i) * n + n0) }
            })
        } else {
            None
        };
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2+FMA verified and all pointers valid for `cols` elements.
            unsafe {
                apply_epilogue_row_avx2(d_row_ptr, d_row_ptr, c_ptr, bias_ptr, cols, epi);
            }
            continue;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx2;
        for j in 0..cols {
            // SAFETY: `j < cols`.
            unsafe {
                let acc_v = *d_row_ptr.add(j);
                let c_v = c_ptr.map(|cp| *cp.add(j)).unwrap_or(0.0);
                let bias_v = bias_ptr.map(|bp| *bp.add(j)).unwrap_or(0.0);
                *d_row_ptr.add(j) = epi.apply(acc_v, c_v, bias_v);
            }
        }
    }
}

/// Writes an accumulated `[rows, cols]` tile (row stride `bn`) to `[m0..m0+rows, n0..n0+cols]`
/// in `d` (row stride `n`), fusing `alpha`, `beta * C`, `bias`, and `relu` in AVX2 registers
/// (with portable scalar fallback).
///
/// # Safety
///
/// Caller must ensure `d` points to a `[m, n]` buffer where the rectangle
/// `[m0..m0+rows, n0..n0+cols]` is owned exclusively by this call, `acc.len() >= rows * bn`,
/// `c` (if `Some` and `beta != 0.0`) has length `>= (m0 + rows) * n`, and
/// `epi.bias` (if `Some`) has length `>= n0 + cols`.
#[allow(clippy::too_many_arguments)]
unsafe fn write_tile(
    acc: &[f32],
    bn: usize,
    rows: usize,
    cols: usize,
    m0: usize,
    n0: usize,
    n: usize,
    c: Option<&[f32]>,
    d: SendMutPtr,
    epi: &Epilogue<'_>,
    use_avx2: bool,
) {
    if epi.is_identity() {
        for i in 0..rows {
            let src = &acc[i * bn..i * bn + cols];
            // SAFETY: `[m0 + i, n0..n0 + cols]` is inside `d` and disjoint across tiles.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), d.get().add((m0 + i) * n + n0), cols);
            }
        }
        return;
    }

    let bias_ptr = epi.bias.map(|b| {
        // SAFETY: `n0 + cols <= b.len()`.
        unsafe { b.as_ptr().add(n0) }
    });
    for i in 0..rows {
        let acc_row = &acc[i * bn..i * bn + cols];
        // SAFETY: Row `m0 + i`, columns `n0..n0 + cols` is exclusively owned.
        let d_row_ptr = unsafe { d.get().add((m0 + i) * n + n0) };
        let c_ptr = if epi.beta != 0.0 {
            c.map(|cv| {
                // SAFETY: `(m0 + i) * n + n0 + cols <= cv.len()`.
                unsafe { cv.as_ptr().add((m0 + i) * n + n0) }
            })
        } else {
            None
        };
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2+FMA verified and all pointers valid for `cols` elements.
            unsafe {
                apply_epilogue_row_avx2(acc_row.as_ptr(), d_row_ptr, c_ptr, bias_ptr, cols, epi);
            }
            continue;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx2;
        for j in 0..cols {
            let acc_v = acc_row[j];
            // SAFETY: `j < cols` stays inside `[n0..n0 + cols]`.
            unsafe {
                let c_v = c_ptr.map(|cp| *cp.add(j)).unwrap_or(0.0);
                let bias_v = bias_ptr.map(|bp| *bp.add(j)).unwrap_or(0.0);
                *d_row_ptr.add(j) = epi.apply(acc_v, c_v, bias_v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] = (0..k).map(|p| a[i * k + p] * b[j * k + p]).sum();
            }
        }
        out
    }

    fn reference_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    out[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }
        out
    }

    fn matrices(m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 37 % 100) as f32) * 0.01 - 0.5)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| ((i * 53 % 100) as f32) * 0.01 - 0.5)
            .collect();
        (a, b)
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "mismatch at {i}: {g} vs {w}"
            );
        }
    }

    #[test]
    fn naive_matches_reference() {
        let (m, k, n) = (7, 5, 3);
        let (a, b) = matrices(m, k, n);
        let mut d = vec![0.0; m * n];
        gemm_nt_naive(&a, &b, &mut d, None, m, k, n);
        assert_close(&d, &reference_nt(&a, &b, m, k, n), 1e-5);
    }

    #[test]
    fn blocked_gemm_matches_naive_across_shapes_and_splits() {
        for (m, k, n) in [
            (1, 1, 1),
            (7, 5, 3),
            (13, 29, 31),
            (64, 32, 64),
            (100, 70, 33),
            (129, 65, 129),
        ] {
            let (a, b) = matrices(m, k, n);
            let mut naive = vec![0.0; m * n];
            gemm_nt_naive(&a, &b, &mut naive, None, m, k, n);

            for splits in [0usize, 2, 4] {
                let mut d = vec![0.0; m * n];
                let stats = gemm_nt(
                    &a,
                    &b,
                    &mut d,
                    None,
                    m,
                    k,
                    n,
                    Epilogue::default(),
                    GemmConfig {
                        splits,
                        num_threads: 4,
                        ..GemmConfig::default()
                    },
                )
                .unwrap();
                assert_eq!(stats.m, m);
                assert!(stats.threads >= 1);
                assert!(stats.tiles >= 1);
                assert_close(&d, &naive, 2e-5);
            }
        }
    }

    #[test]
    fn gemm_nn_into_matches_reference_across_ragged_and_large_shapes() {
        for (m, k, n) in [
            (1, 1, 1),
            (3, 19, 55),
            (7, 33, 49),
            (65, 129, 67),
            (131, 140, 145),
        ] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 29 % 97) as f32) * 0.01 - 0.45)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 43 % 89) as f32) * 0.01 - 0.4)
                .collect();
            let expected = reference_nn(&a, &b, m, k, n);
            for splits in [0usize, 2] {
                let mut d = vec![0.0; m * n];
                let stats = gemm_nn_into(
                    &a,
                    &b,
                    &mut d,
                    None,
                    m,
                    k,
                    n,
                    Epilogue::default(),
                    GemmConfig {
                        splits,
                        num_threads: 4,
                        ..GemmConfig::default()
                    },
                )
                .unwrap();
                assert!(stats.tiles >= 1);
                assert_close(&d, &expected, 3e-5);
            }
        }
    }

    #[test]
    fn epilogue_fuses_beta_bias_and_relu_with_non_static_bias() {
        let (m, k, n) = (16, 19, 21);
        let (a, b) = matrices(m, k, n);
        let c: Vec<f32> = (0..m * n).map(|i| (i % 5) as f32).collect();
        let bias: Vec<f32> = (0..n).map(|j| (j as f32) * 0.1 - 0.8).collect();
        let epi = Epilogue {
            alpha: 2.0,
            beta: 0.5,
            bias: Some(&bias),
            relu: true,
        };
        let mut d = vec![0.0; m * n];
        gemm_nt_into(
            &a,
            &b,
            &mut d,
            Some(&c),
            m,
            k,
            n,
            epi,
            GemmConfig::default(),
        )
        .unwrap();
        let mut naive = vec![0.0; m * n];
        gemm_nt_naive(&a, &b, &mut naive, Some(&c), m, k, n);
        let expected: Vec<f32> = (0..m * n)
            .map(|idx| {
                let j = idx % n;
                let v = 2.0 * (naive[idx] - c[idx]) + 0.5 * c[idx] + bias[j];
                v.max(0.0)
            })
            .collect();
        assert_close(&d, &expected, 1e-4);
    }

    #[test]
    fn split_k_partials_reduce_to_the_single_pass_result() {
        let (m, k, n) = (4, 64, 4);
        let (a, b) = matrices(m, k, n);
        let mut single = vec![0.0; m * n];
        let s1 = gemm_nt(
            &a,
            &b,
            &mut single,
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap();
        let mut split = vec![0.0; m * n];
        let s2 = gemm_nt(
            &a,
            &b,
            &mut split,
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig {
                splits: 8,
                num_threads: 8,
                ..GemmConfig::default()
            },
        )
        .unwrap();
        assert!(s1.splits >= 1);
        assert!(s2.splits > 1);
        assert_close(&split, &single, 1e-5);
        assert!(s2.load_balance() > 0.0 && s2.load_balance() <= 1.0);
    }

    #[test]
    fn empty_problem_is_a_no_op() {
        let stats = gemm_nt(
            &[],
            &[],
            &mut [],
            None,
            0,
            4,
            4,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap();
        assert_eq!(stats.tiles, 0);
    }

    #[test]
    fn invalid_shapes_and_overflow_return_err_without_panicking() {
        let (a, b) = matrices(4, 4, 4);
        let mut d = vec![0.0; 16];
        let err_a = gemm_nt_into(
            &a[..10],
            &b,
            &mut d,
            None,
            4,
            4,
            4,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap_err();
        assert!(err_a.contains("shape mismatch"), "{err_a}");

        let err_b = gemm_nn_into(
            &a,
            &b[..10],
            &mut d,
            None,
            4,
            4,
            4,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap_err();
        assert!(err_b.contains("shape mismatch"), "{err_b}");

        let err_d = gemm_nt_into(
            &a,
            &b,
            &mut d[..8],
            None,
            4,
            4,
            4,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap_err();
        assert!(err_d.contains("shape mismatch"), "{err_d}");

        let err_bias = gemm_nt_into(
            &a,
            &b,
            &mut d,
            None,
            4,
            4,
            4,
            Epilogue {
                bias: Some(&[1.0; 3]),
                ..Epilogue::default()
            },
            GemmConfig::default(),
        )
        .unwrap_err();
        assert!(err_bias.contains("bias shape mismatch"), "{err_bias}");

        let err_ovf = gemm_nt_into(
            &[],
            &[],
            &mut [],
            None,
            usize::MAX,
            2,
            2,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap_err();
        assert!(err_ovf.contains("overflow"), "{err_ovf}");
    }

    #[test]
    fn invalid_tile_shape_is_rejected() {
        let (a, b) = matrices(8, 8, 8);
        let mut d = vec![0.0; 64];
        let err = gemm_nt(
            &a,
            &b,
            &mut d,
            None,
            8,
            8,
            8,
            Epilogue::default(),
            GemmConfig {
                tile: TileShape {
                    threadblock: (96, 128, 32),
                    ..TileShape::f32_default()
                },
                ..GemmConfig::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("multiple of the warp tile"), "{err}");
    }

    #[test]
    fn scalar_and_avx2_6x16_kernels_agree() {
        let (rows, cols, kc): (usize, usize, usize) = (13, 35, 19);
        let a: Vec<f32> = (0..rows * kc)
            .map(|i| ((i * 13 % 47) as f32) * 0.05 - 1.1)
            .collect();
        let b_nt: Vec<f32> = (0..cols * kc)
            .map(|i| ((i * 17 % 53) as f32) * 0.04 - 0.9)
            .collect();
        let m_panels = rows.div_ceil(6);
        let n_panels = cols.div_ceil(16);
        let mut ap_scalar = vec![0.0f32; m_panels * kc * 6];
        let mut ap_simd = vec![0.0f32; m_panels * kc * 6];
        let mut bp_scalar = vec![0.0f32; n_panels * kc * 16];
        let mut bp_simd = vec![0.0f32; n_panels * kc * 16];
        pack_a_panels(&a, kc, 0, 0, rows, kc, false, &mut ap_scalar);
        pack_a_panels(&a, kc, 0, 0, rows, kc, has_avx2_fma(), &mut ap_simd);
        assert_close(&ap_simd, &ap_scalar, 1e-6);

        pack_b_nt_panels(&b_nt, kc, 0, 0, cols, kc, false, &mut bp_scalar);
        pack_b_nt_panels(&b_nt, kc, 0, 0, cols, kc, has_avx2_fma(), &mut bp_simd);
        assert_close(&bp_simd, &bp_scalar, 1e-6);

        let bn = 64;
        let mut acc_scalar = vec![0.0f32; rows * bn];
        let mut acc_simd = vec![0.0f32; rows * bn];
        compute_6x16_panels(
            rows,
            cols,
            kc,
            &ap_scalar,
            &bp_scalar,
            &mut acc_scalar,
            bn,
            true,
            false,
        );
        compute_6x16_panels(
            rows,
            cols,
            kc,
            &ap_simd,
            &bp_simd,
            &mut acc_simd,
            bn,
            true,
            has_avx2_fma(),
        );
        assert_close(&acc_simd, &acc_scalar, 1e-5);
    }

    #[test]
    fn decode_micro_kernels_match_reference_across_strips_and_parallel_ranges() {
        for &(m, k, n) in &[
            (1usize, 37usize, 19usize),
            (1, 512, 96),  // parallel small-n decode GEMV
            (1, 512, 260), // parallel wide decode GEMV
            (2, 65, 35),
            (3, 67, 37),
            (4, 71, 38),
            (5, 49, 27), // strip of 4 + strip of 1
            (9, 53, 33), // 2 strips of 4 + strip of 1
        ] {
            let (a, b) = matrices(m, k, n);
            let c: Vec<f32> = (0..m * n)
                .map(|i| ((i * 7 % 19) as f32) * 0.1 - 0.9)
                .collect();
            let bias: Vec<f32> = (0..n)
                .map(|j| ((j * 11 % 23) as f32) * 0.05 - 0.5)
                .collect();

            // Raw micro-kernel with residual C
            let mut d_raw = vec![0.0f32; m * n];
            gemm_nt_micro(&a, &b, &mut d_raw, Some(&c), m, k, n);
            let mut naive = vec![0.0f32; m * n];
            gemm_nt_naive(&a, &b, &mut naive, Some(&c), m, k, n);
            assert_close(&d_raw, &naive, 5e-5);

            // Micro-kernel with fused alpha/beta/bias/relu epilogue
            let epi = Epilogue {
                alpha: 1.5,
                beta: 0.25,
                bias: Some(&bias),
                relu: true,
            };
            let mut d_epi = vec![0.0f32; m * n];
            gemm_nt_micro_epilogue_impl(&a, &b, &mut d_epi, Some(&c), m, k, n, epi, false);
            let expected: Vec<f32> = (0..m * n)
                .map(|idx| {
                    let j = idx % n;
                    epi.apply(naive[idx] - c[idx], c[idx], bias[j])
                })
                .collect();
            assert_close(&d_epi, &expected, 5e-5);
        }
    }

    #[test]
    fn blis_macro_blocked_gemm_and_parallel_split_k_with_epilogue_match_reference() {
        // Crosses BLIS_KC (256) and BLIS_NC (512) with ragged edges.
        let (m, k, n) = (135, 300, 540);
        let (a, b_nt) = matrices(m, k, n);
        let c: Vec<f32> = (0..m * n)
            .map(|i| ((i * 13 % 29) as f32) * 0.05 - 0.7)
            .collect();
        let bias: Vec<f32> = (0..n)
            .map(|j| ((j * 17 % 31) as f32) * 0.05 - 0.75)
            .collect();
        let epi = Epilogue {
            alpha: 1.25,
            beta: 0.5,
            bias: Some(&bias),
            relu: true,
        };

        let mut naive = vec![0.0f32; m * n];
        gemm_nt_naive(&a, &b_nt, &mut naive, None, m, k, n);
        let expected: Vec<f32> = (0..m * n)
            .map(|idx| epi.apply(naive[idx], c[idx], bias[idx % n]))
            .collect();

        // BLIS splits == 1 path
        let mut d_blis = vec![0.0f32; m * n];
        gemm_nt_into(
            &a,
            &b_nt,
            &mut d_blis,
            Some(&c),
            m,
            k,
            n,
            epi,
            GemmConfig {
                splits: 1,
                num_threads: 4,
                ..GemmConfig::default()
            },
        )
        .unwrap();
        assert_close(&d_blis, &expected, 2e-4);

        // Parallel Split-K reduction path with multiple tiles + vectorized epilogue
        let mut d_split = vec![0.0f32; m * n];
        let stats = gemm_nt_into(
            &a,
            &b_nt,
            &mut d_split,
            Some(&c),
            m,
            k,
            n,
            epi,
            GemmConfig {
                splits: 3,
                num_threads: 4,
                ..GemmConfig::default()
            },
        )
        .unwrap();
        assert!(stats.splits > 1);
        assert_close(&d_split, &expected, 2e-4);
    }

    #[test]
    fn nested_gemm_inside_parallel_for_completes_without_deadlock() {
        let (m, k, n) = (130, 64, 130);
        let (a, b) = matrices(m, k, n);
        let mut expected = vec![0.0f32; m * n];
        gemm_nt_into(
            &a,
            &b,
            &mut expected,
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap();

        let results = std::sync::Mutex::new(Vec::new());
        crate::perf::parallel_for(4, 4, |_| {
            let mut d = vec![0.0f32; m * n];
            gemm_nt_into(
                &a,
                &b,
                &mut d,
                None,
                m,
                k,
                n,
                Epilogue::default(),
                GemmConfig::default(),
            )
            .unwrap();
            results.lock().unwrap().push(d);
        });
        for got in results.into_inner().unwrap() {
            assert_close(&got, &expected, 1e-5);
        }
    }

    #[test]
    fn k_zero_validates_inputs_and_evaluates_epilogue() {
        let (m, n) = (3, 5);
        let c = vec![
            -2.0, 1.0, 0.5, -4.0, 3.0, 1.0, -1.0, 2.0, 0.0, -0.5, 4.0, -3.0, 1.5, 2.5, -2.5,
        ];
        let bias = [0.5, -1.5, 1.0, 2.0, -0.5];
        let epi = Epilogue {
            alpha: 2.0,
            beta: 1.5,
            bias: Some(&bias),
            relu: true,
        };

        let mut d_nt = vec![999.0; m * n];
        let stats_nt = gemm_nt_into(
            &[],
            &[],
            &mut d_nt,
            Some(&c),
            m,
            0,
            n,
            epi,
            GemmConfig::default(),
        )
        .unwrap();
        assert!(stats_nt.tiles >= 1);
        assert_eq!(stats_nt.k, 0);

        let mut d_nn = vec![999.0; m * n];
        let stats_nn = gemm_nn_into(
            &[],
            &[],
            &mut d_nn,
            Some(&c),
            m,
            0,
            n,
            epi,
            GemmConfig::default(),
        )
        .unwrap();
        assert!(stats_nn.tiles >= 1);

        let mut expected = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                expected[i * n + j] = epi.apply(0.0, c[i * n + j], bias[j]);
            }
        }
        assert_close(&d_nt, &expected, 1e-6);
        assert_close(&d_nn, &expected, 1e-6);

        // Identity epilogue with k == 0 must still overwrite stale sentinel values with 0.0.
        let mut d_zero = vec![777.0; m * n];
        gemm_nt_into(
            &[],
            &[],
            &mut d_zero,
            None,
            m,
            0,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .unwrap();
        assert!(d_zero.iter().all(|&v| v == 0.0));

        // Mismatched a / b / c / bias lengths must fail even when k == 0.
        assert!(gemm_nt_into(
            &[1.0; 5],
            &[],
            &mut d_zero,
            None,
            m,
            0,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .is_err());
        assert!(gemm_nn_into(
            &[],
            &[1.0; 2],
            &mut d_zero,
            None,
            m,
            0,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .is_err());
        assert!(gemm_nt_into(
            &[],
            &[],
            &mut d_zero,
            Some(&[1.0; 2]),
            m,
            0,
            n,
            Epilogue::default(),
            GemmConfig::default(),
        )
        .is_err());
        assert!(gemm_nt_into(
            &[],
            &[],
            &mut d_zero,
            None,
            m,
            0,
            n,
            Epilogue {
                bias: Some(&[1.0; 2]),
                ..Epilogue::default()
            },
            GemmConfig::default(),
        )
        .is_err());
    }

    #[test]
    fn split_k_keeps_caller_gemm_scratch_unborrowed_for_worker_zero() {
        let (m, k, n) = (64, 128, 64);
        let (a, b) = matrices(m, k, n);
        let mut d = vec![0.0; m * n];
        let stats = gemm_nt_into(
            &a,
            &b,
            &mut d,
            None,
            m,
            k,
            n,
            Epilogue::default(),
            GemmConfig {
                splits: 4,
                num_threads: 2,
                ..GemmConfig::default()
            },
        )
        .unwrap();
        assert!(stats.splits > 1);
        // Verify GEMM_SCRATCH on this thread was populated by worker 0 / reduction and not left borrowed.
        GEMM_SCRATCH.with(|cell| {
            let guard = cell
                .try_borrow_mut()
                .expect("GEMM_SCRATCH should be unborrowed");
            assert!(guard.acc.capacity() >= 64 * 64);
        });
        SPLIT_K_SCRATCH.with(|cell| {
            let guard = cell
                .try_borrow_mut()
                .expect("SPLIT_K_SCRATCH should be unborrowed");
            assert!(!guard.units.is_empty());
        });
    }
}
