//! Ported from Python: `dragha_engine-src/dragha_engine/model_executor/layers/linear.py`
//!
//! `ReplicatedLinear`, `get_fp8_casting_granularity`, `get_fp8_cast_params`, `bf16_gemm_nt`.
//! CPU `f32` reference implementation; no GPU/torch, no external crates.
//!
//! ## Original -> CPU mapping
//!
//! Original `ReplicatedLinear` (a `torch.nn.Module`):
//! * `weight`: `torch.nn.Parameter` shape `(output_size, input_size)`, `reconstruct_param`-ed
//!   (rebuild `Parameter(requires_grad=False)`, share `.data`, carry `.sf`; a no-op here).
//! * `bias`: optional `torch.nn.Parameter` shape `(output_size,)`, else `None`.
//! * `use_fp32_output`: emit FP32 output instead of input dtype. In the original this requires
//!   bf16 weight (`assert not use_fp32_output` otherwise) and targets GPU `bf16_gemm_nt`.
//!   **GPU-only**; this CPU port is `f32`-only so output is always `f32`.
//! * `forward(x, out_acc=None)` -> `apply_weight(x, self.bias, out_acc)`.
//!
//! `apply_weight` dispatches on `weight.dtype`:
//! * `torch.bfloat16` -> `apply_weight_bf16` -> `bf16_gemm_nt` (DeepGEMM) then `out += bias`.
//! * `element_size() == 1` (FP8 `float8_e4m3fn`, with `weight.sf` scale factors transformed
//!   via `deep_gemm.transform_sf_into_required_layout(..., recipe=(1, g, g))`, `g ==
//!   get_fp8_casting_granularity() == 32`) -> `apply_weight_fp8` ->
//!   `tile_kernels.quant.per_token_cast(x, **get_fp8_cast_params())` +
//!   `deep_gemm.fp8_fp4_gemm_nt(..., recipe=(1, 1, g))`. **GPU-only FP8**; not ported.
//!
//! ## `bf16_gemm_nt` -> `gemm_nt`
//!
//! Original `bf16_gemm_nt(a, b, d, c=None)` calls `deep_gemm.bf16_gemm_nt(a, b, d, c)`
//! (DeepGEMM bf16 GEMM, "NT": `a` row-major `[m, k]`, `b` `[n, k]` i.e. `b^T`; computes
//! `d = a @ b^T (+ c)`, bf16 in / fp32-accumulate; `c` optional accumulation `[m, n]`;
//! in-place accumulate supported when `d` and `c` alias). Returns `None`; writes `d`.
//!
//! On CPU `f32`, [`gemm_nt`] reproduces the numerics with the original 4-arg signature
//! `gemm_nt(a, b, d, c)`: `d[i, j] = sum_p a[i, p] * b[j, p] + c[i, j]` (`c=None` -> `+0`).
//! Shapes travel with the [`Matrix`] values. `c` is read (snapshotted) before writing `d`,
//! so accumulation semantics are preserved. [`gemm_nt_flat`] is the same on raw `&[f32]`
//! with explicit `m`/`k`/`n`. [`bf16_gemm_nt`] is kept as an alias name.
//!
//! GPU-only plumbing not ported: `_OUTPUT_ALIGNMENT_BYTES = 32`, `_allocate_output`
//! (aligned/padded output allocation + slice), `_has_aligned_output_stride`, `_flatten_output`
//! (`as_strided`), `_align_output`, output pre-allocation `out`/`out_acc`, `apply_weight_fp8`,
//! `apply_weight_bf16`'s `out_acc` fast path. The task-named CPU linear is `forward(x, weight, bias)`.
//! Also see `get_fp8_cast_params` docs.

/// `_OUTPUT_ALIGNMENT_BYTES`. Output allocation alignment (GPU); documented, unused on CPU.
pub const OUTPUT_ALIGNMENT_BYTES: usize = 32;

/// `get_fp8_casting_granularity()`. FP8 per-channel casting granularity (elements per scale factor).
pub const FP8_CASTING_GRANULARITY: usize = 32;

/// `get_fp8_casting_granularity=32`.
pub fn get_fp8_casting_granularity() -> usize {
    FP8_CASTING_GRANULARITY
}

/// GPU FP8 casting recipe returned by `get_fp8_cast_params()`.
///
/// **GPU-only** (feeds DeepGEMM/tilelang FP8 kernels); provided here for completeness.
/// Original `dict[str, Any]` keys map to fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp8CastParams {
    /// `fmt`: `"e4m3"` (float8_e4m3fn).
    pub fmt: String,
    /// `num_per_channels`: `get_fp8_casting_granularity()` == 32.
    pub num_per_channels: usize,
    /// `round_sf`: round scale factors. `true`.
    pub round_sf: bool,
    /// `use_packed_ue8m0`: packed ue8m0 scale factors. `true`.
    pub use_packed_ue8m0: bool,
    /// `use_tma_aligned_col_major_sf`: TMA-aligned column-major sf layout. `true`.
    pub use_tma_aligned_col_major_sf: bool,
}

/// `get_fp8_cast_params()`.
///
/// ```text
/// {"fmt": "e4m3", "num_per_channels": get_fp8_casting_granularity(), "round_sf": True,
///  "use_packed_ue8m0": True, "use_tma_aligned_col_major_sf": True}
/// ```
pub fn get_fp8_cast_params() -> Fp8CastParams {
    Fp8CastParams {
        fmt: "e4m3".to_string(),
        num_per_channels: get_fp8_casting_granularity(),
        round_sf: true,
        use_packed_ue8m0: true,
        use_tma_aligned_col_major_sf: true,
    }
}

/// Minimal dense row-major `f32` matrix. `data` length `rows * cols`. No external crates.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Row-major `f32` elements of length `rows * cols`.
    pub data: Vec<f32>,
}

impl Matrix {
    /// Construct a matrix from `rows`, `cols`, and row-major `data`.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols, "data length must be rows * cols");
        Self { rows, cols, data }
    }

    /// Construct a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Return element `(i, j)` in row-major order.
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.cols + j]
    }
}

/// CPU equivalent of `bf16_gemm_nt` / DeepGEMM `bf16_gemm_nt(a, b, d, c)`. Original name kept.
///
/// See [`gemm_nt`].
pub fn bf16_gemm_nt(a: &Matrix, b: &Matrix, d: &mut Matrix, c: Option<&Matrix>) {
    gemm_nt(a, b, d, c);
}

/// CPU equivalent of `bf16_gemm_nt`, named `gemm_nt(a, b, d, c)`.
///
/// Computes `d = a @ b^T + c` in `f32` (original: bf16 inputs, fp32 accumulate, `c` optional):
/// * `a`: `[m, k]`, * `b`: `[n, k]` (i.e. `b^T` on the right; "NT" = A normal, B transposed),
/// * `d`: `[m, n]` output written in place, * `c`: optional accumulation `[m, n]`, `None` -> `+0`.
///   `c` is snapshotted before `d` is written, so `d == c` accumulation works.
///
/// Panics on shape mismatch (original asserts via torch shapes / DeepGEMM).
pub fn gemm_nt(a: &Matrix, b: &Matrix, d: &mut Matrix, c: Option<&Matrix>) {
    let (m, k) = (a.rows, a.cols);
    assert_eq!(b.cols, k, "b.cols must equal a.cols (k); b is [n, k]");
    let n = b.rows;
    assert_eq!(d.rows, m, "d.rows must equal a.rows (m)");
    assert_eq!(d.cols, n, "d.cols must equal b.rows (n)");
    if let Some(cv) = c {
        assert_eq!(cv.rows, m, "c.rows must equal m");
        assert_eq!(cv.cols, n, "c.cols must equal n");
    }
    gemm_nt_flat(
        &a.data,
        &b.data,
        &mut d.data,
        c.map(|mat| mat.data.as_slice()),
        m,
        k,
        n,
    );
}

/// `gemm_nt` on raw row-major slices with explicit dims. `d = a @ b^T + c`.
///
/// `a` `[m,k]`, `b` `[n,k]`, `d` `[m,n]`, `c` optional `[m,n]`. `c` snapshotted before writing `d`.
pub fn gemm_nt_flat(
    a: &[f32],
    b: &[f32],
    d: &mut [f32],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) {
    assert_eq!(a.len(), m * k, "a must be [m, k]");
    assert_eq!(b.len(), n * k, "b must be [n, k]");
    assert_eq!(d.len(), m * n, "d must be [m, n]");
    if let Some(cv) = c {
        assert_eq!(cv.len(), m * n, "c must be [m, n]");
    }
    // Adaptive dispatch: small decode / GEMV shapes avoid the thread spawning
    // and tile-staging overhead of the CUTLASS-structured path; large prefill
    // shapes benefit from the tiled, pipelined `perf::gemm::gemm_nt`.
    if crate::perf::gemm::use_micro_kernel(m, k, n) {
        crate::perf::gemm::gemm_nt_micro(a, b, d, c, m, k, n);
        return;
    }
    // Invariant: all slice lengths (`a`, `b`, `d`, `c`) were validated against `(m, k, n)` above
    // and `GemmConfig::default()` is valid, so `perf::gemm::gemm_nt` cannot fail here.
    let _ = crate::perf::gemm::gemm_nt(
        a,
        b,
        d,
        c,
        m,
        k,
        n,
        crate::perf::gemm::Epilogue::with_beta(if c.is_some() { 1.0 } else { 0.0 }),
        crate::perf::gemm::GemmConfig::default(),
    )
    .expect("gemm_nt: tiled path must accept validated shapes");
}

/// Replicated linear layer (no tensor parallelism; full weight on every rank in the original).
///
/// `weight`: `(output_size, input_size)` row-major `f32`. `bias`: optional `(output_size,)`.
/// (`use_fp32_output`, `apply_weight_fp8`, FP8 `.sf`, `reconstruct_param` are GPU/torch-only.)
#[derive(Clone, Debug, PartialEq)]
pub struct ReplicatedLinear {
    /// input dimension.
    pub input_size: usize,
    /// output dimension.
    pub output_size: usize,
    /// `weight`, shape `(output_size, input_size)`, row-major.
    pub weight: Vec<f32>,
    /// optional `bias`, shape `(output_size,)`.
    pub bias: Option<Vec<f32>>,
    /// original `use_fp32_output`; CPU is `f32`-only. **GPU-only** effect in original.
    pub use_fp32_output: bool,
}

impl ReplicatedLinear {
    /// `ReplicatedLinear(input_size, output_size, weight=..., bias=None)`.
    ///
    /// `weight.len() == output_size * input_size`. (Original `weight` dtype bf16/fp8 asserts
    /// don't apply; CPU `f32`. Original keyword-only `weight`, `bias`.)
    pub fn new(
        input_size: usize,
        output_size: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(
            weight.len(),
            output_size * input_size,
            "weight.shape must be (output_size, input_size)"
        );
        if let Some(b) = &bias {
            assert_eq!(b.len(), output_size, "bias.shape must be (output_size,)");
        }
        Self {
            input_size,
            output_size,
            weight,
            bias,
            use_fp32_output: false,
        }
    }

    /// **CPU linear `forward(x, weight, bias)`**: `out = x @ weight^T + bias`.
    ///
    /// Original `forward(x, out_acc=None)` on GPU dispatches `apply_weight` (bf16 GEMM /
    /// FP8 GEMM) using member `weight`/`bias`; the task-named CPU linear takes weight explicitly.
    /// * `x`: flat row-major `[.., in_features]`; length a multiple of `in_features`
    ///   (`m = x.len() / in_features` rows; original `m_shape`).
    /// * `weight`: shape `(out_features, in_features)` rows (`&[Vec<f32>]`, original `(n, k)`).
    /// * `bias`: optional `(out_features,)`, added after the GEMM (original `out += bias`).
    ///
    /// Output `[m, out_features]` flat `f32` (original `m_shape + (output_size,)`).
    /// (Original `out_acc` accumulation -> use [`gemm_nt`] with `c = Some`.)
    pub fn forward(x: &[f32], weight: &[Vec<f32>], bias: Option<&[f32]>) -> Vec<f32> {
        assert!(!weight.is_empty(), "weight must have output_size rows");
        let out_features = weight.len();
        let in_features = weight[0].len();
        assert!(
            weight.iter().all(|row| row.len() == in_features),
            "weight rows must all have in_features entries"
        );
        assert!(in_features > 0, "in_features must be positive");
        assert!(
            x.len().is_multiple_of(in_features),
            "x length must be a multiple of in_features"
        );

        // Flatten weight to row-major [n, k] and use gemm_nt.
        let mut w_flat = Vec::with_capacity(out_features * in_features);
        for row in weight {
            w_flat.extend_from_slice(row);
        }
        Self::forward_flat(x, &w_flat, bias, in_features, out_features)
    }

    /// CPU `forward` with flat weight. `weight` `(output_size, input_size)` row-major `f32`.
    pub fn forward_flat(
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        in_features: usize,
        out_features: usize,
    ) -> Vec<f32> {
        assert_eq!(
            weight.len(),
            in_features * out_features,
            "weight must be (output_size, input_size)"
        );
        assert!(in_features > 0, "in_features must be positive");
        assert!(
            x.len().is_multiple_of(in_features),
            "x length must be a multiple of in_features"
        );
        let m = x.len() / in_features;

        let mut out = vec![0.0f32; m * out_features];
        gemm_nt_flat(x, weight, &mut out, None, m, in_features, out_features);

        if let Some(b) = bias {
            assert_eq!(b.len(), out_features, "bias length must equal output_size");
            if out_features > 0 {
                for row in out.chunks_exact_mut(out_features) {
                    for (o, &bias_val) in row.iter_mut().zip(b.iter()) {
                        *o += bias_val;
                    }
                }
            }
        }
        out
    }

    /// Pythonic instance `forward(x)` using `self.weight` / `self.bias`.
    /// `out = x @ weight^T + bias`. `x` flat `[.., input_size]`.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert!(
            x.len().is_multiple_of(self.input_size),
            "x length must be a multiple of input_size"
        );
        let m = x.len() / self.input_size;
        let mut out = vec![0.0f32; m * self.output_size];
        gemm_nt_flat(
            x,
            &self.weight,
            &mut out,
            None,
            m,
            self.input_size,
            self.output_size,
        );
        if let Some(b) = &self.bias {
            if self.output_size > 0 {
                for row in out.chunks_exact_mut(self.output_size) {
                    for (o, &bias_val) in row.iter_mut().zip(b.iter()) {
                        *o += bias_val;
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len(), "length mismatch: {:?} vs {:?}", a, b);
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(
                (x - y).abs() <= tol,
                "{} vs {} (tol {}): {:?} vs {:?}",
                x,
                y,
                tol,
                a,
                b
            );
        }
    }

    #[test]
    fn fp8_casting_granularity_is_32() {
        assert_eq!(get_fp8_casting_granularity(), 32);
        assert_eq!(FP8_CASTING_GRANULARITY, 32);
    }

    #[test]
    fn fp8_cast_params_match_python() {
        let p = get_fp8_cast_params();
        assert_eq!(p.fmt, "e4m3");
        assert_eq!(p.num_per_channels, 32);
        assert!(p.round_sf);
        assert!(p.use_packed_ue8m0);
        assert!(p.use_tma_aligned_col_major_sf);
    }

    #[test]
    fn output_alignment_bytes_32() {
        assert_eq!(OUTPUT_ALIGNMENT_BYTES, 32);
    }

    #[test]
    fn gemm_nt_matmul_transposed_b() {
        // a [2,2] = [[1,2],[3,4]] ; b [3,2] ; d = a @ b^T
        let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::new(
            3,
            2,
            vec![
                1.0, 0.0, /*row0*/ 0.0, 1.0, /*row1*/ 1.0, 1.0, /*row2*/
            ],
        );
        let mut d = Matrix::zeros(2, 3);
        gemm_nt(&a, &b, &mut d, None);
        // row0 of a=[1,2]: [1,2,3]; row1 of a=[3,4]: [3,4,7]
        approx(&d.data, &[1.0, 2.0, 3.0, 3.0, 4.0, 7.0], 1e-6);
    }

    #[test]
    fn gemm_nt_with_c_accumulation() {
        let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let c = Matrix::new(2, 2, vec![10.0, 20.0, 30.0, 40.0]);
        let mut d = Matrix::zeros(2, 2);
        gemm_nt(&a, &b, &mut d, Some(&c));
        approx(&d.data, &[11.0, 22.0, 33.0, 44.0], 1e-6); // d = a@I + c
    }

    #[test]
    fn gemm_nt_in_place_accumulate_d_eq_c() {
        // original allows d and c to alias; `c` is snapshotted before writing `d`.
        // Semantics: `d = a@b^T + d_initial`.
        let a = Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let b = Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let mut d = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        let snapshot = d.clone();
        gemm_nt(&a, &b, &mut d, Some(&snapshot));
        approx(&d.data, &[6.0, 6.0, 7.0, 9.0], 1e-6); // identity + initial
    }

    #[test]
    fn bf16_gemm_nt_alias() {
        let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::new(2, 2, vec![1.0, 1.0, 1.0, 1.0]);
        let mut d = Matrix::zeros(2, 2);
        bf16_gemm_nt(&a, &b, &mut d, None);
        approx(&d.data, &[3.0, 3.0, 7.0, 7.0], 1e-6);
    }

    #[test]
    fn gemm_nt_flat_matches_matrix() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut d1 = vec![0.0f32; 6];
        gemm_nt_flat(&a, &b, &mut d1, None, 2, 2, 3);
        let ma = Matrix::new(2, 2, a);
        let mb = Matrix::new(3, 2, b);
        let mut md = Matrix::zeros(2, 3);
        gemm_nt(&ma, &mb, &mut md, None);
        approx(&d1, &md.data, 1e-6);
    }

    #[test]
    fn cpu_linear_forward_no_bias() {
        let weight = vec![vec![1.0f32, 0.0], vec![0.0f32, 1.0]];
        let out = ReplicatedLinear::forward(&[1.0, 2.0], &weight, None);
        approx(&out, &[1.0, 2.0], 1e-6);
    }

    #[test]
    fn cpu_linear_forward_with_bias_and_multi_row() {
        let weight = vec![vec![1.0f32, 0.0], vec![0.0f32, 1.0]];
        let bias = vec![10.0f32, 20.0];
        let x = vec![1.0f32, 2.0, /*row0*/ 3.0, 4.0 /*row1*/];
        let out = ReplicatedLinear::forward(&x, &weight, Some(&bias));
        approx(&out, &[11.0, 22.0, 13.0, 24.0], 1e-6);
    }

    #[test]
    fn cpu_linear_forward_nontrivial_weight() {
        // weight (out=1,in=2)=[2,3]; x=[4,5]; out=8+15=23 (+bias 1 = 24)
        let weight = vec![vec![2.0f32, 3.0]];
        let out = ReplicatedLinear::forward(&[4.0, 5.0], &weight, None);
        approx(&out, &[23.0], 1e-5);
        let out_b = ReplicatedLinear::forward(&[4.0, 5.0], &weight, Some(&[1.0]));
        approx(&out_b, &[24.0], 1e-5);
    }

    #[test]
    fn forward_flat_matches_forward() {
        let weight = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0]; // [3,2]
        let w2d = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        let x = vec![1.0f32, 2.0];
        let a = ReplicatedLinear::forward(&x, &w2d, None);
        let b = ReplicatedLinear::forward_flat(&x, &weight, None, 2, 3);
        approx(&a, &b, 1e-6);
    }

    #[test]
    fn replicated_linear_struct_apply() {
        let lin = ReplicatedLinear::new(2, 2, vec![1.0, 0.0, 0.0, 1.0], Some(vec![1.0, 1.0]));
        assert_eq!(lin.input_size, 2);
        assert_eq!(lin.output_size, 2);
        assert_eq!(lin.weight, vec![1.0, 0.0, 0.0, 1.0]);
        let out = lin.apply(&[1.0, 2.0]);
        approx(&out, &[2.0, 3.0], 1e-6); // identity + bias
    }

    #[test]
    fn replicated_linear_apply_matches_gemm_nt() {
        let weight = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [3,2]
        let bias = vec![0.5f32, -0.5, 1.0];
        let lin = ReplicatedLinear::new(2, 3, weight.clone(), Some(bias.clone()));
        let x = vec![1.0f32, -1.0];
        let got = lin.apply(&x);

        let mut want = Matrix::zeros(1, 3);
        gemm_nt(
            &Matrix::new(1, 2, x),
            &Matrix::new(3, 2, weight),
            &mut want,
            None,
        );
        for j in 0..3 {
            want.data[j] += bias[j];
        }
        approx(&got, &want.data, 1e-6);
    }
}
