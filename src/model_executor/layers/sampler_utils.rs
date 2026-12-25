//! Ported from Python: `dragha_engine/model_executor/layers/sampler_utils.py`.
//!
//! CPU reference implementations of the sampling math. The original runs on
//! torch + custom TileLang kernels; here everything is `f32` on CPU with no
//! device, no async, no context-parallel ranks. Faithful ports also cover the
//! kernels `sampler_utils` delegates to in the original:
//!
//! * `get_logits` (`bf16_gemm_nt` -> dense `hidden @ embedding^T`, but `f32`)
//! * `split_prompt_logprobs`, `compute_prompt_logprobs`
//!   (chunked by [`PROMPT_LOGPROB_CHUNK_SIZE`]; CP rank 0 always; no CP groups)
//! * `process_sampling` (`fused_sample`, `apply_top_p_top_k`, `random_sampling`,
//!   reject sampling, `expand_sampling_params`, `remap_draft_topk`, `force_topk`)
//!   from `dragha_engine/model_executor/layers/tilelang_ops/`
//! * structured-output bitmask `apply_token_bitmask_by_step_inplace`
//!   (`dragha_engine/model_executor/layers/tilelang_ops/structure_output.py`) over
//!   packed int32 masks from `crate::structure_output`
//! * `sum_smaller_probs`, `map_lookup`, `prepare_verification_metadata`
//!
//! Sampling scalars (`temperature`, `top_p`, `top_k`, ...) come from
//! `crate::sampling_params::{SamplingParams, SamplingScalars, SAMPLING_EPS}`.
//! `SAMPLING_EPS` greedy conversion (`temperature < SAMPLING_EPS` ->
//! `temperature = SAMPLING_EPS, top_p = 1, top_k = -1`) lives in
//! `crate::sampling_params::SamplingParams::build`; [`is_greedy`] mirrors it.
//!
//! The RNG is deterministic SplitMix64, bit-matching `random_sampling_ref`
//! (`_hash_to_uniform` + inverse-CDF in `f64`); no external RNG is used.

use crate::model_executor::layers::tilelang_ops::common::REJECTION_MAX_MASS;
use crate::model_executor::layers::tilelang_ops::random_sampling::{
    float_to_fixed_ref, rejection_sampling as exact_rejection_sampling, sampling_config_tl,
    SamplingMode,
};
use crate::sampling_params::{SamplingParams, SAMPLING_EPS};
use crate::structure_output::BITMASK_WORD_BITS;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// `_PROMPT_LOGPROB_CHUNK_SIZE`.
pub const PROMPT_LOGPROB_CHUNK_SIZE: usize = 8192;

/// `tilelang_ops.common.DRAFT_PROB_PENALTY` (reject-sampling draft penalty).
pub const DRAFT_PROB_PENALTY: f32 = 5e-5;

/// `tilelang_ops.common.DRAFT_POS_HASH_MUL`.
pub const DRAFT_POS_HASH_MUL: i32 = 10000019;

/// `fused_sample._MTP_SEED_OFFSET`; `seed_offset = 0` for `tag == "default"`.
pub const MTP_SEED_OFFSET: u64 = 1_000_000_007;

/// `random_sampling` `i64(0x9E3779B97F4A7C15)`.
pub const SPLITMIX64_GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// `_FULL_MASK` re-exported as `crate::structure_output::FULL_MASK`.
pub const FULL_MASK: i32 = crate::structure_output::FULL_MASK;

/// `PromptLogprobs = list[float]`.
pub type PromptLogprobs = Vec<f32>;

/// `SAMPLING_EPS` as `f32` (logits are `f32`).
pub const SAMPLING_EPS_F32: f32 = SAMPLING_EPS as f32;

// ---------------------------------------------------------------------------
// Inputs (csrc `LogitsTransformInputs`, `SamplingKernelInputs`, `PromptLogprobInputs`)
// ---------------------------------------------------------------------------

/// `LogitsTransformInputs`: per-row temperature / top-p / top-k.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogitsTransformInputs {
    /// `temperatures`, `f32`, `[total_q]`. Greedy rows use [`SAMPLING_EPS`].
    pub temperatures: Vec<f32>,
    /// `top_ps`, `f32`, `[total_q]`; `1.0` disables nucleus filtering.
    pub top_ps: Vec<f32>,
    /// `top_ks`, `i32`, `[total_q]`; `-1` disables top-k.
    pub top_ks: Vec<i32>,
}

impl LogitsTransformInputs {
    /// Construct [`LogitsTransformInputs`] from per-row `temperatures`, `top_ps`, and `top_ks`.
    pub fn new(temperatures: Vec<f32>, top_ps: Vec<f32>, top_ks: Vec<i32>) -> Self {
        Self {
            temperatures,
            top_ps,
            top_ks,
        }
    }
    /// All-defaults: `temperature=1`, `top_p=1`, `top_k=-1`.
    pub fn no_op(num_rows: usize) -> Self {
        Self {
            temperatures: vec![1.0; num_rows],
            top_ps: vec![1.0; num_rows],
            top_ks: vec![-1; num_rows],
        }
    }
}

/// `SamplingKernelInputs`: transform params + RNG seeds + positions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplingKernelInputs {
    /// `logits`, nested `LogitsTransformInputs`.
    pub logits: LogitsTransformInputs,
    /// `seq_seeds`, `u64`, `[total_q]` (`seq_seed` from `SamplingParams`).
    pub seq_seeds: Vec<u64>,
    /// `sample_positions`, `i32`, `[total_q]`.
    pub sample_positions: Vec<i32>,
}

/// `PromptLogprobInputs`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PromptLogprobInputs {
    /// `prompt_tokens`, `i32`, `[num_prompt_logprob_tokens]`.
    pub prompt_tokens: Vec<i32>,
    /// `prompt_logprobs_lens`, `[num_requests]`.
    pub prompt_logprobs_lens: Vec<usize>,
    /// `enabled`, `[num_requests]`.
    pub enabled: Vec<bool>,
    /// `logits`, `LogitsTransformInputs`, `[num_prompt_logprob_tokens]`.
    pub logits: LogitsTransformInputs,
}

/// Build `SamplingKernelInputs` for one row from `SamplingParams`.
pub fn sampling_kernel_inputs_from_params(
    params: &SamplingParams,
    sample_position: i32,
) -> SamplingKernelInputs {
    let logits = LogitsTransformInputs::new(
        vec![params.temperature as f32],
        vec![params.top_p as f32],
        vec![params.top_k],
    );
    SamplingKernelInputs {
        logits,
        seq_seeds: vec![params.seq_seed],
        sample_positions: vec![sample_position],
    }
}

// ---------------------------------------------------------------------------
// SAMPLING_EPS / greedy
// ---------------------------------------------------------------------------

/// `SAMPLING_EPS` (`crate::sampling_params::SAMPLING_EPS`, `1e-5`).
pub const EPS: f64 = SAMPLING_EPS;

/// `temperature < SAMPLING_EPS`. Sampling with greedy conversion uses
/// `temperature == SAMPLING_EPS`, so this checks the *original* value.
pub fn is_greedy(temperature: f64) -> bool {
    temperature < SAMPLING_EPS
}

// ---------------------------------------------------------------------------
// Numeric primitives
// ---------------------------------------------------------------------------

/// `i64(x)` in `random_sampling.py`: reinterpret `uint64` as `int64` (wrapping).
pub fn i64_of(x: u64) -> i64 {
    x as i64
}

/// `urshift(x, n)`: logical (unsigned) right shift on 64-bit, result as `i64`.
pub fn urshift(x: i64, n: u32) -> i64 {
    ((x as u64) >> n) as i64
}

/// `_hash_to_uniform`: SplitMix64 of `seed` -> uniform `f64` in `[0, 1)`.
///
/// Bit-matches `random_sampling_ref._hash_to_uniform` (int64 ops emulate u64).
pub fn hash_to_uniform(seed: i64) -> f64 {
    let mut z = seed as u64;
    z = z.wrapping_add(SPLITMIX64_GOLDEN);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// `f32_to_sortable` (`fused_sample_tl`): total order key; `+0.0`/`-0.0` share a
/// key (stable tie order). Sorting keys descending == stable sort descending.
pub fn f32_to_sortable(x: f32) -> u32 {
    let raw = x.to_bits();
    if raw > 0x8000_0000 {
        !raw
    } else {
        raw | 0x8000_0000
    }
}

/// Stable descending sort of indices by value (ties keep original order).
pub fn sort_descending_stable(values: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| {
        // descending key; stable `sort_by` keeps equal keys in original order
        f32_to_sortable(values[b]).cmp(&f32_to_sortable(values[a]))
    });
    idx
}

/// Stable argmax: first index of the maximum (`-inf` allowed; ties -> lowest
/// index). `NaN` is ignored. Empty -> `-1`. Matches torch `argmax` tie order.
pub fn argmax(values: &[f32]) -> i32 {
    let mut best: Option<usize> = None;
    for (i, &v) in values.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) => {
                if f32_to_sortable(v) > f32_to_sortable(values[b]) {
                    best = Some(i);
                }
            }
        }
    }
    best.map(|b| b as i32).unwrap_or(-1)
}

/// `topk(values, k, sorted=true)`: stable top-`k`, sorted descending.
/// Returns `(values, indices)`. `k` is clamped to `values.len()`.
pub fn top_k(values: &[f32], k: usize) -> (Vec<f32>, Vec<i32>) {
    let n = values.len();
    let k = k.min(n);
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    if k == n {
        let order = sort_descending_stable(values);
        let mut vals = Vec::with_capacity(k);
        let mut idxs = Vec::with_capacity(k);
        for i in order {
            vals.push(values[i]);
            idxs.push(i as i32);
        }
        return (vals, idxs);
    }
    let mut items: Vec<(u32, usize)> = values
        .iter()
        .enumerate()
        .map(|(i, &v)| (f32_to_sortable(v), i))
        .collect();
    let cmp = |a: &(u32, usize), b: &(u32, usize)| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1));
    items.select_nth_unstable_by(k - 1, cmp);
    let top = &mut items[..k];
    top.sort_unstable_by(cmp);
    let mut vals = Vec::with_capacity(k);
    let mut idxs = Vec::with_capacity(k);
    for &(_, i) in top.iter() {
        vals.push(values[i]);
        idxs.push(i as i32);
    }
    (vals, idxs)
}

/// Numerically stable `softmax` on one row, output in a fresh `Vec`.
pub fn softmax(row: &[f32]) -> Vec<f32> {
    let mut out = row.to_vec();
    softmax_inplace(&mut out);
    out
}

/// In-place numerically stable softmax. `+/-0` and `-inf` handled; a row that
/// is entirely `-inf` yields `NaN` (matches torch `softmax`).
pub fn softmax_inplace(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    if row.len() >= 16 && row.iter().any(|x| x.is_finite()) && !row.iter().any(|x| x.is_nan()) {
        crate::perf::simd::softmax_inplace_f32(row);
        return;
    }
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    if sum != 0.0 {
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

/// `log(sum(exp(row)))`, numerically stable.
pub fn log_sum_exp(row: &[f32]) -> f32 {
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    let sum: f32 = row.iter().map(|&x| (x - m).exp()).sum();
    m + sum.ln()
}

/// `torch.log_softmax(row, dim=-1)`. Entirely `-inf` row -> `NaN`.
pub fn log_softmax(row: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; row.len()];
    crate::perf::simd::log_softmax_into_f32(row, &mut out);
    out
}

/// In-place `log_softmax`.
pub fn log_softmax_inplace(row: &mut [f32]) {
    let out = log_softmax(row);
    row.copy_from_slice(&out);
}

// ---------------------------------------------------------------------------
// Temperature scaling + top-k + top-p (nucleus) — `apply_top_p_top_k_ref`
// ---------------------------------------------------------------------------

/// `logits.mul_(1.0 / temperature)`. No clamping here (matches `fused_sample_ref`);
/// greedy conversion (`temperature < SAMPLING_EPS -> SAMPLING_EPS`) happens in
/// `crate::sampling_params::SamplingParams`. See [`is_greedy`].
pub fn apply_temperature(logits_row: &mut [f32], temperature: f32) {
    if temperature == 1.0 {
        return;
    }
    let inv_temp = 1.0f32 / temperature;
    crate::perf::simd::scale_inplace_f32(logits_row, inv_temp);
}

/// `apply_top_p_top_k_ref`: stable top-p then stable top-k, masking to `-inf`.
///
/// `top_p` in `(0, 1]`; `1` disables nucleus. `top_k >= 0` keeps that many
/// highest-logit tokens (`top_k.clamp(max=vocab)`); `-1` disables. Applied to
/// one row in place. `temperature` must already be applied by the caller.
pub fn apply_top_p_top_k(logits_row: &mut [f32], top_p: f32, top_k: i32) {
    apply_top_p(logits_row, top_p);
    apply_top_k(logits_row, top_k);
}

/// Stable nucleus (top-p) filtering in place. `top_p` `1.0` disables.
pub fn apply_top_p(logits_row: &mut [f32], top_p: f32) {
    let vocab = logits_row.len();
    if vocab == 0 || top_p >= 1.0 {
        return;
    }
    let probs = softmax(logits_row);
    let order = sort_descending_stable(&probs);
    // sorted_remove = cumsum(sorted_probs) - sorted_probs > top_p  (strictly)
    let mut cum = 0.0f32;
    for &i in &order {
        let p = probs[i];
        if cum > top_p {
            logits_row[i] = f32::NEG_INFINITY;
        }
        cum += p;
    }
}

/// Stable top-k filtering in place on the (already top-p filtered) logits.
/// `top_k < 0` disables; `top_k.clamp(max=vocab)`. NOTE: order is recomputed
/// *after* top-p masking (as in `apply_top_p_top_k_ref`); `-inf` sorts last.
pub fn apply_top_k(logits_row: &mut [f32], top_k: i32) {
    let vocab = logits_row.len();
    if top_k < 0 || vocab == 0 {
        return;
    }
    let k = (top_k as usize).min(vocab);
    if k == vocab {
        return;
    }
    if k == 0 {
        logits_row.fill(f32::NEG_INFINITY);
        return;
    }
    let mut items: Vec<(u32, usize)> = logits_row
        .iter()
        .enumerate()
        .map(|(i, &v)| (f32_to_sortable(v), i))
        .collect();
    let cmp = |a: &(u32, usize), b: &(u32, usize)| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1));
    items.select_nth_unstable_by(k - 1, cmp);
    let mut keep = vec![false; vocab];
    for &(_, idx) in &items[..k] {
        keep[idx] = true;
    }
    for (i, slot) in logits_row.iter_mut().enumerate() {
        if !keep[i] {
            *slot = f32::NEG_INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// `random_sampling_ref` (deterministic SplitMix64 inverse-CDF sampler)
// ---------------------------------------------------------------------------

/// Compute the deterministic uniform `u in [0, 1)` for a `(seq_seed, sample_position)` pair.
pub fn sampling_uniform(seq_seed: u64, sample_position: i32, is_nextn_predict: bool) -> f64 {
    let sample_case: i64 = if is_nextn_predict { 1 } else { 0 };
    // seq = (sample_positions * 3 + sample_case) * 0x9E3779B97F4A7C15 (i64 wrapping)
    let seq = (sample_position as i64)
        .wrapping_mul(3)
        .wrapping_add(sample_case)
        .wrapping_mul(SPLITMIX64_GOLDEN as i64);
    // combined = seq_seeds(int64) + (seq ^ (seq * (1 << 13)))  (i64 wrapping)
    let combined = (seq_seed as i64).wrapping_add(seq ^ seq.wrapping_shl(13));
    hash_to_uniform(combined)
}

/// `random_sampling_ref` for one row. `probs` non-negative, row sum `<= 1`.
/// `sample_case` is `0`, or `1` for `is_nextn_predict`. `sample_position` and
/// `seq_seed` are per row. Returns a column index (`0` if total mass is `0`).
pub fn random_sampling_row(
    probs: &[f32],
    seq_seed: u64,
    sample_position: i32,
    is_nextn_predict: bool,
) -> i32 {
    let u = sampling_uniform(seq_seed, sample_position, is_nextn_predict);
    random_sampling_from_uniform_row(probs, u)
}

/// `random_sampling_ref`'s inverse-CDF step with a given uniform `u in [0,1)`.
/// `cdf = probs.double().cumsum(); target = u * cdf[-1]; (cdf > target).argmax`.
pub fn random_sampling_from_uniform_row(probs: &[f32], u: f64) -> i32 {
    let mut cdf = 0.0f64;
    let total: f64 = probs.iter().map(|&p| p as f64).sum();
    let target = u * total;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p as f64;
        if cdf > target {
            return i as i32;
        }
    }
    // torch `(cdf > target).argmax` on all-false -> 0
    0
}

/// `random_sampling_ref(probs, seq_seeds, sample_positions, is_nextn_predict)`
/// on a `[num_tokens, vocab_size]` row-major batch.
pub fn random_sampling(
    probs: &[f32],
    num_tokens: usize,
    vocab_size: usize,
    seq_seeds: &[u64],
    sample_positions: &[i32],
    is_nextn_predict: bool,
) -> Vec<i32> {
    let mut out = Vec::with_capacity(num_tokens);
    for r in 0..num_tokens {
        let row = &probs[r * vocab_size..(r + 1) * vocab_size];
        out.push(random_sampling_row(
            row,
            seq_seeds[r],
            sample_positions[r],
            is_nextn_predict,
        ));
    }
    out
}

/// Alias for [`random_sampling`] matching `random_sampling_ref`.
pub fn random_sampling_ref(
    probs: &[f32],
    num_tokens: usize,
    vocab_size: usize,
    seq_seeds: &[u64],
    sample_positions: &[i32],
    is_nextn_predict: bool,
) -> Vec<i32> {
    random_sampling(
        probs,
        num_tokens,
        vocab_size,
        seq_seeds,
        sample_positions,
        is_nextn_predict,
    )
}

/// `seed_block = seq_seeds.to(int64) + seed_offset` (as u64 for re-hashing).
pub fn seed_block(seq_seeds: &[u64], seed_offset: u64) -> Vec<u64> {
    seq_seeds
        .iter()
        .map(|&s| s.wrapping_add(seed_offset))
        .collect()
}

// ---------------------------------------------------------------------------
// `fused_sample_ref`
// ---------------------------------------------------------------------------

/// `_MTP_SEED_OFFSET` applied when `tag != "default"`.
pub const DEFAULT_TAG: &str = "default";
/// `"mtp"` RNG namespace tag.
pub const MTP_TAG: &str = "mtp";

/// `seed_offset = 0 if tag == "default" else _MTP_SEED_OFFSET`.
pub fn seed_offset_for_tag(tag: &str) -> u64 {
    if tag == DEFAULT_TAG {
        0
    } else {
        MTP_SEED_OFFSET
    }
}

/// Output of [`fused_sample`] / [`fused_sample_ref`]. `logprobs` is
/// `[num_rows, width]` row-major `f32`; `width == vocab_size`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FusedSampleOutput {
    /// Processed `log_softmax` log-probs after temperature + top-p/top-k.
    pub logprobs: Vec<f32>,
    /// Number of batch rows in `logprobs`.
    pub num_rows: usize,
    /// Column width of each row in `logprobs` (`vocab_size`).
    pub width: usize,
    /// Selected token ids `[num_rows]`, `None` when `do_sample == false`.
    pub sample_result: Option<Vec<i32>>,
    /// Rejection-sampling accept flags `[num_rows]`, `None` when reject off.
    pub accept_verify: Option<Vec<bool>>,
    /// Draft token log-prob `[num_rows]`, `-inf` for negative draft ids.
    pub draft_selected_logprobs: Option<Vec<f32>>,
    /// `max(1 - sum(residual), 0)` for verify rows, `1` elsewhere; `None` off.
    pub accept_probs: Option<Vec<f32>>,
}

/// `fused_sample_ref`. `logits` is `[num_rows, vocab_size]` row-major `f32`
/// (not modified; the original mutates in place, which is safe there).
///
/// * `do_sample`: `sampling_inputs` is `Some` -> sample `candidate_token_ids`.
/// * `do_reject_sampling`: `last_nextn_token_logprobs.is_some()`; requires
///   `do_sample`, `is_verify`, `last_next_n_token_ids`. `mtp_info_read_rows`
///   defaults to `arange(num_rows)`. Draft `-1` forces rejection.
/// * `tag`: RNG namespace; non-default adds `_MTP_SEED_OFFSET`.
#[allow(clippy::too_many_arguments)]
pub fn fused_sample(
    logits: &[f32],
    num_rows: usize,
    vocab_size: usize,
    sampling_inputs: Option<&SamplingKernelInputs>,
    logits_transform: &LogitsTransformInputs,
    tag: &str,
    is_verify: Option<&[bool]>,
    last_nextn_token_logprobs: Option<&[f32]>,
    last_nextn_token_logprobs_width: usize,
    last_next_n_token_ids: Option<&[i32]>,
    mtp_info_read_rows: Option<&[i32]>,
) -> FusedSampleOutput {
    fused_sample_ref_with_outside_mass(
        logits,
        num_rows,
        vocab_size,
        sampling_inputs,
        logits_transform,
        tag,
        is_verify,
        last_nextn_token_logprobs,
        last_nextn_token_logprobs_width,
        last_next_n_token_ids,
        mtp_info_read_rows,
        None,
    )
}

/// `fused_sample` with optional `draft_outside_mass` (`[num_rows]` u32).
#[allow(clippy::too_many_arguments)]
pub fn fused_sample_with_outside_mass(
    logits: &[f32],
    num_rows: usize,
    vocab_size: usize,
    sampling_inputs: Option<&SamplingKernelInputs>,
    logits_transform: &LogitsTransformInputs,
    tag: &str,
    is_verify: Option<&[bool]>,
    last_nextn_token_logprobs: Option<&[f32]>,
    last_nextn_token_logprobs_width: usize,
    last_next_n_token_ids: Option<&[i32]>,
    mtp_info_read_rows: Option<&[i32]>,
    draft_outside_mass: Option<&[u32]>,
) -> FusedSampleOutput {
    fused_sample_ref_with_outside_mass(
        logits,
        num_rows,
        vocab_size,
        sampling_inputs,
        logits_transform,
        tag,
        is_verify,
        last_nextn_token_logprobs,
        last_nextn_token_logprobs_width,
        last_next_n_token_ids,
        mtp_info_read_rows,
        draft_outside_mass,
    )
}

/// `fused_sample_ref` (see [`fused_sample`]). When `sampling_inputs` is `Some`
/// its `logits` transform is ignored in favor of `logits_transform`; callers
/// typically pass `sampling_inputs.logits`. `seq_seeds`/`sample_positions`
/// come from `sampling_inputs`.
#[allow(clippy::too_many_arguments)]
pub fn fused_sample_ref(
    logits: &[f32],
    num_rows: usize,
    vocab_size: usize,
    sampling_inputs: Option<&SamplingKernelInputs>,
    logits_transform: &LogitsTransformInputs,
    tag: &str,
    is_verify: Option<&[bool]>,
    last_nextn_token_logprobs: Option<&[f32]>,
    last_nextn_token_logprobs_width: usize,
    last_next_n_token_ids: Option<&[i32]>,
    mtp_info_read_rows: Option<&[i32]>,
) -> FusedSampleOutput {
    fused_sample_ref_with_outside_mass(
        logits,
        num_rows,
        vocab_size,
        sampling_inputs,
        logits_transform,
        tag,
        is_verify,
        last_nextn_token_logprobs,
        last_nextn_token_logprobs_width,
        last_next_n_token_ids,
        mtp_info_read_rows,
        None,
    )
}

/// `fused_sample_ref` with optional `draft_outside_mass` (`[num_rows]` u32).
#[allow(clippy::too_many_arguments)]
pub fn fused_sample_ref_with_outside_mass(
    logits: &[f32],
    num_rows: usize,
    vocab_size: usize,
    sampling_inputs: Option<&SamplingKernelInputs>,
    logits_transform: &LogitsTransformInputs,
    tag: &str,
    is_verify: Option<&[bool]>,
    last_nextn_token_logprobs: Option<&[f32]>,
    last_nextn_token_logprobs_width: usize,
    last_next_n_token_ids: Option<&[i32]>,
    mtp_info_read_rows: Option<&[i32]>,
    draft_outside_mass: Option<&[u32]>,
) -> FusedSampleOutput {
    let do_sample = sampling_inputs.is_some();
    let do_reject_sampling = last_nextn_token_logprobs.is_some();
    assert!(
        !do_reject_sampling || do_sample,
        "Rejection sampling requires SamplingKernelInputs"
    );
    if do_reject_sampling {
        assert!(
            is_verify.is_some(),
            "is_verify required for reject sampling"
        );
        assert!(
            last_next_n_token_ids.is_some(),
            "last_next_n_token_ids required for reject sampling"
        );
    }

    // Compute temperature scaling, top-p/top-k, and log-softmax in-place in one buffer.
    let mut logprobs = logits.to_vec();
    for r in 0..num_rows {
        let temp = logits_transform.temperatures.get(r).copied().unwrap_or(1.0);
        let top_p = logits_transform.top_ps.get(r).copied().unwrap_or(1.0);
        let top_k = logits_transform.top_ks.get(r).copied().unwrap_or(-1);
        let row = &mut logprobs[r * vocab_size..(r + 1) * vocab_size];
        apply_temperature(row, temp);
        apply_top_p_top_k(row, top_p, top_k);
        crate::perf::simd::log_softmax_inplace_f32(row);
    }

    let mut sample_result: Option<Vec<i32>> = None;
    let mut accept_verify: Option<Vec<bool>> = None;
    let mut draft_selected_logprobs: Option<Vec<f32>> = None;
    let mut accept_probs: Option<Vec<f32>> = None;

    if let Some(kernel) = sampling_inputs {
        let seed_offset = seed_offset_for_tag(tag);
        let seeds = seed_block(&kernel.seq_seeds, seed_offset);
        let positions = &kernel.sample_positions;

        if !do_reject_sampling {
            let mut row_probs = vec![0.0f32; vocab_size];
            let mut fresh = Vec::with_capacity(num_rows);
            for r in 0..num_rows {
                let lp_row = &logprobs[r * vocab_size..(r + 1) * vocab_size];
                crate::perf::simd::exp_slice_into_f32(lp_row, &mut row_probs);
                fresh.push(random_sampling_row(
                    &row_probs,
                    seeds[r],
                    positions[r],
                    false,
                ));
            }
            sample_result = Some(fresh);
        } else {
            // sample_probs = logprobs.exp()
            let mut sample_probs = vec![0.0f32; num_rows * vocab_size];
            crate::perf::simd::exp_slice_into_f32(&logprobs, &mut sample_probs);
            // fresh sampling (`sample_case = 0`, reject uses `sample_case = 1`)
            let mut fresh = random_sampling(
                &sample_probs,
                num_rows,
                vocab_size,
                &seeds,
                positions,
                false,
            );

            if let (Some(last_llp), Some(is_verify), Some(draft_tids_all)) =
                (last_nextn_token_logprobs, is_verify, last_next_n_token_ids)
            {
                let pool_width = last_nextn_token_logprobs_width;
                // default read rows = arange(num_rows)
                let identity: Vec<i32> = (0..num_rows as i32).collect();
                let read_rows: &[i32] = mtp_info_read_rows.unwrap_or(&identity);

                // index_select(0, read_rows)
                let mut draft_logprobs = vec![0.0f32; num_rows * pool_width];
                let mut draft_tids = vec![0i32; num_rows];
                for (r, &rr) in read_rows.iter().enumerate().take(num_rows) {
                    assert!(
                        rr >= 0,
                        "mtp_info_read_rows entry {rr} at row {r} must be non-negative"
                    );
                    let src = rr as usize;
                    let s = src * pool_width;
                    let d = r * pool_width;
                    draft_logprobs[d..d + pool_width].copy_from_slice(&last_llp[s..s + pool_width]);
                    draft_tids[r] = draft_tids_all[src];
                }

                let mut acc_probs = vec![0.0f32; num_rows];
                let mut acc_verify = vec![false; num_rows];
                let mut draft_sel = vec![0.0f32; num_rows];
                let mut residual_all = vec![0.0f32; num_rows * vocab_size];
                let mut legacy_rows = vec![false; num_rows];
                let mut out = vec![0i32; num_rows];
                let scale_bits = sampling_config_tl(vocab_size, None)
                    .map(|c| c.scale_bits)
                    .unwrap_or(31);

                for r in 0..num_rows {
                    let target_row = &sample_probs[r * vocab_size..(r + 1) * vocab_size];
                    let draft_row = &draft_logprobs[r * pool_width..(r + 1) * pool_width];
                    let res_row = &mut residual_all[r * vocab_size..(r + 1) * vocab_size];
                    let mut residual_sum = 0.0f32;
                    for i in 0..vocab_size {
                        let draft_p = if i < pool_width {
                            (draft_row[i] - DRAFT_PROB_PENALTY).exp()
                        } else {
                            0.0
                        };
                        let v = (target_row[i] - draft_p).max(0.0);
                        res_row[i] = v;
                        residual_sum += v;
                    }
                    // accept_probs = (1 - residual.sum()).clamp_min(0); where(is_verify, ., 1.0)
                    let ap = (1.0 - residual_sum).max(0.0);
                    acc_probs[r] = if is_verify[r] { ap } else { 1.0 };

                    let draft_tid = draft_tids[r];
                    let sentinel = draft_tid < 0;
                    let safe = if sentinel { 0usize } else { draft_tid as usize };
                    let draft_lp = if safe < pool_width {
                        draft_row[safe]
                    } else {
                        0.0
                    };
                    draft_sel[r] = if sentinel {
                        f32::NEG_INFINITY
                    } else {
                        draft_lp
                    };

                    if !is_verify[r] {
                        acc_verify[r] = true;
                        out[r] = fresh[r];
                        continue;
                    }

                    let draft_probs_row: Vec<f32> = (0..vocab_size)
                        .map(|i| {
                            if i < pool_width {
                                draft_row[i].exp()
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let p_fixed = float_to_fixed_ref(target_row, scale_bits);
                    let q_fixed = float_to_fixed_ref(&draft_probs_row, scale_bits);
                    let outside = draft_outside_mass.map(|v| v[r]).unwrap_or(0);
                    let zp: i64 = p_fixed.iter().sum();
                    let zq: i64 = q_fixed.iter().sum::<i64>() + outside as i64;
                    let q_star_pos = if draft_tid == -1 {
                        outside > 0
                    } else if draft_tid >= 0 && (draft_tid as usize) < vocab_size {
                        q_fixed[draft_tid as usize] > 0
                    } else {
                        false
                    };

                    if 0 < zp
                        && zp <= REJECTION_MAX_MASS
                        && 0 < zq
                        && zq <= REJECTION_MAX_MASS
                        && q_star_pos
                    {
                        let om_slice = draft_outside_mass.map(|v| &v[r..r + 1]);
                        if let Ok(verified) = exact_rejection_sampling(
                            target_row,
                            &draft_probs_row,
                            vocab_size,
                            &[draft_tid],
                            &[seeds[r]],
                            Some(&[positions[r]]),
                            om_slice,
                            SamplingMode::Seed,
                            None,
                        ) {
                            acc_verify[r] = draft_tid >= 0 && verified[0] == draft_tid;
                            out[r] = verified[0];
                            continue;
                        }
                    }

                    // Legacy fallback for unnormalized synthetic test inputs or sentinel -1 without outside mass.
                    legacy_rows[r] = true;
                    let target_lp = if safe < vocab_size {
                        logprobs[r * vocab_size + safe]
                    } else {
                        f32::NEG_INFINITY
                    };
                    let accept_lp = (target_lp - draft_lp).min(0.0);
                    let verify_seq = (positions[r] as i64).wrapping_mul(3).wrapping_add(2);
                    let verify_combined =
                        (seeds[r] as i64) ^ (verify_seq.wrapping_mul(SPLITMIX64_GOLDEN as i64));
                    let u = hash_to_uniform(verify_combined);
                    let accepted = (accept_lp.exp() > (u as f32)) && !sentinel;
                    acc_verify[r] = accepted;
                }

                if legacy_rows.iter().any(|&v| v) {
                    let reject_sample =
                        random_sampling(&residual_all, num_rows, vocab_size, &seeds, positions, true);
                    for r in 0..num_rows {
                        if legacy_rows[r] {
                            out[r] = if acc_verify[r] {
                                draft_tids[r]
                            } else {
                                reject_sample[r]
                            };
                        }
                    }
                }
                fresh = out;
                accept_verify = Some(acc_verify);
                draft_selected_logprobs = Some(draft_sel);
                accept_probs = Some(acc_probs);
            }

            sample_result = Some(fresh);
        }
    }

    FusedSampleOutput {
        logprobs,
        num_rows,
        width: vocab_size,
        sample_result,
        accept_verify,
        draft_selected_logprobs,
        accept_probs,
    }
}

// ---------------------------------------------------------------------------
// `process_sampling`
// ---------------------------------------------------------------------------

/// Options for [`process_sampling`] (`fused_sample` kwargs in the original).
#[derive(Clone, Debug)]
pub struct ProcessSamplingOptions<'a> {
    /// RNG namespace; `"default"` or `"mtp"`. `seed_offset` = `_MTP_SEED_OFFSET`.
    pub tag: &'a str,
    /// `[total_q]` request ids; expand per-request params (`expand_sampling_params`).
    pub row_to_req: Option<&'a [i32]>,
    /// `[total_q]` request-local steps; required with `row_to_req`.
    pub local_step: Option<&'a [i32]>,
    /// `[total_q]` verification mask; required for rejection sampling.
    pub is_verify: Option<&'a [bool]>,
    /// `[pool_rows * width]` draft log-probs; enables rejection sampling.
    pub last_nextn_token_logprobs: Option<&'a [f32]>,
    /// `[pool_rows * force_topk]` draft vocab ids (draft top-k space); force_topk.
    pub last_nextn_token_logprobs_index: Option<&'a [i32]>,
    /// `[pool_rows]` draft token ids (original vocab); `-1` forces rejection.
    pub draft_token_ids_pool: Option<&'a [i32]>,
    /// `[total_q]` draft pool row indices; default `arange(total_q)`.
    pub mtp_info_read_rows: Option<&'a [i32]>,
}

impl Default for ProcessSamplingOptions<'_> {
    fn default() -> Self {
        // Python's `fused_sample` uses `tag="default"` (seed_offset = 0). A
        // derived `Default` would give `tag=""`, which is treated as an MTP
        // namespace and wrongly adds `_MTP_SEED_OFFSET` to every seed.
        Self {
            tag: DEFAULT_TAG,
            row_to_req: None,
            local_step: None,
            is_verify: None,
            last_nextn_token_logprobs: None,
            last_nextn_token_logprobs_index: None,
            draft_token_ids_pool: None,
            mtp_info_read_rows: None,
        }
    }
}

/// Output of [`process_sampling`]. `logprobs` is `[total_q, width]`; `width ==
/// vocab_size` or `force_topk`. `candidate_token_ids` are in reduced space when
/// `force_topk > 0`. `token_index` maps reduced -> original vocab ids.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProcessSamplingOutput {
    /// Processed `log_softmax` values `[total_q, width]`.
    pub logprobs: Vec<f32>,
    /// Number of rows processed.
    pub total_q: usize,
    /// Width of each row (`vocab_size`, or `force_topk.min(vocab_size)` when `force_topk > 0`).
    pub width: usize,
    /// `[total_q, force_topk]` vocab ids; `None` if `force_topk == 0`.
    pub token_index: Option<Vec<i32>>,
    /// `[total_q]` selected ids (reduced space if `force_topk > 0`).
    pub candidate_token_ids: Vec<i32>,
    /// Rejection outputs; `None` when reject sampling is disabled.
    pub accept_result_verify: Option<Vec<bool>>,
    /// Draft token log-prob `[total_q]`, `None` when reject sampling is disabled.
    pub draft_selected_logprobs: Option<Vec<f32>>,
    /// Speculative acceptance probabilities `[total_q]`, `None` when reject sampling is disabled.
    pub accept_probs: Option<Vec<f32>>,
}

/// `process_sampling`. `sampling_inputs` has `[total_q]` fields (or `[req_cnt]`
/// with `row_to_req`). `force_topk > 0` reduces each row to its top-`force_topk`
/// logits first; sampling then happens in that reduced space. `logits` is
/// `[total_q, vocab_size]` row-major `f32`.
pub fn process_sampling(
    logits: &[f32],
    total_q: usize,
    vocab_size: usize,
    sampling_inputs: &SamplingKernelInputs,
    force_topk: usize,
    options: &ProcessSamplingOptions,
) -> ProcessSamplingOutput {
    // `expand_sampling_params` when `row_to_req` is present.
    let owned;
    let kernel_inputs: &SamplingKernelInputs = if let Some(row_to_req) = options.row_to_req {
        let Some(local_step) = options.local_step else {
            panic!("local_step required with row_to_req");
        };
        owned = expand_sampling_params(sampling_inputs, row_to_req, local_step);
        &owned
    } else {
        sampling_inputs
    };

    // `force_topk`: reduce logits to top-k; token_index maps reduced->vocab.
    // Without force_topk, borrow the caller's logits directly instead of cloning the
    // full [total_q, vocab] buffer (saves a multi-MiB copy per CPU sampling step).
    let (owned_work, width, owned_token_index): (Option<Vec<f32>>, usize, Option<Vec<i32>>) =
        if force_topk > 0 {
            let k = force_topk.min(vocab_size);
            let mut reduced = vec![0.0f32; total_q * k];
            let mut tindex = vec![0i32; total_q * k];
            for r in 0..total_q {
                let row = &logits[r * vocab_size..(r + 1) * vocab_size];
                let (vals, idxs) = top_k(row, k);
                reduced[r * k..(r + 1) * k].copy_from_slice(&vals);
                tindex[r * k..(r + 1) * k].copy_from_slice(&idxs);
            }
            (Some(reduced), k, Some(tindex))
        } else {
            (None, vocab_size, None)
        };
    let work: &[f32] = owned_work.as_deref().unwrap_or(logits);
    let token_index: Option<&[i32]> = owned_token_index.as_deref();

    // `LogitsTransformInputs` sliced to the working width.
    let transform = LogitsTransformInputs {
        temperatures: kernel_inputs.logits.temperatures.clone(),
        top_ps: kernel_inputs.logits.top_ps.clone(),
        top_ks: kernel_inputs.logits.top_ks.clone(),
    };

    // --- reject-sampling alignment ---------------------------------------
    let do_reject = options.last_nextn_token_logprobs.is_some();
    // `last_logprob` / `last_next_n_token_ids` passed to fused_sample; owned buffers.
    let owned_llp: Vec<f32>;
    let owned_draft_ids: Vec<i32>;
    let owned_read_rows: Vec<i32>;
    let owned_outside_mass: Vec<u32>;
    let llp_width = width;
    let identity_read: Vec<i32> = (0..total_q as i32).collect();

    let last_llp: Option<&[f32]>;
    let draft_ids: Option<&[i32]>;
    let read_rows: Option<&[i32]>;
    let outside_mass_opt: Option<&[u32]>;

    if let Some(draft_llp) = options.last_nextn_token_logprobs {
        if let Some(target_index) = token_index {
            // `remap_draft_topk_with_outside_mass`: draft pool -> current target top-k space.
            let draft_index = options.last_nextn_token_logprobs_index.unwrap_or(&[]);
            let draft_pool = options.draft_token_ids_pool.unwrap_or(&[]);
            let rr: &[i32] = options.mtp_info_read_rows.unwrap_or(&identity_read);
            let (aligned, draft_local_ids, identity_rows, outside_mass) =
                remap_draft_topk_with_outside_mass(
                    draft_index,
                    draft_llp,
                    draft_pool,
                    target_index,
                    rr,
                    total_q,
                    width, // force_topk == width
                    vocab_size,
                );
            owned_llp = aligned;
            owned_draft_ids = draft_local_ids;
            owned_read_rows = identity_rows;
            owned_outside_mass = outside_mass;
            last_llp = Some(&owned_llp);
            draft_ids = Some(&owned_draft_ids);
            read_rows = Some(&owned_read_rows);
            outside_mass_opt = Some(&owned_outside_mass);
        } else {
            // full-width: draft pool aligned like `last_nextn_token_logprobs`.
            last_llp = Some(draft_llp);
            draft_ids = options.draft_token_ids_pool;
            read_rows = options.mtp_info_read_rows;
            outside_mass_opt = None;
        }
    } else {
        last_llp = None;
        draft_ids = None;
        read_rows = None;
        outside_mass_opt = None;
    }

    // `is_verify if last_logprob is not None else None`
    let is_verify = if do_reject { options.is_verify } else { None };

    let out = fused_sample_with_outside_mass(
        work,
        total_q,
        width,
        Some(kernel_inputs),
        &transform,
        options.tag,
        is_verify,
        last_llp,
        llp_width,
        draft_ids,
        read_rows,
        outside_mass_opt,
    );

    // `candidate_token_ids` returned by fused_sample (reduced space).
    let candidate_token_ids = out.sample_result.unwrap_or_default();

    ProcessSamplingOutput {
        logprobs: out.logprobs,
        total_q,
        width,
        token_index: owned_token_index,
        candidate_token_ids,
        accept_result_verify: out.accept_verify,
        draft_selected_logprobs: out.draft_selected_logprobs,
        accept_probs: out.accept_probs,
    }
}

/// `expand_sampling_params_ref`. `params` `[req_cnt]` -> `[total_q]`; per row
/// `req = row_to_req[r]`, `sample_positions += local_step * DRAFT_POS_HASH_MUL`.
pub fn expand_sampling_params(
    params: &SamplingKernelInputs,
    row_to_req: &[i32],
    local_step: &[i32],
) -> SamplingKernelInputs {
    let total_q = row_to_req.len();
    assert!(
        local_step.len() >= total_q,
        "local_step len {} < total_q {total_q}",
        local_step.len()
    );
    let mut logits = LogitsTransformInputs {
        temperatures: Vec::with_capacity(total_q),
        top_ps: Vec::with_capacity(total_q),
        top_ks: Vec::with_capacity(total_q),
    };
    let mut seq_seeds = Vec::with_capacity(total_q);
    let mut sample_positions = Vec::with_capacity(total_q);
    for r in 0..total_q {
        let req_raw = row_to_req[r];
        assert!(
            req_raw >= 0,
            "row_to_req entry {req_raw} at row {r} must be non-negative"
        );
        let req = req_raw as usize;
        logits.temperatures.push(params.logits.temperatures[req]);
        logits.top_ps.push(params.logits.top_ps[req]);
        logits.top_ks.push(params.logits.top_ks[req]);
        seq_seeds.push(params.seq_seeds[req]);
        sample_positions.push(
            params.sample_positions[req]
                .wrapping_add(local_step[r].wrapping_mul(DRAFT_POS_HASH_MUL)),
        );
    }
    SamplingKernelInputs {
        logits,
        seq_seeds,
        sample_positions,
    }
}

/// `remap_draft_topk_ref`. Align draft pool into current target top-k space.
/// `draft_index` `[pool,force_topk]`, `draft_logprobs` `[pool,force_topk]`,
/// `draft_token_ids` `[pool]`, `target_index` `[total_q,force_topk]`,
/// `read_rows` `[total_q]`. Returns `(aligned, draft_local_ids, identity_rows)`.
#[allow(clippy::too_many_arguments)]
pub fn remap_draft_topk(
    draft_index: &[i32],
    draft_logprobs: &[f32],
    draft_token_ids: &[i32],
    target_index: &[i32],
    read_rows: &[i32],
    total_q: usize,
    force_topk: usize,
    vocab_size: usize,
) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let (aligned, draft_local_ids, identity, _outside_mass) = remap_draft_topk_with_outside_mass(
        draft_index,
        draft_logprobs,
        draft_token_ids,
        target_index,
        read_rows,
        total_q,
        force_topk,
        vocab_size,
    );
    (aligned, draft_local_ids, identity)
}

/// `remap_draft_topk_ref` returning 4-tuple `(aligned, draft_local_ids, identity_rows, outside_mass)`.
#[allow(clippy::too_many_arguments)]
pub fn remap_draft_topk_with_outside_mass(
    draft_index: &[i32],
    draft_logprobs: &[f32],
    draft_token_ids: &[i32],
    target_index: &[i32],
    read_rows: &[i32],
    total_q: usize,
    force_topk: usize,
    vocab_size: usize,
) -> (Vec<f32>, Vec<i32>, Vec<i32>, Vec<u32>) {
    assert!(
        read_rows.len() >= total_q,
        "read_rows len {} < total_q {total_q}",
        read_rows.len()
    );
    let mut aligned = vec![f32::NEG_INFINITY; total_q * force_topk];
    let mut draft_local_ids = vec![-1i32; total_q];
    let mut outside_mass = vec![0u32; total_q];
    let identity: Vec<i32> = (0..total_q as i32).collect();
    // Reuse one dense buffer across rows and clear only touched slots.
    let mut dense = vec![f32::NEG_INFINITY; vocab_size];
    let mut draft_probs_buf = vec![0.0f32; force_topk];
    let mut aligned_probs_buf = vec![0.0f32; force_topk];
    for r in 0..total_q {
        let rr = read_rows[r];
        assert!(
            rr >= 0,
            "read_rows entry {rr} at row {r} must be non-negative"
        );
        let read = rr as usize;
        let dbase = read * force_topk;
        for j in 0..force_topk {
            let id = draft_index.get(dbase + j).copied().unwrap_or(-1);
            let lp = draft_logprobs
                .get(dbase + j)
                .copied()
                .unwrap_or(f32::NEG_INFINITY);
            draft_probs_buf[j] = lp.exp();
            if id >= 0 && (id as usize) < vocab_size {
                dense[id as usize] = lp;
            }
        }
        let tbase = r * force_topk;
        for j in 0..force_topk {
            let tid = target_index[tbase + j];
            let lp = if tid >= 0 && (tid as usize) < vocab_size {
                dense[tid as usize]
            } else {
                f32::NEG_INFINITY
            };
            aligned[tbase + j] = lp;
            aligned_probs_buf[j] = lp.exp();
        }
        let draft_sum: i64 = float_to_fixed_ref(&draft_probs_buf, 31).into_iter().sum();
        let aligned_sum: i64 = float_to_fixed_ref(&aligned_probs_buf, 31)
            .into_iter()
            .sum();
        outside_mass[r] = (draft_sum - aligned_sum).max(0) as u32;

        for j in 0..force_topk {
            let id = draft_index.get(dbase + j).copied().unwrap_or(-1);
            if id >= 0 && (id as usize) < vocab_size {
                dense[id as usize] = f32::NEG_INFINITY;
            }
        }
        // draft_local_ids: first reduced col where target == draft token
        let draft_token = draft_token_ids.get(read).copied().unwrap_or(-1);
        for j in 0..force_topk {
            if target_index[tbase + j] == draft_token {
                draft_local_ids[r] = j as i32;
                break;
            }
        }
    }
    (aligned, draft_local_ids, identity, outside_mass)
}

/// `prepare_verification_metadata_ref`. `ftp` `[req_cnt]`, `seqlen_q`
/// `[req_cnt]`, `total_q`. `is_verify = local_step != seqlen_q[req] - 1`.
pub fn prepare_verification_metadata(
    ftp: &[i32],
    seqlen_q: &[i32],
    total_q: usize,
) -> (Vec<i32>, Vec<i32>, Vec<bool>) {
    let req_cnt = ftp.len();
    let mut row_to_req = vec![0i32; total_q];
    let mut local_step = vec![0i32; total_q];
    let mut is_verify = vec![false; total_q];
    let mut row = 0usize;
    for (req, &sq) in seqlen_q.iter().enumerate().take(req_cnt) {
        let n = sq.max(0) as usize;
        for step in 0..n {
            if row < total_q {
                row_to_req[row] = req as i32;
                local_step[row] = step as i32;
                is_verify[row] = step != (n - 1);
                row += 1;
            }
        }
    }
    (row_to_req, local_step, is_verify)
}

// ---------------------------------------------------------------------------
// `map_lookup`
// ---------------------------------------------------------------------------

/// `map_lookup_ref` `by_index`. Per-row gather `value[r][query[r]]`; OOB -> `-inf`.
pub fn map_lookup_by_index(
    value: &[f32],
    num_rows: usize,
    width: usize,
    query: &[i32],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_rows);
    for r in 0..num_rows {
        let q = query[r];
        if q >= 0 && (q as usize) < width {
            out.push(value[r * width + q as usize]);
        } else {
            out.push(f32::NEG_INFINITY);
        }
    }
    out
}

/// `map_lookup_ref` `by_key`. `key[r][c] == query[r]` -> `value[r][c]`, max
/// match; missing -> `-inf`. `key` `[num_rows, width]`.
pub fn map_lookup_by_key(
    key: &[i32],
    value: &[f32],
    num_rows: usize,
    width: usize,
    query: &[i32],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_rows);
    for r in 0..num_rows {
        let q = query[r];
        let mut best = f32::NEG_INFINITY;
        for c in 0..width {
            if key[r * width + c] == q {
                let v = value[r * width + c];
                if v > best || best == f32::NEG_INFINITY {
                    best = v;
                }
            }
        }
        // torch.where(mask, value, -inf).max(-1); NaN handling aside, `max`.
        out.push(best);
    }
    out
}

// ---------------------------------------------------------------------------
// `sum_smaller_probs`
// ---------------------------------------------------------------------------

/// `sum_smaller_probs_ref`. Inclusive CDF over tokens sorted by *ascending*
/// probability; ties ordered by column index. `logprobs` `[num_rows, vocab]`
/// normalized. Negative `sample_results` -> `0`.
pub fn sum_smaller_probs(
    logprobs: &[f32],
    num_rows: usize,
    vocab_size: usize,
    sample_results: &[i32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_rows];
    for r in 0..num_rows {
        let invalid = sample_results[r] < 0;
        let pivot_idx = if invalid {
            0usize
        } else {
            sample_results[r] as usize
        };
        let row = &logprobs[r * vocab_size..(r + 1) * vocab_size];
        if pivot_idx >= vocab_size {
            // out-of-range pivot: torch would gather error; treat as 0.
            out[r] = 0.0;
            continue;
        }
        let pivot = row[pivot_idx];
        let mut sum = 0.0f32;
        for (c, &lp) in row.iter().enumerate().take(vocab_size) {
            let mask_less = lp < pivot;
            let mask_equal_before = (lp == pivot) && (c <= pivot_idx);
            if mask_less || mask_equal_before {
                sum += lp.exp();
            }
        }
        out[r] = if invalid { 0.0 } else { sum };
    }
    out
}

/// Alias for [`sum_smaller_probs`] matching `sum_smaller_probs_ref`.
pub fn sum_smaller_probs_ref(
    logprobs: &[f32],
    num_rows: usize,
    vocab_size: usize,
    sample_results: &[i32],
) -> Vec<f32> {
    sum_smaller_probs(logprobs, num_rows, vocab_size, sample_results)
}

// ---------------------------------------------------------------------------
// Structured-output bitmask — `apply_token_bitmask_by_step_inplace`
// (`dragha_engine/model_executor/layers/tilelang_ops/structure_output.py`)
// ---------------------------------------------------------------------------

/// Bits per bitmask word (`_BITS_PER_BLOCK`, `crate::structure_output::BITMASK_WORD_BITS`).
pub const BITS_PER_BLOCK: usize = BITMASK_WORD_BITS;

/// `apply_token_bitmask_by_step_inplace_ref`. `logits` `[total_q, vocab_size]`
/// row-major `f32`, modified in place. `bitmask` `[num_requests, num_words]`
/// int32, `num_words == ceil(vocab/32)` (`crate::structure_output::bitmask_shape`);
/// a token is allowed iff its bit is `1`. Disallowed -> `-inf`. `indices`
/// selects requests. `ftp` (`[num_requests+1]`) maps request -> first packed
/// row; `logits_row = ftp[req] + step`, skipped if `logits_row >= logits_end`
/// (`ftp[req+1]` or `total_q`). `vocab_effective = min(vocab, num_words*32)`.
#[allow(clippy::too_many_arguments)]
pub fn apply_token_bitmask_by_step_inplace(
    logits: &mut [f32],
    total_q: usize,
    vocab_size: usize,
    bitmask: &[i32],
    bitmask_words: usize,
    indices: &[i32],
    ftp: Option<&[i32]>,
    step: usize,
) {
    let Some(expected_logits) = total_q.checked_mul(vocab_size) else {
        panic!("logits dimensions overflow: total_q={total_q}, vocab_size={vocab_size}");
    };
    assert!(
        logits.len() >= expected_logits,
        "logits buffer length {} < expected {expected_logits} ({total_q} * {vocab_size})",
        logits.len()
    );
    // assert ceil(vocab/32) >= bitmask_words
    assert!(
        vocab_size.div_ceil(BITS_PER_BLOCK) >= bitmask_words,
        "The provided logits's vocab size should be no less than the bitmask's vocab size (converted from bitmask size). But got vocab size {vocab_size} vs bitmask size {bitmask_words}"
    );
    if let Ok(step_i32) = i32::try_from(step) {
        crate::structure_output::mask::apply_token_bitmask_by_step_inplace(
            &mut logits[..expected_logits],
            vocab_size,
            bitmask,
            bitmask_words,
            indices,
            ftp,
            step_i32,
        );
        return;
    }

    match ftp {
        None => {
            crate::structure_output::mask::apply_token_bitmask_by_step_inplace(
                &mut logits[..expected_logits],
                vocab_size,
                bitmask,
                bitmask_words,
                indices,
                None,
                0,
            );
        }
        Some(ftp_slice) => {
            let vocab_effective = vocab_size.min(bitmask_words.saturating_mul(BITS_PER_BLOCK));
            let num_words = vocab_effective.div_ceil(BITS_PER_BLOCK);
            for &request in indices {
                assert!(request >= 0, "negative request index {request}");
                let request_idx = request as usize;
                assert!(
                    request_idx < ftp_slice.len(),
                    "ftp index {request_idx} out of range (len {})",
                    ftp_slice.len()
                );
                let base = ftp_slice[request_idx] as i128 + step as i128;
                let logits_end = if request_idx + 1 < ftp_slice.len() {
                    ftp_slice[request_idx + 1] as i128
                } else {
                    total_q as i128
                };
                if base < 0 || base >= logits_end || base >= total_q as i128 || vocab_effective == 0
                {
                    continue;
                }
                let logits_row = base as usize;
                let bm_base = request_idx * bitmask_words;
                let mask_row = &bitmask[bm_base..bm_base + num_words];
                let row_base = logits_row * vocab_size;
                crate::structure_output::mask::apply_token_bitmask_by_step_inplace(
                    &mut logits[row_base..row_base + vocab_size],
                    vocab_size,
                    mask_row,
                    bitmask_words,
                    &[0],
                    None,
                    0,
                );
            }
        }
    }
}

/// `XGrammarUtils.apply_vocab_mask_by_step_inplace` (prefill `step=0`, no `ftp`):
/// `apply_token_bitmask_by_step_inplace(logits, vocab_mask, indices, None, 0)`.
pub fn apply_vocab_mask_by_step_inplace(
    logits: &mut [f32],
    total_q: usize,
    vocab_size: usize,
    vocab_mask: &[i32],
    indices: &[i32],
) {
    let num_words = vocab_size.div_ceil(BITS_PER_BLOCK);
    apply_token_bitmask_by_step_inplace(
        logits, total_q, vocab_size, vocab_mask, num_words, indices, None, 0,
    );
}

// ---------------------------------------------------------------------------
// `get_logits`
// ---------------------------------------------------------------------------

/// `get_logits`. `hidden_states` `[num_tokens, hidden_size]`, `embedding`
/// `[vocab_size, hidden_size]` (row-major). Returns `[num_tokens, vocab_size]`
/// `logits[i, j] = sum_k hidden[i,k] * embedding[j,k]`. Original uses
/// `bf16_gemm_nt`; this CPU reference keeps `f32`. `vocab_size` checked.
pub fn get_logits(
    hidden_states: &[f32],
    num_tokens: usize,
    hidden_size: usize,
    embedding: &[f32],
    vocab_size: usize,
) -> Vec<f32> {
    assert_eq!(embedding.len(), vocab_size * hidden_size, "embedding shape");
    assert_eq!(
        hidden_states.len(),
        num_tokens * hidden_size,
        "hidden_states shape"
    );
    let mut logits = vec![0.0f32; num_tokens * vocab_size];
    if num_tokens == 0 || vocab_size == 0 || hidden_size == 0 {
        return logits;
    }
    if crate::perf::gemm::use_micro_kernel(num_tokens, hidden_size, vocab_size) {
        crate::perf::gemm::gemm_nt_micro(
            hidden_states,
            embedding,
            &mut logits,
            None,
            num_tokens,
            hidden_size,
            vocab_size,
        );
    } else {
        crate::perf::gemm::gemm_nt(
            hidden_states,
            embedding,
            &mut logits,
            None,
            num_tokens,
            hidden_size,
            vocab_size,
            crate::perf::gemm::Epilogue::default(),
            crate::perf::gemm::GemmConfig::default(),
        )
        .expect("get_logits: validated shapes must succeed");
    }
    logits
}

// ---------------------------------------------------------------------------
// `compute_prompt_logprobs` + `split_prompt_logprobs`
// ---------------------------------------------------------------------------

struct PromptLogprobsChunkCtx<'a> {
    hidden_size: usize,
    embedding: &'a [f32],
    vocab_size: usize,
    inputs: &'a PromptLogprobInputs,
    force_topk: usize,
}

/// `_compute_prompt_logprobs_chunk`. Per chunk: `get_logits`, optional
/// `topk(force_topk, sorted=false)`, `fused_sample` (logprobs only,
/// `LogitsTransformInputs` slice `[start:end]`), `map_lookup` actual token.
/// Returns flat `[end-start]`. CPU reference is always "CP rank 0".
fn compute_prompt_logprobs_chunk(
    ctx: &PromptLogprobsChunkCtx<'_>,
    hidden_states_chunk: &[f32],
    chunk_len: usize,
    start: usize,
) -> Vec<f32> {
    let logits = get_logits(
        hidden_states_chunk,
        chunk_len,
        ctx.hidden_size,
        ctx.embedding,
        ctx.vocab_size,
    );
    let (work, width, token_indices): (Vec<f32>, usize, Option<Vec<i32>>) = if ctx.force_topk > 0 {
        let k = ctx.force_topk.min(ctx.vocab_size);
        let mut reduced = vec![0.0f32; chunk_len * k];
        let mut tindex = vec![0i32; chunk_len * k];
        for r in 0..chunk_len {
            let row = &logits[r * ctx.vocab_size..(r + 1) * ctx.vocab_size];
            let (vals, idxs) = top_k(row, k);
            reduced[r * k..(r + 1) * k].copy_from_slice(&vals);
            tindex[r * k..(r + 1) * k].copy_from_slice(&idxs);
        }
        (reduced, k, Some(tindex))
    } else {
        (logits, ctx.vocab_size, None)
    };

    // `LogitsTransformInputs(inputs.logits.*[start:end])`
    let end = start + chunk_len;
    let slice = |v: &[f32]| {
        v.get(start..end)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| v.to_vec())
    };
    let slice_i = |v: &[i32]| {
        v.get(start..end)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| v.to_vec())
    };
    let transform = LogitsTransformInputs {
        temperatures: slice(&ctx.inputs.logits.temperatures),
        top_ps: slice(&ctx.inputs.logits.top_ps),
        top_ks: slice_i(&ctx.inputs.logits.top_ks),
    };

    // `fused_sample(logits, transform, do_sample=false)`
    let processed = fused_sample(
        &work,
        chunk_len,
        width,
        None,
        &transform,
        DEFAULT_TAG,
        None,
        None,
        width,
        None,
        None,
    );
    let logprobs = processed.logprobs;

    // `map_lookup(token_indices, logprobs, prompt_tokens[start:end], mode)`
    let prompt_tokens_end = end.min(ctx.inputs.prompt_tokens.len());
    let actual: Vec<i32> = if start < prompt_tokens_end {
        ctx.inputs.prompt_tokens[start..prompt_tokens_end].to_vec()
    } else {
        vec![0; chunk_len]
    };
    if let Some(tindex) = &token_indices {
        map_lookup_by_key(tindex, &logprobs, chunk_len, width, &actual)
    } else {
        map_lookup_by_index(&logprobs, chunk_len, width, &actual)
    }
}

/// `compute_prompt_logprobs`. `hidden_states` `[num_rows, hidden_size]`
/// (prompt rows; caller selects `selected_prompt_indices`). `inputs` carries
/// `prompt_tokens`, `enabled`, `prompt_logprobs_lens`, per-token transform
/// scalars. Chunked by [`PROMPT_LOGPROB_CHUNK_SIZE`]. Returns flat `[num_rows]`
/// log-prob of each actual prompt token; `None` when `inputs` is `None`.
/// (Original returns `None` on non-CP-rank-0; CPU reference is rank 0.)
pub fn compute_prompt_logprobs(
    hidden_states: &[f32],
    num_rows: usize,
    hidden_size: usize,
    embedding: &[f32],
    vocab_size: usize,
    inputs: Option<&PromptLogprobInputs>,
    force_topk: usize,
) -> Option<Vec<f32>> {
    let inputs = inputs?;
    assert_eq!(
        hidden_states.len(),
        num_rows * hidden_size,
        "hidden_states shape"
    );
    let ctx = PromptLogprobsChunkCtx {
        hidden_size,
        embedding,
        vocab_size,
        inputs,
        force_topk,
    };
    let mut result = vec![0.0f32; num_rows];
    let mut start = 0usize;
    while start < num_rows {
        let end = (start + PROMPT_LOGPROB_CHUNK_SIZE).min(num_rows);
        let chunk_len = end - start;
        let hs = &hidden_states[start * hidden_size..end * hidden_size];
        let part = compute_prompt_logprobs_chunk(&ctx, hs, chunk_len, start);
        result[start..end].copy_from_slice(&part);
        start = end;
    }
    Some(result)
}

/// `split_prompt_logprobs`. `values == None` -> `[]` for enabled, `None` else.
pub fn split_prompt_logprobs(
    inputs: &PromptLogprobInputs,
    values: Option<&[f32]>,
) -> Vec<Option<PromptLogprobs>> {
    match values {
        None => inputs
            .enabled
            .iter()
            .map(|&e| if e { Some(Vec::new()) } else { None })
            .collect(),
        Some(values) => {
            assert_eq!(
                inputs.prompt_logprobs_lens.len(),
                inputs.enabled.len(),
                "prompt_logprobs_lens length mismatch"
            );
            let mut results = Vec::with_capacity(inputs.enabled.len());
            let mut offset = 0usize;
            for (i, &enabled) in inputs.enabled.iter().enumerate() {
                if enabled {
                    let length = inputs.prompt_logprobs_lens[i];
                    assert!(
                        offset
                            .checked_add(length)
                            .is_some_and(|end| end <= values.len()),
                        "prompt logprobs slice [{offset}..+{length}] exceeds values len {}",
                        values.len()
                    );
                    results.push(Some(values[offset..offset + length].to_vec()));
                    offset += length;
                } else {
                    results.push(None);
                }
            }
            assert_eq!(offset, values.len(), "prompt logprobs length mismatch");
            results
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_params::SamplingParams;

    fn approx(a: f32, b: f32, tol: f32) {
        assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
    }

    fn approx_vec(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len(), "len");
        for (x, y) in a.iter().zip(b.iter()) {
            approx(*x, *y, tol);
        }
    }

    // ---- numeric primitives ----

    #[test]
    fn softmax_log_softmax_basic() {
        let row = vec![1.0f32, 2.0, 3.0];
        let p = softmax(&row);
        approx(p.iter().sum::<f32>(), 1.0, 1e-6);
        let lp = log_softmax(&row);
        approx_vec(&lp.iter().map(|x| x.exp()).collect::<Vec<_>>(), &p, 1e-6);
        approx(
            log_sum_exp(&row),
            3.0 + ((-2f32).exp() + (-1f32).exp() + 1.0).ln(),
            1e-5,
        );
    }

    #[test]
    fn softmax_stable_extreme() {
        let row = vec![1000.0f32, 1001.0, 999.0];
        let p = softmax(&row);
        approx(p.iter().sum::<f32>(), 1.0, 1e-6);
        assert!(p.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn sort_stable_signed_zero() {
        // +0 and -0 share key; stable order preserved
        let vals = vec![0.0f32, -0.0, 1.0, 0.0, -0.0, -1.0];
        let order = sort_descending_stable(&vals);
        // descending: 1.0 first, then zeros in original order, then -1.0
        assert_eq!(order[0], 2);
        assert_eq!(&order[1..5], &[0, 1, 3, 4]);
        assert_eq!(order[5], 5);
        assert_eq!(f32_to_sortable(0.0), f32_to_sortable(-0.0));
    }

    #[test]
    fn argmax_first_max_and_inf() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        assert_eq!(argmax(&[]), -1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY]), 1);
        assert_eq!(argmax(&[0.0, -0.0]), 0); // +0/-0 tie -> lowest index
    }

    #[test]
    fn top_k_sorted_stable() {
        let (v, i) = top_k(&[1.0, 3.0, 2.0, 3.0], 2);
        assert_eq!(v, vec![3.0, 3.0]);
        assert_eq!(i, vec![1, 3]);
    }

    // ---- SAMPLING_EPS / greedy ----

    #[test]
    fn sampling_eps_value_and_greedy() {
        assert_eq!(SAMPLING_EPS, 1e-5);
        assert!(is_greedy(0.0));
        assert!(is_greedy(SAMPLING_EPS / 2.0));
        assert!(!is_greedy(SAMPLING_EPS));
        assert!(!is_greedy(1.0));
    }

    #[test]
    fn greedy_params_conversion() {
        // crate::sampling_params applies greedy conversion with SAMPLING_EPS
        let p = SamplingParams::builder()
            .temperature(0.0)
            .top_p(0.3)
            .top_k(4)
            .build()
            .unwrap();
        assert_eq!(p.temperature, SAMPLING_EPS);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.top_k, -1);
    }

    #[test]
    fn temperature_scaling() {
        let mut row = vec![1.0f32, 2.0, 3.0];
        apply_temperature(&mut row, 2.0);
        approx_vec(&row, &[0.5, 1.0, 1.5], 1e-6);
        // greedy temperature == SAMPLING_EPS -> sharp (not clamped here)
        let mut g = vec![1.0f32, 2.0, 3.0];
        apply_temperature(&mut g, SAMPLING_EPS_F32);
        assert!(g[2] > g[1] && g[1] > g[0]);
    }

    // ---- top-k ----

    #[test]
    fn top_k_filter() {
        let mut row = vec![1.0f32, 4.0, 2.0, 3.0];
        apply_top_k(&mut row, 2);
        assert_eq!(row[1], 4.0); // top
        assert_eq!(row[3], 3.0); // second
        assert_eq!(row[0], f32::NEG_INFINITY);
        assert_eq!(row[2], f32::NEG_INFINITY);
        // top_k == vocab keeps all; top_k > vocab clamps
        let mut all = vec![1.0f32, 4.0, 2.0];
        apply_top_k(&mut all, 100);
        assert!(all.iter().all(|x| x.is_finite()));
        // top_k = -1 disables
        let mut off = vec![1.0f32, 4.0, 2.0];
        apply_top_k(&mut off, -1);
        assert!(off.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn top_k_after_top_p_recompute_order() {
        // top-p then top-k, order recomputed after masking (apply_top_p_top_k_ref)
        let mut row = vec![0.4f32, 0.3, 0.2, 0.1];
        // convert to logits (softmax inverse isn't needed; use logs)
        let mut logits = row.iter().map(|p| p.ln()).collect::<Vec<_>>();
        apply_top_p_top_k(&mut logits, 1.0, 2);
        let surviving = logits.iter().filter(|x| x.is_finite()).count();
        assert_eq!(surviving, 2);
        row.clear();
    }

    // ---- top-p (nucleus) ----

    #[test]
    fn top_p_nucleus() {
        // probs ~ [0.5, 0.25, 0.125, 0.125]; top_p=0.5: exclusive cumsum of
        // rank1 == 0.5, NOT > 0.5 (strict), so rank0+rank1 survive.
        let logits = vec![
            (0.5f32).ln(),
            (0.25f32).ln(),
            (0.125f32).ln(),
            (0.125f32).ln(),
        ];
        let mut row = logits.clone();
        apply_top_p(&mut row, 0.5);
        assert!(row[0].is_finite());
        assert!(row[1].is_finite()); // exclusive cumsum 0.5 not > 0.5
        assert!(row[2].is_infinite()); // 0.75 > 0.5
        assert!(row[3].is_infinite()); // 0.875 > 0.5
                                       // top_p=1.0 disables
        let mut full = logits.clone();
        apply_top_p(&mut full, 1.0);
        assert!(full.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn top_p_keeps_min_prefix_crossing() {
        // cumulative-exclusive > top_p removes; token that crosses p is kept
        let logits = vec![(0.4f32).ln(), (0.35f32).ln(), (0.25f32).ln()];
        let mut row = logits;
        apply_top_p(&mut row, 0.5); // exclusive cumsum: 0, .4, .75 ; remove .75>.5
        assert!(row[0].is_finite());
        assert!(row[1].is_finite()); // 0.4 exclusive not > 0.5 -> kept
        assert!(row[2].is_infinite()); // 0.75 exclusive > 0.5 -> removed
    }

    // ---- full fused_sample_ref ----

    fn kernel(num_rows: usize, temperature: f32, top_p: f32, top_k: i32) -> SamplingKernelInputs {
        SamplingKernelInputs {
            logits: LogitsTransformInputs::no_op(num_rows).temps(temperature, top_p, top_k),
            seq_seeds: vec![0; num_rows],
            sample_positions: vec![0; num_rows],
        }
    }

    // helper trait-less construction
    trait Temps {
        fn temps(self, t: f32, p: f32, k: i32) -> Self;
    }
    impl Temps for LogitsTransformInputs {
        fn temps(mut self, t: f32, p: f32, k: i32) -> Self {
            self.temperatures = vec![t; self.temperatures.len()];
            self.top_ps = vec![p; self.top_ps.len()];
            self.top_ks = vec![k; self.top_ks.len()];
            self
        }
    }

    #[test]
    fn fused_sample_logprobs_only() {
        let logits = vec![1.0f32, 2.0, 3.0, 4.0];
        let transform = LogitsTransformInputs::no_op(1);
        let out = fused_sample(
            &logits,
            1,
            4,
            None,
            &transform,
            DEFAULT_TAG,
            None,
            None,
            4,
            None,
            None,
        );
        assert!(out.sample_result.is_none());
        let expected = log_softmax(&[1.0, 2.0, 3.0, 4.0]);
        approx_vec(&out.logprobs, &expected, 1e-5);
    }

    #[test]
    fn fused_sample_renormalizes_after_filtering() {
        let logits = vec![1.0f32, 2.0, 3.0, 4.0];
        let transform = LogitsTransformInputs::no_op(1).temps(1.0, 1.0, 1); // top_k=1
        let out = fused_sample(
            &logits,
            1,
            4,
            None,
            &transform,
            DEFAULT_TAG,
            None,
            None,
            4,
            None,
            None,
        );
        // only argmax survives -> logprob 0 for it, -inf others
        approx(out.logprobs[3], 0.0, 1e-6);
        assert!(out.logprobs[0].is_infinite() && out.logprobs[0] < 0.0);
        // renormalized over surviving set
        let surviving_sum: f32 = out.logprobs.iter().map(|x| x.exp()).sum();
        approx(surviving_sum, 1.0, 1e-5);
    }

    #[test]
    fn greedy_via_sampling_eps_is_argmax() {
        // temperature < SAMPLING_EPS -> clamp SAMPLING_EPS; near-one-hot -> argmax sample
        let logits = vec![0.1f32, 5.0, 0.3, -1.0];
        let k = kernel(1, SAMPLING_EPS_F32, 1.0, -1);
        let out = fused_sample(
            &logits,
            1,
            4,
            Some(&k),
            &k.logits,
            DEFAULT_TAG,
            None,
            None,
            4,
            None,
            None,
        );
        assert_eq!(out.sample_result.unwrap()[0], 1);
    }

    #[test]
    fn random_sampling_deterministic() {
        let probs = vec![0.25f32, 0.25, 0.25, 0.25];
        let a = random_sampling_row(&probs, 42, 0, false);
        let b = random_sampling_row(&probs, 42, 0, false);
        assert_eq!(a, b);
        // zero-probability tokens never sampled
        let sparse = vec![0.0f32, 1.0, 0.0, 0.0];
        for seed in [0u64, 1, 42, 1234, 999999] {
            assert_eq!(random_sampling_row(&sparse, seed, 0, false), 1);
        }
        // degenerate single nonzero
        let one = vec![0.0f32, 0.0, 1e-9, 0.0];
        assert_eq!(random_sampling_row(&one, 7, 3, false), 2);
    }

    #[test]
    fn hash_to_uniform_range_and_splitmix() {
        for seed in [0i64, 1, -1, i64::MAX, i64::MIN, 123456789] {
            let u = hash_to_uniform(seed);
            assert!((0.0..1.0).contains(&u), "u={u}");
        }
        // SplitMix64(0): first output 0xE220A8397B1DCDAF -> /2^53
        let z = SPLITMIX64_GOLDEN; // seed 0 + golden
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let z = z ^ (z >> 31);
        approx(
            hash_to_uniform(0) as f32,
            (((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) as f32,
            1e-9,
        );
    }

    #[test]
    fn random_sampling_uniform_distribution_sanity() {
        // deterministic across batch order; row independent
        let vocab = 4usize;
        let n = 8usize;
        let probs = vec![0.25f32; n * vocab];
        let seeds: Vec<u64> = (0..n as u64).map(|x| x + 12345).collect();
        let pos = vec![0i32; n];
        let out = random_sampling(&probs, n, vocab, &seeds, &pos, false);
        assert_eq!(out.len(), n);
        // batch invariance: single row matches batched
        for r in 0..n {
            let single = random_sampling(
                &probs[r * vocab..(r + 1) * vocab],
                1,
                vocab,
                &[seeds[r]],
                &[pos[r]],
                false,
            );
            assert_eq!(single[0], out[r]);
        }
    }

    #[test]
    fn seed_block_offset() {
        let s = seed_block(&[0, 5], MTP_SEED_OFFSET);
        assert_eq!(s, vec![MTP_SEED_OFFSET, MTP_SEED_OFFSET + 5]);
        assert_eq!(seed_offset_for_tag("default"), 0);
        assert_eq!(seed_offset_for_tag("mtp"), MTP_SEED_OFFSET);
        assert_eq!(i64_of(u64::MAX), -1);
        assert_eq!(urshift(-1, 11), ((1u64 << 53) - 1) as i64);
    }

    // ---- process_sampling ----

    #[test]
    fn process_sampling_basic() {
        let logits = vec![1.0f32, 2.0, 3.0, 0.5];
        let k = kernel(1, 1.0, 1.0, -1);
        let out = process_sampling(&logits, 1, 4, &k, 0, &ProcessSamplingOptions::default());
        assert_eq!(out.width, 4);
        assert!(out.token_index.is_none());
        approx_vec(&out.logprobs, &log_softmax(&logits), 1e-5);
        assert_eq!(out.candidate_token_ids.len(), 1);
    }

    #[test]
    fn process_sampling_greedy() {
        let logits = vec![0.0f32, 0.0, 9.0, 1.0];
        let k = kernel(1, SAMPLING_EPS_F32, 1.0, -1);
        let out = process_sampling(&logits, 1, 4, &k, 0, &ProcessSamplingOptions::default());
        assert_eq!(out.candidate_token_ids[0], 2);
    }

    #[test]
    fn process_sampling_row_to_req_expansion() {
        // 2 requests, packed rows: req0 has 2 rows, req1 has 1 row
        let logits = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0]; // [3, 2]
        let per_req = SamplingKernelInputs {
            logits: LogitsTransformInputs::new(vec![1.0, 1.0], vec![1.0, 1.0], vec![-1, -1]),
            seq_seeds: vec![10, 20],
            sample_positions: vec![100, 200],
        };
        let row_to_req = [0i32, 0, 1];
        let local_step = [0i32, 1, 0];
        let opts = ProcessSamplingOptions {
            row_to_req: Some(&row_to_req),
            local_step: Some(&local_step),
            ..Default::default()
        };
        let out = process_sampling(&logits, 3, 2, &per_req, 0, &opts);
        assert_eq!(out.total_q, 3);
        // expanded params
        let expanded = expand_sampling_params(&per_req, &row_to_req, &local_step);
        assert_eq!(expanded.seq_seeds, vec![10, 10, 20]);
        assert_eq!(
            expanded.sample_positions,
            vec![100, 100 + DRAFT_POS_HASH_MUL, 200]
        );
    }

    #[test]
    fn process_sampling_force_topk() {
        let logits = vec![0.1f32, 5.0, 0.2, 0.3, 4.0, 0.4]; // [1, 6]
        let k = kernel(1, 1.0, 1.0, -1);
        let out = process_sampling(&logits, 1, 6, &k, 2, &ProcessSamplingOptions::default());
        assert_eq!(out.width, 2);
        let tindex = out.token_index.expect("force_topk token_index");
        assert_eq!(tindex.len(), 2);
        // top-2 are token 1 (5.0) and token 4 (4.0)
        assert!(tindex.contains(&1) && tindex.contains(&4));
        assert_eq!(out.logprobs.len(), 2);
    }

    // ---- reject sampling ----

    #[test]
    fn reject_sampling_sentinel_forces_reject() {
        // draft_tid = -1 -> accept=false, draft_selected=-inf
        let vocab = 4usize;
        let logits = vec![1.0f32, 2.0, 3.0, 0.0];
        let k = kernel(1, 1.0, 1.0, -1);
        let draft_llp = log_softmax(&logits);
        let is_verify = [true];
        let draft_tids = [-1i32];
        let opts = ProcessSamplingOptions {
            is_verify: Some(&is_verify),
            last_nextn_token_logprobs: Some(&draft_llp),
            draft_token_ids_pool: Some(&draft_tids),
            ..Default::default()
        };
        let out = process_sampling(&logits, 1, vocab, &k, 0, &opts);
        assert_eq!(out.accept_result_verify, Some(vec![false]));
        assert!(out.draft_selected_logprobs.unwrap()[0].is_infinite());
    }

    #[test]
    fn reject_sampling_identical_draft_accepts() {
        // draft == target -> residual ~0, accept_lp ~0 -> exp=1 > U -> accept
        let vocab = 4usize;
        let logits = vec![1.0f32, 2.0, 3.0, 0.0];
        let k = kernel(1, 1.0, 1.0, -1);
        let draft_llp = log_softmax(&logits); // identical distribution
        let is_verify = [true];
        let draft_token = 2i32; // argmax
        let draft_tids = [draft_token];
        let opts = ProcessSamplingOptions {
            is_verify: Some(&is_verify),
            last_nextn_token_logprobs: Some(&draft_llp),
            draft_token_ids_pool: Some(&draft_tids),
            ..Default::default()
        };
        let out = process_sampling(&logits, 1, vocab, &k, 0, &opts);
        assert_eq!(out.accept_result_verify, Some(vec![true]));
        // candidate = draft token when accepted
        assert_eq!(out.candidate_token_ids[0], draft_token);
        // accept_probs ~ 1
        approx(out.accept_probs.unwrap()[0], 1.0, 1e-4);
    }

    #[test]
    fn reject_sampling_non_verify_row() {
        // non-verify rows always accept=true, accept_probs=1, fresh sample
        let vocab = 4usize;
        let logits = vec![1.0f32, 2.0, 3.0, 0.0];
        let k = kernel(1, 1.0, 1.0, -1);
        let draft_llp = log_softmax(&[0.0, 0.0, 0.0, 0.0]);
        let is_verify = [false];
        let draft_tids = [0i32];
        let opts = ProcessSamplingOptions {
            is_verify: Some(&is_verify),
            last_nextn_token_logprobs: Some(&draft_llp),
            draft_token_ids_pool: Some(&draft_tids),
            ..Default::default()
        };
        let out = process_sampling(&logits, 1, vocab, &k, 0, &opts);
        assert_eq!(out.accept_result_verify, Some(vec![true]));
        assert_eq!(out.accept_probs, Some(vec![1.0]));
    }

    // ---- prepare_verification_metadata ----

    #[test]
    fn verification_metadata() {
        // req0: 2 rows, req1: 1 row
        let (row_to_req, local_step, is_verify) =
            prepare_verification_metadata(&[0, 2], &[2, 1], 3);
        assert_eq!(row_to_req, vec![0, 0, 1]);
        assert_eq!(local_step, vec![0, 1, 0]);
        assert_eq!(is_verify, vec![true, false, false]);
    }

    // ---- map_lookup ----

    #[test]
    fn map_lookup_modes() {
        let value = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        // by_index
        assert_eq!(map_lookup_by_index(&value, 1, 4, &[2]), vec![0.3]);
        assert!(map_lookup_by_index(&value, 1, 4, &[-1])[0].is_infinite());
        assert!(map_lookup_by_index(&value, 1, 4, &[4])[0].is_infinite());
        // by_key
        let key = vec![10i32, 11, 12, 13];
        assert_eq!(map_lookup_by_key(&key, &value, 1, 4, &[11]), vec![0.2]);
        assert!(map_lookup_by_key(&key, &value, 1, 4, &[99])[0].is_infinite());
    }

    // ---- sum_smaller_probs ----

    #[test]
    fn sum_smaller_probs_ordering() {
        // logprobs of probs [0.1,0.2,0.3,0.4]; ascending prob order
        let probs = [0.1f32, 0.2, 0.3, 0.4];
        let lp: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        // sample token 1 (p=0.2): ascending order -> 0.1 then 0.2 => 0.3
        approx(sum_smaller_probs(&lp, 1, 4, &[1])[0], 0.3, 1e-5);
        // sample token 3 (p=0.4): total => 1.0
        approx(sum_smaller_probs(&lp, 1, 4, &[3])[0], 1.0, 1e-5);
        // sample token 0 (p=0.1): => 0.1
        approx(sum_smaller_probs(&lp, 1, 4, &[0])[0], 0.1, 1e-5);
        // invalid negative -> 0
        assert_eq!(sum_smaller_probs(&lp, 1, 4, &[-1])[0], 0.0);
    }

    #[test]
    fn sum_smaller_probs_ties_ordered_by_column() {
        // equal probs tie -> ordered by column index
        let lp = vec![0.25f32.ln(); 4];
        // token 1 inclusive tie group: cols 0,1 => 0.5 ; token 3 => 1.0
        approx(sum_smaller_probs(&lp, 1, 4, &[1])[0], 0.5, 1e-5);
        approx(sum_smaller_probs(&lp, 1, 4, &[3])[0], 1.0, 1e-5);
        approx(sum_smaller_probs(&lp, 1, 4, &[0])[0], 0.25, 1e-5);
    }

    // ---- structured-output bitmask ----

    #[test]
    fn bitmask_shape_full_mask() {
        assert_eq!(crate::structure_output::bitmask_shape(2, 33), (2, 2));
        assert_eq!(crate::structure_output::FULL_MASK, -1);
        assert_eq!(BITS_PER_BLOCK, 32);
        assert_eq!(FULL_MASK, -1);
    }

    #[test]
    fn apply_token_bitmask_no_ftp() {
        let vocab = 8usize;
        let words = vocab.div_ceil(32);
        let mut logits = vec![0.0f32; 2 * vocab];
        // request 0: allow token 3 only ; request 1: full mask (-1)
        let mut bitmask = vec![FULL_MASK; 2 * words];
        bitmask[0] = 1 << 3; // only bit 3 set
        let indices = [0i32];
        apply_token_bitmask_by_step_inplace(
            &mut logits,
            2,
            vocab,
            &bitmask,
            words,
            &indices,
            None,
            0,
        );
        for c in 0..vocab {
            if c == 3 {
                assert_eq!(logits[c], 0.0);
            } else {
                assert!(logits[c].is_infinite() && logits[c] < 0.0);
            }
        }
        // row 1 untouched
        assert!(logits[vocab..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn apply_token_bitmask_with_ftp_step() {
        // packed rows; ftp = [0, 2]; step selects request-local row
        let vocab = 4usize;
        let words = vocab.div_ceil(32);
        let total_q = 4;
        let mut logits = vec![0.0f32; total_q * vocab];
        // request 0 spans rows 0..2, request 1 spans rows 2..4
        let bitmask = vec![0i32; 2 * words]; // nothing allowed
        let ftp = [0i32, 2];
        let indices = [1i32];
        let step = 1usize;
        apply_token_bitmask_by_step_inplace(
            &mut logits,
            total_q,
            vocab,
            &bitmask,
            words,
            &indices,
            Some(&ftp),
            step,
        );
        // req1 logits_row = ftp[1] + step = 3 ; logits_end = total_q = 4
        let row3 = &logits[3 * vocab..4 * vocab];
        assert!(row3.iter().all(|x| x.is_infinite() && *x < 0.0));
        // other rows untouched
        assert!(logits[0..3 * vocab].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn apply_token_bitmask_skips_out_of_range_step() {
        let vocab = 4usize;
        let words = 1usize;
        let mut logits = vec![0.0f32; vocab];
        let bitmask = vec![0i32; words];
        // ftp[0]=0, ftp[1]=1 -> logits_row = 0+5=5 >= end=1 -> skipped
        let ftp = [0i32, 1];
        let indices = [0i32];
        apply_token_bitmask_by_step_inplace(
            &mut logits,
            1,
            vocab,
            &bitmask,
            words,
            &indices,
            Some(&ftp),
            5,
        );
        assert!(logits.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn apply_token_bitmask_word_boundary() {
        // vocab 33 -> 2 words; token 32 is bit 0 of word 1
        let vocab = 33usize;
        let words = vocab.div_ceil(32);
        let mut logits = vec![0.0f32; vocab];
        let mut bitmask = vec![0; words]; // disallow 0..31
        bitmask[1] = 1; // allow token 32
        apply_token_bitmask_by_step_inplace(&mut logits, 1, vocab, &bitmask, words, &[0], None, 0);
        assert_eq!(logits[32], 0.0);
        assert!(logits[0].is_infinite());
        assert!(logits[31].is_infinite());
    }

    #[test]
    fn apply_vocab_mask_by_step_inplace_prefill() {
        let vocab = 8usize;
        let words = 1usize;
        let mut logits = vec![0.0f32; vocab];
        let mask = vec![FULL_MASK; words]; // all allowed
        apply_vocab_mask_by_step_inplace(&mut logits, 1, vocab, &mask, &[0]);
        assert!(logits.iter().all(|&x| x == 0.0));
    }

    // ---- get_logits ----

    #[test]
    fn get_logits_matmul_nt() {
        // hidden [1,2], embedding [2 vocab, 2 hidden]; logits = hidden @ emb^T
        let hidden = vec![1.0f32, 2.0];
        let embedding = vec![3.0f32, 4.0, 5.0, 6.0]; // vocab 2
        let logits = get_logits(&hidden, 1, 2, &embedding, 2);
        approx_vec(
            &logits,
            &[1.0 * 3.0 + 2.0 * 4.0, 1.0 * 5.0 + 2.0 * 6.0],
            1e-5,
        );
    }

    // ---- prompt logprobs ----

    #[test]
    fn split_prompt_logprobs_none_values() {
        let inputs = PromptLogprobInputs {
            enabled: vec![true, false, true],
            prompt_logprobs_lens: vec![2, 0, 1],
            ..Default::default()
        };
        let out = split_prompt_logprobs(&inputs, None);
        assert_eq!(out, vec![Some(vec![]), None, Some(vec![])]);
    }

    #[test]
    fn split_prompt_logprobs_values() {
        let inputs = PromptLogprobInputs {
            enabled: vec![true, false, true],
            prompt_logprobs_lens: vec![2, 0, 1],
            ..Default::default()
        };
        let out = split_prompt_logprobs(&inputs, Some(&[0.1, 0.2, 0.3]));
        assert_eq!(out[0], Some(vec![0.1, 0.2]));
        assert_eq!(out[1], None);
        assert_eq!(out[2], Some(vec![0.3]));
    }

    #[test]
    fn compute_prompt_logprobs_actual_token() {
        // one-hot embedding so logits pick actual token deterministically
        let hidden_size = 2usize;
        let vocab = 3usize;
        // embedding row j = e_j (one-hot) scaled
        let embedding = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]; // vocab 3, hidden 2
                                                            // single prompt-logprob row, actual next token = 1
        let hidden_states = vec![0.0f32, 5.0]; // [1, 2]
        let inputs = PromptLogprobInputs {
            prompt_tokens: vec![1],
            prompt_logprobs_lens: vec![1],
            enabled: vec![true],
            logits: LogitsTransformInputs::no_op(1),
        };
        let result = compute_prompt_logprobs(
            &hidden_states,
            1,
            hidden_size,
            &embedding,
            vocab,
            Some(&inputs),
            0,
        )
        .unwrap();
        assert_eq!(result.len(), 1);
        // logprob of token 1 = logits[1] - logsumexp(logits)
        let logits = get_logits(&hidden_states, 1, hidden_size, &embedding, vocab);
        let expected = log_softmax(&logits)[1];
        approx(result[0], expected, 1e-5);
    }

    #[test]
    fn prompt_logprob_chunk_size() {
        assert_eq!(PROMPT_LOGPROB_CHUNK_SIZE, 8192);
    }

    #[test]
    #[should_panic(expected = "negative request index -1")]
    fn apply_token_bitmask_rejects_negative_request_with_ftp() {
        let mut logits = vec![0.0f32; 4];
        let bitmask = vec![0i32; 1];
        let ftp = [0i32, 1];
        apply_token_bitmask_by_step_inplace(&mut logits, 1, 4, &bitmask, 1, &[-1], Some(&ftp), 0);
    }

    #[test]
    fn apply_token_bitmask_handles_large_step_above_i32_max() {
        let mut logits = vec![1.0f32; 4];
        let bitmask = vec![0i32; 1];
        let ftp = [0i32, 1];
        apply_token_bitmask_by_step_inplace(
            &mut logits,
            1,
            4,
            &bitmask,
            1,
            &[0],
            Some(&ftp),
            i32::MAX as usize + 1,
        );
        assert!(logits.iter().all(|&x| x == 1.0));
    }

    #[test]
    #[should_panic(expected = "logits buffer length")]
    fn apply_token_bitmask_rejects_short_logits() {
        let mut logits = vec![0.0f32; 3];
        let bitmask = vec![0i32; 1];
        apply_token_bitmask_by_step_inplace(&mut logits, 1, 4, &bitmask, 1, &[0], None, 0);
    }

    #[test]
    fn remap_draft_topk_computes_outside_mass() {
        // Draft top-2 is tokens [0, 1] with probs [0.6, 0.4]; target top-2 is [1, 2].
        // Token 0 is outside target top-k, so outside_mass = float_to_fixed(0.6).
        let draft_index = [0i32, 1];
        let draft_lp = [0.6f32.ln(), 0.4f32.ln()];
        let draft_pool = [0i32]; // drafted token 0 (outside target top-2)
        let target_index = [1i32, 2];
        let read_rows = [0i32];
        let (aligned, local_ids, identity, outside_mass) = remap_draft_topk_with_outside_mass(
            &draft_index,
            &draft_lp,
            &draft_pool,
            &target_index,
            &read_rows,
            1,
            2,
            4,
        );
        assert_eq!(identity, vec![0]);
        assert_eq!(local_ids, vec![-1]);
        approx(aligned[0], 0.4f32.ln(), 1e-6);
        assert!(aligned[1].is_infinite() && aligned[1] < 0.0);
        let expected_outside = float_to_fixed_ref(&[0.6f32], 31)[0] as u32;
        assert_eq!(outside_mass[0], expected_outside);
    }
}
