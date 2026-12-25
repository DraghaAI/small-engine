//! Ported from Python: `dragha_engine/model_executor/layers/sampler.py`.
//!
//! A CPU reference of `Sampler`. The original is a `torch.nn.Module` that runs
//! on CUDA with custom TileLang kernels, MTP/speculative verification, CUDA
//! streams, context-parallel ranks, and `deep_select.topk`. This port keeps the
//! hardware-independent sampling math on `f32` logits and drops the
//! CUDA/async/distributed machinery and the MTP `DFlash` draft module. The
//! scalar sampling knobs come from
//! `crate::sampling_params::{SamplingParams, SamplingScalars, SAMPLING_EPS}`,
//! and structured-output uses packed int32 masks from `crate::structure_output`.
//!
//! Faithfully ported pieces of `sampler.py`:
//! * `__init__`: `vocab_size`, `force_topk`, `need_sum_smaller_probs`,
//!   `decode_token_blacklist` (masked to `-inf`).
//! * `_prefill_golden_gen`, `_prepare_top_info`, `_update_golden_tokens`
//!   (golden override, `-1` sentinel, `force_topk` remapping,
//!   `sum_smaller_probs`, `top_logprobs`, `map_lookup`).
//! * `_verification` (non-speculative path) -> [`Sampler::decode`].
//! * first-token EOS suppression `first_n_token_no_eos` (+`eos_id`),
//!   `logits[row, eos].fill_(-inf)`, driven by `eos_suppression_rows`.
//! * `ignore_eos` / `eos_id` stop-token mapping (`prepare_sample.cpp`).
//! * structured output: `apply_token_bitmask_by_step_inplace`
//!   (`XGrammarUtils.apply_vocab_mask_by_step_inplace` /
//!   `apply_vocab_mask_by_step_inplace`) before sampling.
//! * `process_sampling` + `fused_sample_ref` sampling math (re-exported).
//!
//! Greedy (`temperature < SAMPLING_EPS`, converted to `temperature=SAMPLING_EPS,
//! top_p=1, top_k=-1` in `SamplingParams`) reduces to [`sample_greedy`]
//! (stable argmax); [`sample_greedy`] is also exposed directly.

use crate::engine::sequence::SequenceMetadata;
use crate::sampling_params::{SamplingParams, SamplingScalars, SAMPLING_EPS};
use crate::structure_output::BITMASK_WORD_BITS;

pub use crate::model_executor::layers::sampler_utils::{
    self, apply_token_bitmask_by_step_inplace, apply_top_k, apply_top_p, apply_top_p_top_k,
    apply_vocab_mask_by_step_inplace, argmax, fused_sample, log_softmax, process_sampling,
    random_sampling, sum_smaller_probs, top_k, LogitsTransformInputs, ProcessSamplingOptions,
    ProcessSamplingOutput, PromptLogprobInputs, PromptLogprobs, SamplingKernelInputs,
    DRAFT_PROB_PENALTY, MTP_SEED_OFFSET, SAMPLING_EPS_F32,
};

/// `_MTP_SEED_OFFSET` re-export.
pub const SAMPLING_EPS_VALUE: f64 = SAMPLING_EPS;

/// Output of [`Sampler::get_so_mask`] (`Sampler._get_so_mask`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SoMask {
    /// `[num_requests, ceil(vocab/32)]` packed int32 next-token masks; only the
    /// rows listed in `indices` are meaningful.
    pub bitmask: Vec<i32>,
    /// Request rows whose bitmask must be applied to the logits.
    pub indices: Vec<i32>,
    /// `[num_requests]` updated `so_status` to write back into the ledger:
    /// `-1` aborted, `0` no SO, `1` just started, `2` started.
    pub status: Vec<i32>,
}

/// `golden_output == -1` sentinel (`_update_golden_tokens`, `get_accept_result`).
pub const GOLDEN_NONE: i32 = -1;

/// `eos` suppression sentinel in `stop_token_ids` (`-1` = no eos stop).
pub const NO_EOS_STOP: i32 = -1;

// ---------------------------------------------------------------------------
// `DraghaEngineTopkInfo`, `SampledInfo`
// ---------------------------------------------------------------------------

/// `DraghaEngineTopkInfo`. `topk == None`/`0` -> members `None`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraghaEngineTopkInfo {
    /// Configured top-k logprobs width (`None` or `0` disables top-k logprobs).
    pub topk: Option<usize>,
    /// `[num_token, topk]` `f32`, logps before tokens (matches `deep_select`).
    pub logps: Option<Vec<f32>>,
    /// `[num_token, topk]` `i32`.
    pub tokens: Option<Vec<i32>>,
}

impl DraghaEngineTopkInfo {
    /// Allocate zero-initialized buffers for `req_cnt` rows of width `topk`,
    /// or return an empty [`DraghaEngineTopkInfo`] when `topk == 0`.
    pub fn from_reqcnt_topk(req_cnt: usize, topk: usize) -> Self {
        if topk == 0 {
            return Self::default();
        }
        Self {
            topk: Some(topk),
            logps: Some(vec![0.0; req_cnt * topk]),
            tokens: Some(vec![0; req_cnt * topk]),
        }
    }
}

/// `SampledInfo`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SampledInfo {
    /// Batch size / number of sampled rows.
    pub bs: Option<usize>,
    /// Speculative decode lookahead width (`1` for non-speculative sampling).
    pub nextn: usize,
    /// Whether `token_ids` come from speculative draft verification.
    pub is_verified_token: bool,
    /// `[bs]` newly sampled token ids.
    pub token_ids: Vec<i32>,
    /// `[bs]` token log-probs.
    pub token_logprobs: Vec<f32>,
    /// Top-k token log-probs and ids per row (`topk_tokens`).
    pub topk_tokens: DraghaEngineTopkInfo,
    /// `[bs]`, only when `need_sum_smaller_probs`.
    pub sum_smaller_probs: Option<Vec<f32>>,
}

impl SampledInfo {
    /// Construct a `SampledInfo` initialized for batch size `bs` and `nextn = 1`.
    pub fn new(bs: usize) -> Self {
        Self {
            bs: Some(bs),
            nextn: 1,
            ..Default::default()
        }
    }
}

// ---------------------------------------------------------------------------
// `PrefillSamplingInputs` (`csrc` struct) + EOS handling
// ---------------------------------------------------------------------------

/// `PrefillSamplingInputs`. `eos_suppression_rows`/`eos_token_ids` are aligned.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrefillSamplingInputs {
    /// Prompt logprob computation inputs (`prompt_tokens`, `enabled`, transforms).
    pub prompt_logprobs: PromptLogprobInputs,
    /// Logits row indices whose first-token EOS should be suppressed to `-inf`.
    pub eos_suppression_rows: Vec<i32>,
    /// EOS token id to suppress for each corresponding row in `eos_suppression_rows`.
    pub eos_token_ids: Vec<i32>,
}

/// `suppresses_eos` (`csrc/engine/prepare_sample.cpp`):
/// `first_n_token_no_eos == 1 && is_last_prompt_chunk`.
pub fn suppresses_eos(scalars: &SamplingScalars, is_last_prompt_chunk: bool) -> bool {
    scalars.first_n_token_no_eos == 1 && is_last_prompt_chunk
}

/// `suppresses_eos_for_seq`: checks `first_n_token_no_eos == 1 && is_last_prompt_chunk && output_len == 0`.
pub fn suppresses_eos_for_seq(
    scalars: &SamplingScalars,
    is_last_prompt_chunk: bool,
    output_len: usize,
) -> bool {
    suppresses_eos(scalars, is_last_prompt_chunk) && output_len == 0
}

/// `first_n_token_no_eos` suppression count as `usize` (`max(0)`).
pub fn first_n_token_no_eos(scalars: &SamplingScalars) -> usize {
    scalars.first_n_token_no_eos.max(0) as usize
}

/// EOS `eos_id` as `i32`, checked range (`checked_token_id`).
pub fn eos_id_i32(scalars: &SamplingScalars) -> i32 {
    scalars.eos_id.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Whether a generated token ends the sequence. `ignore_eos` disables the EOS
/// check (`scheduler.hpp`: `!ignore_eos && token_id == eos_token_id`).
pub fn is_eos_stop(token_id: i32, scalars: &SamplingScalars) -> bool {
    !scalars.ignore_eos && token_id as i64 == scalars.eos_id
}

/// `ignore_eos` -> `stop_token_ids`. Original `stop_token_ids` `[num_reqs, 2]`:
/// `[ignore_eos ? -1 : eos_id, -1]`. `-1` never matches non-negative tokens.
pub fn stop_token_ids(scalars: &SamplingScalars) -> [i32; 2] {
    [
        if scalars.ignore_eos {
            NO_EOS_STOP
        } else {
            eos_id_i32(scalars)
        },
        NO_EOS_STOP,
    ]
}

/// Mask `eos_id` -> `-inf` for one logits row (`logits[row, eos].fill_(-inf)`).
/// Out-of-range `eos_id` is a no-op.
pub fn apply_eos_suppression(logits_row: &mut [f32], eos_id: i64) {
    if eos_id >= 0 && (eos_id as usize) < logits_row.len() {
        logits_row[eos_id as usize] = f32::NEG_INFINITY;
    }
}

// ---------------------------------------------------------------------------
// `Sampler`
// ---------------------------------------------------------------------------

/// CPU reference `Sampler`.
#[derive(Clone, Debug)]
pub struct Sampler {
    /// Target vocabulary size per logits row.
    pub vocab_size: usize,
    /// `force_topk` (`DRAGHAENGINE_SAMPLER_FORCE_TOPK`); `0` disables.
    pub force_topk: usize,
    /// `need_sum_smaller_probs` (`DRAGHAENGINE_COMPUTE_SUM_SMALLER_PROBS`).
    pub need_sum_smaller_probs: bool,
    /// `decode_token_blacklist`; masked to `-inf` on every logits row.
    pub decode_token_blacklist: Vec<i32>,
}

impl Sampler {
    /// Construct a `Sampler` with default flags (`force_topk = 0`, no blacklist).
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            force_topk: 0,
            need_sum_smaller_probs: false,
            decode_token_blacklist: Vec::new(),
        }
    }

    /// Construct a `Sampler` configured from a cached [`crate::environ::EnvsSnapshot`]
    /// without cloning `dragha_engine_decode_token_blacklist`.
    pub fn from_snapshot(vocab_size: usize, env: &crate::environ::EnvsSnapshot) -> Self {
        let force_topk = env.dragha_engine_sampler_force_topk.max(0) as usize;
        let blacklist = env
            .dragha_engine_decode_token_blacklist
            .split(',')
            .filter_map(|s| s.trim().parse::<i32>().ok())
            .collect();
        Self {
            vocab_size,
            force_topk,
            need_sum_smaller_probs: env.dragha_engine_compute_sum_smaller_probs,
            decode_token_blacklist: blacklist,
        }
    }

    /// Construct a `Sampler` configured from the process-wide cached [`crate::environ::Envs::snapshot`].
    pub fn from_env(vocab_size: usize) -> Self {
        Self::from_snapshot(vocab_size, crate::environ::Envs::snapshot())
    }

    /// Set the `force_topk` candidate reduction width (`0` disables).
    pub fn with_force_topk(mut self, force_topk: usize) -> Self {
        self.force_topk = force_topk;
        self
    }

    /// Enable or disable `sum_smaller_probs` output computation.
    pub fn with_sum_smaller_probs(mut self, need: bool) -> Self {
        self.need_sum_smaller_probs = need;
        self
    }

    /// Set token IDs masked to `-inf` on decode logits rows.
    pub fn with_decode_token_blacklist(mut self, blacklist: Vec<i32>) -> Self {
        self.decode_token_blacklist = blacklist;
        self
    }

    /// `logits.index_fill_(-1, decode_token_blacklist, -inf)`.
    pub fn apply_decode_token_blacklist(&self, logits: &mut [f32]) {
        if self.vocab_size == 0 || self.decode_token_blacklist.is_empty() {
            return;
        }
        for row in logits.chunks_mut(self.vocab_size) {
            for &tok in &self.decode_token_blacklist {
                if tok >= 0 && (tok as usize) < row.len() {
                    row[tok as usize] = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// `_prepare_top_info`. `max_top_logprobs == 0` -> `(None, None)`.
    /// `topk(logprobs, k, sorted=true)`; `force_topk` remaps ids via `token_index`.
    pub fn prepare_top_info(
        &self,
        max_top_logprobs: usize,
        logprobs: &[f32],
        num_rows: usize,
        width: usize,
        token_index: Option<&[i32]>,
    ) -> (Option<Vec<f32>>, Option<Vec<i32>>) {
        if max_top_logprobs == 0 {
            return (None, None);
        }
        let k = max_top_logprobs.min(width);
        let mut top_logprobs = vec![0.0f32; num_rows * k];
        let mut top_token_ids = vec![0i32; num_rows * k];
        for r in 0..num_rows {
            let row = &logprobs[r * width..(r + 1) * width];
            let (vals, idxs) = top_k(row, k);
            for j in 0..k {
                top_logprobs[r * k + j] = vals[j];
                let id = idxs[j];
                // force_topk: top_token_ids = token_index.gather(-1, top_token_ids)
                top_token_ids[r * k + j] = match token_index {
                    Some(tindex) => {
                        let reduced = id as usize;
                        tindex[r * width + reduced]
                    }
                    None => id,
                };
            }
        }
        (Some(top_logprobs), Some(top_token_ids))
    }

    /// `_update_golden_tokens`. `golden_output` `[total_q]`, `-1` leaves row
    /// unchanged. `sample_results` (input) reduced-space if `force_topk > 0`;
    /// output `sample_results` always original-vocab ids. `token_logprobs`
    /// gathered by `map_lookup` (`by_key` if `force_topk`, else `by_index`).
    pub fn update_golden_tokens(
        &self,
        golden_output: Option<&[i32]>,
        sample_results: &[i32],
        logprobs: &[f32],
        num_rows: usize,
        width: usize,
        token_index: Option<&[i32]>,
    ) -> (Vec<i32>, Vec<f32>) {
        let total_q = sample_results.len();
        let active_tindex = token_index.filter(|_| self.force_topk > 0);
        if let Some(g) = golden_output {
            assert_eq!(g.len(), total_q, "golden_output shape");
        }
        match golden_output {
            Some(golden) => {
                let mut out = vec![0i32; total_q];
                let mut token_logprobs = vec![0.0f32; total_q];
                for r in 0..total_q {
                    // force_topk: remap reduced -> vocab id first
                    let s_reduced = sample_results[r];
                    let mut s = match active_tindex {
                        Some(ti) if s_reduced >= 0 && (s_reduced as usize) < width => {
                            ti[r * width + s_reduced as usize]
                        }
                        Some(_) => GOLDEN_NONE,
                        None => s_reduced,
                    };
                    // apply golden
                    if golden[r] != GOLDEN_NONE {
                        s = golden[r];
                    }
                    out[r] = s;
                    token_logprobs[r] =
                        lookup_token_logprob(logprobs, r, width, s, token_index, num_rows);
                }
                (out, token_logprobs)
            }
            None => {
                let mut out = vec![0i32; total_q];
                let mut token_logprobs = vec![0.0f32; total_q];
                for r in 0..total_q {
                    let s_reduced = sample_results[r];
                    let valid = s_reduced >= 0 && (s_reduced as usize) < width;
                    // token_logprobs gathered BEFORE remapping (reduced index)
                    token_logprobs[r] = if valid {
                        logprobs[r * width + s_reduced as usize]
                    } else {
                        f32::NEG_INFINITY
                    };
                    // then remap reduced -> vocab
                    out[r] = match active_tindex {
                        Some(ti) if valid => ti[r * width + s_reduced as usize],
                        Some(_) => GOLDEN_NONE,
                        None => s_reduced,
                    };
                }
                (out, token_logprobs)
            }
        }
    }

    /// `_prefill_golden_gen`. `kernel_inputs` `[num_rows]`. `golden_output`
    /// `[num_rows]`. Returns `SampledInfo`.
    pub fn prefill_golden_gen(
        &self,
        logits: &[f32],
        num_rows: usize,
        kernel_inputs: &SamplingKernelInputs,
        max_top_logprobs: usize,
        golden_output: Option<&[i32]>,
    ) -> SampledInfo {
        let vocab_size = self.vocab_size;
        // process_sampling (no rejection on prefill)
        let processed = process_sampling(
            logits,
            num_rows,
            vocab_size,
            kernel_inputs,
            self.force_topk,
            &ProcessSamplingOptions::default(),
        );
        let logprobs = &processed.logprobs;
        let width = processed.width;
        let token_index = processed.token_index.as_deref();
        let sample_results_reduced = &processed.candidate_token_ids;

        // _prepare_top_info BEFORE golden update
        let (top_logprobs, top_token_ids) =
            self.prepare_top_info(max_top_logprobs, logprobs, num_rows, width, token_index);

        // _update_golden_tokens
        let (sample_results, token_logprobs) = self.update_golden_tokens(
            golden_output,
            sample_results_reduced,
            logprobs,
            num_rows,
            width,
            token_index,
        );

        // sum_smaller_probs (AFTER golden update); map reduced-space sample back.
        let sum_smaller = if self.need_sum_smaller_probs {
            let idx_flat = if let Some(ti) = token_index {
                // find reduced-space index of (golden-adjusted) vocab id
                sample_results
                    .iter()
                    .enumerate()
                    .map(|(r, &s)| match_index(ti, r, width, s))
                    .collect::<Vec<_>>()
            } else {
                sample_results.clone()
            };
            Some(sum_smaller_probs(logprobs, num_rows, width, &idx_flat))
        } else {
            None
        };

        SampledInfo {
            bs: Some(num_rows),
            nextn: 1,
            is_verified_token: false,
            token_ids: sample_results,
            token_logprobs,
            topk_tokens: DraghaEngineTopkInfo {
                topk: Some(max_top_logprobs),
                logps: top_logprobs,
                tokens: top_token_ids,
            },
            sum_smaller_probs: sum_smaller,
        }
    }

    /// `_verification`, non-speculative branch. `sampled` = `process_sampling`
    /// output `[num_rows]`. Applies `golden_output`. `num_rows == req_cnt`.
    pub fn decode(
        &self,
        logits: &[f32],
        num_rows: usize,
        kernel_inputs: &SamplingKernelInputs,
        max_top_logprobs: usize,
        golden_output: Option<&[i32]>,
    ) -> SampledInfo {
        if let Some(g) = golden_output {
            assert_eq!(g.len(), num_rows, "golden_output shape");
        }
        // `_verification` applies decode blacklist before sampling (done by caller or here)
        let processed = process_sampling(
            logits,
            num_rows,
            self.vocab_size,
            kernel_inputs,
            self.force_topk,
            &ProcessSamplingOptions::default(),
        );
        let logprobs = &processed.logprobs;
        let width = processed.width;
        let token_index = processed.token_index.as_deref();
        let candidate = &processed.candidate_token_ids;

        // sample_results_cur = where(golden==-1, candidate, golden) ; (original maps reduced->vocab first when force_topk)
        let mut sample_results = vec![0i32; num_rows];
        let mut token_logprobs = vec![0.0f32; num_rows];
        for r in 0..num_rows {
            let s_reduced = candidate[r];
            let cand_vocab = match token_index {
                Some(ti) if s_reduced >= 0 && (s_reduced as usize) < width => {
                    ti[r * width + s_reduced as usize]
                }
                Some(_) => GOLDEN_NONE,
                None => s_reduced,
            };
            let s = match golden_output {
                Some(g) if g[r] != GOLDEN_NONE => g[r],
                _ => cand_vocab,
            };
            sample_results[r] = s;
            token_logprobs[r] = lookup_token_logprob(logprobs, r, width, s, token_index, num_rows);
        }

        let (top_logprobs, top_token_ids) =
            self.prepare_top_info(max_top_logprobs, logprobs, num_rows, width, token_index);

        let sum_smaller = if self.need_sum_smaller_probs {
            let idx_flat = if let Some(ti) = token_index {
                sample_results
                    .iter()
                    .enumerate()
                    .map(|(r, &s)| match_index(ti, r, width, s))
                    .collect::<Vec<_>>()
            } else {
                sample_results.clone()
            };
            Some(sum_smaller_probs(logprobs, num_rows, width, &idx_flat))
        } else {
            None
        };

        SampledInfo {
            bs: Some(num_rows),
            nextn: 1,
            is_verified_token: false,
            token_ids: sample_results,
            token_logprobs,
            topk_tokens: DraghaEngineTopkInfo {
                topk: Some(max_top_logprobs),
                logps: top_logprobs,
                tokens: top_token_ids,
            },
            sum_smaller_probs: sum_smaller,
        }
    }

    // ---- structured output ----------------------------------------------

    /// `apply_token_bitmask_by_step_inplace`. `bitmask` `[num_requests,
    /// ceil(vocab/32)]` int32 from `crate::structure_output`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_structured_output_bitmask(
        &self,
        logits: &mut [f32],
        num_rows: usize,
        bitmask: &[i32],
        bitmask_words: usize,
        indices: &[i32],
        ftp: Option<&[i32]>,
        step: usize,
    ) {
        apply_token_bitmask_by_step_inplace(
            logits,
            num_rows,
            self.vocab_size,
            bitmask,
            bitmask_words,
            indices,
            ftp,
            step,
        );
    }

    /// `XGrammarUtils.apply_vocab_mask_by_step_inplace` (prefill `step=0`, no `ftp`).
    pub fn apply_vocab_mask_by_step_inplace(
        &self,
        logits: &mut [f32],
        num_rows: usize,
        vocab_mask: &[i32],
        indices: &[i32],
    ) {
        let num_words = self.vocab_size.div_ceil(BITMASK_WORD_BITS);
        apply_token_bitmask_by_step_inplace(
            logits,
            num_rows,
            self.vocab_size,
            vocab_mask,
            num_words,
            indices,
            None,
            0,
        );
    }

    /// `Sampler._get_so_mask`: advance every active matcher by the tokens the
    /// previous step produced, then materialise this step's next-token bitmask.
    ///
    /// Returns `None` when no request is doing structured output (upstream's
    /// `all(s.so_status <= 0)` fast path). Otherwise the caller applies
    /// [`SoMask::bitmask`] to the selected logits rows listed in
    /// [`SoMask::indices`] and writes [`SoMask::status`] back into the ledger.
    ///
    /// State machine (upstream `update_so_status`):
    /// * `status == 1` -> promote to `2` without accepting a token (nothing was
    ///   generated yet when the matcher was attached);
    /// * `status == 2` -> accept `mtp_accepted_tokens` then `last_output_token`;
    /// * `last_output_token == -1` -> non-final chunked-prefill chunk, skip;
    /// * missing or aborted matcher, or a rejected token -> `status = -1`
    ///   (kills only this request).
    ///
    /// Deviation (documented): the CUDA original also fills per-MTP-step masks
    /// (`so_indices[k + 1]`) after probing draft tokens. This CPU port's
    /// `verify_drafts` is greedy-only and has no per-step bitmask plumbing, so
    /// only the main-token mask (step 0) is produced; the draft probe admits and
    /// rolls back matcher state so matcher position stays consistent.
    pub fn get_so_mask(&self, seq_metadata_list: &[SequenceMetadata]) -> Option<SoMask> {
        if seq_metadata_list.iter().all(|s| s.so_status <= 0) {
            return None;
        }
        let num_requests = seq_metadata_list.len();
        let words = self.vocab_size.div_ceil(BITMASK_WORD_BITS);
        let mut bitmask = vec![0i32; num_requests * words];
        let mut indices: Vec<i32> = Vec::new();
        let mut status: Vec<i32> = Vec::with_capacity(num_requests);

        for (idx, sm) in seq_metadata_list.iter().enumerate() {
            let cur = sm.so_status;
            status.push(cur);
            // `ignore chunked prefill`: no token emitted by this row yet.
            if cur <= 0 || sm.last_output_token == -1 {
                continue;
            }
            let Some(matcher) = sm.so_matcher.as_ref() else {
                status[idx] = -1;
                continue;
            };
            let mut matcher = matcher.lock().unwrap_or_else(|e| e.into_inner());
            if matcher.is_aborted() {
                status[idx] = -1;
                continue;
            }
            let mut failed = false;
            match cur {
                2 => {
                    for &token in sm
                        .mtp_accepted_tokens
                        .iter()
                        .chain(std::iter::once(&sm.last_output_token))
                    {
                        if !matcher.accept_token(token) {
                            // upstream raises here: matcher/ledger divergence
                            failed = true;
                            break;
                        }
                    }
                }
                1 => {
                    status[idx] = 2;
                }
                _ => failed = true,
            }
            if failed {
                matcher.set_aborted("SO matcher runtime failure in update_so_status");
                status[idx] = -1;
                continue;
            }
            if matcher.constrained() {
                let row = &mut bitmask[idx * words..(idx + 1) * words];
                if !matcher.fill_vocab_mask(row) {
                    matcher.set_aborted("SO matcher runtime failure in update_so_status");
                    status[idx] = -1;
                    continue;
                }
                indices.push(idx as i32);
            }
            // MTP draft probe: admit accepted drafts, then restore matcher state.
            // Per-step masks are not materialised (see the deviation note above).
            let mut accepted_steps = 0usize;
            for &draft_token in &sm.mtp_draft_tokens {
                if matcher.accept_token(draft_token) {
                    accepted_steps += 1;
                } else {
                    break;
                }
            }
            matcher.rollback(accepted_steps);
        }

        Some(SoMask {
            bitmask,
            indices,
            status,
        })
    }

    // ---- greedy ----------------------------------------------------------

    /// `sample_greedy`: stable argmax (`greedy`, `temperature < SAMPLING_EPS`).
    pub fn sample_greedy(&self, logits_row: &[f32]) -> i32 {
        argmax(logits_row)
    }
}

// ---------------------------------------------------------------------------
// `sample_greedy`, `sample_token`, `kernel inputs`
// ---------------------------------------------------------------------------

/// Greedy sampling = stable argmax. Greedy in `SamplingParams` is
/// `temperature < SAMPLING_EPS -> temperature=SAMPLING_EPS, top_p=1, top_k=-1`;
/// with near-one-hot softmax this selects argmax. Ties -> lowest index.
pub fn sample_greedy(logits_row: &[f32]) -> i32 {
    argmax(logits_row)
}

/// `SAMPLING_EPS`.
pub const EPS: f64 = SAMPLING_EPS;

/// `temperature < SAMPLING_EPS`.
pub fn is_greedy(temperature: f64) -> bool {
    temperature < SAMPLING_EPS
}

/// Build one-row `SamplingKernelInputs` from `SamplingScalars`.
pub fn kernel_inputs_from_scalars(
    scalars: &SamplingScalars,
    sample_position: i32,
) -> SamplingKernelInputs {
    SamplingKernelInputs {
        logits: LogitsTransformInputs::new(
            vec![scalars.temperature as f32],
            vec![scalars.top_p as f32],
            vec![scalars.top_k],
        ),
        seq_seeds: vec![scalars.seq_seed],
        sample_positions: vec![sample_position],
    }
}

/// Build `SamplingKernelInputs` for `num_rows` rows sharing `SamplingParams`.
pub fn kernel_inputs_from_params(
    params: &SamplingParams,
    num_rows: usize,
    sample_position: i32,
) -> SamplingKernelInputs {
    let scalars = params.sampling_scalars();
    SamplingKernelInputs {
        logits: LogitsTransformInputs::new(
            vec![scalars.temperature as f32; num_rows],
            vec![scalars.top_p as f32; num_rows],
            vec![scalars.top_k; num_rows],
        ),
        seq_seeds: vec![scalars.seq_seed; num_rows],
        sample_positions: vec![sample_position; num_rows],
    }
}

/// Compact CSR-style per-row emitted-token penalty inputs matching the A5 GPU
/// kernel `qwen_apply_penalties_sparse` (ModelOpt `Qwen3.6-35B-A3B` fast path:
/// `O(total_unique)` instead of scanning `batch * vocab_size`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparsePenaltyInputs {
    /// Concatenated unique emitted token IDs across all selected rows (`[total_unique]`).
    pub unique_token_ids: Vec<i32>,
    /// Emitted counts aligned 1:1 with `unique_token_ids` (`[total_unique]`).
    pub unique_token_counts: Vec<i32>,
    /// CSR row offsets (`[num_rows + 1]`), where row `r` owns `row_offsets[r]..row_offsets[r + 1]`.
    pub row_offsets: Vec<i32>,
    /// Per-row presence penalty (`[num_rows]`).
    pub presence_penalties: Vec<f32>,
    /// Per-row frequency penalty (`[num_rows]`).
    pub frequency_penalties: Vec<f32>,
    /// Per-row multiplicative repetition penalty (`[num_rows]`, `1.0` = disabled).
    pub repetition_penalties: Vec<f32>,
}

/// Build compact [`SparsePenaltyInputs`] for `selected_rows` across
/// `seq_metadata_list`. Returns `None` with zero allocations when no sequence
/// has an active presence, frequency, or repetition penalty, or when all
/// active sequences have zero emitted tokens so far.
pub fn build_sparse_penalty_inputs(
    seq_metadata_list: &[SequenceMetadata],
    selected_rows: &[usize],
) -> Option<SparsePenaltyInputs> {
    if selected_rows.is_empty()
        || !seq_metadata_list
            .iter()
            .any(|s| s.sampling_params.has_penalties())
    {
        return None;
    }

    let num_rows = selected_rows.len();
    let mut unique_token_ids = Vec::new();
    let mut unique_token_counts = Vec::new();
    let mut row_offsets = Vec::with_capacity(num_rows + 1);
    let mut presence_penalties = Vec::with_capacity(num_rows);
    let mut frequency_penalties = Vec::with_capacity(num_rows);
    let mut repetition_penalties = Vec::with_capacity(num_rows);
    row_offsets.push(0i32);

    // Sort-and-run-length-encode emitted tokens per active sequence (same ascending
    // token-id order and counts as a BTreeMap histogram, without per-step node allocations).
    let mut sorted_tokens: Vec<i32> = Vec::new();
    let mut cursor = 0usize;
    let mut query_offset = 0usize;
    for seq in seq_metadata_list {
        let end = query_offset + seq.seqlen_q;
        let active = seq.sampling_params.has_penalties();
        let pres = seq.sampling_params.presence_penalty as f32;
        let freq = seq.sampling_params.frequency_penalty as f32;
        let rep = seq.sampling_params.repetition_penalty as f32;
        let mut prepared = false;
        while cursor < num_rows && selected_rows[cursor] < end {
            if active && !prepared {
                sorted_tokens.clear();
                sorted_tokens.extend(
                    seq.seq_data
                        .get_output_token_ids()
                        .iter()
                        .copied()
                        .filter(|&tid| tid >= 0),
                );
                sorted_tokens.sort_unstable();
                prepared = true;
            }
            if active && !sorted_tokens.is_empty() {
                let mut i = 0usize;
                while i < sorted_tokens.len() {
                    let tid = sorted_tokens[i];
                    let mut j = i + 1;
                    while j < sorted_tokens.len() && sorted_tokens[j] == tid {
                        j += 1;
                    }
                    unique_token_ids.push(tid);
                    unique_token_counts.push((j - i) as i32);
                    i = j;
                }
            }
            row_offsets.push(unique_token_ids.len() as i32);
            presence_penalties.push(if active { pres } else { 0.0 });
            frequency_penalties.push(if active { freq } else { 0.0 });
            repetition_penalties.push(if active { rep } else { 1.0 });
            cursor += 1;
        }
        query_offset = end;
        if cursor >= num_rows {
            break;
        }
    }
    while presence_penalties.len() < num_rows {
        row_offsets.push(unique_token_ids.len() as i32);
        presence_penalties.push(0.0);
        frequency_penalties.push(0.0);
        repetition_penalties.push(1.0);
    }

    if unique_token_ids.is_empty() {
        return None;
    }

    Some(SparsePenaltyInputs {
        unique_token_ids,
        unique_token_counts,
        row_offsets,
        presence_penalties,
        frequency_penalties,
        repetition_penalties,
    })
}

/// CPU bit-exact reference for `qwen_apply_penalties_sparse`.
pub fn apply_penalties_sparse_cpu(
    logits: &mut [f32],
    vocab_size: usize,
    penalties: &SparsePenaltyInputs,
) {
    if vocab_size == 0 || penalties.unique_token_ids.is_empty() {
        return;
    }
    let num_rows = penalties.presence_penalties.len();
    for row in 0..num_rows {
        let start = penalties.row_offsets[row].max(0) as usize;
        let end = penalties.row_offsets[row + 1].max(0) as usize;
        if start >= end {
            continue;
        }
        let row_base = row * vocab_size;
        if row_base + vocab_size > logits.len() {
            break;
        }
        let pres = penalties.presence_penalties[row];
        let freq = penalties.frequency_penalties[row];
        let rep = penalties.repetition_penalties[row];
        for u in start..end {
            let tid = penalties.unique_token_ids[u];
            if tid < 0 || (tid as usize) >= vocab_size {
                continue;
            }
            let cnt = penalties.unique_token_counts[u];
            let idx = row_base + tid as usize;
            let mut val = logits[idx];
            if rep != 1.0 {
                val = if val > 0.0 { val / rep } else { val * rep };
            }
            val -= pres + freq * (cnt as f32);
            logits[idx] = val;
        }
    }
}

/// `Sampler.sample_token`. Single row: optional structured-output bitmask row,
/// EOS suppression, decode blacklist, then `process_sampling`, then `golden`.
/// `bitmask_row` is `[ceil(vocab/32)]` int32 for this row.
#[allow(clippy::too_many_arguments)]
pub fn sample_token(
    sampler: &Sampler,
    logits_row: &[f32],
    scalars: &SamplingScalars,
    sample_position: i32,
    golden: Option<i32>,
    bitmask_row: Option<&[i32]>,
) -> SampledInfo {
    let vocab = sampler.vocab_size;
    let mut row = logits_row.to_vec();
    let bound = vocab.min(row.len());
    // blacklist
    for &tok in &sampler.decode_token_blacklist {
        if tok >= 0 && (tok as usize) < bound {
            row[tok as usize] = f32::NEG_INFINITY;
        }
    }
    // structured output (this row)
    if let Some(mask) = bitmask_row {
        let words = vocab.div_ceil(BITMASK_WORD_BITS);
        apply_token_bitmask_by_step_inplace(&mut row, 1, vocab, mask, words, &[0], None, 0);
    }
    let kernel = kernel_inputs_from_scalars(scalars, sample_position);
    sampler.prefill_golden_gen(
        &row,
        1,
        &kernel,
        scalars.top_logprobs.max(0) as usize,
        golden.as_ref().map(std::slice::from_ref),
    )
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// `match_index`: reduced-space column of `vocab_id` in `token_index[r]`, else `-1`.
fn match_index(token_index: &[i32], r: usize, width: usize, vocab_id: i32) -> i32 {
    for c in 0..width {
        if token_index[r * width + c] == vocab_id {
            return c as i32;
        }
    }
    -1
}

/// `map_lookup`. `token_index` `by_key` when `force_topk`, else `by_index`.
/// `s` original-vocab id. Missing -> `-inf`.
fn lookup_token_logprob(
    logprobs: &[f32],
    r: usize,
    width: usize,
    s: i32,
    token_index: Option<&[i32]>,
    _num_rows: usize,
) -> f32 {
    match token_index {
        Some(tindex) => {
            // by_key: value where token_index[r][c]==s, max; missing -inf
            let mut best = f32::NEG_INFINITY;
            for c in 0..width {
                if tindex[r * width + c] == s {
                    let v = logprobs[r * width + c];
                    if v > best || best == f32::NEG_INFINITY {
                        best = v;
                    }
                }
            }
            best
        }
        None => {
            if s >= 0 && (s as usize) < width {
                logprobs[r * width + s as usize]
            } else {
                f32::NEG_INFINITY
            }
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
    use crate::structure_output::{XGrammarMatcher, FULL_MASK};

    fn approx(a: f32, b: f32, tol: f32) {
        assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
    }

    fn log_softmax_row(row: &[f32]) -> Vec<f32> {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&x| (x - m).exp()).sum();
        let lse = m + sum.ln();
        row.iter().map(|&x| x - lse).collect()
    }

    fn scalars_from(p: &SamplingParams) -> SamplingScalars {
        p.sampling_scalars()
    }

    // ---- greedy / argmax ----

    #[test]
    fn greedy_argmax() {
        let s = Sampler::new(4);
        assert_eq!(s.sample_greedy(&[0.1, 0.9, 0.9, 0.2]), 1); // tie -> lowest
        assert_eq!(sample_greedy(&[1.0, 5.0, 3.0]), 1);
        assert_eq!(
            sample_greedy(&[f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY]),
            1
        );
    }

    #[test]
    fn greedy_via_temperature_eps() {
        assert!(is_greedy(0.0));
        assert!(is_greedy(SAMPLING_EPS / 10.0));
        assert!(!is_greedy(SAMPLING_EPS));
        // SamplingParams converts temperature<SAMPLING_EPS to greedy
        let p = SamplingParams::builder()
            .temperature(0.0)
            .top_p(0.1)
            .top_k(3)
            .build()
            .unwrap();
        assert_eq!(p.temperature, SAMPLING_EPS);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.top_k, -1);
    }

    // ---- first_n_token_no_eos / ignore_eos / eos_id ----

    #[test]
    fn first_n_token_no_eos_suppression() {
        let p = SamplingParams::builder()
            .first_n_token_no_eos(1)
            .eos_id(7)
            .build()
            .unwrap();
        let scalars = scalars_from(&p);
        assert_eq!(scalars.first_n_token_no_eos, 1);
        assert_eq!(scalars.eos_id, 7);
        assert!(suppresses_eos(&scalars, true)); // last prompt chunk
        assert!(!suppresses_eos(&scalars, false)); // not last chunk
                                                   // first_n_token_no_eos == 0 -> no suppression
        let p0 = SamplingParams::builder().eos_id(7).build().unwrap();
        assert!(!suppresses_eos(&scalars_from(&p0), true));
        // count accessor
        assert_eq!(first_n_token_no_eos(&scalars), 1);
    }

    #[test]
    fn apply_eos_suppression_masks_eos() {
        let mut row = vec![1.0f32, 2.0, 3.0, 4.0];
        apply_eos_suppression(&mut row, 2);
        assert!(row[2].is_infinite() && row[2] < 0.0);
        assert_eq!(row[0], 1.0);
        // out-of-range eos_id no-op
        let mut row2 = vec![1.0f32, 2.0];
        apply_eos_suppression(&mut row2, 99);
        apply_eos_suppression(&mut row2, -1);
        assert_eq!(row2, vec![1.0, 2.0]);
    }

    #[test]
    fn ignore_eos_and_eos_id_stop_tokens() {
        let p = SamplingParams::builder()
            .eos_id(13)
            .ignore_eos(false)
            .build()
            .unwrap();
        let s = scalars_from(&p);
        assert_eq!(stop_token_ids(&s), [13, -1]);
        assert!(is_eos_stop(13, &s));
        assert!(!is_eos_stop(14, &s));
        assert_eq!(eos_id_i32(&s), 13);
        // ignore_eos -> no eos stop ; stop_token_ids[0] = -1
        let p2 = SamplingParams::builder()
            .eos_id(13)
            .ignore_eos(true)
            .build()
            .unwrap();
        let s2 = scalars_from(&p2);
        assert_eq!(stop_token_ids(&s2), [-1, -1]);
        assert!(!is_eos_stop(13, &s2));
    }

    // ---- temperature / top-k / top-p plumbing ----

    #[test]
    fn prefill_applies_temperature_topk_topp() {
        let sampler = Sampler::new(4);
        let logits = vec![1.0f32, 2.0, 3.0, 4.0];
        // temperature=1, top_k=1 -> only argmax survives -> logprob 0
        let p = SamplingParams::builder()
            .temperature(1.0)
            .top_k(1)
            .seq_seed(Some(0))
            .build()
            .unwrap();
        let k = kernel_inputs_from_params(&p, 1, 0);
        let out = sampler.prefill_golden_gen(&logits, 1, &k, 0, None);
        assert_eq!(out.token_ids, vec![3]);
        approx(out.token_logprobs[0], 0.0, 1e-5);
    }

    #[test]
    fn top_logprobs_returned() {
        let sampler = Sampler::new(4);
        let logits = vec![1.0f32, 4.0, 2.0, 3.0];
        let p = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap();
        let k = kernel_inputs_from_params(&p, 1, 0);
        let out = sampler.prefill_golden_gen(&logits, 1, &k, 2, None);
        let topk = out.topk_tokens;
        assert_eq!(topk.topk, Some(2));
        let ids = topk.tokens.unwrap();
        let lps = topk.logps.unwrap();
        assert_eq!(ids, vec![1, 3]); // token1=4.0, token3=3.0
        let expected = log_softmax_row(&logits);
        approx(lps[0], expected[1], 1e-5);
        approx(lps[1], expected[3], 1e-5);
        // top_logprobs=0 -> None
        let out0 = sampler.prefill_golden_gen(&logits, 1, &k, 0, None);
        assert!(out0.topk_tokens.logps.is_none() && out0.topk_tokens.tokens.is_none());
    }

    #[test]
    fn golden_token_override() {
        let sampler = Sampler::new(4);
        let logits = vec![1.0f32, 2.0, 3.0, 4.0];
        let p = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap();
        let k = kernel_inputs_from_params(&p, 1, 0);
        let expected = log_softmax_row(&logits);
        // golden=0 forces token 0; token_logprob = logprob of token 0
        let out = sampler.prefill_golden_gen(&logits, 1, &k, 0, Some(&[0]));
        assert_eq!(out.token_ids, vec![0]);
        approx(out.token_logprobs[0], expected[0], 1e-5);
        // golden == -1 leaves sampled token unchanged
        let out_keep = sampler.prefill_golden_gen(&logits, 1, &k, 0, Some(&[GOLDEN_NONE]));
        assert_eq!(out_keep.token_ids, vec![3]); // argmax token3
    }

    // ---- sum_smaller_probs ----

    #[test]
    fn sum_smaller_probs_output() {
        let sampler = Sampler::new(4).with_sum_smaller_probs(true);
        let logits = vec![0.1f32, 0.2, 0.3, 0.4]; // not normalized; logprobs computed inside
        let p = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap();
        let k = kernel_inputs_from_params(&p, 1, 0);
        let out = sampler.prefill_golden_gen(&logits, 1, &k, 0, None);
        let ssp = out.sum_smaller_probs.expect("sum_smaller_probs");
        // inclusive CDF ascending prob at sampled token; value in [p,1]
        let lp = out.token_logprobs[0].exp();
        assert!(ssp[0] >= lp - 1e-4 && ssp[0] <= 1.0 + 1e-4);
        // disabled by default
        let sampler2 = Sampler::new(4);
        assert!(sampler2
            .prefill_golden_gen(&logits, 1, &k, 0, None)
            .sum_smaller_probs
            .is_none());
    }

    // ---- decode blacklist ----

    #[test]
    fn decode_token_blacklist() {
        let sampler = Sampler::new(4).with_decode_token_blacklist(vec![3]);
        let mut logits = vec![0.0f32; 8]; // 2 rows
        sampler.apply_decode_token_blacklist(&mut logits);
        assert!(logits[3].is_infinite() && logits[3] < 0.0);
        assert!(logits[4 + 3].is_infinite() && logits[4 + 3] < 0.0);
        assert_eq!(logits[0], 0.0);
    }

    #[test]
    fn decode_blacklist_affects_sampling() {
        let sampler = Sampler::new(4).with_decode_token_blacklist(vec![3]);
        let logits = vec![0.0f32, 0.0, 0.0, 100.0]; // argmax token3, but blacklisted
        let mut work = logits.clone();
        sampler.apply_decode_token_blacklist(&mut work);
        let p = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap();
        let k = kernel_inputs_from_params(&p, 1, 0);
        let out = sampler.decode(&work, 1, &k, 0, None);
        assert_ne!(out.token_ids[0], 3);
    }

    // ---- structured-output bitmask ----

    #[test]
    fn structured_output_bitmask_application() {
        let sampler = Sampler::new(8);
        let vocab = 8usize;
        let words = vocab.div_ceil(32);
        let mut logits = vec![0.0f32; vocab];
        let mut mask = vec![crate::structure_output::FULL_MASK; words];
        mask[0] &= !(1 << 5); // disallow token 5
        sampler.apply_vocab_mask_by_step_inplace(&mut logits, 1, &mask, &[0]);
        assert!(logits[5].is_infinite() && logits[5] < 0.0);
        assert!(logits
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 5)
            .all(|(_, &x)| x == 0.0));
    }

    #[test]
    fn structured_output_bitmask_then_sample() {
        let sampler = Sampler::new(4);
        let mut row = vec![0.0f32, 0.0, 10.0, 0.0]; // argmax token2
        let mask = vec![0b1011i32]; // disallow token2 (bit2=0)
        let scalars = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap()
            .sampling_scalars();
        let out = sample_token(&sampler, &row, &scalars, 0, None, Some(&mask));
        assert_ne!(out.token_ids[0], 2); // token2 masked out
        let _ = &mut row;
    }

    #[test]
    fn structured_output_full_mask_allows_all() {
        let sampler = Sampler::new(4);
        let row = vec![0.0f32, 0.0, 10.0, 0.0];
        let mask = vec![crate::structure_output::FULL_MASK];
        let scalars = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap()
            .sampling_scalars();
        let out = sample_token(&sampler, &row, &scalars, 0, None, Some(&mask));
        assert_eq!(out.token_ids[0], 2);
    }

    // ---- decode path ----

    #[test]
    fn decode_non_speculative() {
        let sampler = Sampler::new(4);
        let logits = vec![1.0f32, 4.0, 2.0, 3.0];
        let p = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap();
        let k = kernel_inputs_from_params(&p, 1, 0);
        let out = sampler.decode(&logits, 1, &k, 1, None);
        assert_eq!(out.bs, Some(1));
        assert_eq!(out.topk_tokens.topk, Some(1));
        assert!(!out.is_verified_token);
    }

    // ---- sample_token ----

    #[test]
    fn sample_token_single_row() {
        let sampler = Sampler::new(4);
        let row = vec![0.0f32, 1.0, 2.0, 3.0];
        let scalars = SamplingParams::builder()
            .temperature(0.0)
            .eos_id(0)
            .seq_seed(Some(0))
            .build()
            .unwrap()
            .sampling_scalars();
        // greedy -> argmax token3
        let out = sample_token(&sampler, &row, &scalars, 0, None, None);
        assert_eq!(out.token_ids, vec![3]);
        // `top_logprobs` honored
        let scalars2 = SamplingParams::builder()
            .temperature(1.0)
            .top_logprobs(2)
            .seq_seed(Some(0))
            .build()
            .unwrap()
            .sampling_scalars();
        let out2 = sample_token(&sampler, &row, &scalars2, 0, None, None);
        assert_eq!(out2.topk_tokens.tokens.unwrap().len(), 2);
    }

    // ---- structures ----

    #[test]
    fn sampled_info_and_topk_info_defaults() {
        let s = SampledInfo::new(3);
        assert_eq!(s.bs, Some(3));
        assert_eq!(s.nextn, 1);
        assert!(s.topk_tokens.logps.is_none());
        let tk = DraghaEngineTopkInfo::from_reqcnt_topk(3, 2);
        assert_eq!(tk.logps.unwrap().len(), 6);
        assert_eq!(tk.tokens.unwrap().len(), 6);
        assert_eq!(
            DraghaEngineTopkInfo::from_reqcnt_topk(3, 0),
            DraghaEngineTopkInfo::default()
        );
    }

    // ---- kernel inputs ----

    #[test]
    fn kernel_inputs_from_sampling_scalars() {
        let p = SamplingParams::builder()
            .temperature(0.7)
            .top_p(0.9)
            .top_k(5)
            .seq_seed(Some(42))
            .build()
            .unwrap();
        let k = kernel_inputs_from_scalars(&p.sampling_scalars(), 11);
        assert_eq!(k.logits.temperatures, vec![0.7f32]);
        assert_eq!(k.logits.top_ps, vec![0.9f32]);
        assert_eq!(k.logits.top_ks, vec![5]);
        assert_eq!(k.seq_seeds, vec![42]);
        assert_eq!(k.sample_positions, vec![11]);
    }

    #[test]
    fn sampler_from_snapshot_and_from_env() {
        let mut snap = crate::environ::Envs::snapshot().clone();
        snap.dragha_engine_sampler_force_topk = 16;
        snap.dragha_engine_compute_sum_smaller_probs = true;
        snap.dragha_engine_decode_token_blacklist = "1, 42, bad, 7".to_string();
        let s = Sampler::from_snapshot(128, &snap);
        assert_eq!(s.vocab_size, 128);
        assert_eq!(s.force_topk, 16);
        assert!(s.need_sum_smaller_probs);
        assert_eq!(s.decode_token_blacklist, vec![1, 42, 7]);

        let env_sampler = Sampler::from_env(64);
        assert_eq!(env_sampler.vocab_size, 64);
    }

    #[test]
    fn apply_decode_token_blacklist_zero_vocab_is_noop() {
        let sampler = Sampler::new(0).with_decode_token_blacklist(vec![0, 1]);
        let mut logits = vec![1.5f32; 4];
        sampler.apply_decode_token_blacklist(&mut logits);
        assert_eq!(logits, vec![1.5f32; 4]);
    }

    #[test]
    fn update_golden_tokens_and_decode_handle_oob_sample_results() {
        let sampler = Sampler::new(4).with_force_topk(2);
        let token_index = vec![2i32, 3];
        let logprobs = vec![-0.5f32, -1.0];

        // None golden with negative / OOB reduced index returns GOLDEN_NONE and -inf.
        let (toks_neg, lps_neg) =
            sampler.update_golden_tokens(None, &[-1], &logprobs, 1, 2, Some(&token_index));
        assert_eq!(toks_neg, vec![GOLDEN_NONE]);
        assert!(lps_neg[0].is_infinite() && lps_neg[0] < 0.0);

        // Some(golden) with GOLDEN_NONE and OOB reduced index returns GOLDEN_NONE without panic.
        let (toks_oob, lps_oob) =
            sampler.update_golden_tokens(Some(&[-1]), &[5], &logprobs, 1, 2, Some(&token_index));
        assert_eq!(toks_oob, vec![GOLDEN_NONE]);
        assert!(lps_oob[0].is_infinite() && lps_oob[0] < 0.0);

        // decode with zero vocab_size does not panic on width == 0.
        let zero_sampler = Sampler::new(0).with_force_topk(2);
        let p = SamplingParams::builder()
            .temperature(1.0)
            .seq_seed(Some(0))
            .build()
            .unwrap();
        let k = kernel_inputs_from_params(&p, 1, 0);
        let out = zero_sampler.decode(&[], 1, &k, 0, None);
        assert_eq!(out.token_ids, vec![GOLDEN_NONE]);
    }

    // ---- `_get_so_mask` state machine ----

    /// Minimal inner matcher allowing a fixed token subset, logging accepted
    /// tokens to a shared buffer so tests can observe matcher position.
    struct TinyMatcher {
        allowed: Vec<i32>,
        rejected: Vec<i32>,
        history: std::sync::Arc<std::sync::Mutex<Vec<i32>>>,
    }

    impl crate::structure_output::GrammarMatcher for TinyMatcher {
        fn accept_token(&mut self, token: i32, _debug_print: bool) -> bool {
            if self.rejected.contains(&token) {
                return false;
            }
            self.history.lock().unwrap().push(token);
            true
        }

        fn fill_next_token_bitmask(
            &mut self,
            vocab_mask: &mut [i32],
            _idx: usize,
            _debug_print: bool,
        ) -> bool {
            vocab_mask.fill(0);
            for &tok in &self.allowed {
                let w = (tok as usize) / 32;
                if w < vocab_mask.len() {
                    vocab_mask[w] |= 1i32 << ((tok as usize) % 32);
                }
            }
            !self.allowed.is_empty()
        }

        fn rollback(&mut self, steps: usize) {
            let mut h = self.history.lock().unwrap();
            let keep = h.len().saturating_sub(steps);
            h.truncate(keep);
        }
    }

    /// Build a matcher plus the shared history buffer backing it.
    fn so_matcher(
        allowed: Vec<i32>,
        rejected: Vec<i32>,
    ) -> (
        std::sync::Arc<std::sync::Mutex<XGrammarMatcher>>,
        std::sync::Arc<std::sync::Mutex<Vec<i32>>>,
    ) {
        let history = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let inner = TinyMatcher {
            allowed,
            rejected,
            history: history.clone(),
        };
        let matcher = XGrammarMatcher::new(
            None,
            Some(1),
            vec![FULL_MASK],
            vec![],
            None,
            Some(Box::new(inner)),
        );
        (std::sync::Arc::new(std::sync::Mutex::new(matcher)), history)
    }

    fn so_meta(status: i32, last_output_token: i32) -> SequenceMetadata {
        let params = SamplingParams::builder().temperature(0.0).build().unwrap();
        SequenceMetadata {
            request_id: "r".into(),
            seq_id: 0,
            is_placeholder: false,
            seq_data: crate::engine::sequence::SequenceData::new(vec![1, 2]),
            compressed_seq_data: crate::engine::sequence::SequenceData::default(),
            prompt_tokens: None,
            block_table: vec![1],
            multi_modal_data: None,
            sampling: params.sampling_scalars(),
            sampling_params: params,
            is_prompt: false,
            seqlen_q: 1,
            seqlen_k: 3,
            golden_token: None,
            swa_valid_start: 0,
            state_id: -1,
            last_output_token,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: status,
            so_matcher: None,
            prompt_logprobs: None,
        }
    }

    #[test]
    fn get_so_mask_none_when_no_request_does_structured_output() {
        let sampler = Sampler::new(64);
        let metas = vec![so_meta(0, 5), so_meta(-1, 5)];
        assert!(sampler.get_so_mask(&metas).is_none());
        assert!(sampler.get_so_mask(&[]).is_none());
    }

    #[test]
    fn get_so_mask_promotes_status_1_and_fills_mask_without_accepting() {
        let sampler = Sampler::new(64);
        let (matcher, history) = so_matcher(vec![7, 13], vec![]);
        let mut meta = so_meta(1, 5);
        meta.so_matcher = Some(matcher);
        let so = sampler.get_so_mask(&[meta]).expect("mask expected");
        // 1 -> 2, nothing accepted (no token generated yet), row is masked.
        assert_eq!(so.status, vec![2]);
        assert_eq!(so.indices, vec![0]);
        assert_eq!(so.bitmask.len(), 2);
        assert_eq!(so.bitmask[0], (1i32 << 7) | (1i32 << 13));
        assert!(history.lock().unwrap().is_empty());
    }

    #[test]
    fn get_so_mask_status_2_accepts_previous_token_before_masking() {
        let sampler = Sampler::new(64);
        let (matcher, history) = so_matcher(vec![7, 13], vec![]);
        let mut meta = so_meta(2, 7);
        meta.so_matcher = Some(matcher);
        let so = sampler.get_so_mask(&[meta]).expect("mask expected");
        assert_eq!(so.status, vec![2]);
        assert_eq!(so.indices, vec![0]);
        assert_eq!(*history.lock().unwrap(), vec![7]);
    }

    #[test]
    fn get_so_mask_status_2_accepts_mtp_tokens_then_last_output_token() {
        let sampler = Sampler::new(64);
        let (matcher, history) = so_matcher(vec![7, 13], vec![]);
        let mut meta = so_meta(2, 7);
        meta.mtp_accepted_tokens = vec![13];
        meta.so_matcher = Some(matcher);
        let so = sampler.get_so_mask(&[meta]).expect("mask expected");
        assert_eq!(so.status, vec![2]);
        assert_eq!(*history.lock().unwrap(), vec![13, 7]);
    }

    #[test]
    fn get_so_mask_skips_chunked_prefill_rows() {
        let sampler = Sampler::new(64);
        let (matcher, history) = so_matcher(vec![7], vec![]);
        let mut meta = so_meta(2, -1); // non-final chunk: no token emitted yet
        meta.so_matcher = Some(matcher);
        let so = sampler.get_so_mask(&[meta]).expect("mask step exists");
        assert!(so.indices.is_empty());
        assert_eq!(so.status, vec![2]); // ledger unchanged
        assert!(so.bitmask.iter().all(|&w| w == 0));
        assert!(history.lock().unwrap().is_empty());
    }

    #[test]
    fn get_so_mask_aborts_when_matcher_missing() {
        let sampler = Sampler::new(64);
        let meta = so_meta(2, 7);
        let so = sampler.get_so_mask(&[meta]).expect("mask step exists");
        assert_eq!(so.status, vec![-1]);
        assert!(so.indices.is_empty());
    }

    #[test]
    fn get_so_mask_aborts_when_matcher_rejects_previous_token() {
        let sampler = Sampler::new(64);
        let (matcher, _history) = so_matcher(vec![7], vec![9]);
        let mut meta = so_meta(2, 9);
        meta.so_matcher = Some(matcher.clone());
        let so = sampler.get_so_mask(&[meta]).expect("mask step exists");
        assert_eq!(so.status, vec![-1]);
        assert!(so.indices.is_empty());
        // The matcher is marked aborted so the request dies, not the engine.
        assert!(matcher.lock().unwrap().is_aborted());
    }

    #[test]
    fn get_so_mask_rejects_unknown_status() {
        let sampler = Sampler::new(64);
        let (matcher, _history) = so_matcher(vec![7], vec![]);
        let mut meta = so_meta(3, 7);
        meta.so_matcher = Some(matcher);
        let so = sampler.get_so_mask(&[meta]).expect("mask step exists");
        assert_eq!(so.status, vec![-1]);
    }

    #[test]
    fn get_so_mask_accepts_drafts_then_rolls_back() {
        let sampler = Sampler::new(64);
        let (matcher, history) = so_matcher(vec![7, 13], vec![]);
        let mut meta = so_meta(2, 7);
        meta.mtp_draft_tokens = vec![13, 7];
        meta.so_matcher = Some(matcher.clone());
        let so = sampler.get_so_mask(&[meta]).expect("mask expected");
        assert_eq!(so.status, vec![2]);
        assert_eq!(so.indices, vec![0]);
        // Draft probe is rolled back: only the committed token remains.
        assert_eq!(*history.lock().unwrap(), vec![7]);
        assert!(matcher.lock().unwrap().accept_token(13));
    }

    #[test]
    fn get_so_mask_handles_multiple_requests_independently() {
        let sampler = Sampler::new(64);
        let (m0, _h0) = so_matcher(vec![7], vec![]);
        let (m1, _h1) = so_matcher(vec![8], vec![]);
        let mut a = so_meta(1, 5);
        a.so_matcher = Some(m0);
        let mut b = so_meta(0, 5); // no SO
        b.so_matcher = Some(m1);
        let so = sampler.get_so_mask(&[a, b]).expect("mask step exists");
        assert_eq!(so.status, vec![2, 0]);
        assert_eq!(so.indices, vec![0]);
        // Row 1 is untouched.
        let words = 64usize.div_ceil(32);
        assert!(so.bitmask[words..].iter().all(|&w| w == 0));
    }

    #[test]
    fn suppresses_eos_for_seq_checks_output_len_and_small_sampler_new_stays_lazy() {
        let s = SamplingParams::builder()
            .first_n_token_no_eos(1)
            .build()
            .unwrap()
            .sampling_scalars();
        assert!(suppresses_eos(&s, true));
        assert!(suppresses_eos_for_seq(&s, true, 0));
        assert!(!suppresses_eos_for_seq(&s, true, 1));
        assert!(!suppresses_eos_for_seq(&s, false, 0));

        // Sampler::new with small vocab_size must not fail on DRAGHAENGINE_MAX_TOP_LOGPROBS=1024.
        for v in [0usize, 4, 8, 64, 256] {
            let smp = Sampler::new(v);
            assert_eq!(smp.vocab_size, v);
        }
    }

    #[test]
    fn sparse_penalty_inputs_and_cpu_apply_match_dense_reference() {
        use crate::engine::sequence::SequenceData;

        let make_seq = |seq_id: i64, output_ids: &[i32], params: SamplingParams| {
            let mut sd = SequenceData::new(vec![1, 2]);
            for &t in output_ids {
                sd.append_token_id(t);
            }
            let mut meta = so_meta(0, output_ids.last().copied().unwrap_or(-1));
            meta.request_id = format!("req-{seq_id}");
            meta.seq_id = seq_id;
            meta.seq_data = sd;
            meta.sampling = params.sampling_scalars();
            meta.sampling_params = params;
            meta.seqlen_q = 1;
            meta.seqlen_k = 2 + output_ids.len();
            meta
        };

        // Fast-path: no active penalties -> None.
        let plain = make_seq(0, &[3, 3, 5], SamplingParams::new());
        assert!(build_sparse_penalty_inputs(&[plain.clone()], &[0]).is_none());

        // Active penalties with zero emitted tokens -> None (nothing to penalize yet).
        let active_empty = make_seq(
            1,
            &[],
            SamplingParams::builder()
                .presence_penalty(1.5)
                .build()
                .unwrap(),
        );
        assert!(build_sparse_penalty_inputs(&[active_empty], &[0]).is_none());

        // Mixed batch: row 0 penalized (pres=1.5, freq=0.5, rep=2.0), row 1 unpenalized.
        let penalized = make_seq(
            2,
            &[3, 1, 3, 4],
            SamplingParams::builder()
                .presence_penalty(1.5)
                .frequency_penalty(0.5)
                .repetition_penalty(2.0)
                .build()
                .unwrap(),
        );
        let inputs = build_sparse_penalty_inputs(&[penalized, plain], &[0, 1])
            .expect("must build sparse penalty inputs");
        assert_eq!(inputs.unique_token_ids, vec![1, 3, 4]);
        assert_eq!(inputs.unique_token_counts, vec![1, 2, 1]);
        assert_eq!(inputs.row_offsets, vec![0, 3, 3]);
        assert_eq!(inputs.presence_penalties, vec![1.5, 0.0]);
        assert_eq!(inputs.frequency_penalties, vec![0.5, 0.0]);
        assert_eq!(inputs.repetition_penalties, vec![2.0, 1.0]);

        let vocab = 6usize;
        // Row 0 has positive and negative logits; Row 1 must stay untouched.
        let mut logits = vec![
            1.0f32, 4.0, 2.0, -3.0, 6.0, 0.5, // row 0
            1.0, 4.0, 2.0, -3.0, 6.0, 0.5, // row 1
        ];
        apply_penalties_sparse_cpu(&mut logits, vocab, &inputs);
        // Row 0:
        // tid 0 (unseen): 1.0
        // tid 1 (cnt=1, +4.0): 4.0/2.0 - (1.5 + 0.5*1) = 0.0
        // tid 2 (unseen): 2.0
        // tid 3 (cnt=2, -3.0): -3.0*2.0 - (1.5 + 0.5*2) = -8.5
        // tid 4 (cnt=1, +6.0): 6.0/2.0 - (1.5 + 0.5*1) = 1.0
        // tid 5 (unseen): 0.5
        assert_eq!(&logits[0..6], &[1.0, 0.0, 2.0, -8.5, 1.0, 0.5]);
        assert_eq!(&logits[6..12], &[1.0, 4.0, 2.0, -3.0, 6.0, 0.5]);
    }
}
