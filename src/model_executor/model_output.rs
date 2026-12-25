//! Ported from Python: `dragha_engine/model_executor/model_output.py` and the
//! `SamplerOutput` / `MTPPredictInfo` / `SampledInfo` dataclasses in
//! `dragha_engine/sequence.py`.
//!
//! The Python types hold `torch.Tensor`s that live on GPU while the step runs
//! and are copied to CPU before the scheduler consumes them. This CPU port
//! stores the already-materialised CPU buffers (`Vec<f32>` / `Vec<i32>`), so the
//! `sampler_epilogue()` copies are no-ops.
//!
//! FIXME(gpu): `CausalLMForwardOutput.hidden_states` is `[num_tokens,
//! hidden_size]` on GPU; there is no device copy / async D2H here.

use crate::model_executor::layers::sampler::{DraghaEngineTopkInfo, SampledInfo};

/// `PromptLogprobs = list[float]`.
pub type PromptLogprobs = Vec<f32>;

/// `CausalLMForwardOutput`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CausalLMForwardOutput {
    /// Input of the lm_head. Shape: `[num_tokens, hidden_size]` row-major.
    pub hidden_states: Vec<f32>,
    pub num_tokens: usize,
    pub hidden_size: usize,
}

impl CausalLMForwardOutput {
    pub fn new(hidden_states: Vec<f32>, hidden_size: usize) -> Self {
        assert!(
            hidden_size == 0 || hidden_states.len() % hidden_size == 0,
            "hidden_states must be [num_tokens, hidden_size]"
        );
        let num_tokens = if hidden_size == 0 {
            0
        } else {
            hidden_states.len() / hidden_size
        };
        Self {
            hidden_states,
            num_tokens,
            hidden_size,
        }
    }

    /// `narrow(num_tokens)`.
    pub fn narrow(&self, num_tokens: usize) -> Self {
        assert!(
            num_tokens > 0 && num_tokens <= self.num_tokens,
            "narrow out of range: num_tokens={num_tokens}, have={}",
            self.num_tokens
        );
        Self {
            hidden_states: self.hidden_states[..num_tokens * self.hidden_size].to_vec(),
            num_tokens,
            hidden_size: self.hidden_size,
        }
    }

    /// `copy_(src)`. Requires equal shapes (Python `Tensor.copy_` broadcasts;
    /// the capture path always uses identical cuts).
    pub fn copy_from(&mut self, src: &CausalLMForwardOutput) {
        assert_eq!(
            (self.num_tokens, self.hidden_size),
            (src.num_tokens, src.hidden_size),
            "CausalLMForwardOutput::copy_from shape mismatch"
        );
        self.hidden_states.copy_from_slice(&src.hidden_states);
    }

    /// Row `r` of `hidden_states`.
    pub fn row(&self, r: usize) -> &[f32] {
        &self.hidden_states[r * self.hidden_size..(r + 1) * self.hidden_size]
    }
}

/// `MTPPredictInfo`. Every member is `None` when the step has no MTP draft.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MTPPredictInfo {
    /// `[bs, nextn]` draft token ids.
    pub token_ids: Option<Vec<Vec<i32>>>,
    /// `[bs, nextn]` confidence-head accept rates in `[0, 1]`.
    pub confidence_rates: Option<Vec<Vec<f32>>>,
}

impl MTPPredictInfo {
    /// `narrow(req_cnt)`: keep the first `req_cnt` requests.
    pub fn narrow(&self, req_cnt: usize) -> Self {
        assert!(
            self.token_ids.is_some(),
            "MTPPredictInfo::narrow requires token_ids"
        );
        let token_ids = self.token_ids.as_ref().unwrap();
        assert!(
            req_cnt > 0 && req_cnt <= token_ids.len(),
            "narrow out of range: req_cnt={req_cnt}, bs={}",
            token_ids.len()
        );
        Self {
            token_ids: Some(token_ids[..req_cnt].to_vec()),
            confidence_rates: self
                .confidence_rates
                .as_ref()
                .map(|c| c[..req_cnt].to_vec()),
        }
    }

    /// `copy_(src)`.
    pub fn copy_from(&mut self, src: &MTPPredictInfo) {
        assert_eq!(
            self.token_ids.is_some(),
            src.token_ids.is_some(),
            "token_ids presence mismatch"
        );
        assert_eq!(
            self.confidence_rates.is_some(),
            src.confidence_rates.is_some(),
            "confidence_rates presence mismatch"
        );
        self.token_ids = src.token_ids.clone();
        self.confidence_rates = src.confidence_rates.clone();
    }

    /// Allocate CPU buffers matching the current `MTPPredictInfo` shape.
    pub fn allocate_cpu_buffers(&self) -> Self {
        Self {
            token_ids: self
                .token_ids
                .as_ref()
                .map(|rows| rows.iter().map(|r| vec![0i32; r.len()]).collect()),
            confidence_rates: self
                .confidence_rates
                .as_ref()
                .map(|rows| rows.iter().map(|r| vec![0.0f32; r.len()]).collect()),
        }
    }

    /// `sampler_epilogue`: D2H copy of scheduler-consumed results.
    /// FIXME(gpu): no device tensors; buffers are already on CPU.
    pub fn sampler_epilogue(&mut self) {}

    /// Flattened `[bs * nextn]` token ids (row-major), `None` when no drafts.
    pub fn flat_token_ids(&self) -> Option<Vec<i32>> {
        self.token_ids.as_ref().map(|rows| {
            let mut out = Vec::with_capacity(rows.len() * rows.first().map_or(0, Vec::len));
            for row in rows {
                out.extend_from_slice(row);
            }
            out
        })
    }

    /// Flattened `[bs * nextn]` confidence rates (row-major).
    pub fn flat_confidence_rates(&self) -> Option<Vec<f32>> {
        self.confidence_rates.as_ref().map(|rows| {
            let mut out = Vec::with_capacity(rows.len() * rows.first().map_or(0, Vec::len));
            for row in rows {
                out.extend_from_slice(row);
            }
            out
        })
    }
}

/// `SamplerOutput`. Python exposes the sampled/verified fields through
/// properties; here they are accessor methods over the two [`SampledInfo`]s.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplerOutput {
    /// Common: the token sampled this step.
    pub sampled_token: SampledInfo,
    /// Verified draft tokens (MTP / rejection sampling).
    pub verified_tokens: SampledInfo,
    /// Deferred callbacks in Python. FIXME(gpu): unused in the CPU port.
    pub post_funcs: Vec<String>,

    /// `[total_q]`, only when `DRAGHAENGINE_COMPUTE_SUM_SMALLER_PROBS` is on.
    pub accepted_token_last_logprobs: Option<Vec<f32>>,
    /// `[req_cnt]` first token row of each request in the flat `[total_q]` layout.
    pub first_token_positions: Option<Vec<i32>>,

    /// MTP draft predictions.
    pub predict_tokens: MTPPredictInfo,

    /// `[idx]` is `nextn - idx`; `nextn == 0` means no MTP.
    pub num_generated_tokens: Option<Vec<i64>>,
    /// `[idx]` is `nextn - idx`; `nextn == 0` means no MTP.
    pub num_verified_tokens: Option<Vec<i64>>,
    /// `[nextn]` mean per-request confidence prefix products by MTP position,
    /// including rejected drafts; `None` without a confidence head.
    pub predicted_accept_rates: Option<Vec<f32>>,

    /// Prompt logprobs, present for a prompt run with `prompt_logprobs=True`.
    pub prompt_logprobs: Option<Vec<Option<PromptLogprobs>>>,
    /// `-1` aborted, `0` non-SO, `1` just started, `2` started.
    pub so_status: Option<Vec<i32>>,
    pub moe_load_balance_ratio: Option<(f64, f64)>,

    // FIXME(gpu): GPU-resident copies used for ZOS D2D copies. Kept as CPU
    // mirrors so the ZOS bookkeeping path is exercised in tests.
    /// `[num_seqs]` sampled token ids for ZOS.
    pub sampled_token_ids_gpu: Option<Vec<i32>>,
    /// `[num_seqs, nextn]` MTP predict tokens for ZOS.
    pub predict_token_ids_gpu: Option<Vec<Vec<i32>>>,
    /// `[num_seqs]` accepted draft count, range `[0, nextn]`.
    pub num_accepted_tokens_gpu: Option<Vec<i32>>,
    /// `[num_seqs, nextn]` MTP confidence rates for ZOS.
    pub confidence_rates_gpu: Option<Vec<Vec<f32>>>,
}

impl SamplerOutput {
    /// `token_ids`: sampled token ids, empty tensor when unset.
    pub fn token_ids(&self) -> &[i32] {
        &self.sampled_token.token_ids
    }
    /// `token_logprobs`.
    pub fn token_logprobs(&self) -> &[f32] {
        &self.sampled_token.token_logprobs
    }
    /// `top_logprobs`.
    pub fn top_logprobs(&self) -> Option<&Vec<f32>> {
        self.sampled_token.topk_tokens.logps.as_ref()
    }
    /// `top_token_ids`.
    pub fn top_token_ids(&self) -> Option<&Vec<i32>> {
        self.sampled_token.topk_tokens.tokens.as_ref()
    }
    /// `sum_smaller_probs`.
    pub fn sum_smaller_probs(&self) -> Option<&Vec<f32>> {
        self.sampled_token.sum_smaller_probs.as_ref()
    }
    /// `accepted_token_ids`.
    pub fn accepted_token_ids(&self) -> Option<&Vec<i32>> {
        if self.verified_tokens.token_ids.is_empty() {
            None
        } else {
            Some(&self.verified_tokens.token_ids)
        }
    }
    /// `accepted_token_logprobs`.
    pub fn accepted_token_logprobs(&self) -> Option<&Vec<f32>> {
        if self.verified_tokens.token_logprobs.is_empty() {
            None
        } else {
            Some(&self.verified_tokens.token_logprobs)
        }
    }
    /// `accepted_top_logprobs`.
    pub fn accepted_top_logprobs(&self) -> Option<&Vec<f32>> {
        self.verified_tokens.topk_tokens.logps.as_ref()
    }
    /// `accepted_top_token_ids`.
    pub fn accepted_top_token_ids(&self) -> Option<&Vec<i32>> {
        self.verified_tokens.topk_tokens.tokens.as_ref()
    }
    /// `accepted_sum_smaller_probs`.
    pub fn accepted_sum_smaller_probs(&self) -> Option<&Vec<f32>> {
        self.verified_tokens.sum_smaller_probs.as_ref()
    }
    /// `next_n_token_ids` (`[bs, nextn]`; `None` when the step has no drafts).
    pub fn next_n_token_ids(&self) -> Option<&Vec<Vec<i32>>> {
        self.predict_tokens.token_ids.as_ref()
    }
    /// `next_n_token_confidence_rates`.
    pub fn next_n_token_confidence_rates(&self) -> Option<&Vec<Vec<f32>>> {
        self.predict_tokens.confidence_rates.as_ref()
    }

    /// `sampler_epilogue`: move scheduler-consumed results to CPU.
    /// FIXME(gpu): already CPU here.
    pub fn sampler_epilogue(&mut self) {
        self.sampled_token.sampler_epilogue();
        self.predict_tokens.sampler_epilogue();
    }
}

impl DraghaEngineTopkInfo {
    /// Slice the first `rows` rows of top-k logprobs and token ids.
    pub fn narrow(&self, rows: usize) -> Self {
        let k = self.topk.unwrap_or(0);
        let n = rows.saturating_mul(k);
        Self {
            topk: self.topk,
            logps: self
                .logps
                .as_ref()
                .map(|v| v[..n.min(v.len())].to_vec()),
            tokens: self
                .tokens
                .as_ref()
                .map(|v| v[..n.min(v.len())].to_vec()),
        }
    }
}

impl SampledInfo {
    /// Slice token rows; optionally override `bs`.
    pub fn narrow(&self, rows: usize, bs: Option<usize>) -> Self {
        Self {
            bs: bs.or(self.bs),
            nextn: self.nextn,
            is_verified_token: self.is_verified_token,
            token_ids: self.token_ids[..rows.min(self.token_ids.len())].to_vec(),
            token_logprobs: self.token_logprobs[..rows.min(self.token_logprobs.len())].to_vec(),
            topk_tokens: self.topk_tokens.narrow(rows),
            sum_smaller_probs: self
                .sum_smaller_probs
                .as_ref()
                .map(|v| v[..rows.min(v.len())].to_vec()),
        }
    }

    /// `sampler_epilogue`: D2H copy of the sampled buffers.
    /// FIXME(gpu): already CPU here.
    pub fn sampler_epilogue(&mut self) {
        // `topk_tokens.sampler_epilogue()` has no buffer to move in the CPU port.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampled(ids: Vec<i32>) -> SampledInfo {
        SampledInfo {
            bs: Some(ids.len()),
            nextn: 1,
            is_verified_token: false,
            token_ids: ids,
            token_logprobs: vec![-0.5; 1],
            topk_tokens: DraghaEngineTopkInfo::from_reqcnt_topk(1, 2),
            sum_smaller_probs: None,
        }
    }

    #[test]
    fn forward_output_narrow_and_copy() {
        let out = CausalLMForwardOutput::new((0..12).map(|v| v as f32).collect(), 4);
        assert_eq!(out.num_tokens, 3);
        let cut = out.narrow(2);
        assert_eq!(cut.hidden_states, vec![0., 1., 2., 3., 4., 5., 6., 7.]);
        let mut dst = CausalLMForwardOutput::default();
        dst.hidden_size = 4;
        dst.num_tokens = 2;
        dst.hidden_states = vec![0.0; 8];
        dst.copy_from(&cut);
        assert_eq!(dst, cut);
        assert_eq!(dst.row(1), &[4., 5., 6., 7.]);
    }

    #[test]
    fn mtp_predict_info_flatten_and_narrow() {
        let info = MTPPredictInfo {
            token_ids: Some(vec![vec![1, 2], vec![3, 4]]),
            confidence_rates: Some(vec![vec![0.9, 0.8], vec![0.7, 0.6]]),
        };
        assert_eq!(info.flat_token_ids().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(
            info.flat_confidence_rates().unwrap(),
            vec![0.9, 0.8, 0.7, 0.6]
        );
        let one = info.narrow(1);
        assert_eq!(one.flat_token_ids().unwrap(), vec![1, 2]);
        assert_eq!(one.flat_confidence_rates().unwrap(), vec![0.9, 0.8]);
    }

    #[test]
    fn sampler_output_accessors() {
        let mut out = SamplerOutput {
            sampled_token: sampled(vec![7, 9]),
            ..Default::default()
        };
        assert_eq!(out.token_ids(), &[7, 9]);
        assert!(out.accepted_token_ids().is_none());
        out.verified_tokens.token_ids = vec![5, -1];
        assert_eq!(out.accepted_token_ids().unwrap(), &vec![5, -1]);
        out.predict_tokens = MTPPredictInfo {
            token_ids: Some(vec![vec![11, 12], vec![13, 14]]),
            confidence_rates: None,
        };
        assert_eq!(out.next_n_token_ids().unwrap().len(), 2);
        out.sampler_epilogue();
        assert_eq!(out.next_n_token_ids().unwrap()[1], vec![13, 14]);
    }

    #[test]
    fn sampled_info_and_topk_narrow_and_allocate_cpu_buffers() {
        let info = SampledInfo {
            bs: Some(3),
            nextn: 1,
            is_verified_token: true,
            token_ids: vec![10, 20, 30],
            token_logprobs: vec![-0.1, -0.2, -0.3],
            topk_tokens: DraghaEngineTopkInfo {
                topk: Some(2),
                logps: Some(vec![-0.1, -0.5, -0.2, -0.6, -0.3, -0.7]),
                tokens: Some(vec![10, 11, 20, 21, 30, 31]),
            },
            sum_smaller_probs: Some(vec![0.4, 0.5, 0.6]),
        };
        let narrowed = info.narrow(2, Some(1));
        assert_eq!(narrowed.bs, Some(1));
        assert_eq!(narrowed.token_ids, vec![10, 20]);
        assert_eq!(narrowed.token_logprobs, vec![-0.1, -0.2]);
        assert_eq!(narrowed.sum_smaller_probs, Some(vec![0.4, 0.5]));
        assert_eq!(
            narrowed.topk_tokens.tokens,
            Some(vec![10, 11, 20, 21])
        );

        let pred = MTPPredictInfo {
            token_ids: Some(vec![vec![1, 2], vec![3, 4]]),
            confidence_rates: Some(vec![vec![0.9, 0.8], vec![0.7, 0.6]]),
        };
        let cpu = pred.allocate_cpu_buffers();
        assert_eq!(cpu.token_ids, Some(vec![vec![0, 0], vec![0, 0]]));
        assert_eq!(
            cpu.confidence_rates,
            Some(vec![vec![0.0, 0.0], vec![0.0, 0.0]])
        );
    }
}
