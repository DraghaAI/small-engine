//! Ported from Python: `dragha_engine/model_executor/sampling_inputs.py` and the
//! native `prepare_sampler_inputs` entry point used by `worker/model_runner.py`.
//!
//! Two families of types live here:
//! - [`SamplerInputs`] / [`DecodeSamplingInputs`]: the CPU-side index metadata
//!   telling the sampler which rows of `[total_q]` logits to sample.
//! - [`MTPSamplingInput`] / [`MTPDriverInput`] / [`MTPDecodeInput`]: driver-only
//!   draft sampling controls and per-rank MTP decode input.
//!
//! FIXME(gpu): `torch.Tensor` fields become owned `Vec`s (already CPU-resident);
//! the CUDA graph `cut()` helpers only slice host buffers.

use crate::engine::sequence::SequenceMetadata;
use crate::model_executor::layers::sampler::PrefillSamplingInputs;
use crate::model_executor::layers::sampler_utils::{LogitsTransformInputs, SamplingKernelInputs};

/// `DecodeSamplingInputs`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodeSamplingInputs {
    /// Row of each request's first query token in the main varlen layout;
    /// `-1` marks CUDA-graph padding.
    pub mtp_first_token_positions: Vec<i32>,
    /// Number of query tokens (`1 + nextn` for a full decode).
    pub mtp_seqlens_q: Vec<i32>,
}

/// `SamplerInputs`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SamplerInputs {
    /// `[req_cnt]` row in `[total_q]` logits where the sampled token is read.
    pub selected_token_indices: Vec<usize>,
    /// `[num_prompt_logprob_tokens]` rows whose prompt logprobs are requested.
    pub selected_prompt_indices: Vec<usize>,
    /// Present for decode runs only.
    pub decode: Option<DecodeSamplingInputs>,
}

/// `prepare_sampler_inputs`.
///
/// * prompt: sample from the last query token of every request (chunked prefill
///   rows are still sampled; `process_outputs` discards them);
/// * decode: sample from the first query token of every request, leaving the
///   remaining `nextn` rows for MTP verification.
///
/// `yoco_prefill_truncation_mode` and `keep_tokens` only affect the compact
/// prefill layout; the CPU port keeps the full layout (documented divergence).
pub fn prepare_sampler_inputs(
    seq_metadata_list: &[SequenceMetadata],
    nextn: i32,
    yoco_prefill_truncation_mode: &str,
    keep_tokens: i64,
) -> SamplerInputs {
    assert!(
        !seq_metadata_list.is_empty(),
        "prepare_sampler_inputs needs >= 1 seq"
    );
    let is_prompt = seq_metadata_list.iter().any(|s| s.is_prompt);
    let mut query_start_loc = Vec::with_capacity(seq_metadata_list.len() + 1);
    query_start_loc.push(0i32);
    for seq in seq_metadata_list {
        let last = *query_start_loc.last().unwrap();
        query_start_loc.push(last + seq.seqlen_q as i32);
    }

    let mut selected_token_indices = Vec::with_capacity(seq_metadata_list.len());
    let mut selected_prompt_indices = Vec::new();

    for (i, seq) in seq_metadata_list.iter().enumerate() {
        let start = query_start_loc[i] as usize;
        let end = query_start_loc[i + 1] as usize;
        assert!(end > start, "every scheduled seq has >= 1 query token");
        if is_prompt {
            selected_token_indices.push(end - 1);
            if seq.is_prompt && seq.sampling_params.prompt_logprobs {
                // Every prompt token except the request's first has a logprob.
                selected_prompt_indices.extend(start + 1..end);
                let _ = keep_tokens;
            }
        } else {
            selected_token_indices.push(start);
        }
    }

    let decode = if is_prompt {
        None
    } else {
        Some(DecodeSamplingInputs {
            mtp_first_token_positions: (0..seq_metadata_list.len())
                .map(|i| query_start_loc[i])
                .collect(),
            mtp_seqlens_q: seq_metadata_list
                .iter()
                .map(|s| s.seqlen_q.min((1 + nextn.max(0)) as usize) as i32)
                .collect(),
        })
    };

    let _ = yoco_prefill_truncation_mode;

    SamplerInputs {
        selected_token_indices,
        selected_prompt_indices,
        decode,
    }
}

/// Kernel inputs for the selected rows of one run.
///
/// `sample_positions` are absolute positions of the selected query rows, i.e.
/// `seqlen_k - seqlen_q + row_offset`. `row_offset` is derived from
/// [`SamplerInputs::selected_token_indices`] and the per-request query offsets.
pub fn build_sampling_kernel_inputs(
    seq_metadata_list: &[SequenceMetadata],
    selected_token_indices: &[usize],
) -> SamplingKernelInputs {
    let mut temperatures = Vec::with_capacity(selected_token_indices.len());
    let mut top_ps = Vec::with_capacity(selected_token_indices.len());
    let mut top_ks = Vec::with_capacity(selected_token_indices.len());
    let mut seq_seeds = Vec::with_capacity(selected_token_indices.len());
    let mut sample_positions = Vec::with_capacity(selected_token_indices.len());

    let mut cursor = 0usize;
    let mut query_offset = 0usize;
    for seq in seq_metadata_list {
        let start = query_offset;
        let end = query_offset + seq.seqlen_q;
        // Selected rows belonging to this request.
        while cursor < selected_token_indices.len() && selected_token_indices[cursor] < end {
            let offset = selected_token_indices[cursor] - start;
            temperatures.push(seq.sampling.temperature as f32);
            top_ps.push(seq.sampling.top_p as f32);
            top_ks.push(seq.sampling.top_k);
            seq_seeds.push(seq.sampling.seq_seed);
            sample_positions.push((seq.seqlen_k - seq.seqlen_q + offset) as i32);
            cursor += 1;
        }
        query_offset = end;
        if cursor >= selected_token_indices.len() {
            break;
        }
    }

    SamplingKernelInputs {
        logits: LogitsTransformInputs::new(temperatures, top_ps, top_ks),
        seq_seeds,
        sample_positions,
    }
}

/// `update_metadata_for_sampling_zos` (C++ `SchedulerOutputs` method).
///
/// Rewrites the CPU-side lengths of the current batch with the values corrected
/// from the previous step's sampled results. The C++ signature passes only
/// `seqlens_q_cpu`; this port also takes `seqlens_k_cpu` because the corrected
/// key length is needed by [`crate::model_executor::model_metadata_utils`].
pub fn update_metadata_for_sampling_zos(
    seq_metadata_list: &mut [SequenceMetadata],
    seqlens_q_cpu: &[i32],
    seqlens_k_cpu: &[i32],
    remap_cpu: &[i32],
    nextn: i32,
) {
    for (i, seq) in seq_metadata_list.iter_mut().enumerate() {
        if i >= remap_cpu.len() || remap_cpu[i] < 0 {
            continue;
        }
        if i < seqlens_q_cpu.len() {
            seq.seqlen_q = seqlens_q_cpu[i].max(0) as usize;
        }
        if i < seqlens_k_cpu.len() {
            seq.seqlen_k = seqlens_k_cpu[i].max(0) as usize;
        }
        seq.seqlen_q = seq.seqlen_q.min((1 + nextn.max(0)) as usize).max(1);
    }
}

// ---------------------------------------------------------------------------
// MTP sampling inputs
// ---------------------------------------------------------------------------

/// `MTPSamplingInput`: driver-only controls used when sampling MTP drafts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MTPSamplingInput {
    pub kernel_inputs: SamplingKernelInputs,
    /// `[num_reqs]` MTP info pool write slots (`0` = padding slot).
    pub mtp_info_write_slots: Vec<i32>,
}

impl MTPSamplingInput {
    /// `build_padding(num_reqs)`: unit temperatures, full top-p, `top_k = -1`.
    pub fn build_padding(num_reqs: usize) -> MTPSamplingInput {
        MTPSamplingInput {
            mtp_info_write_slots: vec![0; num_reqs],
            kernel_inputs: SamplingKernelInputs {
                logits: LogitsTransformInputs {
                    temperatures: vec![1.0; num_reqs],
                    top_ps: vec![1.0; num_reqs],
                    top_ks: vec![-1; num_reqs],
                },
                seq_seeds: vec![0; num_reqs],
                sample_positions: vec![0; num_reqs],
            },
        }
    }

    /// `cut(num_reqs)`.
    pub fn cut(&self, num_reqs: usize) -> MTPSamplingInput {
        MTPSamplingInput {
            mtp_info_write_slots: self.mtp_info_write_slots[..num_reqs].to_vec(),
            kernel_inputs: SamplingKernelInputs {
                logits: LogitsTransformInputs {
                    temperatures: self.kernel_inputs.logits.temperatures[..num_reqs].to_vec(),
                    top_ps: self.kernel_inputs.logits.top_ps[..num_reqs].to_vec(),
                    top_ks: self.kernel_inputs.logits.top_ks[..num_reqs].to_vec(),
                },
                seq_seeds: self.kernel_inputs.seq_seeds[..num_reqs].to_vec(),
                sample_positions: self.kernel_inputs.sample_positions[..num_reqs].to_vec(),
            },
        }
    }
}

/// `SpeculativeSamplingInputs` (`csrc/engine/prepare_sample.hpp`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeSamplingInputs {
    pub nextn_tokens: usize,
    pub mtp_info_read_rows: Vec<i32>,
    pub mtp_info_write_slots: Vec<i32>,
    /// Flattened `[num_reqs, 2]` int32 stop token ids (`-1` = none).
    pub stop_token_ids: Vec<i32>,
}

/// `DriverSamplingInputs` (`csrc/engine/prepare_sample.hpp`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DriverSamplingInputs {
    pub kernel: SamplingKernelInputs,
    pub golden_output: Option<Vec<i32>>,
    pub prefill: Option<PrefillSamplingInputs>,
    pub speculative: Option<SpeculativeSamplingInputs>,
}

/// `TargetSamplingInputs`: native request parameters, or prepared token parameters plus fixed-capacity request metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TargetSamplingInputs {
    pub kernel: SamplingKernelInputs,
    pub first_token_positions: Vec<i32>,
    pub seqlens_q: Vec<i32>,
    pub golden_output: Option<Vec<i32>>,
    pub nextn_tokens: usize,
    pub mtp_info_read_rows: Option<Vec<i32>>,
    pub stop_token_ids: Option<Vec<i32>>,
    pub row_to_req: Option<Vec<i32>>,
    pub is_verify: Option<Vec<bool>>,
    pub so_mask: Option<Vec<bool>>,
}

impl TargetSamplingInputs {
    pub fn from_native(driver: &DriverSamplingInputs, decode: &DecodeSamplingInputs) -> Self {
        let speculative = driver.speculative.as_ref();
        Self {
            kernel: driver.kernel.clone(),
            first_token_positions: decode.mtp_first_token_positions.clone(),
            seqlens_q: decode.mtp_seqlens_q.clone(),
            golden_output: driver.golden_output.clone(),
            nextn_tokens: speculative.map_or(0, |s| s.nextn_tokens),
            mtp_info_read_rows: speculative.map(|s| s.mtp_info_read_rows.clone()),
            stop_token_ids: speculative.map(|s| s.stop_token_ids.clone()),
            row_to_req: None,
            is_verify: None,
            so_mask: None,
        }
    }

    pub fn allocate(total_q: usize, nextn_tokens: usize, num_max_reqs: usize) -> Self {
        Self {
            kernel: SamplingKernelInputs {
                logits: LogitsTransformInputs {
                    temperatures: vec![0.0; total_q],
                    top_ps: vec![0.0; total_q],
                    top_ks: vec![0; total_q],
                },
                seq_seeds: vec![0; total_q],
                sample_positions: vec![0; total_q],
            },
            first_token_positions: vec![0; num_max_reqs],
            seqlens_q: vec![0; num_max_reqs],
            golden_output: Some(vec![0; total_q]),
            nextn_tokens,
            mtp_info_read_rows: if nextn_tokens > 0 {
                Some(vec![0; total_q])
            } else {
                None
            },
            stop_token_ids: if nextn_tokens > 0 {
                Some(vec![0; num_max_reqs * 2])
            } else {
                None
            },
            row_to_req: Some(vec![0; total_q]),
            is_verify: Some(vec![false; total_q]),
            so_mask: Some(vec![false; total_q]),
        }
    }

    /// Trim token-dimensioned fields to `total_q`, keeping full request-capacity buffers.
    pub fn cut(&self, total_q: usize) -> Self {
        let logits = &self.kernel.logits;
        Self {
            kernel: SamplingKernelInputs {
                logits: LogitsTransformInputs {
                    temperatures: logits.temperatures[..total_q].to_vec(),
                    top_ps: logits.top_ps[..total_q].to_vec(),
                    top_ks: logits.top_ks[..total_q].to_vec(),
                },
                seq_seeds: self.kernel.seq_seeds[..total_q].to_vec(),
                sample_positions: self.kernel.sample_positions[..total_q].to_vec(),
            },
            first_token_positions: self.first_token_positions.clone(),
            seqlens_q: self.seqlens_q.clone(),
            golden_output: self
                .golden_output
                .as_ref()
                .map(|g| g[..total_q].to_vec()),
            nextn_tokens: self.nextn_tokens,
            mtp_info_read_rows: self
                .mtp_info_read_rows
                .as_ref()
                .map(|r| r[..total_q].to_vec()),
            stop_token_ids: self.stop_token_ids.clone(),
            row_to_req: self.row_to_req.as_ref().map(|r| r[..total_q].to_vec()),
            is_verify: self.is_verify.as_ref().map(|v| v[..total_q].to_vec()),
            so_mask: self.so_mask.as_ref().map(|m| m[..total_q].to_vec()),
        }
    }
}

/// `MTPDriverInput`: verification results + sampling controls for next drafts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MTPDriverInput {
    /// `[req_cnt]` accepted draft count of each request this step.
    pub last_valid_offset: Vec<i32>,
    /// `[req_cnt]` token sampled after verification.
    pub golden_tokens: Vec<i32>,
    pub sampling: MTPSamplingInput,
    /// Whether each request emitted a stop token this step (`[req_cnt]`, optional).
    pub emitted_stop_token: Option<Vec<bool>>,
}

impl MTPDriverInput {
    /// `build_padding(num_reqs, golden_token_id)`.
    pub fn build_padding(num_reqs: usize, golden_token_id: i32) -> MTPDriverInput {
        MTPDriverInput {
            last_valid_offset: vec![0; num_reqs],
            golden_tokens: vec![golden_token_id; num_reqs],
            sampling: MTPSamplingInput::build_padding(num_reqs),
            emitted_stop_token: Some(vec![false; num_reqs]),
        }
    }

    pub fn cut(&self, num_reqs: usize) -> MTPDriverInput {
        MTPDriverInput {
            last_valid_offset: self.last_valid_offset[..num_reqs].to_vec(),
            golden_tokens: self.golden_tokens[..num_reqs].to_vec(),
            sampling: self.sampling.cut(num_reqs),
            emitted_stop_token: self
                .emitted_stop_token
                .as_ref()
                .map(|v| v[..num_reqs].to_vec()),
        }
    }
}

/// `MTPDecodeInput`: per-rank MTP decode input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MTPDecodeInput {
    /// `[req_cnt]` row of each request's first query token; `-1` = padding.
    pub first_token_positions: Vec<i32>,
    /// Driver results; `None` on follower ranks.
    pub driver: Option<MTPDriverInput>,
}

impl MTPDecodeInput {
    /// `build_padding(num_reqs, golden_token_id, has_driver)`.
    pub fn build_padding(
        num_reqs: usize,
        golden_token_id: i32,
        has_driver: bool,
    ) -> MTPDecodeInput {
        MTPDecodeInput {
            first_token_positions: vec![-1; num_reqs],
            driver: if has_driver {
                Some(MTPDriverInput::build_padding(num_reqs, golden_token_id))
            } else {
                None
            },
        }
    }

    pub fn cut(&self, num_reqs: usize) -> MTPDecodeInput {
        MTPDecodeInput {
            first_token_positions: self.first_token_positions[..num_reqs].to_vec(),
            driver: self.driver.as_ref().map(|d| d.cut(num_reqs)),
        }
    }

    /// `req_cnt`.
    pub fn req_cnt(&self) -> usize {
        self.first_token_positions.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sequence::SequenceData;
    use crate::sampling_params::SamplingParams;

    fn seq(is_prompt: bool, seqlen_q: usize, seqlen_k: usize, prompt: usize) -> SequenceMetadata {
        let ids: Vec<i32> = (0..prompt).map(|i| i as i32).collect();
        let params = SamplingParams::builder().top_logprobs(3).build().unwrap();
        SequenceMetadata {
            request_id: "r".into(),
            seq_id: 0,
            is_placeholder: false,
            seq_data: SequenceData::new(ids),
            compressed_seq_data: SequenceData::default(),
            prompt_tokens: None,
            block_table: vec![1],
            multi_modal_data: None,
            sampling: params.sampling_scalars(),
            sampling_params: params,
            is_prompt,
            seqlen_q,
            seqlen_k,
            golden_token: None,
            swa_valid_start: 0,
            state_id: -1,
            last_output_token: -1,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }
    }

    #[test]
    fn prefill_selects_last_chunk_token() {
        let inputs = prepare_sampler_inputs(&[seq(true, 4, 4, 8), seq(true, 2, 2, 8)], 0, "off", 0);
        assert_eq!(inputs.selected_token_indices, vec![3, 5]);
        // prompt logprobs are off by default
        assert!(inputs.selected_prompt_indices.is_empty());
        assert!(inputs.decode.is_none());

        let kernel = build_sampling_kernel_inputs(
            &[seq(true, 4, 4, 8), seq(true, 2, 2, 8)],
            &inputs.selected_token_indices,
        );
        assert_eq!(kernel.sample_positions, vec![3, 1]);
        assert_eq!(kernel.logits.top_ks, vec![-1, -1]);
        assert_eq!(kernel.logits.top_ps.len(), 2);
    }

    #[test]
    fn prompt_logprobs_skip_first_token() {
        let mut s = seq(true, 3, 3, 3);
        s.sampling_params.prompt_logprobs = true;
        s.sampling.need_prompt_logprobs = true;
        let inputs = prepare_sampler_inputs(&[s], 0, "off", 0);
        assert_eq!(inputs.selected_prompt_indices, vec![1, 2]);
    }

    #[test]
    fn decode_first_token_positions() {
        let inputs =
            prepare_sampler_inputs(&[seq(false, 3, 7, 8), seq(false, 3, 5, 8)], 2, "off", 0);
        assert_eq!(inputs.selected_token_indices, vec![0, 3]);
        let decode = inputs.decode.unwrap();
        assert_eq!(decode.mtp_first_token_positions, vec![0, 3]);
        assert_eq!(decode.mtp_seqlens_q, vec![3, 3]);
    }

    #[test]
    fn mtp_padding_and_cut() {
        let pad = MTPSamplingInput::build_padding(4);
        assert_eq!(pad.mtp_info_write_slots, vec![0; 4]);
        assert_eq!(pad.kernel_inputs.logits.top_ks, vec![-1; 4]);
        let driver = MTPDriverInput::build_padding(4, 9);
        assert_eq!(driver.golden_tokens, vec![9; 4]);
        let decode = MTPDecodeInput::build_padding(4, 9, true);
        assert_eq!(decode.req_cnt(), 4);
        assert_eq!(decode.first_token_positions, vec![-1; 4]);
        let cut = decode.cut(2);
        assert_eq!(cut.req_cnt(), 2);
        let follower = MTPDecodeInput::build_padding(2, 9, false);
        assert!(follower.driver.is_none());
    }

    #[test]
    fn zos_metadata_update_clamps_to_nextn() {
        let mut seqs = vec![seq(false, 1, 4, 4)];
        update_metadata_for_sampling_zos(&mut seqs, &[4], &[8], &[0], 3);
        assert_eq!(seqs[0].seqlen_q, 4);
        assert_eq!(seqs[0].seqlen_k, 8);
        // remap -1 leaves the row untouched
        let mut seqs = vec![seq(false, 1, 4, 4)];
        update_metadata_for_sampling_zos(&mut seqs, &[2], &[6], &[-1], 3);
        assert_eq!(seqs[0].seqlen_q, 1);
    }

    #[test]
    fn target_sampling_inputs_allocate_cut_and_from_native() {
        let driver = DriverSamplingInputs {
            kernel: SamplingKernelInputs {
                logits: LogitsTransformInputs::no_op(2),
                seq_seeds: vec![11, 22],
                sample_positions: vec![3, 4],
            },
            golden_output: Some(vec![-1, 5]),
            prefill: None,
            speculative: Some(SpeculativeSamplingInputs {
                nextn_tokens: 2,
                mtp_info_read_rows: vec![0, 1],
                mtp_info_write_slots: vec![1, 2],
                stop_token_ids: vec![2, -1, 2, -1],
            }),
        };
        let decode = DecodeSamplingInputs {
            mtp_first_token_positions: vec![0, 3],
            mtp_seqlens_q: vec![3, 3],
        };
        let native = TargetSamplingInputs::from_native(&driver, &decode);
        assert_eq!(native.nextn_tokens, 2);
        assert_eq!(native.first_token_positions, vec![0, 3]);
        assert_eq!(native.seqlens_q, vec![3, 3]);
        assert_eq!(native.stop_token_ids, Some(vec![2, -1, 2, -1]));

        let alloc = TargetSamplingInputs::allocate(6, 2, 4);
        assert_eq!(alloc.first_token_positions.len(), 4);
        assert_eq!(alloc.so_mask.as_ref().unwrap().len(), 6);
        let cut = alloc.cut(3);
        assert_eq!(cut.kernel.seq_seeds.len(), 3);
        assert_eq!(cut.first_token_positions.len(), 4);
        assert_eq!(cut.stop_token_ids.as_ref().unwrap().len(), 8);
        assert_eq!(cut.so_mask.as_ref().unwrap().len(), 3);
    }
}
