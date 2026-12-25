//! Sequence and related types. Port of `dragha_engine/sequence.py` +
//! `csrc/engine/sequence.hpp`.
//!
//! Python `Sequence` is the C++ `dragha_engine._C.engine.Sequence`. `sampling_params`
//! is a Python object in C++; here it's [`crate::sampling_params::SamplingParams`].
//! `multi_modal_data` is `Option<serde_json::Value>`. The structured-output
//! matcher is `Option<Arc<Mutex<XGrammarMatcher>>>`. `SequenceMetadata` borrows
//! in C++ (shared mutable object); in Rust it owns clones of the `Arc`, and the
//! `Mutex` preserves the original's shared-mutable matcher semantics so the
//! sampler can advance matcher state while the scheduler still owns the
//! `Sequence`. Other metadata fields are plain clones (CPU port).

use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::sampling_params::{SamplingParams, SamplingScalars};
use crate::structure_output::XGrammarMatcher;

/// `PLACEHOLDER_REQUEST_ID`.
pub const PLACEHOLDER_REQUEST_ID: &str = "placeholder";

/// Image special-token offsets local to the engine (previously from `multimodal_tokens`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum MMTokenOffset { ImageStart = 0, ImagePad = 1, Image = 2, ImageNewLine = 3, ImageEnd = 4 }
impl MMTokenOffset { pub const fn value(self) -> i32 { self as i32 } pub const fn token_id(self, vocab_size: i32) -> i32 { vocab_size + self.value() } }

/// `SequenceStatus`. Order matters: `is_finished == status >= FINISHED_STOPPED`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SequenceStatus {
    Waiting = 0,
    Running = 1,
    Swapped = 2,
    FinishedStopped = 3,
    FinishedLengthCapped = 4,
    FinishedAborted = 5,
    FinishedIgnored = 6,
    FinishedPreempted = 7,
    FinishedSoFailed = 8,
    FinishedVeFailed = 9,
    /// A queued (never-prefilled) request exceeded the admission queue
    /// timeout and was rejected cleanly without occupying KV blocks.
    FinishedQueueTimeout = 10,
}

/// `is_finished`.
pub fn is_finished(status: SequenceStatus) -> bool {
    status >= SequenceStatus::FinishedStopped
}

/// `get_finished_reason`.
pub fn get_finished_reason(status: SequenceStatus) -> &'static str {
    match status {
        SequenceStatus::FinishedStopped => "stop",
        SequenceStatus::FinishedLengthCapped => "length",
        SequenceStatus::FinishedAborted => "abort",
        SequenceStatus::FinishedIgnored => "prompt_length_exceeded",
        SequenceStatus::FinishedPreempted => "insufficient_system_resource",
        SequenceStatus::FinishedSoFailed => "xgrammar runtime errors or timeout",
        SequenceStatus::FinishedVeFailed => "ve_error",
        SequenceStatus::FinishedQueueTimeout => "queue_timeout",
        _ => "",
    }
}

/// `SequenceData`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequenceData {
    pub token_ids: Vec<i32>,
    pub prompt_len: usize,
}

impl SequenceData {
    pub fn new(prompt_token_ids: Vec<i32>) -> SequenceData {
        let prompt_len = prompt_token_ids.len();
        SequenceData {
            token_ids: prompt_token_ids,
            prompt_len,
        }
    }
    pub fn append_token_id(&mut self, token_id: i32) {
        self.token_ids.push(token_id);
    }
    pub fn get_len(&self) -> usize {
        self.token_ids.len()
    }
    pub fn get_prompt_len(&self) -> usize {
        self.prompt_len
    }
    pub fn get_output_len(&self) -> usize {
        self.token_ids.len() - self.prompt_len
    }
    /// Output-only token ids (after the prompt), used by engine accounting tests.
    pub fn get_output_token_ids(&self) -> &[i32] {
        &self.token_ids[self.prompt_len.min(self.token_ids.len())..]
    }
    pub fn get_token_ids(&self) -> &Vec<i32> {
        &self.token_ids
    }
    pub fn get_last_token_id(&self) -> i32 {
        *self.token_ids.last().expect("get_last_token_id on empty")
    }
}

/// `StoppingCriteria`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoppingCriteria {
    pub max_tokens: i32,
    pub min_tokens: i32,
    pub ignore_eos: bool,
}

/// `MtpState`.
#[derive(Clone, Debug, Default)]
pub struct MtpState {
    pub golden_tokens: Option<Vec<i64>>,
    pub last_output_token: i32,
    pub accepted_tokens: Vec<i32>,
    pub draft_tokens: Vec<i32>,
    pub accept_rates: Vec<f32>,
    pub prev_accept_rates: Vec<f32>,
    pub confidence_raw: Vec<f32>,
    pub prev_confidence_raw: Vec<f32>,
    pub info_slot: usize,
    pub has_draft_info: bool,
    pub process_cnt: i64,
    pub schedule_cnt: i64,
}

impl MtpState {
    pub fn reset_for_recompute(&mut self) {
        self.draft_tokens.clear();
        self.accept_rates.clear();
        self.prev_accept_rates.clear();
        self.confidence_raw.clear();
        self.has_draft_info = false;
        self.process_cnt = 0;
        self.schedule_cnt = 0;
    }
    pub fn clear_info_slot(&mut self) {
        self.info_slot = 0;
        self.has_draft_info = false;
    }
    pub fn take_draft_info_slot(&mut self) -> usize {
        let read_slot = if self.has_draft_info {
            self.info_slot
        } else {
            0
        };
        self.has_draft_info = false;
        read_slot
    }
    /// `next_golden_tokens(output_len, nextn)`.
    pub fn next_golden_tokens(&self, output_len: usize, nextn: usize) -> Option<Vec<i64>> {
        let golden = self.golden_tokens.as_ref()?;
        if output_len >= golden.len() {
            return None;
        }
        let mut result = Vec::with_capacity(nextn * 2 + 1);
        for i in output_len..output_len + nextn * 2 + 1 {
            result.push(if i < golden.len() { golden[i] } else { -1 });
        }
        Some(result)
    }
}

/// `SequenceRequest`.
#[derive(Clone, Debug, Default)]
pub struct SequenceRequest {
    pub seq_id: i64,
    pub request_id: String,
    pub user_id: String,
    pub arrival_time: f64,
}

/// `SequenceInput`.
#[derive(Clone, Debug, Default)]
pub struct SequenceInput {
    pub tokens: SequenceData,
    /// Deprecated compatibility field (unused by Qwen4; kept empty for legacy callers).
    #[doc(hidden)]
    pub compressed_tokens: SequenceData,
    pub multi_modal_data: Option<Value>,
}

/// `GenerationState`.
#[derive(Clone, Debug)]
pub struct GenerationState {
    pub params: SamplingParams,
    pub sampling: SamplingScalars,
    pub stopping: StoppingCriteria,
    pub prompt_logprobs: Option<Vec<f64>>,
}

/// `KvCacheState`.
#[derive(Clone, Debug, Default)]
pub struct KvCacheState {
    pub block_size: usize,
    pub previous_num_tokens: usize,
    pub num_tokens: usize,
    pub hit_tokens: usize,
    pub block_table: Vec<usize>,
    pub state_id: i64,
    pub last_copy_state_token_idx: usize,
}

impl KvCacheState {
    pub fn set_num_tokens(&mut self, value: usize) {
        self.num_tokens = value;
        self.previous_num_tokens = value;
    }
    pub fn advance_optimistically(&mut self, token_count: usize) {
        self.previous_num_tokens = self.num_tokens;
        self.num_tokens += token_count;
    }
    pub fn commit_processed_tokens(&mut self, token_count: usize) {
        self.num_tokens = self.previous_num_tokens + token_count;
    }
    pub fn reset_for_recompute(&mut self) {
        self.previous_num_tokens = 0;
        self.num_tokens = 0;
    }
}

/// `StructuredOutputState`. status: 0 not started, 1 just started, 2 started, -1 aborted.
#[derive(Clone, Default)]
pub struct StructuredOutputState {
    pub status: i32,
    pub matcher: Option<Arc<Mutex<XGrammarMatcher>>>,
}

/// `SequenceScheduleState`.
#[derive(Clone, Debug)]
pub struct SequenceScheduleState {
    pub status: SequenceStatus,
    pub schedulable: bool,
    pub branch_id: String,
    pub chunked_rest_len: usize,
    pub chunk_checkpoints: std::collections::VecDeque<usize>,
    pub total_inflight_tokens: usize,
    pub last_inflight_tokens: usize,
}

impl Default for SequenceScheduleState {
    fn default() -> Self {
        SequenceScheduleState {
            status: SequenceStatus::Waiting,
            schedulable: false,
            branch_id: "default".to_string(),
            chunked_rest_len: 0,
            chunk_checkpoints: std::collections::VecDeque::new(),
            total_inflight_tokens: 0,
            last_inflight_tokens: 0,
        }
    }
}

impl SequenceScheduleState {
    pub fn start_inflight_step(&mut self, token_count: usize) {
        self.total_inflight_tokens += token_count;
        self.last_inflight_tokens = token_count;
    }
    pub fn finish_inflight_step(&mut self) {
        if self.total_inflight_tokens == self.last_inflight_tokens {
            self.total_inflight_tokens = 0;
            self.last_inflight_tokens = 0;
        } else {
            self.total_inflight_tokens = self.last_inflight_tokens;
        }
    }
    pub fn reset_for_recompute(&mut self) {
        self.total_inflight_tokens = 0;
        self.last_inflight_tokens = 0;
    }
}

/// `Sequence`.
#[derive(Clone)]
pub struct Sequence {
    pub request: SequenceRequest,
    pub input: SequenceInput,
    pub generation: GenerationState,
    pub cache: KvCacheState,
    pub mtp: MtpState,
    pub structured_output: StructuredOutputState,
    pub schedule: SequenceScheduleState,
}

impl Sequence {
    /// Construct. `mtp.last_output_token` = last prompt token or -1.
    pub fn new(
        request: SequenceRequest,
        input: SequenceInput,
        params: SamplingParams,
        cache: KvCacheState,
        mtp: MtpState,
        structured_output: StructuredOutputState,
        schedule: SequenceScheduleState,
    ) -> Sequence {
        let sampling = params.sampling_scalars();
        let stopping = StoppingCriteria {
            max_tokens: params.max_tokens,
            min_tokens: params.min_tokens,
            ignore_eos: params.ignore_eos,
        };
        let last_output_token = input.tokens.token_ids.last().copied().unwrap_or(-1);
        let mut mtp = mtp;
        mtp.last_output_token = last_output_token;
        Sequence {
            request,
            input,
            generation: GenerationState {
                params,
                sampling,
                stopping,
                prompt_logprobs: None,
            },
            cache,
            mtp,
            structured_output,
            schedule,
        }
    }

    pub fn reserve_output_tokens(&mut self) {
        let extra = self.generation.stopping.max_tokens.max(0) as usize;
        self.input
            .tokens
            .token_ids
            .reserve(self.input.tokens.token_ids.len() + extra);
    }

    pub fn get_num_blocks(&self) -> usize {
        // prefill: get_len()
        // decode: cache.num_tokens + 1 + schedule.total_inflight_tokens
        let base = self
            .get_len()
            .max(self.cache.num_tokens + 1 + self.schedule.total_inflight_tokens);
        let block_size = self.cache.block_size.max(1);
        (base + self.get_nextn_len() + block_size - 1) / block_size
    }

    pub fn append_token_id(&mut self, token_id: i32) {
        self.input.tokens.append_token_id(token_id);
    }
    pub fn get_nextn_len(&self) -> usize {
        self.mtp.draft_tokens.len()
    }
    pub fn get_len(&self) -> usize {
        self.input.tokens.get_len()
    }
    pub fn get_prompt_len(&self) -> usize {
        self.input.tokens.get_prompt_len()
    }
    pub fn get_output_len(&self) -> usize {
        self.input.tokens.get_output_len()
    }
    pub fn get_output_token_ids(&self) -> &[i32] {
        self.input.tokens.get_output_token_ids()
    }
    pub fn get_last_token_id(&self) -> i32 {
        self.input.tokens.get_last_token_id()
    }
    pub fn get_token_ids(&self) -> &Vec<i32> {
        self.input.tokens.get_token_ids()
    }
    pub fn is_finished(&self) -> bool {
        is_finished(self.schedule.status)
    }

    pub fn reset_for_recompute(&mut self) {
        self.cache.reset_for_recompute();
        self.schedule.reset_for_recompute();
        self.mtp.reset_for_recompute();
        // Scores accumulated from a partial prefill are stale once the
        // sequence recomputes from scratch.
        self.generation.prompt_logprobs = None;
    }
}

/// `SequenceMetadata`. Owns cloned data (CPU port).
#[derive(Clone)]
pub struct SequenceMetadata {
    pub request_id: String,
    pub seq_id: i64,
    pub is_placeholder: bool,
    pub seq_data: SequenceData,
    pub compressed_seq_data: SequenceData,
    pub prompt_tokens: Option<Vec<i32>>,
    pub block_table: Vec<usize>,
    pub multi_modal_data: Option<Value>,
    pub sampling_params: SamplingParams,
    pub sampling: SamplingScalars,
    pub is_prompt: bool,
    pub seqlen_q: usize,
    pub seqlen_k: usize,
    pub golden_token: Option<Vec<i64>>,
    pub swa_valid_start: usize,
    pub state_id: i64,
    pub last_output_token: i32,
    pub mtp_info_read_slot: usize,
    pub mtp_info_write_slot: usize,
    pub mtp_accepted_tokens: Vec<i32>,
    pub mtp_draft_tokens: Vec<i32>,
    pub so_status: i32,
    pub so_matcher: Option<Arc<Mutex<XGrammarMatcher>>>,
    pub prompt_logprobs: Option<Vec<f64>>,
}

impl SequenceMetadata {
    /// `is_last_prompt_chunk`.
    pub fn is_last_prompt_chunk(&self) -> bool {
        self.is_prompt && self.seqlen_k >= self.seq_data.get_len()
    }

    /// Absolute position of the first query token in this chunk.
    ///
    /// `seqlen_k` is the absolute end (exclusive) of this chunk, so the
    /// chunk starts `seqlen_q` positions before it. Saturating keeps a
    /// degenerate `seqlen_k < seqlen_q` metadata from underflowing.
    pub fn chunk_start(&self) -> usize {
        self.seqlen_k.saturating_sub(self.seqlen_q)
    }

    /// Absolute end (exclusive) of this chunk capped to the prompt.
    ///
    /// Query positions at or after the prompt length are generated tokens
    /// (e.g. a decode-preempted sequence recomputing its full token list),
    /// and prompt scores must never cover them.
    pub fn prompt_chunk_end(&self) -> usize {
        self.seqlen_k.min(self.seq_data.get_prompt_len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(prompt: Vec<i32>) -> Sequence {
        Sequence::new(
            SequenceRequest {
                seq_id: 1,
                request_id: "r".into(),
                user_id: String::new(),
                arrival_time: 0.0,
            },
            SequenceInput {
                tokens: SequenceData::new(prompt),
                ..Default::default()
            },
            SamplingParams::new(),
            KvCacheState {
                block_size: 4,
                ..Default::default()
            },
            MtpState::default(),
            StructuredOutputState::default(),
            SequenceScheduleState::default(),
        )
    }

    fn metadata(
        prompt: Vec<i32>,
        generated: Vec<i32>,
        seqlen_q: usize,
        seqlen_k: usize,
    ) -> SequenceMetadata {
        let mut seq_data = SequenceData::new(prompt);
        for token in generated {
            seq_data.append_token_id(token);
        }
        let params = SamplingParams::new();
        SequenceMetadata {
            request_id: "r".into(),
            seq_id: 1,
            is_placeholder: false,
            seq_data,
            compressed_seq_data: SequenceData::default(),
            prompt_tokens: None,
            block_table: Vec::new(),
            multi_modal_data: None,
            sampling: params.sampling_scalars(),
            sampling_params: params,
            is_prompt: true,
            seqlen_q,
            seqlen_k,
            golden_token: None,
            swa_valid_start: 0,
            state_id: 0,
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
    fn metadata_chunk_bounds_cap_generated_tokens() {
        // Ordinary second prefill chunk: prompt positions 4..8.
        let m = metadata((10..20).collect(), Vec::new(), 4, 8);
        assert_eq!(m.chunk_start(), 4);
        assert_eq!(m.prompt_chunk_end(), 8);

        // Decode-preemption recompute of the full token list: prompt is 5
        // tokens followed by 3 generated tokens, all recomputed in one chunk.
        let m = metadata(vec![10, 11, 12, 13, 14], vec![20, 21, 22], 8, 8);
        assert_eq!(m.chunk_start(), 0);
        assert_eq!(m.prompt_chunk_end(), 5);

        // Recompute chunk lying entirely past the prompt scores nothing.
        let m = metadata(vec![10, 11, 12, 13, 14], vec![20, 21, 22], 3, 8);
        assert_eq!(m.chunk_start(), 5);
        assert_eq!(m.prompt_chunk_end(), 5);

        // Degenerate metadata saturates instead of underflowing.
        let m = metadata(vec![10, 11], Vec::new(), 4, 2);
        assert_eq!(m.chunk_start(), 0);
        assert_eq!(m.prompt_chunk_end(), 2);
    }

    #[test]
    fn finished_ordering() {
        assert!(!is_finished(SequenceStatus::Running));
        assert!(is_finished(SequenceStatus::FinishedStopped));
        assert!(SequenceStatus::FinishedVeFailed > SequenceStatus::FinishedStopped);
        assert_eq!(
            get_finished_reason(SequenceStatus::FinishedPreempted),
            "insufficient_system_resource"
        );
    }

    #[test]
    fn sequence_data_arithmetic() {
        let mut d = SequenceData::new(vec![1, 2, 3]);
        assert_eq!(d.get_len(), 3);
        assert_eq!(d.get_prompt_len(), 3);
        assert_eq!(d.get_output_len(), 0);
        d.append_token_id(4);
        assert_eq!(d.get_output_len(), 1);
        assert_eq!(d.get_last_token_id(), 4);
    }

    #[test]
    fn num_blocks_and_inflight() {
        let mut s = seq(vec![1, 2, 3, 4, 5]);
        s.cache.block_size = 4;
        // Prefill: base = max(get_len=5, cache.num_tokens=0 + 1 + inflight=0) = 5 -> 2 blocks
        assert_eq!(s.get_num_blocks(), 2);
        s.schedule.total_inflight_tokens = 3;
        // Prefill with inflight chunk: base = max(5, 0 + 1 + 3) = 5 -> 2 blocks
        assert_eq!(s.get_num_blocks(), 2);
        s.mtp.draft_tokens = vec![9];
        // Prefill with inflight=3 and nextn=1: (5 + 1 + 3) / 4 = 2 blocks
        assert_eq!(s.get_num_blocks(), 2);

        // Decode: cache.num_tokens = 5, inflight = 3 -> base = max(5, 5 + 1 + 3) = 9
        s.cache.num_tokens = 5;
        s.mtp.draft_tokens.clear();
        assert_eq!(s.get_num_blocks(), 3); // (9 + 0 + 3) / 4 = 3
        s.mtp.draft_tokens = vec![9, 10, 11];
        assert_eq!(s.get_num_blocks(), 3); // (9 + 3 + 3) / 4 = 3
        s.mtp.draft_tokens = vec![9, 10, 11, 12];
        assert_eq!(s.get_num_blocks(), 4); // (9 + 4 + 3) / 4 = 4
    }

    #[test]
    fn golden_tokens() {
        let mut m = MtpState {
            golden_tokens: Some(vec![10, 11, 12]),
            ..Default::default()
        };
        assert_eq!(m.next_golden_tokens(1, 1), Some(vec![11, 12, -1]));
        assert_eq!(m.next_golden_tokens(5, 1), None);
        m.golden_tokens = None;
        assert_eq!(m.next_golden_tokens(0, 1), None);
    }
}
