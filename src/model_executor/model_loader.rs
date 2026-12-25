//! Ported from Python: `dragha_engine/model_executor/model_loader.py`.
//!
//! Responsibilities kept 1:1 with the Python module:
//! - architecture lookup (`ModelRegistry`) and `get_model`;
//! - `auto` / `dummy` load formats (`skip_load`);
//! - MoE redundancy padding (`_configure_moe_redundancy`,
//!   `finalize_model_config`, `resolve_num_extra_experts`);
//! - `build_model_on_meta`.
//!
//! FIXME(model): there is no checkpoint reader, no `torch.nn.Module` and no
//! device placement in this crate. `get_model` therefore returns a
//! [`ModelBackend`] implementation; the shipped CPU backend
//! ([`CpuReferenceModel`]) produces deterministic pseudo-random logits so the
//! engine/worker book-keeping can be exercised end-to-end. Weight loading is a
//! documented gap, not a claim of model parity.
//!
//! FIXME(tokenizer): `dragha_engine.hugging_face.get_hf_tokenizer` has no Rust
//! equivalent; [`ByteTokenizer`] is a byte-level stand-in.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use serde_json::{json, Value};

use crate::attrdict::AttrDict;
use crate::engine::arg_utils::ModelConfig;
use crate::environ::Envs;
use crate::model_executor::model_metadata_utils::ModelMetadata;
use crate::model_executor::model_output::CausalLMForwardOutput;
use crate::worker::cache_engine::GPUCacheInterface;

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// Tokenizer surface used by the engine/entrypoint.
pub trait Tokenizer: Send {
    fn encode(&self, text: &str) -> Vec<i32>;
    fn decode(&self, token_ids: &[i32]) -> String;
    fn eos_token_id(&self) -> i32;
    fn vocab_size(&self) -> usize;
}

/// Byte-level tokenizer: token id `i` in `[0, 256)` is byte `i`.
#[derive(Clone, Debug)]
pub struct ByteTokenizer {
    pub eos_token_id: i32,
    pub vocab_size: usize,
}

impl Default for ByteTokenizer {
    fn default() -> Self {
        Self {
            eos_token_id: 2,
            vocab_size: 256,
        }
    }
}

impl ByteTokenizer {
    pub fn new(eos_token_id: i32, vocab_size: usize) -> Self {
        Self {
            eos_token_id,
            vocab_size,
        }
    }
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<i32> {
        text.bytes().map(|b| b as i32).collect()
    }

    fn decode(&self, token_ids: &[i32]) -> String {
        let bytes: Vec<u8> = token_ids
            .iter()
            .filter_map(|&t| u8::try_from(t).ok())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn eos_token_id(&self) -> i32 {
        self.eos_token_id
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

/// Adapter from the full `hugging_face::tokenizer::HfTokenizer` to the
/// engine-facing `Tokenizer` trait (`i32` ids, no special-token flag).
#[derive(Clone, Debug)]
pub struct HfTokenizerAdapter {
    inner: crate::hugging_face::tokenizer::BasicTokenizer,
}

impl HfTokenizerAdapter {
    pub fn new(inner: crate::hugging_face::tokenizer::BasicTokenizer) -> Self {
        Self { inner }
    }

    pub fn into_inner(self) -> crate::hugging_face::tokenizer::BasicTokenizer {
        self.inner
    }
}

impl Tokenizer for HfTokenizerAdapter {
    fn encode(&self, text: &str) -> Vec<i32> {
        use crate::hugging_face::tokenizer::HfTokenizer;
        self.inner
            .encode(text, true)
            .into_iter()
            .map(|id| id as i32)
            .collect()
    }

    fn decode(&self, token_ids: &[i32]) -> String {
        use crate::hugging_face::tokenizer::HfTokenizer;
        let ids: Vec<i64> = token_ids.iter().map(|&id| id as i64).collect();
        self.inner.decode(&ids)
    }

    fn eos_token_id(&self) -> i32 {
        use crate::hugging_face::tokenizer::HfTokenizer;
        self.inner.eos_token_id().unwrap_or(2) as i32
    }

    fn vocab_size(&self) -> usize {
        use crate::hugging_face::tokenizer::HfTokenizer;
        self.inner.len()
    }
}

/// `get_hf_tokenizer`: load the Qwen4 Tiktoken tokenizer from `tiktoken.model` +
/// `tokenizer_config.json` when the path exists, falling back to the byte-level
/// stand-in otherwise (e.g. `load_format="dummy"` with no tokenizer files).
pub fn get_hf_tokenizer(
    tokenizer: &str,
    trust_remote_code: bool,
    _tokenizer_revision: Option<&str>,
    _revision: Option<&str>,
) -> Box<dyn Tokenizer> {
    let path = std::path::Path::new(tokenizer);
    if path.join("tiktoken.model").is_file() && path.join("tokenizer_config.json").is_file() {
        match crate::hugging_face::tokenizer::get_hf_tokenizer(
            path,
            &crate::hugging_face::tokenizer::TokenizerOptions {
                trust_remote_code,
                tokenizer_revision: _tokenizer_revision.map(str::to_string),
            },
        ) {
            Ok(tok) => {
                // `get_hf_tokenizer` returns a trait object; recover the
                // concrete BasicTokenizer through the info it exposes by
                // rebuilding from the same files (no downcast needed).
                let info = tok.info().clone();
                return Box::new(HfTokenizerAdapter::new(
                    crate::hugging_face::tokenizer::BasicTokenizer::new(info),
                ));
            }
            Err(e) => {
                crate::logger::init_logger("dragha_engine.model_loader").warning(
                    file!(),
                    line!(),
                    &format!("HF tokenizer load failed: {e}; using byte fallback"),
                );
            }
        }
    }
    Box::new(ByteTokenizer::default())
}

// ---------------------------------------------------------------------------
// ModelBackend
// ---------------------------------------------------------------------------

/// Execution telemetry exported by device-resident backends (`DeviceBackendBridge`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceExecutionCounts {
    pub forward_calls: u64,
    pub engram_calls: u64,
    pub logits_calls: u64,
    pub greedy_sample_calls: u64,
}

/// Result of a DFlash 2 block speculative draft + multi-token target verify step.
#[derive(Clone, Debug, Default)]
pub struct DFlash2VerifyResult {
    /// Per-sequence accepted draft token IDs (`0..block_size - 1`).
    pub accepted_drafts: Vec<Vec<i32>>,
    /// Per-sequence bonus / correction token ID (or final clamped token).
    pub bonus_tokens: Vec<i32>,
    /// Draft block size (`8` for Qwen4-35B-A3B-Dflash2).
    pub block_size: usize,
}

/// Result of a native Qwen4 MTP speculative draft + multi-token target verify step.
#[derive(Clone, Debug, Default)]
pub struct MtpVerifyResult {
    /// Per-sequence accepted draft token IDs (`0..=spec_steps`).
    pub accepted_drafts: Vec<Vec<i32>>,
    /// Per-sequence bonus / correction token ID (or final clamped token).
    pub bonus_tokens: Vec<i32>,
    /// Configured number of speculative draft steps (`K`, e.g. `2`).
    pub spec_steps: usize,
}

/// Forward-execution backend. GPU backends implement this on top of CUDA
/// graphs / DeepGEMM kernels (`FIXME(gpu)`); the CPU reference backend below is
/// what the tests run.
pub trait ModelBackend {
    /// Stable backend identifier (useful for registry/telemetry assertions).
    fn backend_name(&self) -> &'static str {
        "unknown"
    }

    /// Model-layer metadata (attention layout, vocab size, ...).
    fn metadata(&self) -> &ModelMetadata;

    /// The model config this backend was built from.
    fn cfg(&self) -> &AttrDict;

    fn vocab_size(&self) -> usize {
        self.metadata().vocab_size.max(0) as usize
    }

    /// `model(kv_caches=..., input_metadata=...)`: run the main model forward.
    fn forward(
        &mut self,
        kv_caches: &GPUCacheInterface,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> CausalLMForwardOutput;

    fn try_forward(
        &mut self,
        kv_caches: &GPUCacheInterface,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> Result<CausalLMForwardOutput, String> {
        Ok(self.forward(kv_caches, input_metadata))
    }

    /// Serving-optimized forward pass. Backends that retain device-resident
    /// or cached hidden states for `try_sample_greedy`, `try_logits_selected`,
    /// and `try_logits` may return an empty host `hidden_states` buffer here.
    fn try_forward_for_serving(
        &mut self,
        kv_caches: &GPUCacheInterface,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> Result<CausalLMForwardOutput, String> {
        self.try_forward(kv_caches, input_metadata)
    }

    /// lm_head: `[num_tokens, hidden_size]` -> `[num_tokens, vocab_size]`.
    fn logits(&self, hidden_states: &[f32], num_tokens: usize) -> Vec<f32>;

    /// Fallible `lm_head` projection returning any backend error instead of
    /// silently producing zeros.
    fn try_logits(&self, hidden_states: &[f32], num_tokens: usize) -> Result<Vec<f32>, String> {
        Ok(self.logits(hidden_states, num_tokens))
    }

    /// Gather `selected_rows` from `hidden_states` (`[total_q, hidden_size]`)
    /// and project only those rows through `lm_head`.
    fn try_logits_selected(
        &self,
        hidden_states: &[f32],
        total_q: usize,
        selected_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if selected_rows.is_empty() {
            return Ok(Vec::new());
        }
        if selected_rows.len() == total_q
            && selected_rows.iter().enumerate().all(|(i, &r)| r == i)
        {
            return self.try_logits(hidden_states, total_q);
        }
        let meta_h = self.metadata().n_embed.max(0) as usize;
        let h = if meta_h > 0 {
            meta_h
        } else if total_q > 0 && hidden_states.len() % total_q == 0 {
            hidden_states.len() / total_q
        } else {
            return Err("try_logits_selected: cannot infer hidden_size".to_string());
        };
        if hidden_states.len() < total_q * h {
            return Err(format!(
                "try_logits_selected: expected at least {} hidden floats, got {}",
                total_q * h,
                hidden_states.len()
            ));
        }
        let mut selected_hidden = Vec::with_capacity(selected_rows.len() * h);
        for &row in selected_rows {
            if row >= total_q {
                return Err(format!(
                    "try_logits_selected: selected row {row} out of bounds for total_q={total_q}"
                ));
            }
            selected_hidden.extend_from_slice(&hidden_states[row * h..(row + 1) * h]);
        }
        self.try_logits(&selected_hidden, selected_rows.len())
    }

    /// Optional device-resident greedy sampling fast path over `selected_rows`
    /// of the latest `total_q` hidden states. Backends that return `Ok(None)`
    /// fall back to [`ModelBackend::try_logits`] + host `Sampler`.
    fn try_sample_greedy(
        &self,
        _hidden_states: &[f32],
        _total_q: usize,
        _selected_rows: &[usize],
    ) -> Result<Option<Vec<i32>>, String> {
        Ok(None)
    }

    /// Optional device-resident exact top-k / top-p / temperature sampling
    /// fast path over `selected_rows` of the latest `total_q` hidden states.
    /// Avoids transferring `[num_rows, vocab_size]` FP32 logits to host and
    /// CPU full-vocab sorting. Returning `Ok(None)` falls back seamlessly to
    /// [`ModelBackend::try_logits_selected`] + host `Sampler`.
    #[allow(clippy::too_many_arguments)]
    fn try_sample_top_k_top_p(
        &self,
        _hidden_states: &[f32],
        _total_q: usize,
        _selected_rows: &[usize],
        _temperatures: &[f32],
        _top_ps: &[f32],
        _top_ks: &[i32],
        _suppress_eos_ids: &[i32],
        _uniforms: &[f32],
    ) -> Result<Option<Vec<i32>>, String> {
        Ok(None)
    }

    /// Optional device-resident exact top-k / top-p / temperature sampling fast
    /// path with ModelOpt A5 sparse `presence_penalty` / `frequency_penalty` /
    /// `repetition_penalty` applied on GPU before sampling. Returning `Ok(None)`
    /// falls back seamlessly to [`ModelBackend::try_logits_selected`] + host
    /// `Sampler`.
    #[allow(clippy::too_many_arguments)]
    fn try_sample_top_k_top_p_with_penalties(
        &self,
        hidden_states: &[f32],
        total_q: usize,
        selected_rows: &[usize],
        temperatures: &[f32],
        top_ps: &[f32],
        top_ks: &[i32],
        suppress_eos_ids: &[i32],
        uniforms: &[f32],
        penalties: Option<&crate::model_executor::layers::sampler::SparsePenaltyInputs>,
    ) -> Result<Option<Vec<i32>>, String> {
        if penalties.is_some() {
            Ok(None)
        } else {
            self.try_sample_top_k_top_p(
                hidden_states,
                total_q,
                selected_rows,
                temperatures,
                top_ps,
                top_ks,
                suppress_eos_ids,
                uniforms,
            )
        }
    }

    /// Execution counters when backed by a device-resident backend.
    fn device_execution_counts(&self) -> Option<DeviceExecutionCounts> {
        None
    }

    /// `model.allocate_output(max_batch_size)` for CUDA-graph buffers.
    fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput;

    /// `model.MTP_module.predict(...)`: MTP head draft tokens `[bs, nextn]`.
    /// The CPU reference backend has no MTP head, so the default is no drafts
    /// (FIXME(gpu): DFlash/MTP modules are not ported).
    fn predict_drafts(
        &mut self,
        _input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        _kv_caches: &GPUCacheInterface,
    ) -> crate::model_executor::model_output::MTPPredictInfo {
        crate::model_executor::model_output::MTPPredictInfo::default()
    }

    /// `model.MTP_module is not None`.
    fn has_mtp_module(&self) -> bool {
        false
    }

    /// Snapshot per-slot PLE 2-token history for hybrid prefix caching.
    fn snapshot_ple_history(&self, _state_id: i64) -> Option<Vec<i64>> {
        None
    }

    /// Restore per-slot PLE 2-token history for hybrid prefix caching.
    fn restore_ple_history(&mut self, _state_id: i64, _history: &[i64]) {}

    /// Raw handle of the backend main compute stream, used to order
    /// host<->device snapshot transfers against in-flight compute without
    /// device-wide synchronization. None (CPU/test backends) keeps the
    /// legacy default-stream ordering.
    fn compute_stream_raw(&self) -> Option<*mut std::ffi::c_void> {
        None
    }

    /// Host-drain any deferred prefill work (e.g. graphed prefill chunks on
    /// side streams) so device state is stable for host snapshot reads.
    fn sync_prefill_pending(&self) -> Result<(), String> {
        Ok(())
    }

    /// Whether a native DFlash 2 block speculative drafter is loaded and active.
    fn has_dflash2(&self) -> bool {
        false
    }

    /// Block size of the loaded DFlash 2 drafter (`0` when inactive).
    fn dflash2_block_size(&self) -> usize {
        0
    }

    /// Reset the DFlash 2 sliding-window KV ring metadata for `state_slot`
    /// (e.g. after hybrid prefix cache restore or state zero).
    fn dflash2_reset_slot(&mut self, _state_slot: usize) {}

    /// Snapshot the DFlash 2 KV ring for `state_slot` into host memory (for prefix caching).
    fn dflash2_snapshot_slot(
        &self,
        _state_slot: usize,
    ) -> Result<Option<crate::model_executor::models::qwen4::dflash2::DFlash2RingSnapshot>, String>
    {
        Ok(None)
    }

    /// Restore a previously snapshotted DFlash 2 KV ring into `state_slot`.
    fn dflash2_restore_slot(
        &mut self,
        _state_slot: usize,
        _snap: &crate::model_executor::models::qwen4::dflash2::DFlash2RingSnapshot,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Execute one DFlash 2 block draft + multi-token target verify + exact Pool B commit step.
    fn execute_dflash2_verify_step(
        &mut self,
        _kv_caches: &GPUCacheInterface,
        _seq_metadata_list: &[crate::engine::sequence::SequenceMetadata],
        _kv_block_size: usize,
        _eos_token_id: i32,
        _max_model_len: i32,
    ) -> Result<DFlash2VerifyResult, String> {
        Err("DFlash 2 speculative decoding is not supported by this backend".to_string())
    }

    /// Whether a native checkpoint-bundled Qwen4 MTP drafter (`mtp.layers.0.*`) is active.
    fn has_native_mtp(&self) -> bool {
        false
    }

    /// Configured speculative draft steps (`K`, e.g. `2`) for the native MTP drafter (`0` when inactive).
    fn native_mtp_spec_steps(&self) -> usize {
        0
    }

    /// Reset native MTP per-slot state (e.g. `slot_last_hidden` validity) for `state_slot`.
    fn native_mtp_reset_slot(&mut self, _state_slot: usize) {}

    /// Snapshot native MTP per-slot pre-final-mixer `multi_hidden` (`[8192]` BF16 = 16 KiB) for prefix caching.
    fn native_mtp_snapshot_slot(&self, _state_slot: usize) -> Result<Option<Vec<u8>>, String> {
        Ok(None)
    }

    /// Restore a previously snapshotted native MTP `multi_hidden` (`[8192]` BF16) into `state_slot`.
    fn native_mtp_restore_slot(
        &mut self,
        _state_slot: usize,
        _hidden_bytes: &[u8],
    ) -> Result<(), String> {
        Ok(())
    }

    /// Async GPU-to-GPU snapshot of native MTP `slot_last_hidden[state_slot]` into
    /// GPU prefix-cache snapshot slot `snap_slot` on `compute_stream` (no host sync).
    /// Returns `Ok(true)` when captured on-GPU, `Ok(false)` to fall back to host bytes.
    fn native_mtp_snapshot_slot_to_gpu(
        &mut self,
        _state_slot: usize,
        _snap_slot: usize,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Async GPU-to-GPU restore of native MTP `slot_last_hidden[state_slot]` from
    /// GPU prefix-cache snapshot slot `snap_slot` on `compute_stream` (no host sync).
    /// Returns `Ok(true)` when restored on-GPU, `Ok(false)` if unavailable.
    fn native_mtp_restore_slot_from_gpu(
        &mut self,
        _state_slot: usize,
        _snap_slot: usize,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Execute one native Qwen4 MTP-K draft + multi-token target verify + exact commit/rollback step.
    fn execute_native_mtp_step(
        &mut self,
        _kv_caches: &GPUCacheInterface,
        _seq_metadata_list: &[crate::engine::sequence::SequenceMetadata],
        _kv_block_size: usize,
        _eos_token_id: i32,
        _max_model_len: i32,
    ) -> Result<MtpVerifyResult, String> {
        Err("Native MTP speculative decoding is not supported by this backend".to_string())
    }

    /// Capture CUDA decode graphs into `runner` when supported by this backend.
    #[cfg(feature = "cuda")]
    #[allow(clippy::type_complexity)]
    fn try_capture_cuda_graphs(
        &mut self,
        _runner: &mut crate::worker::cuda_graph_runner::CudaGraphRunner,
        _kv_caches: &GPUCacheInterface,
        _max_num_blocks_per_seq: usize,
        _padding_seq: crate::engine::sequence::SequenceMetadata,
        _prepare_input: &mut dyn FnMut(
            &[crate::engine::sequence::SequenceMetadata],
        )
            -> crate::model_executor::model_metadata_utils::InputMetadata,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Replay a captured CUDA decode graph via `runner` when supported by this backend.
    #[cfg(feature = "cuda")]
    fn try_replay_cuda_graph(
        &mut self,
        _runner: &crate::worker::cuda_graph_runner::CudaGraphRunner,
        _bucket: usize,
        _mode: crate::worker::cuda_graph_runner::QsaGraphMode,
        _padded_md: &crate::model_executor::model_metadata_utils::InputMetadataV4,
        _graph_size: usize,
    ) -> Result<Option<CausalLMForwardOutput>, String> {
        Ok(None)
    }
}

/// Deterministic CPU reference backend.
///
/// Hidden states are derived from the query token ids with a splitmix64 hash;
/// the lm_head is a fixed pseudo-random projection. Greedy sampling therefore
/// selects a reproducible token, which the port's tests assert on.
#[derive(Clone, Debug)]
pub struct CpuReferenceModel {
    metadata: ModelMetadata,
    cfg: AttrDict,
    hidden_size: usize,
    vocab_size: usize,
    /// `[vocab_size, hidden_size]` lm_head weights.
    lm_head: Vec<f32>,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform in `[-1, 1)`.
fn hash_unit(x: u64) -> f32 {
    let v = splitmix64(x) >> 40; // 24 bits
    (v as f32 / (1u32 << 23) as f32) - 1.0
}

impl CpuReferenceModel {
    pub fn new(metadata: ModelMetadata, cfg: AttrDict) -> Self {
        let hidden_size = (metadata.n_embed.max(1)) as usize;
        let vocab_size = (metadata.vocab_size.max(1)) as usize;
        let mut lm_head = vec![0.0f32; vocab_size * hidden_size];
        let scale = 1.0 / (hidden_size as f32).sqrt();
        for j in 0..vocab_size {
            for d in 0..hidden_size {
                lm_head[j * hidden_size + d] =
                    hash_unit(0x5EED_0000 ^ ((j as u64) << 20) ^ d as u64) * scale;
            }
        }
        Self {
            metadata,
            cfg,
            hidden_size,
            vocab_size,
            lm_head,
        }
    }

    /// Deterministic embedding of `token` (one hidden row).
    pub fn embed(&self, token: i32) -> Vec<f32> {
        (0..self.hidden_size)
            .map(|d| hash_unit(0xE000_0000 ^ ((token as u32 as u64) << 20) ^ d as u64))
            .collect()
    }
}

impl ModelBackend for CpuReferenceModel {
    fn backend_name(&self) -> &'static str {
        "cpu-reference"
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn cfg(&self) -> &AttrDict {
        &self.cfg
    }

    fn forward(
        &mut self,
        _kv_caches: &GPUCacheInterface,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> CausalLMForwardOutput {
        // FIXME(gpu): no attention / MoE / KV write. The CPU reference only
        // produces a per-token hidden state so sampling can run.
        let mut hidden = Vec::with_capacity(input_metadata.total_q * self.hidden_size);
        for &token in &input_metadata.input_ids {
            hidden.extend_from_slice(&self.embed(token));
        }
        CausalLMForwardOutput::new(hidden, self.hidden_size)
    }

    fn logits(&self, hidden_states: &[f32], num_tokens: usize) -> Vec<f32> {
        let h = self.hidden_size;
        let required = num_tokens * h;
        assert!(
            hidden_states.len() >= required,
            "logits: hidden buffer too small"
        );
        let mut logits = vec![0.0f32; num_tokens * self.vocab_size];
        if num_tokens == 0 || self.vocab_size == 0 {
            return logits;
        }
        crate::perf::gemm::gemm_nt_into(
            &hidden_states[..required],
            &self.lm_head,
            &mut logits,
            None,
            num_tokens,
            h,
            self.vocab_size,
            crate::perf::gemm::Epilogue::default(),
            crate::perf::gemm::GemmConfig::default(),
        )
        .expect("CpuReferenceModel::logits: gemm_nt_into must accept validated shapes");
        logits
    }

    fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
        CausalLMForwardOutput::new(
            vec![0.0; max_batch_size * self.hidden_size],
            self.hidden_size,
        )
    }
}

// ---------------------------------------------------------------------------
// Qwen4CpuBackend (real checkpoint execution on CPU)
// ---------------------------------------------------------------------------

/// Real checkpoint-backed CPU execution backend wrapping [`Qwen4ForCausalLM`].
///
/// Retains per-`state_id` [`Qwen4Session`] states across prefill and decode
/// steps and caches the latest post-mixer hidden states so serving callers can
/// use [`ModelBackend::try_forward_for_serving`],
/// [`ModelBackend::try_logits_selected`], and [`ModelBackend::try_sample_greedy`]
/// without transferring `[total_q, hidden_size]` on every step.
pub struct Qwen4CpuBackend {
    model: crate::model_executor::models::qwen4::model::Qwen4ForCausalLM,
    metadata: ModelMetadata,
    cfg: AttrDict,
    sessions: HashMap<i64, crate::model_executor::models::qwen4::model::Qwen4Session>,
    last_hidden: Option<CausalLMForwardOutput>,
}

impl Qwen4CpuBackend {
    pub fn load(dir: &std::path::Path, cfg: &AttrDict) -> Result<Self, String> {
        let model = crate::model_executor::models::qwen4::model::Qwen4ForCausalLM::load(dir)?;
        let mut gpt = gpt_cfg(cfg);
        let mut metadata = match ModelMetadata::new(&gpt) {
            Ok(md) => md,
            Err(_) => {
                let cfg_path = dir.join("config.json");
                let hf_cfg = crate::hugging_face::model_config_loader::load_hf_model_config(&cfg_path)
                    .map_err(|e| format!("load Qwen4 ModelMetadata from {}: {e}", cfg_path.display()))?;
                gpt = gpt_cfg(&hf_cfg);
                ModelMetadata::new(&gpt)?
            }
        };
        metadata.n_embed = model.hidden_size() as i64;
        metadata.vocab_size = model.vocab_size() as i64;
        Ok(Self {
            model,
            metadata,
            cfg: gpt,
            sessions: HashMap::new(),
            last_hidden: None,
        })
    }

    pub fn model(&self) -> &crate::model_executor::models::qwen4::model::Qwen4ForCausalLM {
        &self.model
    }

    fn forward_hidden_impl(
        &mut self,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> Result<CausalLMForwardOutput, String> {
        use crate::model_executor::models::qwen4::model::Qwen4Session;

        let h = self.model.hidden_size();
        let total_q = input_metadata.total_q;
        let num_reqs = input_metadata.num_reqs;
        if num_reqs == 0 || total_q == 0 {
            return Ok(CausalLMForwardOutput::new(Vec::new(), h));
        }

        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(num_reqs);
        if input_metadata.query_start_loc.len() > num_reqs {
            for r in 0..num_reqs {
                let s = input_metadata.query_start_loc[r].max(0) as usize;
                let e = input_metadata.query_start_loc[r + 1].max(0) as usize;
                if e < s || e > input_metadata.input_ids.len() {
                    return Err(format!(
                        "Qwen4CpuBackend: invalid query_start_loc [{s}, {e}) for input_ids len {}",
                        input_metadata.input_ids.len()
                    ));
                }
                spans.push((s, e));
            }
        } else if input_metadata.seq_lens_q.len() >= num_reqs {
            let mut cursor = 0usize;
            for &q in &input_metadata.seq_lens_q[..num_reqs] {
                let next = cursor + q.max(0) as usize;
                if next > input_metadata.input_ids.len() {
                    return Err("Qwen4CpuBackend: seq_lens_q exceeds input_ids length".into());
                }
                spans.push((cursor, next));
                cursor = next;
            }
        } else if num_reqs == 1 && input_metadata.input_ids.len() >= total_q {
            spans.push((0, total_q));
        } else {
            return Err("Qwen4CpuBackend: missing request spans in InputMetadataV4".into());
        }

        let mut hidden = Vec::with_capacity(total_q * h);
        for (req_idx, &(start, end)) in spans.iter().enumerate() {
            let state_id = input_metadata.state_ids.get(req_idx).copied().unwrap_or(-1);
            let start_pos = input_metadata.positions.get(start).copied().unwrap_or(0);
            if state_id >= 0 {
                if input_metadata.is_prompt && start_pos == 0 {
                    self.sessions
                        .insert(state_id, Qwen4Session::new(&self.model));
                }
                let session = self
                    .sessions
                    .entry(state_id)
                    .or_insert_with(|| Qwen4Session::new(&self.model));
                for &tok in &input_metadata.input_ids[start..end] {
                    let (_, final_hidden) = session.decode_hidden(&self.model, tok as i64)?;
                    hidden.extend_from_slice(&final_hidden);
                }
            } else {
                let mut temp = Qwen4Session::new(&self.model);
                for &tok in &input_metadata.input_ids[start..end] {
                    let (_, final_hidden) = temp.decode_hidden(&self.model, tok as i64)?;
                    hidden.extend_from_slice(&final_hidden);
                }
            }
        }
        let target_len = total_q * h;
        if hidden.len() < target_len {
            hidden.resize(target_len, 0.0);
        }
        Ok(CausalLMForwardOutput::new(hidden, h))
    }

    fn resolve_hidden<'a>(
        &'a self,
        hidden_states: &'a [f32],
        needed_tokens: usize,
    ) -> Result<&'a [f32], String> {
        let h = self.model.hidden_size();
        let needed = needed_tokens
            .checked_mul(h)
            .ok_or_else(|| "Qwen4CpuBackend: hidden size overflow".to_string())?;
        if hidden_states.len() >= needed && !hidden_states.is_empty() {
            return Ok(hidden_states);
        }
        if hidden_states.is_empty() {
            if let Some(cached) = self.last_hidden.as_ref() {
                if cached.hidden_states.len() >= needed {
                    return Ok(&cached.hidden_states);
                }
            }
        }
        Err(format!(
            "Qwen4CpuBackend: expected at least {needed} hidden floats, got {}",
            hidden_states.len()
        ))
    }
}

impl ModelBackend for Qwen4CpuBackend {
    fn backend_name(&self) -> &'static str {
        "qwen4-cpu"
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn cfg(&self) -> &AttrDict {
        &self.cfg
    }

    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn forward(
        &mut self,
        kv_caches: &GPUCacheInterface,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> CausalLMForwardOutput {
        self.try_forward(kv_caches, input_metadata)
            .unwrap_or_else(|err| panic!("Qwen4CpuBackend::forward failed: {err}"))
    }

    fn try_forward(
        &mut self,
        _kv_caches: &GPUCacheInterface,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> Result<CausalLMForwardOutput, String> {
        let out = self.forward_hidden_impl(input_metadata)?;
        self.last_hidden = Some(out.clone());
        Ok(out)
    }

    fn try_forward_for_serving(
        &mut self,
        _kv_caches: &GPUCacheInterface,
        input_metadata: &crate::model_executor::model_metadata_utils::InputMetadataV4,
    ) -> Result<CausalLMForwardOutput, String> {
        let out = self.forward_hidden_impl(input_metadata)?;
        let h = out.hidden_size;
        self.last_hidden = Some(out);
        Ok(CausalLMForwardOutput::new(Vec::new(), h))
    }

    fn logits(&self, hidden_states: &[f32], num_tokens: usize) -> Vec<f32> {
        self.try_logits(hidden_states, num_tokens)
            .unwrap_or_else(|err| panic!("Qwen4CpuBackend::logits failed: {err}"))
    }

    fn try_logits(&self, hidden_states: &[f32], num_tokens: usize) -> Result<Vec<f32>, String> {
        if num_tokens == 0 {
            return Ok(Vec::new());
        }
        let buf = self.resolve_hidden(hidden_states, num_tokens)?;
        self.model.logits_from_hidden(buf, num_tokens)
    }

    fn try_logits_selected(
        &self,
        hidden_states: &[f32],
        total_q: usize,
        selected_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if selected_rows.is_empty() {
            return Ok(Vec::new());
        }
        let buf = self.resolve_hidden(hidden_states, total_q)?;
        self.model
            .logits_selected_from_hidden(buf, total_q, selected_rows)
    }

    fn try_sample_greedy(
        &self,
        hidden_states: &[f32],
        total_q: usize,
        selected_rows: &[usize],
    ) -> Result<Option<Vec<i32>>, String> {
        if selected_rows.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let buf = self.resolve_hidden(hidden_states, total_q)?;
        self.model
            .sample_greedy_from_hidden(buf, total_q, selected_rows)
            .map(Some)
    }

    fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
        CausalLMForwardOutput::new(
            vec![0.0; max_batch_size * self.model.hidden_size()],
            self.model.hidden_size(),
        )
    }
}

// ---------------------------------------------------------------------------
// ModelRegistry
// ---------------------------------------------------------------------------

/// `ModelRegistry.load_model_cls` factory signature.
pub type ModelFactory = fn(&ModelConfig, &AttrDict, bool) -> Box<dyn ModelBackend>;

/// Load real [`Qwen4ForCausalLM`] whenever Qwen4 checkpoint files are present
/// and `skip_load` is false; otherwise fall back to [`CpuReferenceModel`] only
/// for weightless synthetic unit tests. Real Qwen4 checkpoints never fall back.
pub fn try_build_qwen4(
    model_config: &ModelConfig,
    cfg: &AttrDict,
    skip_load: bool,
) -> Result<Box<dyn ModelBackend>, String> {
    let dir = std::path::Path::new(&model_config.model);
    if !skip_load && crate::model_executor::models::qwen4::cuda_backend::has_qwen4_checkpoint_files(dir)
    {
        return Ok(Box::new(Qwen4CpuBackend::load(dir, cfg)?));
    }
    Ok(build_cpu_reference(model_config, cfg, true))
}

pub fn build_qwen4(
    model_config: &ModelConfig,
    cfg: &AttrDict,
    skip_load: bool,
) -> Box<dyn ModelBackend> {
    try_build_qwen4(model_config, cfg, skip_load)
        .unwrap_or_else(|err| panic!("failed to load Qwen4 checkpoint: {err}"))
}

fn registry() -> &'static Mutex<HashMap<String, ModelFactory>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, ModelFactory>>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut map: HashMap<String, ModelFactory> = HashMap::new();
        map.insert("CpuReferenceForCausalLM".to_string(), build_cpu_reference);
        map.insert("Qwen4MoeForConditionalGeneration".to_string(), build_qwen4);
        map.insert("Qwen4MoeForCausalLM".to_string(), build_qwen4);
        Mutex::new(map)
    })
}

/// `ModelRegistry`.
pub struct ModelRegistry;

impl ModelRegistry {
    /// `register_model` (test/back-end extension point).
    pub fn register(arch: &str, factory: ModelFactory) {
        registry().lock().unwrap().insert(arch.to_string(), factory);
    }

    /// `load_model_cls`.
    pub fn load_model_cls(arch: &str) -> Option<ModelFactory> {
        registry().lock().unwrap().get(arch).copied()
    }

    /// `get_supported_archs`.
    pub fn get_supported_archs() -> Vec<String> {
        let mut archs: Vec<String> = registry().lock().unwrap().keys().cloned().collect();
        archs.sort();
        archs
    }
}

pub fn build_cpu_reference(
    _model_config: &ModelConfig,
    cfg: &AttrDict,
    _skip_load: bool,
) -> Box<dyn ModelBackend> {
    // FIXME(model): `skip_load=false` would read safetensors weights; both
    // formats produce the CPU reference model here (`dummy` = `auto`).
    let gpt = gpt_cfg(cfg);
    let metadata = ModelMetadata::new(&gpt).unwrap_or_else(|err| {
        panic!("CpuReferenceForCausalLM requires a valid V4 config: {err}");
    });
    Box::new(CpuReferenceModel::new(metadata, gpt))
}

/// `model_cfg.gpt` (the runtime reads `full_cfg.gpt`).
pub fn gpt_cfg(cfg: &AttrDict) -> AttrDict {
    match cfg.get("gpt") {
        Some(v) => AttrDict::from_value(v.clone()),
        None => cfg.clone(),
    }
}

/// `_get_model_architecture`.
///
/// `load_hf_model_config` writes the HF architecture at the **root** of the
/// model config, so the declared architecture is read from either scope before
/// falling back to the CPU reference backend.
pub fn _get_model_architecture(
    model_config: &ModelConfig,
    cfg: &AttrDict,
) -> Result<String, String> {
    let arch = declared_architecture(cfg).unwrap_or_else(|| "CpuReferenceForCausalLM".to_string());
    if ModelRegistry::load_model_cls(&arch).is_none() {
        return Err(format!(
            "Model architecture {arch} is not supported for now. Supported architectures: {:?}",
            ModelRegistry::get_supported_archs()
        ));
    }
    let _ = model_config;
    Ok(arch)
}

fn declared_architecture(cfg: &AttrDict) -> Option<String> {
    let gpt = gpt_cfg(cfg);
    for scope in [cfg, &gpt] {
        if let Some(arch) = scope
            .get_str("architecture")
            .or_else(|| scope.get_array("architectures")?.first()?.as_str())
        {
            return Some(arch.to_string());
        }
    }
    None
}

/// `checkpoint_load_watchdog`. FIXME(model): no checkpoint loading; the scope is
/// a no-op.
pub fn checkpoint_load_watchdog<T>(_timeout_secs: u64, f: impl FnOnce() -> T) -> T {
    f()
}

/// `_set_default_torch_dtype`. FIXME(gpu): no global torch dtype.
pub fn _set_default_torch_dtype<T>(_dtype: &str, f: impl FnOnce() -> T) -> T {
    f()
}

/// `get_model`.
///
/// `load_format="cuda"` is routed to the native CUDA checkpoint backend. It
/// fails closed (no host fallback) whenever the device, the vendor shims, or the
/// checkpoint are unusable, and names the specific cause.
pub fn get_model(
    model_config: &ModelConfig,
    cfg: &AttrDict,
    skip_load: bool,
) -> Result<Box<dyn ModelBackend>, String> {
    get_model_with_parallel(model_config, cfg, None, skip_load)
}

/// [`get_model`] with explicit [`crate::engine::arg_utils::ParallelConfig`]
/// propagated into the device topology guard.
pub fn get_model_with_parallel(
    model_config: &ModelConfig,
    cfg: &AttrDict,
    parallel_config: Option<&crate::engine::arg_utils::ParallelConfig>,
    skip_load: bool,
) -> Result<Box<dyn ModelBackend>, String> {
    if let Some(mesh_plan) = crate::device::multi_gpu_executor::take_active_mesh_plan() {
        if mesh_plan.is_multi_rank() && !skip_load {
            let arch = declared_architecture(cfg)
                .ok_or("DRAGHAENGINE_MULTI_GPU requires a declared checkpoint architecture")?;
            if is_device_arch(&arch) {
                let backend = crate::device::multi_gpu_executor::DistributedQwen4Backend::load(
                    &model_config.model,
                    mesh_plan,
                    cfg.clone(),
                )?;
                return Ok(Box::new(backend));
            }
        }
    }
    if model_config.load_format == "cuda" {
        if skip_load {
            return Err("load_format=cuda requires loading a real checkpoint".into());
        }
        let arch = declared_architecture(cfg)
            .ok_or("load_format=cuda requires a declared checkpoint architecture")?;
        if !is_device_arch(&arch) {
            return Err(format!(
                "load_format=cuda: no native CUDA checkpoint execution backend is registered for {arch}"
            ));
        }
        // Native device execution is only compiled in with the `cuda` feature;
        // the CPU graph stays the loadable default otherwise.
        #[cfg(feature = "cuda")]
        {
            let mut gpt = gpt_cfg(cfg);
            if model_config.runtime_max_model_len > 0
                && gpt.get_i64("runtime_max_model_len").is_none()
            {
                gpt.set(
                    "runtime_max_model_len",
                    serde_json::json!(model_config.runtime_max_model_len),
                );
            }
            let trunc_mode = match crate::environ::Envs::dragha_engine_yoco_prefill_truncation_mode() {
                crate::environ::YocoPrefillTruncationMode::Mask => Some("mask"),
                crate::environ::YocoPrefillTruncationMode::Compact => Some("compact"),
                crate::environ::YocoPrefillTruncationMode::Off => None,
            };
            if let Some(mode) = trunc_mode {
                gpt.set("yoco_prefill_truncation_mode", serde_json::json!(mode));
            }
            if let Some(pc) = parallel_config {
                if pc.context_parallel_size > 1 {
                    gpt.set("cp_size", serde_json::json!(pc.context_parallel_size));
                }
                if pc.expert_parallel_size > 1 {
                    gpt.set(
                        "expert_parallel_size",
                        serde_json::json!(pc.expert_parallel_size),
                    );
                }
                if pc.engram_parallel_size > 1 {
                    gpt.set(
                        "engram_parallel_size",
                        serde_json::json!(pc.engram_parallel_size),
                    );
                }
            }
            let backend = crate::model_executor::models::qwen4::cuda_backend::Qwen4CudaBackend::new(
                model_config,
                &gpt,
                parallel_config,
            )
            .map_err(|unavailable| unavailable.message())?;
            return Ok(Box::new(backend));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = parallel_config;
            return Err(
                "load_format=cuda: no CUDA device backend; rebuild with --features cuda".into(),
            );
        }
    }
    let _ = parallel_config;
    let arch = _get_model_architecture(model_config, cfg)?;
    let factory = ModelRegistry::load_model_cls(&arch).expect("checked above");
    if is_device_arch(&arch)
        && factory as *const () as usize == build_qwen4 as *const () as usize
    {
        return _set_default_torch_dtype(&format!("{:?}", model_config.model), || {
            try_build_qwen4(model_config, cfg, skip_load)
        });
    }
    let model = _set_default_torch_dtype(&format!("{:?}", model_config.model), || {
        factory(model_config, cfg, skip_load)
    });
    // Python asserts every parameter is on CUDA; the CPU port has no parameters.
    Ok(model)
}

/// Architectures with a native CUDA checkpoint backend.
fn is_device_arch(arch: &str) -> bool {
    matches!(
        arch,
        "Qwen4MoeForConditionalGeneration" | "Qwen4MoeForCausalLM"
    )
}

#[cfg(test)]
#[test]
fn cuda_checkpoint_load_routes_to_the_device_backend_and_fails_closed() {
    let model_config = ModelConfig::new(
        "missing-checkpoint",
        "missing-checkpoint",
        false,
        "cuda",
        0,
        4,
        None,
        None,
        Some(64),
        Some(64),
        0,
        "dummy",
        crate::engine::engine_type::EngineType::Normal,
    )
    .unwrap();
    let mut cfg = AttrDict::new();
    cfg.set(
        "architectures",
        serde_json::json!(["Qwen4MoeForCausalLM"]),
    );
    cfg.set("hidden_size", serde_json::json!(5120));
    cfg.set("vocab_size", serde_json::json!(256));
    cfg.set("num_hidden_layers", serde_json::json!(1));
    // Constrain the device branch to the unavailability path.
    cfg.set("attn_module_list", serde_json::json!([{}, {}]));

    // `skip_load` is rejected before any device probe.
    assert!(matches!(get_model(&model_config, &cfg, true), Err(err)
        if err.contains("requires loading a real checkpoint")));

    // Without a CUDA device / shims / checkpoint the call must fail with a
    // reason that names the cause, never a silent CPU fallback.
    match get_model(&model_config, &cfg, false) {
        Ok(model) => {
            // A real GPU host with the shims may legitimately build the device
            // backend; it must then identify itself as the CUDA backend.
            assert_eq!(model.backend_name(), "qwen4-v4-cuda");
        }
        Err(err) => {
            assert!(
                err.starts_with("load_format=cuda:"),
                "unexpected error: {err}"
            );
            assert!(
                err.contains("no CUDA device")
                    || err.contains("shim libraries")
                    || err.contains("checkpoint is unusable"),
                "error must name the missing piece: {err}"
            );
        }
    }

    assert!(
        matches!(get_model(&model_config, &AttrDict::new(), false), Err(err)
        if err.contains("requires a declared checkpoint architecture"))
    );
}

/// `resolve_num_extra_experts`: smallest extra count `>= min` that makes
/// `num_routed_experts + extra` divisible by `ep_size`.
pub fn resolve_num_extra_experts(
    num_routed_experts: i64,
    min_num_extra_experts: i64,
    ep_size: i64,
) -> i64 {
    let ep = ep_size.max(1);
    let padding = -((num_routed_experts + min_num_extra_experts) % ep);
    let padding = if padding < 0 { padding + ep } else { padding };
    min_num_extra_experts + padding
}

/// `_configure_moe_redundancy`.
pub fn _configure_moe_redundancy(gpt: &mut AttrDict, min_num_extra_experts: i64, ep_size: i64) {
    let Some(main_moe_val) = gpt.get("moe").cloned() else {
        return;
    };
    let mut main_moe = AttrDict::from_value(main_moe_val);

    let resolve = |moe: &AttrDict, layout: &str| -> i64 {
        let n_routed = moe.get_i64("n_routed_experts").unwrap_or(0);
        let extra = resolve_num_extra_experts(n_routed, min_num_extra_experts, ep_size);
        if extra != min_num_extra_experts {
            eprintln!(
                "{layout} DRAGHAENGINE_OVERRIDE_NUM_EXTRA_EXPERTS={min_num_extra_experts} padded to {extra} \
                 so num_routed_experts={n_routed} + num_extra_experts is divisible by ep_size={ep_size}"
            );
        }
        extra
    };

    let main_extra = resolve(&main_moe, "backbone");
    main_moe.set("n_redundant_experts", json!(main_extra));
    gpt.set("moe", Value::Object(main_moe.clone().into_map()));

    let Some(dflash_val) = gpt.get("dflash_cfg").cloned() else {
        return;
    };
    let mut dflash = AttrDict::from_value(dflash_val);
    if let Some(dflash_moe_val) = dflash.get("moe").cloned() {
        let mut dflash_moe = AttrDict::from_value(dflash_moe_val);
        // Python merges `main_moe_cfg + dflash_moe_override` (recursive merge).
        let merged = AttrDict::from_value(Value::Object(main_moe.as_map().clone()))
            .merged(dflash_moe.as_map());
        let merged_n = merged.get_i64("n_routed_experts").unwrap_or(0);
        let extra = resolve_num_extra_experts(merged_n, min_num_extra_experts, ep_size);
        if extra != min_num_extra_experts {
            eprintln!(
                "DFlash DRAGHAENGINE_OVERRIDE_NUM_EXTRA_EXPERTS={min_num_extra_experts} padded to {extra}"
            );
        }
        dflash_moe.set("n_redundant_experts", json!(extra));
        dflash.set("moe", Value::Object(dflash_moe.into_map()));
        gpt.set("dflash_cfg", Value::Object(dflash.into_map()));
    }
}

/// `finalize_model_config`.
///
/// Takes the `model_cfg.gpt` dict (Python takes the wrapper config and reads
/// `.gpt`) and writes the runtime parallel/token bounds consumed by the model
/// builders. `max_num_seqs` / `max_num_batched_tokens` must already be present.
pub fn finalize_model_config(gpt: &mut AttrDict, ep_size: i64, cp_size: i64) -> Result<(), String> {
    let nextn = Envs::dragha_engine_use_nextn_decode();
    let max_num_seqs = gpt
        .get_i64("max_num_seqs")
        .ok_or_else(|| "model_cfg.gpt.max_num_seqs must be set before finalize".to_string())?;
    let max_num_batched_tokens = gpt.get_i64("max_num_batched_tokens").ok_or_else(|| {
        "model_cfg.gpt.max_num_batched_tokens must be set before finalize".to_string()
    })?;

    gpt.set("max_num_decoding_tokens", json!(max_num_seqs * (1 + nextn)));
    gpt.set(
        "max_num_prefilling_tokens",
        json!(max_num_batched_tokens / cp_size.max(1)),
    );
    _configure_moe_redundancy(gpt, Envs::dragha_engine_override_num_extra_experts(), ep_size);
    Ok(())
}

/// `build_model_on_meta`. FIXME(model): meta-device parameter containers are not
/// modeled; the CPU backend is built with dummy weights.
pub fn build_model_on_meta(
    model_config: &ModelConfig,
    cfg: &AttrDict,
) -> Result<Box<dyn ModelBackend>, String> {
    get_model(model_config, cfg, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_executor::model_metadata_utils::test_support;

    fn model_config() -> ModelConfig {
        ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(64),
            Some(64),
            0,
            "cpu-ref",
            crate::engine::engine_type::EngineType::Normal,
        )
        .unwrap()
    }

    #[test]
    fn resolve_extra_experts_rounds_up_to_divisible() {
        assert_eq!(resolve_num_extra_experts(4, 0, 3), 2);
        assert_eq!(resolve_num_extra_experts(4, 1, 3), 2);
        assert_eq!(resolve_num_extra_experts(8, 0, 4), 0);
        assert_eq!(resolve_num_extra_experts(7, 1, 2), 1);
        // ep_size 1 never pads
        assert_eq!(resolve_num_extra_experts(5, 0, 1), 0);
    }

    #[test]
    fn moe_redundancy_written_into_config() {
        let mut gpt = test_support::default_cfg(32, 2);
        _configure_moe_redundancy(&mut gpt, 1, 3);
        let moe = gpt.get_object("moe").unwrap();
        // 4 routed + extra(2) = 6 divisible by 3
        assert_eq!(moe.get("n_redundant_experts").unwrap().as_i64(), Some(2));
    }

    #[test]
    fn finalize_writes_token_bounds() {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::remove_var("DRAGHAENGINE_OVERRIDE_NUM_EXTRA_EXPERTS");
        crate::environ::Envs::refresh_cache();
        let mut gpt = test_support::default_cfg(32, 2);
        gpt.set("max_num_seqs", json!(8));
        gpt.set("max_num_batched_tokens", json!(128));
        finalize_model_config(&mut gpt, 1, 4).unwrap();
        assert_eq!(gpt.get_i64("max_num_decoding_tokens"), Some(8));
        assert_eq!(gpt.get_i64("max_num_prefilling_tokens"), Some(32));
    }

    #[test]
    fn cpu_reference_model_is_deterministic() {
        let cfg = test_support::default_cfg(32, 2);
        let model_config = model_config();
        let mut model = get_model(&model_config, &cfg, true).unwrap();
        let cache = GPUCacheInterface::default();
        let md = crate::model_executor::model_metadata_utils::InputMetadataV4 {
            is_prompt: true,
            num_reqs: 1,
            total_q: 2,
            max_seqlen_q: 2,
            max_seqlen_k: 2,
            input_ids: vec![5, 7],
            positions: vec![0, 1],
            seq_lens_q: vec![2],
            seq_lens_k: vec![2],
            query_start_loc: vec![0, 2],
            block_tables: vec![1],
            max_num_blocks: 1,
            context_lens: vec![2],
            slot_mapping: vec![1, 2],
            state_ids: vec![-1],
            swa_valid_starts: vec![0],
            so_status: vec![0],
            ngram_ids: vec![],
            ..Default::default()
        };
        let out = model.forward(&cache, &md);
        assert_eq!(out.num_tokens, 2);
        let logits = model.logits(&out.hidden_states, 2);
        assert_eq!(logits.len(), 2 * 32);
        let again = model.logits(&out.hidden_states, 2);
        assert_eq!(logits, again);
        // distinct tokens -> distinct logits rows
        assert_ne!(logits[..32], logits[32..]);
    }

    #[test]
    fn unknown_architecture_is_rejected() {
        let mut cfg = test_support::default_cfg(16, 1);
        cfg.set("architectures", json!(["NotARealArch"]));
        let err = _get_model_architecture(&model_config(), &cfg).unwrap_err();
        assert!(err.contains("not supported"), "{err}");
    }

    #[test]
    fn root_architecture_resolves_to_qwen4_backend() {
        assert!(ModelRegistry::get_supported_archs()
            .iter()
            .any(|arch| arch == "Qwen4MoeForCausalLM"));
        let mut cfg = AttrDict::new();
        cfg.set("architecture", json!("Qwen4MoeForCausalLM"));
        cfg.set(
            "gpt",
            Value::Object(test_support::default_cfg(32, 2).into_map()),
        );
        assert_eq!(
            _get_model_architecture(&model_config(), &cfg).unwrap(),
            "Qwen4MoeForCausalLM"
        );
    }

    #[test]
    fn gpt_architectures_field_still_resolves() {
        let mut gpt = test_support::default_cfg(32, 2);
        gpt.set("architectures", json!(["Qwen4MoeForConditionalGeneration"]));
        let mut cfg = AttrDict::new();
        cfg.set("gpt", Value::Object(gpt.into_map()));
        assert_eq!(
            _get_model_architecture(&model_config(), &cfg).unwrap(),
            "Qwen4MoeForConditionalGeneration"
        );
    }

    /// On a real GPU the `load_format=cuda` path must build the device backend
    /// from a checkpoint, not the CPU graph.
    #[test]
    #[ignore = "requires a physical CUDA device and compiled qwen4 CUDA shims"]
    fn cuda_load_builds_the_device_backend_on_hardware() {
        let dir = std::env::var_os("DRAGHAENGINE_QWEN4_CUDA_FIXTURE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4")
            });
        assert!(
            dir.join("golden_logits.json").is_file(),
            "Generate tests/fixtures/tiny_qwen4 goldens first"
        );
        let cfg =
            crate::hugging_face::model_config_loader::load_hf_model_config(&dir.join("config.json"))
                .unwrap();

        let model_config = ModelConfig::new(
            dir.to_str().unwrap(),
            dir.to_str().unwrap(),
            false,
            "cuda",
            0,
            4,
            None,
            None,
            Some(256),
            Some(256),
            0,
            "tiny-qwen4-cuda",
            crate::engine::engine_type::EngineType::Normal,
        )
        .unwrap();
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut model = get_model(&model_config, &cfg, false)
            .expect("load_format=cuda must build the device backend on hardware");
        assert_eq!(model.backend_name(), "qwen4-v4-cuda");

        #[cfg(feature = "cuda")]
        {
            let gpt = gpt_cfg(&cfg);
            let mut cache_cfg = crate::engine::arg_utils::CacheConfig::new(64, 0.9, 0).unwrap();
            let mut cache_engine =
                crate::worker::cache_engine::CacheEngine::new(&mut cache_cfg, &gpt, 1, false, Some(4))
                    .expect("CacheEngine::new for tiny_qwen4");
            cache_engine
                .allocate_cuda_cache(&mut cache_cfg, &gpt, 0)
                .expect("allocate_cuda_cache for tiny_qwen4");

            let golden: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.join("golden_logits.json")).unwrap())
                    .unwrap();
            let prompt: Vec<i32> = golden["prompt"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            let expected_prefill: Vec<f32> = golden["prompt_logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let expected_tokens: Vec<i64> = golden["generated_tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let expected_decode: Vec<f32> = golden["decode_logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();

            let n_prompt = prompt.len();
            let vocab = model.vocab_size();
            let prefill_md = crate::model_executor::model_metadata_utils::InputMetadataV4 {
                is_prompt: true,
                num_reqs: 1,
                total_q: n_prompt,
                max_seqlen_q: n_prompt,
                max_seqlen_k: n_prompt,
                input_ids: prompt.clone(),
                positions: (0..n_prompt as i32).collect(),
                seq_lens_q: vec![n_prompt as i32],
                seq_lens_k: vec![n_prompt as i32],
                query_start_loc: vec![0, n_prompt as i32],
                block_tables: vec![0],
                max_num_blocks: 1,
                context_lens: vec![n_prompt as i32],
                slot_mapping: (0..n_prompt as i64).collect(),
                state_ids: vec![0],
                ..Default::default()
            };
            fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let xf = x as f64;
                    let yf = y as f64;
                    dot += xf * yf;
                    na += xf * xf;
                    nb += yf * yf;
                }
                let denom = na.sqrt() * nb.sqrt();
                if denom == 0.0 { 1.0 } else { (dot / denom) as f32 }
            }

            let p_out = model
                .try_forward_for_serving(&cache_engine.gpu_cache, &prefill_md)
                .expect("CUDA prefill failed");
            let prefill_logits = model
                .try_logits(&p_out.hidden_states, n_prompt)
                .expect("CUDA prefill logits failed");
            let prefill_max_diff = prefill_logits
                .iter()
                .zip(&expected_prefill)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let prefill_cos = cosine_sim(&prefill_logits, &expected_prefill);
            let prefill_next_tok = prefill_logits[(n_prompt - 1) * vocab..n_prompt * vocab]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as i64;
            eprintln!(
                "tiny_qwen4 CUDA prefill max_abs_diff = {prefill_max_diff:.6}, cos = {prefill_cos:.6}, next_tok = {prefill_next_tok}"
            );
            assert!(
                prefill_max_diff < 5e-2,
                "CUDA prefill max_abs_diff={prefill_max_diff} exceeds 5e-2"
            );
            assert!(
                prefill_cos > 0.999,
                "CUDA prefill cosine similarity {prefill_cos} <= 0.999"
            );
            assert_eq!(
                prefill_next_tok, expected_tokens[0],
                "CUDA prefill greedy next_tok mismatch: got {prefill_next_tok}, expected {}",
                expected_tokens[0]
            );

            let mut decode_max_diff = 0.0f32;
            let mut min_decode_cos = 1.0f32;
            let mut exact_greedy_matches = 0usize;
            for (step, &exp_tok) in expected_tokens.iter().enumerate() {
                let pos = (n_prompt + step) as i32;
                let dec_md = crate::model_executor::model_metadata_utils::InputMetadataV4 {
                    is_prompt: false,
                    num_reqs: 1,
                    total_q: 1,
                    max_seqlen_q: 1,
                    max_seqlen_k: (pos + 1) as usize,
                    input_ids: vec![exp_tok as i32],
                    positions: vec![pos],
                    seq_lens_q: vec![1],
                    seq_lens_k: vec![pos + 1],
                    query_start_loc: vec![0, 1],
                    block_tables: vec![0],
                    max_num_blocks: 1,
                    context_lens: vec![pos + 1],
                    slot_mapping: vec![pos as i64],
                    state_ids: vec![0],
                    ..Default::default()
                };
                let d_out = model
                    .try_forward_for_serving(&cache_engine.gpu_cache, &dec_md)
                    .expect("CUDA decode failed");
                let step_logits = model
                    .try_logits_selected(&d_out.hidden_states, 1, &[0])
                    .expect("CUDA decode logits_selected failed");
                let exp_slice = &expected_decode[step * vocab..(step + 1) * vocab];
                let step_diff = step_logits
                    .iter()
                    .zip(exp_slice)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let step_cos = cosine_sim(&step_logits, exp_slice);
                decode_max_diff = decode_max_diff.max(step_diff);
                min_decode_cos = min_decode_cos.min(step_cos);
                assert!(
                    step_diff < 5e-2,
                    "CUDA decode step {step} max_abs_diff={step_diff} exceeds 5e-2"
                );
                assert!(
                    step_cos > 0.999,
                    "CUDA decode step {step} cosine similarity {step_cos} <= 0.999"
                );

                let host_argmax = step_logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as i32;
                let greedy = model
                    .try_sample_greedy(&d_out.hidden_states, 1, &[0])
                    .expect("CUDA greedy sample failed")
                    .expect("CUDA backend must implement try_sample_greedy");
                assert_eq!(
                    greedy[0], host_argmax,
                    "CUDA try_sample_greedy mismatch vs host argmax at step {step}"
                );
                if step + 1 < expected_tokens.len() {
                    let mut sorted_exp = exp_slice.to_vec();
                    sorted_exp.sort_by(|a, b| b.total_cmp(a));
                    let margin = sorted_exp[0] - sorted_exp[1];
                    if greedy[0] as i64 == expected_tokens[step + 1] {
                        exact_greedy_matches += 1;
                    } else if margin > 5e-2 {
                        panic!(
                            "CUDA decode greedy mismatch at step {step} (HF margin={margin:.4}): got {}, expected {}",
                            greedy[0], expected_tokens[step + 1]
                        );
                    }
                }
            }
            eprintln!(
                "tiny_qwen4 CUDA decode(16) max_abs_diff = {decode_max_diff:.6}, min_cos = {min_decode_cos:.6}, exact_greedy_matches = {exact_greedy_matches}/15"
            );
        }
    }

    #[test]
    fn qwen4_checkpoint_loads_real_model_and_supports_serving_hooks() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
        if !dir.join("config.json").is_file() {
            return;
        }
        let cfg =
            crate::hugging_face::model_config_loader::load_hf_model_config(&dir.join("config.json"))
                .unwrap();
        let mc = ModelConfig::new(
            dir.to_str().unwrap(),
            dir.to_str().unwrap(),
            false,
            "auto",
            0,
            4,
            None,
            None,
            Some(256),
            Some(256),
            0,
            "tiny-qwen4",
            crate::engine::engine_type::EngineType::Normal,
        )
        .unwrap();

        let mut model = get_model(&mc, &cfg, false).expect("real Qwen4 checkpoint must load");
        assert_eq!(model.backend_name(), "qwen4-cpu");

        let cache = GPUCacheInterface::default();
        let md = crate::model_executor::model_metadata_utils::InputMetadataV4 {
            is_prompt: true,
            num_reqs: 1,
            total_q: 3,
            max_seqlen_q: 3,
            max_seqlen_k: 3,
            input_ids: vec![5, 6, 7],
            positions: vec![0, 1, 2],
            seq_lens_q: vec![3],
            seq_lens_k: vec![3],
            query_start_loc: vec![0, 3],
            block_tables: vec![0],
            max_num_blocks: 1,
            context_lens: vec![3],
            slot_mapping: vec![0, 1, 2],
            state_ids: vec![0],
            ..Default::default()
        };
        let serving_out = model.try_forward_for_serving(&cache, &md).unwrap();
        assert!(serving_out.hidden_states.is_empty());
        assert_eq!(serving_out.hidden_size, 32);

        let selected_logits = model.try_logits_selected(&[], 3, &[2]).unwrap();
        let v = model.vocab_size();
        assert_eq!(selected_logits.len(), v);

        let greedy = model.try_sample_greedy(&[], 3, &[2]).unwrap().unwrap();
        let expected = selected_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        assert_eq!(greedy, vec![expected]);

        // Weightless synthetic skip_load=true keeps CpuReferenceModel fallback.
        let synthetic = get_model(&mc, &cfg, true).unwrap();
        assert_eq!(synthetic.backend_name(), "cpu-reference");
    }

    #[test]
    fn qwen4_broken_checkpoint_fails_closed_without_cpu_fallback() {
        let dir = std::env::temp_dir().join("dragha_engine_broken_qwen4_ckpt_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fixture =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
        if !fixture.join("config.json").is_file() {
            return;
        }
        std::fs::copy(fixture.join("config.json"), dir.join("config.json")).unwrap();
        // Write an invalid safetensors file so checkpoint files are detected as present.
        std::fs::write(dir.join("model.safetensors"), b"corrupt").unwrap();

        let cfg =
            crate::hugging_face::model_config_loader::load_hf_model_config(&dir.join("config.json"))
                .unwrap();
        let mc = ModelConfig::new(
            dir.to_str().unwrap(),
            dir.to_str().unwrap(),
            false,
            "auto",
            0,
            4,
            None,
            None,
            Some(256),
            Some(256),
            0,
            "broken-qwen4",
            crate::engine::engine_type::EngineType::Normal,
        )
        .unwrap();

        let err = match get_model(&mc, &cfg, false) {
            Ok(m) => panic!("broken checkpoint must fail closed, got {}", m.backend_name()),
            Err(e) => e,
        };
        assert!(!err.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
