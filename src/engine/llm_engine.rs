//! Ported from Python: `dragha_engine/engine/llm_engine.py`.
//!
//! The engine owns the scheduler, the driver worker, the KV/state block
//! managers and the request lifecycle. `add_request` → `step` → output
//! collection mirrors the Python flow, including:
//! - token-id validation and dropped requests;
//! - YoCo prefill-truncation interaction with prompt logprobs;
//! - `process_MTPInfo` padding, `Scheduler::process_outputs` and
//!   `build_request_outputs`;
//! - deferred release of step resources (released at the next
//!   `pre_sampler_sync`);
//! - ZOS decode deferral (`DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING`).
//!
//! Deliberate differences:
//! - `RequestOutput`s are owned values instead of `uint64` handles into a
//!   shared-memory pool; [`RequestOutputPool`] keeps the clone/release
//!   bookkeeping.
//! - `StatsLogger<'a>` borrows the engine in Python, which Rust cannot embed in
//!   the engine itself. Step stats are recorded in
//!   [`LLMEngine::step_stats_history`] instead.
//! - Structured-output building runs synchronously at `add_request` (the
//!   builder's async `submit`/`pump` path needs `Rc<RefCell<Sequence>>` to be
//!   `Send`, which it is not). `so_builder_has_pending()` therefore only
//!   reflects an injected builder's queue.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::engine::arg_utils::{CacheConfig, ModelConfig, ParallelConfig};
use crate::engine::block_manager::{
    BlockManager, CompactionStats, KvSegmentCache, KvSegmentCacheStats, RetentionPriority,
};
use crate::engine::engine_type::EngineType;
use crate::engine::flops_estimator::FlopsEstimator;
use crate::engine::router::{BudgetMeterRouter, RouteDecision};
use crate::engine::scheduler::{
    get_finished_seqs_info, process_mtp_info, AgenticSchedulerConfig, AgenticSchedulerStats,
    Scheduler, SchedulerConfig, SchedulerOutputs, SequencePtr,
};
use crate::engine::spec_prompt_lookup::{
    PromptLookupConfig, PromptLookupDraft, PromptLookupProposer, PromptLookupStats,
};
use crate::engine::sequence::{
    get_finished_reason, KvCacheState, MtpState, Sequence, SequenceData, SequenceInput,
    SequenceRequest, SequenceScheduleState, SequenceStatus, StructuredOutputState,
};
use crate::engine::stats_logger::{perf_counter, StepStats};
use crate::environ::Envs;
use crate::model_executor::model_loader::{get_hf_tokenizer, Tokenizer};
use crate::model_executor::models::qwen4::dflash2::DFlash2RingSnapshot;
use crate::model_executor::model_metadata_utils::ModelMetadata;
use crate::model_executor::model_output::SamplerOutput;
use crate::sampling_params::SamplingParams;
use crate::structure_output::readout_guard::{
    audit_control_tag_bpe, ControlTagAudit, ReasoningReadoutGuard,
};
use crate::structure_output::so_matcher_builder::SOMatcherBuilder;
use crate::structure_output::XGrammarMatcher;
use crate::utils::Counter;
use crate::worker::cache_engine::HostKvOffloadMetrics;
use crate::worker::model_runner::get_nextn_pad_token_ids;
use crate::worker::worker::{Worker, WorkerCommand, WorkerReply, WorkerStepState};

/// `RequestOutput` (C++ `dragha_engine._C.engine.RequestOutput`).
#[derive(Clone, Debug, PartialEq)]
pub struct RequestOutput {
    pub request_id: String,
    pub token_id: i32,
    pub token_logprob: f32,
    /// `(token_id, logprob)` pairs, highest logprob first.
    pub top_logprobs: Option<Vec<(i32, f32)>>,
    /// `Some(reason)` on the final output of a request.
    pub finish_reason: Option<String>,
    /// `finished` flag of the C++ struct.
    pub finished: bool,
    pub prompt_logprobs: Option<Vec<f32>>,
    pub so_status: i32,
}

impl RequestOutput {
    /// `RequestOutput.clone(raw_output)`.
    pub fn clone_output(&self) -> RequestOutput {
        self.clone()
    }
}

/// `RequestOutputPool`. Python hands out `uint64` handles and releases them on
/// the next step; the CPU port owns the values and only tracks the lifecycle.
#[derive(Debug, Default)]
pub struct RequestOutputPool {
    pub allocated: usize,
    pub released: usize,
}

impl RequestOutputPool {
    pub fn new() -> Self {
        Self::default()
    }
    /// `pool.release(list[RequestOutput])`.
    pub fn release(&mut self, outputs: &[RequestOutput]) {
        self.released += outputs.len();
    }
}

/// `DeferredRelease`: resources produced by a step are released at the next
/// `pre_sampler_sync`, overlapping with GPU work in the original.
#[derive(Default)]
pub struct DeferredRelease {
    pub sequence_metadata_to_release: Vec<crate::engine::sequence::SequenceMetadata>,
    pub request_outputs_to_release: Vec<RequestOutput>,
    pub clone_unpins_to_release: Option<(Vec<i32>, Vec<i32>)>,
    pub released_steps: usize,
}

impl DeferredRelease {
    pub fn new() -> Self {
        Self::default()
    }

    /// `collect_sequence_metadata`.
    pub fn collect_sequence_metadata(
        &mut self,
        seq_metadata_list: Vec<crate::engine::sequence::SequenceMetadata>,
    ) {
        self.sequence_metadata_to_release.extend(seq_metadata_list);
    }

    /// `collect_request_outputs`.
    pub fn collect_request_outputs(&mut self, request_outputs: Vec<RequestOutput>) {
        self.request_outputs_to_release.extend(request_outputs);
    }

    /// `collect_clone_unpins`.
    pub fn collect_clone_unpins(
        &mut self,
        states: Vec<i32>,
        blocks: Vec<i32>,
    ) -> Result<(), String> {
        if self.clone_unpins_to_release.is_some() {
            return Err("clone unpins already collected this step".to_string());
        }
        self.clone_unpins_to_release = Some((states, blocks));
        Ok(())
    }

    /// `release`. FIXME(gpu): `cuda.Event.synchronize()` and `unpin_blocks`
    /// (block ref-count release) are device/refcount operations; the CPU port
    /// drops the collected values and counts the release.
    pub fn release(
        &mut self,
        block_manager: &mut BlockManager,
        state_manager: Option<&mut BlockManager>,
    ) -> usize {
        let released = self.request_outputs_to_release.len();
        self.sequence_metadata_to_release.clear();
        self.request_outputs_to_release.clear();
        if let Some((states, blocks)) = self.clone_unpins_to_release.take() {
            // `unpin_blocks` has no CPU counterpart in `BlockManager` (blocks
            // are reference counted on GPU). Keep the accounting visible.
            let _ = (states, blocks);
        }
        let _ = (block_manager, state_manager);
        self.released_steps += 1;
        released
    }
}

/// Append one prefill chunk of prompt-logprob rows to `seq`'s accumulator,
/// validating the per-request total for this chunk.
///
/// Handling is per-request: a count mismatch/missing row clears only this
/// sequence's accumulator, so `build_request_outputs` attaches no (partial)
/// scores for it while unrelated requests in the same batch proceed. This
/// runs after `Scheduler::process_outputs` has already mutated state, so
/// failing the whole step here would poison every other request in the
/// batch for one request's bad rows.
///
/// Mirrors the scheduler discard in `process_outputs`/`process_mtp_info`: a
/// `Waiting` sequence with an empty block table is a preempted/recomputed
/// step being discarded without requeueing, so its chunk rows are discarded
/// here too (no append, no validation). `reset_for_recompute` clears any
/// stale accumulator when the sequence is rescheduled.
fn accumulate_prompt_logprob_chunk(
    seq: &mut Sequence,
    chunk_scores: Option<&[f32]>,
    pushed_tokens: i32,
) {
    if seq.schedule.status == SequenceStatus::Waiting && seq.cache.block_table.is_empty() {
        return;
    }
    if !seq.generation.params.prompt_logprobs {
        return;
    }
    let acc_len = {
        let acc = seq.generation.prompt_logprobs.get_or_insert_with(Vec::new);
        if let Some(scores) = chunk_scores {
            acc.extend(scores.iter().map(|&x| x as f64));
        }
        acc.len()
    };
    let prompt_len = seq.input.tokens.get_prompt_len();
    let expected = if pushed_tokens > 0 {
        prompt_len.saturating_sub(1)
    } else {
        // Intermediate chunk: scores for tokens 1..=chunk_end, where
        // chunk_end == cache.num_tokens after the scheduler's optimistic
        // advance.
        seq.cache.num_tokens.min(prompt_len.saturating_sub(1))
    };
    if acc_len != expected {
        crate::logger::print_error_line(&format!(
            "prompt logprobs incomplete for request {}: accumulated {} scores (expected {}, prompt_len={}, cache.num_tokens={}); discarding scores for this request only",
            seq.request.request_id, acc_len, expected, prompt_len, seq.cache.num_tokens
        ));
        seq.generation.prompt_logprobs = None;
    }
}

/// `build_request_outputs` (C++). Emits one [`RequestOutput`] per pushed token,
/// plus one per ignored/finished-before-accounting sequence.
pub fn build_request_outputs(
    scheduler_outputs: &SchedulerOutputs,
    output: &SamplerOutput,
    pushed_tokens_before_finish: &[i32],
) -> Vec<RequestOutput> {
    let token_ids = output.token_ids();
    let accepted = output.accepted_token_ids().cloned().unwrap_or_default();
    let top_logprobs = output.top_token_ids().zip(output.top_logprobs());
    let mut result = Vec::new();

    let mut flat_offset = 0usize;
    for (i, seq_ptr) in scheduler_outputs.scheduled_seqs.iter().enumerate() {
        let seq = seq_ptr.borrow();
        let pushed = pushed_tokens_before_finish
            .get(i)
            .copied()
            .unwrap_or(0)
            .max(0) as usize;
        let is_finished = seq.is_finished();
        let finish_reason = if is_finished {
            Some(get_finished_reason(seq.schedule.status).to_string())
        } else {
            None
        };
        let seqlen_q = scheduler_outputs
            .seqlens_q
            .get(i)
            .copied()
            .unwrap_or(1)
            .max(0) as usize;

        if pushed == 0 {
            // Aborted / preempted before any token was accounted this step: still
            // surface a final output so the caller sees the finish reason.
            if is_finished {
                result.push(RequestOutput {
                    request_id: seq.request.request_id.clone(),
                    token_id: seq.get_last_token_id(),
                    token_logprob: 0.0,
                    top_logprobs: None,
                    finish_reason,
                    finished: true,
                    prompt_logprobs: None,
                    so_status: seq.structured_output.status,
                });
            }
            flat_offset += seqlen_q;
            continue;
        }

        let num_draft_i = seqlen_q.saturating_sub(1);
        let mut accepted_count = 0usize;
        if !accepted.is_empty() && seq.schedule.status != SequenceStatus::FinishedSoFailed {
            for j in 0..num_draft_i {
                match accepted.get(flat_offset + j).copied() {
                    Some(tid) if tid != -1 => accepted_count += 1,
                    _ => break,
                }
            }
        }

        for j in 0..pushed {
            let token_id = if j < accepted_count {
                accepted.get(flat_offset + j).copied().unwrap_or(-1)
            } else {
                token_ids.get(i).copied().unwrap_or(-1)
            };
            let is_last = j + 1 == pushed;
            let top = if is_last {
                top_logprobs.as_ref().map(|(ids, probs)| {
                    let width = ids.len() / token_ids.len().max(1);
                    (0..width)
                        .map(|k| {
                            (
                                ids[i * width + k],
                                probs.get(i * width + k).copied().unwrap_or(0.0),
                            )
                        })
                        .collect()
                })
            } else {
                None
            };
            result.push(RequestOutput {
                request_id: seq.request.request_id.clone(),
                token_id,
                token_logprob: if is_last {
                    output.token_logprobs().get(i).copied().unwrap_or(0.0)
                } else {
                    0.0
                },
                top_logprobs: top,
                finish_reason: if is_last { finish_reason.clone() } else { None },
                finished: is_last && is_finished,
                prompt_logprobs: if is_last
                    && scheduler_outputs.prompt_run
                    && seq.get_output_len() == 1
                    && seq.generation.params.prompt_logprobs
                {
                    // Accumulated across every prefill chunk by
                    // `process_model_outputs_inner`; attach only complete
                    // scores (one per prompt token after the first).
                    let expected = seq.input.tokens.get_prompt_len().saturating_sub(1);
                    seq.generation
                        .prompt_logprobs
                        .as_ref()
                        .filter(|acc| acc.len() == expected)
                        .map(|acc| acc.iter().map(|&x| x as f32).collect())
                } else {
                    None
                },
                so_status: seq.structured_output.status,
            });
        }
        flat_offset += seqlen_q;
    }

    // `ignored_seqs`: aborted before scheduling.
    for seq_ptr in &scheduler_outputs.ignored_seqs {
        let seq = seq_ptr.borrow();
        result.push(RequestOutput {
            request_id: seq.request.request_id.clone(),
            token_id: seq.get_last_token_id(),
            token_logprob: 0.0,
            top_logprobs: None,
            finish_reason: Some(get_finished_reason(seq.schedule.status).to_string()),
            finished: true,
            prompt_logprobs: None,
            so_status: seq.structured_output.status,
        });
    }
    result
}


/// `add_request` arguments (Python keyword arguments).
#[derive(Clone, Debug, Default)]
pub struct AddRequest {
    pub user_id: String,
    pub request_id: String,
    pub sampling_params: Option<SamplingParams>,
    pub prompt_token_ids: Vec<i32>,
    pub arrival_time: Option<f64>,
    pub extra: Option<serde_json::Value>,
    pub enqueue: bool,
    pub chunk_checkpoints: Option<Vec<usize>>,
}

/// `LLMEngine`.
///
/// Non-driver context ranks run in dedicated threads. The Worker itself stays
/// on its owning thread (its model backend is intentionally not `Send`); only
/// serde-owned lifecycle commands and replies cross the channel.
struct RankWorker {
    #[cfg_attr(not(test), allow(dead_code))]
    global_rank: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    command_tx: Option<Sender<WorkerCommand>>,
    #[cfg_attr(not(test), allow(dead_code))]
    reply_rx: Receiver<WorkerReply>,
    #[cfg_attr(not(test), allow(dead_code))]
    join: Option<JoinHandle<()>>,
}

impl RankWorker {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        global_rank: usize,
        engine_type: EngineType,
        model_config: ModelConfig,
        model_cfg: crate::attrdict::AttrDict,
        parallel_config: ParallelConfig,
        scheduler_config: SchedulerConfig,
        cache_config: CacheConfig,
        local_rank: usize,
        cp_rank: usize,
        distributed_init_method: String,
    ) -> Result<Self, String> {
        let (command_tx, command_rx) = mpsc::channel::<WorkerCommand>();
        let (reply_tx, reply_rx) = mpsc::channel::<WorkerReply>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let join = thread::Builder::new()
            .name(format!("dragha_engine-worker-rank-{global_rank}"))
            .spawn(move || {
                let mut worker = match Worker::try_new(
                    engine_type,
                    model_config,
                    model_cfg,
                    parallel_config,
                    scheduler_config,
                    cache_config,
                    local_rank,
                    cp_rank,
                    distributed_init_method,
                    false,
                ) {
                    Ok(worker) => worker,
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };
                #[cfg(feature = "cuda")]
                if worker.model_config.load_format == "cuda" || worker.rank_topology.world_size > 1
                {
                    let device_id = match worker
                        .device_id()
                        .and_then(|id| crate::device::cuda::CudaDevice::new(id).map(|_| id))
                    {
                        Ok(device_id) => device_id,
                        Err(err) => {
                            let _ = ready_tx.send(Err(format!(
                                "rank {global_rank} could not bind its CUDA device: {err}"
                            )));
                            return;
                        }
                    };
                    if worker.rank_topology.world_size > 1 && device_id < 0 {
                        let _ = ready_tx.send(Err(format!(
                            "rank {global_rank} has invalid CUDA device ordinal {device_id}"
                        )));
                        return;
                    }
                }
                let _ = ready_tx.send(Ok(()));

                while let Ok(command) = command_rx.recv() {
                    let stop = matches!(command, WorkerCommand::Stop);
                    let reply = worker.handle_command(command);
                    if reply_tx.send(reply).is_err() || stop {
                        break;
                    }
                }
            })
            .map_err(|err| format!("could not spawn worker for rank {global_rank}: {err}"))?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                global_rank,
                command_tx: Some(command_tx),
                reply_rx,
                join: Some(join),
            }),
            Ok(Err(err)) => {
                let _ = join.join();
                Err(err)
            }
            Err(err) => {
                let _ = join.join();
                Err(format!(
                    "worker rank {global_rank} failed during startup: {err}"
                ))
            }
        }
    }

    fn send(&self, command: WorkerCommand) -> Result<(), String> {
        self.command_tx
            .as_ref()
            .ok_or_else(|| format!("worker rank {} is stopped", self.global_rank))?
            .send(command)
            .map_err(|err| format!("could not send command to rank {}: {err}", self.global_rank))
    }

    fn receive(&self) -> Result<WorkerReply, String> {
        self.reply_rx.recv().map_err(|err| {
            format!(
                "worker rank {} reply channel closed: {err}",
                self.global_rank
            )
        })
    }

    fn join(&mut self) {
        self.command_tx.take();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for RankWorker {
    fn drop(&mut self) {
        // If construction fails before the coordinated Stop broadcast, close
        // the channel so the actor exits without entering a partial NCCL barrier.
        self.join();
    }
}

#[cfg(test)]
static RANK_WORKER_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Dispatch one lifecycle command to every follower before the driver calls
/// it. That order is required for rendezvous/NCCL operations that block until
/// all ranks enter the same collective.
fn run_worker_command(
    driver: &mut Worker,
    followers: &mut [RankWorker],
    command: WorkerCommand,
) -> Result<Vec<WorkerReply>, String> {
    for follower in followers.iter() {
        follower.send(command.clone())?;
    }
    let stop = matches!(command, WorkerCommand::Stop);
    let driver_reply = driver.handle_command(command);
    let mut replies = Vec::with_capacity(followers.len() + 1);
    replies.push(driver_reply);
    for follower in followers.iter() {
        replies.push(follower.receive()?);
    }
    for (index, reply) in replies.iter().enumerate() {
        if let WorkerReply::Error { message } = reply {
            return Err(format!(
                "worker rank {}: {message}",
                if index == 0 {
                    driver.global_rank
                } else {
                    followers[index - 1].global_rank
                }
            ));
        }
    }
    if stop {
        for follower in followers.iter_mut() {
            follower.command_tx.take();
            if let Some(join) = follower.join.take() {
                join.join().map_err(|_| {
                    format!(
                        "worker rank {} panicked during shutdown",
                        follower.global_rank
                    )
                })?;
            }
        }
    }
    Ok(replies)
}

/// Snapshot statistics for [`HybridPrefixCache`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HybridPrefixCacheStats {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub cached_tokens_reused: u64,
    pub pinned_blocks: usize,
}

/// Cap the number of prefix-cache entries holding a host-side DFlash 2 KV ring
/// snapshot (~10 MiB each -> <= 640 MiB host RAM) without evicting Pool A/B entries.
const MAX_DFLASH2_RING_SNAPSHOTS: usize = 64;

/// Whether to skip non-boundary periodic mid-prefill prefix cache checkpoints
/// (keeping semantic `sys_boundary`, `turn_boundary`, `post_prefill`, and `post_turn`
/// checkpoints).
///
/// Controlled by `DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY` (default `1` / enabled):
/// - Explicit `0`/`false`/`no`/`off`: keep periodic checkpoints at `DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS`.
/// - Explicit `1`/`true`/`yes`/`on`: skip non-boundary periodic checkpoints.
/// - Unset (default): skip the default 8192-token periodic cadence (eliminating ~50 redundant
///   Pool B / DFlash 2 ring D2H snapshots during 420K cold prefill) unless the caller
///   explicitly configured `DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS`.
fn prefix_checkpoint_skip_nonboundary() -> bool {
    match std::env::var("DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY") {
        Ok(val) => {
            let t = val.trim();
            !(t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("no")
                || t.eq_ignore_ascii_case("off"))
        }
        Err(_) => std::env::var_os("DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS").is_none(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PoolBSnapshotBacking {
    Empty,
    Host(Vec<u8>),
    GpuSlot(usize),
}

impl PoolBSnapshotBacking {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Host(v) => v.is_empty(),
            Self::GpuSlot(_) => false,
        }
    }

    #[inline]
    fn gpu_slot(&self) -> Option<usize> {
        match self {
            Self::GpuSlot(s) => Some(*s),
            _ => None,
        }
    }
}

#[inline]
fn prefix_first_block_hash(tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let take = tokens.len().min(16);
    for &t in &tokens[..take] {
        h ^= (t as u32) as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Clone, Debug)]
struct HybridPrefixCacheEntry {
    tokens: Vec<i32>,
    /// Fast O(1) FNV-1a hash of the first 16 tokens to reject mismatched
    /// prefixes before comparing full token slices.
    first_block_hash: u64,
    pinned_blocks: Vec<usize>,
    pool_b_state: PoolBSnapshotBacking,
    ple_history: Vec<i64>,
    pub dflash2_ring: Option<Arc<DFlash2RingSnapshot>>,
    pub mtp_last_hidden: Option<Arc<Vec<u8>>>,
    /// When `Some(snap_slot)`, native MTP `slot_last_hidden` is stored on-GPU
    /// at `snap_slot` for zero-PCIe async D2D restore on `compute_stream`.
    pub mtp_last_hidden_gpu_slot: Option<usize>,
    last_used: u64,
}

/// Multi-turn prefix cache holding pinned Pool A KV blocks alongside Pool B
/// GPU recurrent/indexer snapshots and host PLE 2-token histories.
#[derive(Debug)]
pub struct HybridPrefixCache {
    max_entries: usize,
    /// Maximum pinned blocks for a single cached prefix (skips caching
    /// multi-hundred-K/1M-token single-turn KV that would pin GiBs while
    /// idle). `usize::MAX` until `with_block_limits` is applied.
    max_entry_blocks: usize,
    /// Maximum total pinned blocks across all entries. LRU entries are evicted
    /// when a new capture would exceed this budget.
    max_total_pinned_blocks: usize,
    clock: u64,
    entries: Vec<HybridPrefixCacheEntry>,
    /// Refcounts of unique physical KV block IDs held across `entries`.
    /// Entries from the same turn (`turn_boundary`, `post_prefill`, `post_turn`)
    /// share nearly all physical block IDs; counting unique IDs avoids
    /// double-counting shared blocks and falsely evicting `turn_boundary` on
    /// long (> max_entry_blocks / 2) prompts such as 420K W4 sessions.
    pinned_block_refs: HashMap<usize, usize>,
    stats: HybridPrefixCacheStats,
    request_hits: HashMap<String, usize>,
    missed_requests: std::collections::HashSet<String>,
    registered_checkpoints: HashMap<String, Vec<usize>>,
    /// GPU Pool B snapshot slot indices released by LRU eviction or cache clear,
    /// drained back to `Worker::free_pool_b_snapshot_slot`.
    pending_freed_gpu_slots: Vec<usize>,
}

impl HybridPrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_entry_blocks: usize::MAX,
            max_total_pinned_blocks: usize::MAX,
            clock: 0,
            entries: Vec::new(),
            pinned_block_refs: HashMap::new(),
            stats: HybridPrefixCacheStats::default(),
            request_hits: HashMap::new(),
            missed_requests: std::collections::HashSet::new(),
            registered_checkpoints: HashMap::new(),
            pending_freed_gpu_slots: Vec::new(),
        }
    }

    pub fn drain_freed_gpu_slots(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.pending_freed_gpu_slots)
    }

    /// Apply KV-budget-derived pin limits. Under normal/high-VRAM profiles,
    /// allows pinning up to 1/2 of KV token capacity (with anti-starvation LRU
    /// eviction immediately freeing idle pins whenever active requests need
    /// blocks), supporting 4x more warm multi-user sessions. Under `low-vram`
    /// keeps the conservative 1/8 cap (256K-token floor). Explicit
    /// `DRAGHAENGINE_PREFIX_CACHE_MAX_BLOCKS` overrides both limits.
    pub fn with_block_limits(mut self, total_blocks: usize, block_size: usize) -> Self {
        let bs = block_size.max(1);
        let usable = total_blocks.saturating_sub(1);
        let capacity_tokens = usable.saturating_mul(bs);
        let low_vram = Envs::dragha_engine_low_vram_profile() != "off";
        let cap_tokens = if low_vram {
            std::cmp::max(262_144, capacity_tokens / 8)
        } else {
            // Allow pinning up to 75% of GPU KV capacity (~4.0M tokens on 96 GiB)
            // so 50+ concurrent coding users hold ~80K cached tokens each without
            // eviction; anti-starvation LRU still yields immediately under pressure.
            std::cmp::max(262_144, capacity_tokens.saturating_mul(3) / 4)
        };
        let default_cap = (cap_tokens / bs).max(64);
        let max_entry = std::env::var("DRAGHAENGINE_PREFIX_CACHE_MAX_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default_cap);
        self.max_entry_blocks = max_entry;
        self.max_total_pinned_blocks = std::cmp::max(128, max_entry);
        self
    }

    /// Evict every cached entry, releasing all pinned blocks. Returns the
    /// number of entries removed.
    pub fn clear_entries(&mut self, bm: &mut BlockManager) -> usize {
        let removed = self.entries.len();
        for entry in self.entries.drain(..) {
            if let Some(slot) = entry.pool_b_state.gpu_slot() {
                self.pending_freed_gpu_slots.push(slot);
            }
            bm.free_blocks_nolock(&entry.pinned_blocks);
        }
        self.pinned_block_refs.clear();
        self.stats.evictions += removed as u64;
        self.refresh_counts();
        removed
    }

    fn register_checkpoints(&mut self, request_id: &str, checkpoints: Vec<usize>) {
        if checkpoints.is_empty() {
            self.registered_checkpoints.remove(request_id);
        } else {
            self.registered_checkpoints
                .insert(request_id.to_string(), checkpoints);
        }
    }

    fn is_registered_checkpoint(&self, request_id: &str, len: usize) -> bool {
        self.registered_checkpoints
            .get(request_id)
            .is_some_and(|ckpts| ckpts.contains(&len))
    }

    fn nearest_checkpoint_at_or_after(&self, request_id: &str, pos: usize) -> Option<usize> {
        self.registered_checkpoints
            .get(request_id)
            .and_then(|ckpts| ckpts.iter().copied().filter(|&c| c >= pos).min())
    }

    fn remove_registered_checkpoints(&mut self, request_id: &str) {
        self.registered_checkpoints.remove(request_id);
    }

    fn record_pinned_blocks(&mut self, blocks: &[usize]) {
        self.pinned_block_refs.reserve(blocks.len().saturating_sub(self.pinned_block_refs.len()));
        for &bid in blocks {
            *self.pinned_block_refs.entry(bid).or_insert(0) += 1;
        }
    }

    fn unrecord_pinned_blocks(&mut self, blocks: &[usize]) {
        for &bid in blocks {
            if let Some(cnt) = self.pinned_block_refs.get_mut(&bid) {
                if *cnt <= 1 {
                    self.pinned_block_refs.remove(&bid);
                } else {
                    *cnt -= 1;
                }
            }
        }
    }

    fn total_pinned_blocks(&self) -> usize {
        self.pinned_block_refs.len()
    }

    fn refresh_counts(&mut self) {
        self.stats.entries = self.entries.len();
        self.stats.pinned_blocks = self.total_pinned_blocks();
    }

    /// Enforce the `MAX_DFLASH2_RING_SNAPSHOTS` host-RAM cap by dropping
    /// `dflash2_ring = None` on the oldest-LRU entries that still hold one,
    /// without evicting their Pool A/B prefix cache entries.
    fn enforce_dflash2_ring_cap(&mut self) {
        loop {
            let count = self
                .entries
                .iter()
                .filter(|e| e.dflash2_ring.is_some())
                .count();
            if count <= MAX_DFLASH2_RING_SNAPSHOTS {
                break;
            }
            let Some(oldest_idx) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.dflash2_ring.is_some())
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            self.entries[oldest_idx].dflash2_ring = None;
        }
    }

    fn evict_lru_except(&mut self, bm: &mut BlockManager, keep_idx: Option<usize>) -> Option<usize> {
        let eidx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != keep_idx)
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i)?;
        let evicted = self.entries.remove(eidx);
        if let Some(slot) = evicted.pool_b_state.gpu_slot() {
            self.pending_freed_gpu_slots.push(slot);
        }
        self.unrecord_pinned_blocks(&evicted.pinned_blocks);
        bm.free_blocks_nolock(&evicted.pinned_blocks);
        self.stats.evictions += 1;
        self.refresh_counts();
        Some(eidx)
    }

    fn clear(&mut self, bm: &mut BlockManager) {
        for entry in self.entries.drain(..) {
            if let Some(slot) = entry.pool_b_state.gpu_slot() {
                self.pending_freed_gpu_slots.push(slot);
            }
            bm.free_blocks_nolock(&entry.pinned_blocks);
        }
        self.pinned_block_refs.clear();
        self.request_hits.clear();
        self.missed_requests.clear();
        self.registered_checkpoints.clear();
        self.refresh_counts();
    }
}

pub struct LLMEngine {
    pub model_config: ModelConfig,
    pub model_cfg: crate::attrdict::AttrDict,
    pub cache_config: CacheConfig,
    pub parallel_config: ParallelConfig,
    pub scheduler_config: SchedulerConfig,
    pub offline_inference: bool,
    pub log_stats: bool,
    pub engine_type: EngineType,
    pub closed: bool,

    pub tokenizer: Box<dyn Tokenizer>,
    pub eos_id: i32,
    pub im_start_token_id: Option<i32>,
    pub seq_counter: Counter,
    pub request_output_pool: RequestOutputPool,
    pub deferred_release: DeferredRelease,

    pub driver_worker: Worker,
    /// CP followers owned by this engine rank. DP engine ranks are launched by
    /// their external engine process; CP ranks are local worker actors.
    rank_workers: Vec<RankWorker>,
    pub block_manager: Arc<Mutex<BlockManager>>,
    pub state_manager: Option<Arc<Mutex<BlockManager>>>,
    pub scheduler: Scheduler,

    /// Immutable advisor/HTTP predictor and its activation provenance. None
    /// preserves measured-curve and scheduler behaviour.
    pub servecast_runtime: Option<crate::engine::servecast::runtime::ServeCastRuntime>,
    /// Shared with the profile HTTP handler; no engine locks cross requests.
    pub servecast_http_state:
        Arc<std::sync::RwLock<crate::engine::profile_server::ServeCastHttpState>>,
    pub profile_manager: Option<Arc<crate::engine::profile_server::ProfileManager>>,
    pub profile_http_thread: Option<JoinHandle<()>>,
    /// EWMA of absolute prediction error for automatic fallback.
    pub servecast_error_ewma: f64,
    /// Number of observed steps contributing to `servecast_error_ewma`.
    pub servecast_observations: u64,

    pub model_metadata: ModelMetadata,

    pub so_matcher_builder: Option<SOMatcherBuilder>,

    pub num_finished_completion: i64,
    /// `(timestamp, (num_finished, output_len, prompt_len, payload_len_X), step)`.
    pub finished_payload: Vec<(f64, (i32, i32, i32, i64), i64)>,
    pub name: String,
    pub generate_step: i64,
    pub dp_rank: i64,

    pub last_step_time: f64,
    pub servecast_last_batch: Option<crate::engine::servecast::BatchComposition>,
    pub servecast_last_step_is_prompt: Option<bool>,
    pub step_start: f64,
    pub prev_step_start: Option<f64>,
    pub last_step_interval: f64,

    /// `copy_state` buffer for PD-disaggregation.
    pub copy_state: Option<Vec<u8>>,
    /// Step stats for `log_stats` (see the module note about `StatsLogger`).
    pub step_stats_history: Vec<StepStats>,
    /// Optional segment-hashed prefix + suffix KV block cache (`arXiv:2611.34147`).
    pub kv_segment_cache: Option<KvSegmentCache>,
    /// Multi-turn hybrid prefix cache (Pool A KV + Pool B GPU state + host PLE).
    pub hybrid_prefix_cache: Option<HybridPrefixCache>,
    /// Optional 3-tier budget-aware conditional compute router (`arXiv:2611.34327`).
    pub budget_router: Option<BudgetMeterRouter>,
    /// Last routing decisions keyed by `(request_id, decision)`.
    pub last_route_decisions: Vec<(String, RouteDecision)>,
    /// Optional per-request reasoning-block closure guards (`arXiv:2611.34068`).
    pub readout_guards: HashMap<String, ReasoningReadoutGuard>,
    /// Default readout guard `(open_tokens, close_tokens, answer_reserve)` when enabled.
    pub default_readout_guard: Option<(Vec<i32>, Vec<i32>, usize)>,
    /// Zero-weight n-gram prompt-lookup speculative draft proposer.
    pub prompt_lookup_proposer: PromptLookupProposer,
    /// Consecutive idle engine steps while elastic KV is over-committed
    /// (hysteresis counter for `DRAGHAENGINE_KV_ELASTIC_RECLAIM`).
    pub elastic_kv_idle_steps: usize,
    /// Hard KV block capacity enforced by the block manager. Under elastic
    /// growth this is `min(logical_blocks, elastic_plan.budget_blocks)`, so
    /// the scheduler can never allocate a block the physical VMM budget cannot
    /// commit. Non-elastic engines use the profiled block count verbatim.
    pub kv_capacity_blocks: usize,
    /// Logical KV block count reported by the worker (may exceed physical
    /// budget when `max_model_len` is larger than the VRAM budget).
    pub kv_logical_blocks: usize,
    /// Maximum queued (waiting, not yet prefilling) requests admitted by
    /// `add_request`. Over-limit submissions are rejected immediately with a
    /// clean error instead of growing the queue without bound.
    /// `DRAGHAENGINE_MAX_QUEUED_REQUESTS`, default `max(1024, max_num_seqs * 4)`;
    /// `0` disables the cap.
    pub max_queued_requests: usize,
    /// Maximum total prompt tokens held in the waiting queue before
    /// `add_request` rejects new work with a clean overload error.
    /// `DRAGHAENGINE_MAX_QUEUED_TOKENS`, default 64,000,000 tokens (~256 MiB of
    /// i32 prompt ids; enough for 28 x 1M queued prompts); `0` disables.
    pub max_queued_tokens: usize,
    /// Count of `add_request` rejections due to admission limits.
    pub admission_rejections: u64,
    /// Count of step-level elastic KV growth failures handled cleanly.
    pub kv_grow_failures: u64,
}

impl LLMEngine {
    /// `LLMEngine.__init__`.
    ///
    /// `model_cfg` is the loaded HF config (`model_config.model_cfg` in Python);
    /// `tokenizer` is optional because the Rust port has no HF tokenizer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_config: ModelConfig,
        model_cfg: crate::attrdict::AttrDict,
        cache_config: CacheConfig,
        parallel_config: ParallelConfig,
        scheduler_config: SchedulerConfig,
        log_stats: bool,
        engine_type: EngineType,
        offline_inference: bool,
        tokenizer: Option<Box<dyn Tokenizer>>,
    ) -> Result<LLMEngine, String> {
        if parallel_config.context_parallel_size > 1 && engine_type == EngineType::Completion {
            return Err("context parallelism is not supported for completion engines".to_string());
        }
        if parallel_config.engine_rank != 0 {
            return Err(format!(
                "LLMEngine currently starts only engine_rank=0; rank {} must be launched by the \
                 external data-parallel coordinator",
                parallel_config.engine_rank
            ));
        }
        if parallel_config.data_parallel_size > 1 {
            return Err(
                "data-parallel engine groups require scheduler DP voting/reductions and external \
                 engine-rank orchestration, which are not implemented yet"
                    .to_string(),
            );
        }
        let dp_cp_world_size = parallel_config
            .data_parallel_size
            .checked_mul(parallel_config.context_parallel_size)
            .ok_or_else(|| "data_parallel_size * context_parallel_size overflows".to_string())?;
        if parallel_config.world_size > dp_cp_world_size {
            return Err(format!(
                "this engine currently launches context ranks within each externally launched DP engine; \
                 world_size={} exceeds data_parallel_size*context_parallel_size={} (Engram-only ranks \
                 require their own external workers)",
                parallel_config.world_size, dp_cp_world_size
            ));
        }
        // WS4: opt-in multi-GPU planner gate; no-op when DRAGHAENGINE_MULTI_GPU=off
        // (default). Runs before any worker spawn / device selection.
        crate::device::multi_gpu_plan::check_startup(
            &model_config,
            &model_cfg,
            &scheduler_config,
            &cache_config,
        )?;
        // WS6: log the resolved deployment profile once at startup, only
        // when explicitly selected — unset keeps startup output and the
        // snapshot byte-identical to baseline.
        if std::env::var_os("DRAGHAENGINE_PROFILE").is_some_and(|v| !v.is_empty()) {
            crate::logger::init_logger("dragha_engine.engine").info(
                file!(),
                line!(),
                &crate::environ::Envs::deployment_profile_summary(),
            );
        }
        // WS5 (auto clamp below) mutates these locals; the shadows are
        // identity when DRAGHAENGINE_LOW_VRAM_PROFILE != auto.
        let mut model_config = model_config;
        let mut scheduler_config = scheduler_config;
        let tokenizer = tokenizer.unwrap_or_else(|| {
            get_hf_tokenizer(
                &model_config.tokenizer,
                model_config.trust_remote_code,
                model_config.tokenizer_revision.as_deref(),
                model_config.revision.as_deref(),
            )
        });
        let eos_id = tokenizer.eos_token_id();
        let im_start_token_id = {
            let encoded = tokenizer.encode("<|im_start|>");
            if encoded.len() == 1 {
                Some(encoded[0])
            } else {
                None
            }
        };

        let mut cache_config = cache_config;
        let cp_size = usize::try_from(parallel_config.context_parallel_size)
            .map_err(|_| "context_parallel_size must be positive".to_string())?;
        if cp_size == 0 {
            return Err("context_parallel_size must be positive".to_string());
        }
        let distributed_init_method = if parallel_config.world_size > 1 {
            crate::utils::get_distributed_init_method(parallel_config.engine_group_rank)
        } else {
            // Size-one groups never use the rendezvous endpoint.
            "tcp://127.0.0.1:0".to_string()
        };
        let mut rank_workers = Vec::with_capacity(cp_size.saturating_sub(1));
        for cp_rank in 1..cp_size {
            let global_rank = usize::try_from(parallel_config.engine_rank)
                .map_err(|_| "engine_rank must be non-negative".to_string())?
                .checked_mul(cp_size)
                .and_then(|rank| rank.checked_add(cp_rank))
                .ok_or_else(|| "global worker rank calculation overflows".to_string())?;
            rank_workers.push(RankWorker::spawn(
                global_rank,
                engine_type,
                model_config.clone(),
                model_cfg.clone(),
                parallel_config.clone(),
                scheduler_config.clone(),
                cache_config.clone(),
                cp_rank,
                cp_rank,
                distributed_init_method.clone(),
            )?);
        }

        let mut worker = Worker::try_new(
            engine_type,
            model_config.clone(),
            model_cfg.clone(),
            parallel_config.clone(),
            scheduler_config.clone(),
            cache_config.clone(),
            0,
            0,
            distributed_init_method,
            true,
        )?;

        #[cfg(feature = "cuda")]
        if worker.model_config.load_format == "cuda" || worker.rank_topology.world_size > 1 {
            crate::device::cuda::CudaDevice::new(worker.device_id()?)?;
        }

        let startup = (|| -> Result<usize, String> {
            // `_run_workers("load_model", skip_load=load_format == "dummy")`.
            // Rank commands are dispatched before the driver enters NCCL init,
            // so every process-group participant reaches the rendezvous.
            let load_replies = run_worker_command(
                &mut worker,
                &mut rank_workers,
                WorkerCommand::LoadModel {
                    skip_load: model_config.load_format == "dummy",
                },
            )?;
            if load_replies.len() != worker.rank_topology.world_size {
                return Err(format!(
                    "loaded {} workers for world_size {}",
                    load_replies.len(),
                    worker.rank_topology.world_size
                ));
            }

            // `_init_cache`: each worker profiles its own device, then an
            // int64 NCCL SUM produces the shared even-rounded block budget.
            let replies =
                run_worker_command(&mut worker, &mut rank_workers, WorkerCommand::ProfileBlocks)?;
            let num_gpu_blocks = match replies.first() {
                Some(WorkerReply::Blocks { blocks }) => *blocks,
                other => return Err(format!("driver ProfileBlocks returned {other:?}")),
            };
            if replies
                .iter()
                .skip(1)
                .any(|reply| !matches!(reply, WorkerReply::Blocks { blocks } if *blocks == num_gpu_blocks))
            {
                return Err(format!(
                    "workers disagreed on the collectively reduced KV block count: {replies:?}"
                ));
            }
            if num_gpu_blocks == 0 {
                return Err(
                    "No available memory for the cache blocks. Try increasing `gpu_memory_utilization` \
                     when initializing the engine."
                        .to_string(),
                );
            }
            // Elastic: `num_gpu_blocks` is the logical capacity, so admit up
            // to the exact token capacity instead of the 0.8 preallocation
            // heuristic. Flag off keeps the baseline formula verbatim.
            let max_seq_len = if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
                i64::try_from(num_gpu_blocks - 1).unwrap_or(i64::MAX)
                    * cache_config.block_size.max(0)
            } else {
                ((cache_config.block_size * num_gpu_blocks as i64) as f64 * 0.8) as i64
            };
            if model_config.runtime_max_model_len > max_seq_len {
                // WS5 (auto only): clamp to the KV-derived recommendation
                // instead of failing startup. Off/Advisory keep the baseline
                // error verbatim. NOTE: driver-worker-local copies keep the
                // unclamped runtime len (oversized metadata only); the
                // scheduler (built from these locals below) is clamped.
                let low_vram_mode = crate::device::offload::parse_low_vram_profile_mode(
                    &crate::environ::Envs::dragha_engine_low_vram_profile(),
                )
                .unwrap_or(crate::device::offload::LowVramProfileMode::Off);
                let clamped = crate::device::offload::round_down_context_step(
                    max_seq_len.max(0) as usize,
                    cache_config.block_size.max(1) as usize,
                );
                if low_vram_mode == crate::device::offload::LowVramProfileMode::Auto
                    && (clamped as i64) >= cache_config.block_size.max(1) as i64
                {
                    eprintln!(
                        "[low-vram] profile auto: clamped runtime_max_model_len {} -> {} tokens (was max_model_len={}); quality unchanged, context capability reduced — raise --gpu-memory-utilization, lower --max-model-len, or set DRAGHAENGINE_LOW_VRAM_PROFILE=off to restore the hard error",
                        model_config.runtime_max_model_len,
                        clamped,
                        model_config.max_model_len
                    );
                    model_config.runtime_max_model_len = clamped as i64;
                    model_config.max_model_len =
                        model_config.max_model_len.min(clamped as i64);
                    scheduler_config.runtime_max_model_len = clamped as i32;
                    scheduler_config.max_model_len =
                        scheduler_config.max_model_len.min(clamped as i32);
                } else {
                    return Err(format!(
                        "The model's runtime max seq len ({}, derived from max_model_len={}) is larger than \
                         the maximum number of tokens that can be stored in KV cache ({}). Try increasing \
                         `gpu_memory_utilization` or decreasing `max_model_len` when initializing the engine.",
                        model_config.runtime_max_model_len, model_config.max_model_len, max_seq_len
                    ));
                }
            }
            run_worker_command(&mut worker, &mut rank_workers, WorkerCommand::InitCache)?;
            run_worker_command(&mut worker, &mut rank_workers, WorkerCommand::WarmUp)?;
            Ok(num_gpu_blocks)
        })();
        let num_gpu_blocks = match startup {
            Ok(blocks) => blocks,
            Err(err) => {
                for follower in &mut rank_workers {
                    follower.command_tx.take();
                }
                rank_workers.clear();
                worker.shutdown_distributed();
                return Err(err);
            }
        };
        cache_config = worker.cache_config.clone();

        // `_create_scheduler`
        let gpt_cfg = crate::model_executor::model_loader::gpt_cfg(&model_cfg);
        let model_metadata = ModelMetadata::new(&gpt_cfg)?;

        // Under elastic KV growth, auto-select `min_id` unless the caller explicitly
        // pinned `DRAGHAENGINE_KV_BLOCK_ALLOCATOR`, preventing monotonic high-water VRAM
        // drift across repeated request waves.
        let kv_allocator = if Envs::dragha_engine_kv_elastic_growth()
            && std::env::var_os("DRAGHAENGINE_KV_BLOCK_ALLOCATOR").is_none()
        {
            "min_id".to_string()
        } else {
            Envs::dragha_engine_kv_block_allocator()
        };
        // Hard KV capacity: never let the scheduler allocate beyond the
        // physical elastic budget. Elastic logical capacity is normally
        // `max(max_model_len blocks, budget_blocks)`; when `max_model_len`
        // exceeds the VRAM budget the logical pool can be larger than what
        // the VMM planner can commit. Capping the block manager at the budget
        // turns that case into normal queueing / a clean admission rejection
        // instead of a mid-request grow failure.
        let kv_logical_blocks = num_gpu_blocks;
        let elastic_budget_blocks = worker
            .cache_engine
            .as_ref()
            .and_then(|e| e.elastic_plan.as_ref())
            .map(|p| p.budget_blocks)
            .filter(|&b| b > 0);
        let mut kv_capacity_blocks = match elastic_budget_blocks {
            Some(budget) => kv_logical_blocks.min(budget),
            None => kv_logical_blocks,
        };
        if kv_capacity_blocks <= 1 {
            kv_capacity_blocks = kv_capacity_blocks.max(2);
        }
        let max_queued_default = (scheduler_config.max_num_seqs.max(1) as usize)
            .saturating_mul(4)
            .max(1024);
        let max_queued_requests = std::env::var("DRAGHAENGINE_MAX_QUEUED_REQUESTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(max_queued_default);
        let max_queued_tokens = std::env::var("DRAGHAENGINE_MAX_QUEUED_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64_000_000);
        let block_manager = Arc::new(Mutex::new(BlockManager::with_allocator(
            kv_capacity_blocks,
            &kv_allocator,
        )));
        let state_manager = if cache_config.bytes_of_state_per_seqs.unwrap_or(0) > 0 {
            Some(Arc::new(Mutex::new(BlockManager::new(
                cache_config.num_state_seqs.unwrap_or(0).max(0) as usize,
            ))))
        } else {
            None
        };

        let mut scheduler_config = scheduler_config;
        scheduler_config.engine_type = engine_type;
        let prefill_max_sum_seqlen_k = Envs::dragha_engine_prefill_max_sum_seqlen_k() as i32;
        let flops_metadata = model_metadata.to_flops_metadata();
        let scheduler_result = (|| -> Result<Scheduler, String> {
            let scheduler = Scheduler::new(
                cache_config.block_size.max(0) as i32,
                block_manager.clone(),
                state_manager.clone(),
                eos_id,
                scheduler_config.clone(),
                0,
                cache_config.lookahead_tokens.max(0) as i32,
                prefill_max_sum_seqlen_k,
                FlopsEstimator::new(&flops_metadata, "off", 0),
                Vec::new(),
                parallel_config.context_parallel_size as i32,
                model_metadata.vocab_size.max(0) as i32,
                log_stats,
            );
            Ok(scheduler)
        })();
        let scheduler = match scheduler_result {
            Ok(scheduler) => scheduler,
            Err(err) => {
                let _ = run_worker_command(&mut worker, &mut rank_workers, WorkerCommand::Barrier);
                let _ = run_worker_command(&mut worker, &mut rank_workers, WorkerCommand::Stop);
                return Err(err);
            }
        };

        let dp_rank = parallel_config.data_parallel_rank;
        let name = format!("{}_{}", engine_type_string(engine_type), dp_rank);
        let now = perf_counter();
        let prefix_cache_block_size = cache_config.block_size.max(1) as usize;
        let mut engine = LLMEngine {
            model_config,
            model_cfg,
            cache_config,
            parallel_config,
            scheduler_config,
            offline_inference,
            log_stats,
            engine_type,
            closed: false,
            tokenizer,
            eos_id,
            im_start_token_id,
            seq_counter: Counter::new(0),
            request_output_pool: RequestOutputPool::new(),
            deferred_release: DeferredRelease::new(),
            driver_worker: worker,
            rank_workers,
            block_manager,
            state_manager,
            scheduler,
            servecast_runtime: None,
            servecast_http_state: Arc::new(std::sync::RwLock::new(
                crate::engine::profile_server::ServeCastHttpState::default(),
            )),
            profile_manager: None,
            profile_http_thread: None,
            servecast_error_ewma: 0.0,
            servecast_observations: 0,
            model_metadata,
            so_matcher_builder: None,
            num_finished_completion: 0,
            finished_payload: Vec::new(),
            name,
            generate_step: 0,
            dp_rank,
            last_step_time: now,
            servecast_last_batch: None,
            servecast_last_step_is_prompt: None,
            step_start: now,
            prev_step_start: None,
            last_step_interval: 0.0,
            copy_state: None,
            step_stats_history: Vec::new(),
            kv_segment_cache: None,
            hybrid_prefix_cache: if Envs::dragha_engine_enable_prefix_cache() {
                Some(
                    HybridPrefixCache::new(
                        Envs::dragha_engine_prefix_cache_max_entries().unwrap_or(256),
                    )
                    .with_block_limits(kv_capacity_blocks, prefix_cache_block_size),
                )
            } else {
                None
            },
            budget_router: None,
            last_route_decisions: Vec::new(),
            readout_guards: HashMap::new(),
            default_readout_guard: None,
            prompt_lookup_proposer: PromptLookupProposer::from_env(),
            elastic_kv_idle_steps: 0,
            kv_capacity_blocks,
            kv_logical_blocks,
            max_queued_requests,
            max_queued_tokens,
            admission_rejections: 0,
            kv_grow_failures: 0,
        };
        engine.configure_servecast_from_environment()?;
        Ok(engine)
    }

    /// Enable prefix KV block cache with capacity `max_entries` (suffix reuse
    /// disabled; prefix hits fail closed until `HybridStateSnapshot` is wired).
    pub fn enable_kv_segment_cache(&mut self, max_entries: usize) {
        let mut cache = KvSegmentCache::new(max_entries);
        // Hold evicted blocks pinned until sync_evicted_kv_to_host has
        // demoted their payload (or determined the host tier is disabled) and
        // frees them explicitly, so the allocator cannot reuse a block while
        // its D2H copy is still pending.
        cache.set_defer_evicted_free(true);
        self.kv_segment_cache = Some(cache);
    }

    /// Return whether prefix cache hits are currently permitted (fail-closed `false`
    /// until hybrid GDN+QSA state checkpoint/restore is enabled).
    pub fn allow_prefix_hit(&self) -> bool {
        self.kv_segment_cache
            .as_ref()
            .is_some_and(KvSegmentCache::allow_prefix_hit)
    }

    /// Return current [`KvSegmentCacheStats`] if the segment cache is enabled.
    pub fn kv_segment_cache_stats(&self) -> Option<KvSegmentCacheStats> {
        self.kv_segment_cache.as_ref().map(KvSegmentCache::stats)
    }

    /// Enable multi-turn hybrid prefix caching (Pool A KV + Pool B state + PLE).
    fn release_freed_prefix_cache_gpu_slots(&mut self) {
        if let Some(cache) = self.hybrid_prefix_cache.as_mut() {
            for slot in cache.drain_freed_gpu_slots() {
                self.driver_worker.free_pool_b_snapshot_slot(slot);
            }
        }
    }

    pub fn enable_hybrid_prefix_cache(&mut self, max_entries: usize) {
        if let Some(mut prev) = self.hybrid_prefix_cache.take() {
            let mut bm = self.block_manager.lock().unwrap();
            prev.clear(&mut bm);
            drop(bm);
            for slot in prev.drain_freed_gpu_slots() {
                self.driver_worker.free_pool_b_snapshot_slot(slot);
            }
        }
        let effective_max = Envs::dragha_engine_prefix_cache_max_entries().unwrap_or(max_entries);
        self.hybrid_prefix_cache = Some(
            HybridPrefixCache::new(effective_max).with_block_limits(
                self.kv_capacity_blocks,
                self.cache_config.block_size.max(1) as usize,
            ),
        );
    }

    /// Return current [`HybridPrefixCacheStats`] if hybrid prefix caching is enabled.
    pub fn hybrid_prefix_cache_stats(&self) -> Option<HybridPrefixCacheStats> {
        self.hybrid_prefix_cache.as_ref().map(|c| c.stats.clone())
    }

    /// Consume the recorded cached-token hit count for `request_id`.
    pub fn take_request_cached_tokens(&mut self, request_id: &str) -> usize {
        self.hybrid_prefix_cache
            .as_mut()
            .and_then(|c| c.request_hits.remove(request_id))
            .unwrap_or(0)
    }

    fn prepare_hybrid_prefix_cache_before_schedule(&mut self) {
        if self.hybrid_prefix_cache.is_none() {
            return;
        }
        // Reclaim finished sequences whose post-processing already completed
        // (e.g., Turn 1 before Turn 2 schedules on max_num_seqs=1).
        if self.driver_worker.prev_step_state.is_none()
            && self.scheduler.running.iter().any(|s| s.borrow().is_finished())
        {
            let finished = self.scheduler.free_finished_seqs();
            for seq in &finished {
                self.finalize_seq(seq);
            }
        }

        let waiting: Vec<SequencePtr> = self.scheduler.waiting.iter().cloned().collect();
        let waiting_count = waiting.len();
        let block_size = self.cache_config.block_size.max(1) as usize;
        let lookahead_min = self.cache_config.lookahead_tokens.max(1) as usize;
        let min_prefix = block_size.max(lookahead_min);
        let prompt_limit = self.scheduler.prompt_limit;
        let hit_clock_floor = self.hybrid_prefix_cache.as_ref().unwrap().clock;

        for seq_ptr in waiting {
            let (eligible, request_id, prompt_tokens, total_blocks) = {
                let seq = seq_ptr.borrow();
                // A scoring request must prefill every token itself: a restored
                // prefix was never scored for this request, so restoring it
                // would silently skip those prompt logprobs.
                let eligible = seq.schedule.status == SequenceStatus::Waiting
                    && seq.schedule.schedulable
                    && !seq.generation.params.prompt_logprobs
                    && seq.cache.block_table.is_empty()
                    && (seq.get_len() as i32) <= prompt_limit;
                (
                    eligible,
                    seq.request.request_id.clone(),
                    seq.get_token_ids().clone(),
                    seq.get_num_blocks(),
                )
            };
            if !eligible {
                continue;
            }

            let prompt_head_hash = prefix_first_block_hash(&prompt_tokens);
            let best_idx_opt = {
                let cache = self.hybrid_prefix_cache.as_mut().unwrap();
                let found = cache
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        let plen = e.tokens.len();
                        plen >= min_prefix
                            && plen + lookahead_min <= prompt_tokens.len()
                            && e.first_block_hash == prompt_head_hash
                            && prompt_tokens[..plen] == e.tokens[..]
                    })
                    .max_by_key(|(_, e)| e.tokens.len())
                    .map(|(i, _)| i);
                if found.is_none() && cache.missed_requests.insert(request_id.clone()) {
                    cache.stats.misses += 1;
                }
                found
            };

            let mut restored_cached_len = 0usize;
            if let Some(mut best_idx) = best_idx_opt {
                let can_alloc_state = self
                    .state_manager
                    .as_ref()
                    .map_or(true, |sm| sm.lock().unwrap().can_allocate_single_nolock());
                if !can_alloc_state {
                    continue;
                }

                let cached_len = self.hybrid_prefix_cache.as_ref().unwrap().entries[best_idx]
                    .tokens
                    .len();
                let full_blocks = cached_len / block_size;
                let has_tail = (cached_len % block_size) != 0;
                // Native MTP Pool A layer 40 holds N - 1 tokens (`0..cached_len - 2`),
                // leaving slot `cached_len - 1` unwritten inside the last full block when
                // `cached_len` is block-aligned. COW-clone that last block so future writes
                // to slot `cached_len - 1` never mutate a shared pinned block.
                let cow_last_full_for_mtp =
                    self.driver_worker.has_native_mtp() && cached_len > 0 && !has_tail;
                let shared_count = if cow_last_full_for_mtp {
                    full_blocks.saturating_sub(1)
                } else {
                    full_blocks
                };
                let new_blocks_needed = total_blocks.saturating_sub(shared_count);

                let alloc_attempt = {
                    let cache = self.hybrid_prefix_cache.as_mut().unwrap();
                    let mut bm = self.block_manager.lock().unwrap();
                    while bm.get_num_free_blocks() < new_blocks_needed {
                        let Some(eidx) = cache.evict_lru_except(&mut bm, Some(best_idx)) else {
                            break;
                        };
                        if eidx < best_idx {
                            best_idx -= 1;
                        }
                    }
                    if bm.get_num_free_blocks() < new_blocks_needed {
                        None
                    } else {
                        let entry = &cache.entries[best_idx];
                        let shared_blocks = entry.pinned_blocks[..shared_count].to_vec();
                        let tail_src = if has_tail {
                            Some(entry.pinned_blocks[full_blocks])
                        } else if cow_last_full_for_mtp {
                            Some(entry.pinned_blocks[full_blocks - 1])
                        } else {
                            None
                        };
                        let pool_b_state = entry.pool_b_state.clone();
                        let ple_history = entry.ple_history.clone();
                        let dflash2_ring = entry.dflash2_ring.clone();
                        let mtp_last_hidden = entry.mtp_last_hidden.clone();
                        let mtp_last_hidden_gpu_slot = entry.mtp_last_hidden_gpu_slot;
                        bm.pin_blocks_nolock(&shared_blocks);
                        let new_blocks = bm.allocate_nolock(new_blocks_needed);
                        Some((
                            shared_blocks,
                            new_blocks,
                            tail_src,
                            pool_b_state,
                            ple_history,
                            dflash2_ring,
                            mtp_last_hidden,
                            mtp_last_hidden_gpu_slot,
                        ))
                    }
                };
                self.release_freed_prefix_cache_gpu_slots();
                let Some((
                    shared_blocks,
                    new_blocks,
                    tail_src,
                    pool_b_state,
                    ple_history,
                    dflash2_ring,
                    mtp_last_hidden,
                    mtp_last_hidden_gpu_slot,
                )) = alloc_attempt
                else {
                    continue;
                };

                let state_id: i64 = if let Some(sm) = self.state_manager.as_ref() {
                    let mut sm = sm.lock().unwrap();
                    if !sm.can_allocate_single_nolock() {
                        drop(sm);
                        let mut bm = self.block_manager.lock().unwrap();
                        bm.free_blocks_nolock(&shared_blocks);
                        bm.free_blocks_nolock(&new_blocks);
                        continue;
                    }
                    sm.allocate_single_nolock() as i64
                } else {
                    -1
                };

                let mut restore_ok = true;
                if let Some(src_tail) = tail_src {
                    if let Err(err) = self
                        .driver_worker
                        .ensure_kv_blocks_committed(src_tail.max(new_blocks[0]) + 1)
                        .and_then(|_| {
                            self.driver_worker
                                .clone_single_block(src_tail, new_blocks[0])
                        })
                    {
                        crate::logger::print_error_line(&format!(
                            "hybrid prefix cache tail block clone failed: {err}"
                        ));
                        restore_ok = false;
                    }
                }
                if restore_ok && state_id != -1 && !pool_b_state.is_empty() {
                    let res = match &pool_b_state {
                        PoolBSnapshotBacking::GpuSlot(snap_slot) => self
                            .driver_worker
                            .restore_pool_b_from_gpu_slot(state_id as usize, *snap_slot),
                        PoolBSnapshotBacking::Host(bytes) => self
                            .driver_worker
                            .restore_pool_b_snapshot(state_id as usize, bytes),
                        PoolBSnapshotBacking::Empty => Ok(()),
                    };
                    if let Err(err) = res {
                        crate::logger::print_error_line(&format!(
                            "hybrid prefix cache Pool B restore failed: {err}"
                        ));
                        restore_ok = false;
                    }
                }
                if restore_ok && state_id != -1 && !ple_history.is_empty() {
                    if let Some(model) = self.driver_worker.model_runner.model.as_mut() {
                        model.restore_ple_history(state_id, &ple_history);
                    }
                }
                if restore_ok && state_id != -1 {
                    if let Some(ref snap) = dflash2_ring {
                        if let Err(err) = self
                            .driver_worker
                            .dflash2_restore_slot(state_id as usize, snap)
                        {
                            crate::logger::print_error_line(&format!(
                                "hybrid prefix cache DFlash2 ring restore failed (resetting slot): {err}"
                            ));
                            self.driver_worker.dflash2_reset_slot(state_id as usize);
                        }
                    } else {
                        self.driver_worker.dflash2_reset_slot(state_id as usize);
                    }
                    let restored_mtp_gpu = if let Some(snap_slot) = mtp_last_hidden_gpu_slot {
                        match self
                            .driver_worker
                            .native_mtp_restore_slot_from_gpu(state_id as usize, snap_slot)
                        {
                            Ok(true) => true,
                            Ok(false) => false,
                            Err(err) => {
                                crate::logger::print_error_line(&format!(
                                    "hybrid prefix cache native MTP GPU restore failed (falling back): {err}"
                                ));
                                false
                            }
                        }
                    } else {
                        false
                    };
                    if !restored_mtp_gpu {
                        if let Some(ref mtp_hidden) = mtp_last_hidden {
                            if let Err(err) = self
                                .driver_worker
                                .native_mtp_restore_slot(state_id as usize, mtp_hidden)
                            {
                                crate::logger::print_error_line(&format!(
                                    "hybrid prefix cache native MTP restore failed (resetting slot): {err}"
                                ));
                                self.driver_worker.native_mtp_reset_slot(state_id as usize);
                            }
                        } else {
                            self.driver_worker.native_mtp_reset_slot(state_id as usize);
                        }
                    }
                }

                if !restore_ok {
                    if state_id != -1 {
                        self.driver_worker.dflash2_reset_slot(state_id as usize);
                        self.driver_worker.native_mtp_reset_slot(state_id as usize);
                        if let Some(sm) = self.state_manager.as_ref() {
                            sm.lock().unwrap().free_blocks_nolock(&[state_id as usize]);
                        }
                    }
                    let mut bm = self.block_manager.lock().unwrap();
                    bm.free_blocks_nolock(&shared_blocks);
                    bm.free_blocks_nolock(&new_blocks);
                    continue;
                }

                let mut block_table = Vec::with_capacity(shared_blocks.len() + new_blocks.len());
                block_table.extend_from_slice(&shared_blocks);
                block_table.extend_from_slice(&new_blocks);
                {
                    let mut seq = seq_ptr.borrow_mut();
                    seq.cache.block_table = block_table;
                    seq.cache.state_id = state_id;
                    seq.cache.num_tokens = cached_len;
                }
                let cache = self.hybrid_prefix_cache.as_mut().unwrap();
                cache.clock = cache.clock.saturating_add(1);
                cache.entries[best_idx].last_used = cache.clock;
                cache.stats.hits += 1;
                cache.stats.cached_tokens_reused += cached_len as u64;
                cache.request_hits.insert(request_id.clone(), cached_len);
                restored_cached_len = cached_len;
            }

            // Plan system-prompt boundary + periodic + turn-boundary mid-prefill checkpoints
            // when chunked prefill is enabled so both cross-conversation system+tools prefixes
            // and subsequent turns with differing assistant/role tails hit the prefix cache.
            if self.scheduler.chunked_prefill
                && prompt_tokens.len() >= min_prefix + lookahead_min
                && seq_ptr.borrow().schedule.chunk_checkpoints.is_empty()
            {
                let uncached_tail_for_tb = prompt_tokens.len().saturating_sub(restored_cached_len);
                // Under high-concurrency shared-prefix bursts (waiting >= 4, warm hit,
                // short uncached suffix < 4K), avoid splitting every request at the tail
                // `<|im_start|>assistant` boundary into two queued prefill passes; keep
                // `turn_boundary` for cold prompts, low-concurrency multi-turn coding
                // sessions (W1-W4), and long uncached tails.
                let skip_burst_turn_boundary = restored_cached_len > 0
                    && uncached_tail_for_tb < 4096
                    && waiting_count >= 4;
                let turn_boundary = if skip_burst_turn_boundary {
                    None
                } else {
                    self.im_start_token_id.and_then(|im_start| {
                        let search_start = prompt_tokens.len().saturating_sub(256);
                        prompt_tokens[search_start..]
                            .iter()
                            .rposition(|&t| t == im_start)
                            .map(|rel| search_start + rel)
                            .filter(|&pos| {
                                pos >= min_prefix
                                    && pos > restored_cached_len
                                    && pos + lookahead_min <= prompt_tokens.len()
                            })
                    })
                };
                // Qwen4 ChatML starts with short reasoning-effort system msg (~12 tokens)
                // followed by the shared system+tools prompt (~13K-15K tokens) and then the
                // first `<|im_start|>user`. The first `<|im_start|>` in [1024..=24576] marks
                // the exact end of the shared system+tools prefix across conversations.
                let sys_boundary = self.im_start_token_id.and_then(|im_start| {
                    let sys_start = 1024usize.max(min_prefix);
                    let max_pos_incl = 32_768usize
                        .min(prompt_tokens.len().saturating_sub(lookahead_min));
                    let max_pos_incl = match turn_boundary {
                        Some(tb) => max_pos_incl.min(tb.saturating_sub(min_prefix)),
                        None => max_pos_incl,
                    };
                    if sys_start > max_pos_incl || max_pos_incl >= prompt_tokens.len() {
                        return None;
                    }
                    prompt_tokens[sys_start..=max_pos_incl]
                        .iter()
                        .position(|&t| t == im_start)
                        .map(|rel| sys_start + rel)
                        .filter(|&pos| pos > restored_cached_len)
                });
                let mut checkpoints: Vec<usize> = Vec::new();
                let every = Envs::dragha_engine_prefix_cache_every_tokens();
                let skip_nonboundary = prefix_checkpoint_skip_nonboundary();
                let explicit_skip =
                    std::env::var_os("DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY").is_some();
                let gpu_pool_b_fast = self.driver_worker.pool_b_snapshot_pool_capacity() > 0;
                // On ultra-long prompts (>= 65,536 tokens, e.g. W4 420K sessions),
                // keep sparse periodic checkpoints every max(every, 32,768) tokens even
                // under the default skip_nonboundary setting. Entries share physical KV
                // blocks via `pinned_block_refs`, so a minor tail divergence still hits
                // >90% of the prompt instead of dropping to 0%.
                // When GPU-resident Pool B snapshots are active and the prompt has no
                // ChatML `<|im_start|>` boundaries (e.g. `/v1/completions`), align
                // periodic checkpoints to the chunked-prefill budget (min 4096) so we
                // never shatter a cold prefill into 256/512-token micro-chunks.
                let uncached_tail = prompt_tokens.len().saturating_sub(restored_cached_len);
                let chunk_align = (self.scheduler.max_num_batched_tokens as usize).max(4096);
                let effective_every = if every > 0 && !skip_nonboundary {
                    every
                } else if every > 0 && prompt_tokens.len() >= 65_536 {
                    every.max(32_768)
                } else if every > 0
                    && gpu_pool_b_fast
                    && !explicit_skip
                    && sys_boundary.is_none()
                    && turn_boundary.is_none()
                    && prompt_tokens.len() > chunk_align
                {
                    if restored_cached_len == 0 || uncached_tail >= chunk_align {
                        every.max(chunk_align)
                    } else {
                        0
                    }
                } else {
                    0
                };
                if effective_every > 0 {
                    let upper = turn_boundary.unwrap_or(prompt_tokens.len());
                    let min_periodic = restored_cached_len.saturating_add(min_prefix);
                    let mut m = effective_every;
                    while m < upper {
                        let ok_gap = match turn_boundary {
                            Some(tb) => m + min_prefix <= tb,
                            None => m + lookahead_min <= upper,
                        };
                        let ok_sys = sys_boundary.map_or(true, |sb| m.abs_diff(sb) >= min_prefix);
                        let ok_prev = checkpoints
                            .last()
                            .map_or(true, |&prev| m >= prev.saturating_add(min_prefix));
                        if m >= min_periodic && ok_gap && ok_sys && ok_prev {
                            checkpoints.push(m);
                        }
                        match m.checked_add(effective_every) {
                            Some(next) => m = next,
                            None => break,
                        }
                    }
                }
                if let Some(sb) = sys_boundary {
                    checkpoints.push(sb);
                }
                if let Some(tb) = turn_boundary {
                    checkpoints.push(tb);
                }
                checkpoints.sort_unstable();
                checkpoints.dedup();
                if !checkpoints.is_empty() {
                    {
                        let mut seq = seq_ptr.borrow_mut();
                        seq.schedule.chunk_checkpoints = checkpoints.iter().copied().collect();
                    }
                    if let Some(cache) = self.hybrid_prefix_cache.as_mut() {
                        cache.register_checkpoints(&request_id, checkpoints);
                    }
                }
            }
        }

        // Anti-starvation & watermark guard: evict LRU cached entries under pressure
        // so unrelated prompts or decoding sequences are never blocked by pinned KV.
        loop {
            let has_entries = self
                .hybrid_prefix_cache
                .as_ref()
                .is_some_and(|c| !c.entries.is_empty());
            if !has_entries {
                break;
            }
            let watermark_pressure =
                !self.scheduler.waiting.is_empty() && self.scheduler.get_gpu_cache_usage(0) > 0.85;
            let head_waiting_needs = self
                .scheduler
                .waiting
                .front()
                .and_then(|s| {
                    let seq = s.borrow();
                    if seq.schedule.schedulable && seq.cache.block_table.is_empty() {
                        Some(seq.get_num_blocks())
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            let running_reserve = if !self.scheduler.running.is_empty() {
                // Two blocks per running sequence covers the next decode
                // boundary plus speculative-verify growth; never let prefix
                // cache pins eat that headroom.
                self.scheduler.running.len().saturating_mul(2).max(16)
            } else {
                0
            };
            let (hard_pressure, soft_pressure) = {
                let bm = self.block_manager.lock().unwrap();
                let free = bm.get_num_free_blocks();
                (
                    free < head_waiting_needs || free < running_reserve,
                    watermark_pressure,
                )
            };
            if !hard_pressure && !soft_pressure {
                break;
            }
            let cache = self.hybrid_prefix_cache.as_mut().unwrap();
            if !hard_pressure && !cache.entries.iter().any(|e| e.last_used <= hit_clock_floor) {
                break;
            }
            let mut bm = self.block_manager.lock().unwrap();
            if cache.evict_lru_except(&mut bm, None).is_none() {
                break;
            }
        }
        self.release_freed_prefix_cache_gpu_slots();
    }

    fn capture_hybrid_prefix_cache_entries(
        &mut self,
        scheduler_outputs: &SchedulerOutputs,
        overlapped_state_ids: Option<&HashSet<i64>>,
        pre_finished_seqs: &[bool],
    ) {
        let _cap_t0 = std::time::Instant::now();
        if self.hybrid_prefix_cache.is_none() {
            return;
        }
        let block_size = self.cache_config.block_size.max(1) as usize;
        let max_entry_blocks = self
            .hybrid_prefix_cache
            .as_ref()
            .map(|c| c.max_entry_blocks)
            .unwrap_or(usize::MAX);
        for (idx, seq_ptr) in scheduler_outputs.scheduled_seqs.iter().enumerate() {
            let capture_info = {
                let seq = seq_ptr.borrow();
                let post_prefill = scheduler_outputs.prompt_run
                    && seq.schedule.status == SequenceStatus::Running
                    && seq.get_output_len() == 1;
                let post_turn = seq.is_finished();
                let cached_len = seq.cache.num_tokens;
                let is_ckpt = !post_prefill
                    && scheduler_outputs.prompt_run
                    && self
                        .hybrid_prefix_cache
                        .as_ref()
                        .is_some_and(|c| c.is_registered_checkpoint(&seq.request.request_id, cached_len));
                let post_prefill_or_ckpt = post_prefill || is_ckpt;
                if !(post_prefill_or_ckpt || post_turn) {
                    None
                } else {
                    let rid = seq.request.request_id.clone();
                    if cached_len < block_size || seq.cache.block_table.is_empty() {
                        Some((rid, false, false, post_turn, Vec::new(), Vec::new(), -1))
                    } else {
                        let used_blocks = (cached_len + block_size - 1) / block_size;
                        if used_blocks > seq.cache.block_table.len()
                            || cached_len > seq.get_token_ids().len()
                            || used_blocks > max_entry_blocks
                        {
                            Some((rid, false, false, post_turn, Vec::new(), Vec::new(), -1))
                        } else {
                            Some((
                                rid,
                                true,
                                post_prefill_or_ckpt,
                                post_turn,
                                seq.get_token_ids()[..cached_len].to_vec(),
                                seq.cache.block_table[..used_blocks].to_vec(),
                                seq.cache.state_id,
                            ))
                        }
                    }
                }
            };
            let Some((
                request_id,
                should_capture,
                post_prefill_or_ckpt,
                post_turn,
                tokens,
                blocks,
                state_id,
            )) = capture_info
            else {
                continue;
            };
            if post_turn {
                if let Some(cache) = self.hybrid_prefix_cache.as_mut() {
                    cache.remove_registered_checkpoints(&request_id);
                }
            }
            if !should_capture {
                continue;
            }
            if post_turn
                && (pre_finished_seqs.get(idx).copied().unwrap_or(false)
                    || overlapped_state_ids
                        .is_some_and(|ids| state_id >= 0 && ids.contains(&state_id)))
            {
                crate::logger::print_error_line(&format!(
                    "hybrid prefix cache post_turn capture skipped: state_id={state_id} overlapped with concurrent step"
                ));
                continue;
            }
            let tokens_head_hash = prefix_first_block_hash(&tokens);
            if let Some(existing_idx) = self
                .hybrid_prefix_cache
                .as_ref()
                .unwrap()
                .entries
                .iter()
                .position(|e| e.tokens.len() == tokens.len() && e.first_block_hash == tokens_head_hash && e.tokens == tokens)
            {
                let (needs_ring, needs_mtp_hidden, existing_gpu_slot) = {
                    let entry = &self.hybrid_prefix_cache.as_ref().unwrap().entries[existing_idx];
                    (
                        entry.dflash2_ring.is_none(),
                        entry.mtp_last_hidden.is_none() && entry.mtp_last_hidden_gpu_slot.is_none(),
                        entry.pool_b_state.gpu_slot(),
                    )
                };
                let refreshed_ring = if needs_ring
                    && state_id >= 0
                    && self.driver_worker.has_dflash2()
                {
                    let expected_len = tokens.len() as i32;
                    match self.driver_worker.dflash2_snapshot_slot(state_id as usize) {
                        Ok(Some(snap)) if snap.prefix_len == expected_len => Some(Arc::new(snap)),
                        Ok(_) => None,
                        Err(err) => {
                            crate::logger::print_error_line(&format!(
                                "hybrid prefix cache DFlash2 ring refresh skipped: {err}"
                            ));
                            None
                        }
                    }
                } else {
                    None
                };
                let mut refreshed_mtp_gpu_slot = None;
                let refreshed_mtp_hidden = if needs_mtp_hidden
                    && state_id >= 0
                    && self.driver_worker.has_native_mtp()
                {
                    let gpu_ok = if let Some(snap_slot) = existing_gpu_slot {
                        match self
                            .driver_worker
                            .native_mtp_snapshot_slot_to_gpu(state_id as usize, snap_slot)
                        {
                            Ok(true) => {
                                refreshed_mtp_gpu_slot = Some(snap_slot);
                                true
                            }
                            Ok(false) => false,
                            Err(_) => false,
                        }
                    } else {
                        false
                    };
                    if gpu_ok {
                        None
                    } else {
                        match self
                            .driver_worker
                            .native_mtp_snapshot_slot(state_id as usize)
                        {
                            Ok(Some(bytes)) => Some(Arc::new(bytes)),
                            Ok(None) => None,
                            Err(err) => {
                                crate::logger::print_error_line(&format!(
                                    "hybrid prefix cache native MTP hidden refresh skipped: {err}"
                                ));
                                None
                            }
                        }
                    }
                } else {
                    None
                };
                let cache = self.hybrid_prefix_cache.as_mut().unwrap();
                cache.clock = cache.clock.saturating_add(1);
                cache.entries[existing_idx].last_used = cache.clock;
                if let Some(ring) = refreshed_ring {
                    cache.entries[existing_idx].dflash2_ring = Some(ring);
                    cache.enforce_dflash2_ring_cap();
                }
                if let Some(slot) = refreshed_mtp_gpu_slot {
                    cache.entries[existing_idx].mtp_last_hidden_gpu_slot = Some(slot);
                }
                if let Some(mtp_hidden) = refreshed_mtp_hidden {
                    cache.entries[existing_idx].mtp_last_hidden = Some(mtp_hidden);
                }
                continue;
            }

            // If the cache is already at `max_entries`, evict LRU first so its GPU
            // Pool B snapshot slot (if any) is recycled immediately for this capture.
            {
                let needs_room = self
                    .hybrid_prefix_cache
                    .as_ref()
                    .is_some_and(|c| c.entries.len() >= c.max_entries);
                if needs_room {
                    let mut bm = self.block_manager.lock().unwrap();
                    if let Some(cache) = self.hybrid_prefix_cache.as_mut() {
                        while cache.entries.len() >= cache.max_entries {
                            if cache.evict_lru_except(&mut bm, None).is_none() {
                                break;
                            }
                        }
                    }
                    drop(bm);
                    self.release_freed_prefix_cache_gpu_slots();
                }
            }

            let pool_b_state = if state_id >= 0 {
                if let Some(snap_slot) = self.driver_worker.allocate_pool_b_snapshot_slot() {
                    match self
                        .driver_worker
                        .capture_pool_b_to_gpu_slot(state_id as usize, snap_slot)
                    {
                        Ok(()) => PoolBSnapshotBacking::GpuSlot(snap_slot),
                        Err(err) => {
                            self.driver_worker.free_pool_b_snapshot_slot(snap_slot);
                            crate::logger::print_error_line(&format!(
                                "hybrid prefix cache GPU Pool B capture failed (falling back to host): {err}"
                            ));
                            match self
                                .driver_worker
                                .capture_pool_b_snapshot(state_id as usize)
                            {
                                Ok(bytes) if bytes.is_empty() => PoolBSnapshotBacking::Empty,
                                Ok(bytes) => PoolBSnapshotBacking::Host(bytes),
                                Err(host_err) => {
                                    crate::logger::print_error_line(&format!(
                                        "hybrid prefix cache Pool B capture skipped: {host_err}"
                                    ));
                                    continue;
                                }
                            }
                        }
                    }
                } else {
                    match self
                        .driver_worker
                        .capture_pool_b_snapshot(state_id as usize)
                    {
                        Ok(bytes) if bytes.is_empty() => PoolBSnapshotBacking::Empty,
                        Ok(bytes) => PoolBSnapshotBacking::Host(bytes),
                        Err(err) => {
                            crate::logger::print_error_line(&format!(
                                "hybrid prefix cache Pool B capture skipped: {err}"
                            ));
                            continue;
                        }
                    }
                }
            } else {
                PoolBSnapshotBacking::Empty
            };
            let ple_history = if state_id >= 0 {
                self.driver_worker
                    .model_runner
                    .model
                    .as_ref()
                    .and_then(|m| m.snapshot_ple_history(state_id))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };

            let cached_len = tokens.len();
            let dflash2_ring = if state_id >= 0 && self.driver_worker.has_dflash2() {
                match self.driver_worker.dflash2_snapshot_slot(state_id as usize) {
                    Ok(Some(snap)) if snap.prefix_len == cached_len as i32 => Some(Arc::new(snap)),
                    Ok(Some(snap)) => {
                        crate::logger::print_error_line(&format!(
                            "hybrid prefix cache DFlash2 ring snapshot skipped: prefix_len={} != cached_len={cached_len}",
                            snap.prefix_len
                        ));
                        None
                    }
                    Ok(None) => None,
                    Err(err) => {
                        crate::logger::print_error_line(&format!(
                            "hybrid prefix cache DFlash2 ring snapshot skipped: {err}"
                        ));
                        None
                    }
                }
            } else {
                None
            };
            let mut mtp_last_hidden_gpu_slot = None;
            let mtp_last_hidden = if state_id >= 0 && self.driver_worker.has_native_mtp() {
                let gpu_ok = if let Some(snap_slot) = pool_b_state.gpu_slot() {
                    match self
                        .driver_worker
                        .native_mtp_snapshot_slot_to_gpu(state_id as usize, snap_slot)
                    {
                        Ok(true) => {
                            mtp_last_hidden_gpu_slot = Some(snap_slot);
                            true
                        }
                        Ok(false) => false,
                        Err(err) => {
                            crate::logger::print_error_line(&format!(
                                "hybrid prefix cache native MTP GPU hidden snapshot failed (falling back): {err}"
                            ));
                            false
                        }
                    }
                } else {
                    false
                };
                if gpu_ok {
                    None
                } else {
                    match self
                        .driver_worker
                        .native_mtp_snapshot_slot(state_id as usize)
                    {
                        Ok(Some(bytes)) => Some(Arc::new(bytes)),
                        Ok(None) => None,
                        Err(err) => {
                            crate::logger::print_error_line(&format!(
                                "hybrid prefix cache native MTP hidden snapshot skipped: {err}"
                            ));
                            None
                        }
                    }
                }
            } else {
                None
            };
            let (blocks_to_pin, pinned_blocks) =
                if post_prefill_or_ckpt && !post_turn && (cached_len % block_size != 0) {
                    let full_blocks = cached_len / block_size;
                    let orig_tail = blocks[full_blocks];
                    let snapshot_tail = {
                        let mut bm = self.block_manager.lock().unwrap();
                        if !bm.can_allocate_single_nolock() {
                            if let Some(slot) = pool_b_state.gpu_slot() {
                                self.driver_worker.free_pool_b_snapshot_slot(slot);
                            }
                            crate::logger::print_error_line(
                                "hybrid prefix cache post_prefill partial tail capture skipped: no free block available",
                            );
                            continue;
                        }
                        bm.allocate_nolock(1)[0]
                    };
                    if let Err(err) = self
                        .driver_worker
                        .ensure_kv_blocks_committed(orig_tail.max(snapshot_tail) + 1)
                        .and_then(|_| {
                            self.driver_worker
                                .clone_single_block(orig_tail, snapshot_tail)
                        })
                    {
                        if let Some(slot) = pool_b_state.gpu_slot() {
                            self.driver_worker.free_pool_b_snapshot_slot(slot);
                        }
                        crate::logger::print_error_line(&format!(
                            "hybrid prefix cache post_prefill tail block clone failed: {err}"
                        ));
                        self.block_manager
                            .lock()
                            .unwrap()
                            .free_blocks_nolock(&[snapshot_tail]);
                        continue;
                    }
                    let mut pinned = Vec::with_capacity(blocks.len());
                    pinned.extend_from_slice(&blocks[..full_blocks]);
                    pinned.push(snapshot_tail);
                    (full_blocks, pinned)
                } else {
                    let full_len = blocks.len();
                    (full_len, blocks)
                };

            let cache = self.hybrid_prefix_cache.as_mut().unwrap();
            let mut bm = self.block_manager.lock().unwrap();
            if blocks_to_pin > 0 {
                bm.pin_blocks_nolock(&pinned_blocks[..blocks_to_pin]);
            }
            cache.clock = cache.clock.saturating_add(1);
            let last_used = cache.clock;
            cache.record_pinned_blocks(&pinned_blocks);
            let first_block_hash = prefix_first_block_hash(&tokens);
            cache.entries.push(HybridPrefixCacheEntry {
                tokens,
                first_block_hash,
                pinned_blocks,
                pool_b_state,
                ple_history,
                dflash2_ring,
                mtp_last_hidden,
                mtp_last_hidden_gpu_slot,
                last_used,
            });
            while cache.entries.len() > cache.max_entries {
                if cache.evict_lru_except(&mut bm, None).is_none() {
                    break;
                }
            }
            while cache.total_pinned_blocks() > cache.max_total_pinned_blocks {
                if cache.evict_lru_except(&mut bm, None).is_none() {
                    break;
                }
            }
            cache.enforce_dflash2_ring_cap();
            cache.refresh_counts();
            drop(bm);
            self.release_freed_prefix_cache_gpu_slots();
        }
        if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() {
            eprintln!("[phase-cap] capture_hybrid total={}us", _cap_t0.elapsed().as_micros());
        }
    }

    fn step_state_will_finish_any_seq(&self, step_state: &WorkerStepState) -> bool {
        if step_state.is_placeholder {
            return false;
        }
        let Some(scheduler_outputs) = step_state.scheduler_outputs.as_ref() else {
            return false;
        };
        if scheduler_outputs.scheduled_seqs.is_empty() {
            return false;
        }
        let output = &step_state.sampler_output;
        let output_token_ids = output.token_ids();
        if output_token_ids.len() != scheduler_outputs.scheduled_seqs.len() {
            return true;
        }
        let accepted = output.accepted_token_ids().map(Vec::as_slice).unwrap_or(&[]);
        let has_accepted_tokens = !accepted.is_empty();
        let so_status = output.so_status.as_deref();
        let mut flat_offset = 0usize;

        for (i, seq_ptr) in scheduler_outputs.scheduled_seqs.iter().enumerate() {
            let seq = seq_ptr.borrow();
            if seq.is_finished() {
                return true;
            }
            let seqlen_q = scheduler_outputs
                .seqlens_q
                .get(i)
                .copied()
                .unwrap_or(0)
                .max(0) as usize;
            if seq.schedule.status == SequenceStatus::Waiting && seq.cache.block_table.is_empty() {
                if has_accepted_tokens {
                    flat_offset += seqlen_q;
                }
                continue;
            }
            let optimistic_num_tokens = seq.cache.num_tokens + seqlen_q;
            let prefill_finish_or_is_decode =
                !scheduler_outputs.prompt_run || optimistic_num_tokens >= seq.input.tokens.get_len();
            if !prefill_finish_or_is_decode {
                if has_accepted_tokens {
                    flat_offset += seqlen_q;
                }
                continue;
            }
            let eff_so_status = so_status
                .and_then(|s| s.get(i).copied())
                .unwrap_or(seq.structured_output.status);
            if eff_so_status == -1 {
                return true;
            }

            let mut cur_len = seq.input.tokens.get_len();
            let mut cur_output_len = seq.get_output_len();
            let max_len = self
                .scheduler
                .max_model_len
                .min(self.scheduler.runtime_max_model_len);
            let mut will_stop_after_token = |tid: i32| -> bool {
                cur_len += 1;
                cur_output_len += 1;
                (!seq.generation.stopping.ignore_eos
                    && cur_output_len as i32 >= seq.generation.stopping.min_tokens
                    && tid == self.scheduler.eos_token_id)
                    || cur_len as i32 >= max_len
                    || cur_output_len as i32 >= seq.generation.stopping.max_tokens
            };
            if has_accepted_tokens {
                let num_draft_i = seqlen_q.saturating_sub(1);
                for j in 0..num_draft_i {
                    let Some(&tid) = accepted.get(flat_offset + j) else {
                        break;
                    };
                    if tid == -1 {
                        break;
                    }
                    if will_stop_after_token(tid) {
                        return true;
                    }
                }
                flat_offset += seqlen_q;
            }
            if will_stop_after_token(output_token_ids[i]) {
                return true;
            }
        }
        false
    }

    /// Configure zero-weight prompt-lookup speculative drafting.
    pub fn enable_prompt_lookup_spec(&mut self, mut config: PromptLookupConfig) {
        config.enabled = true;
        self.prompt_lookup_proposer = PromptLookupProposer::new(config);
    }

    /// Return current [`PromptLookupStats`].
    pub fn prompt_lookup_stats(&self) -> PromptLookupStats {
        self.prompt_lookup_proposer.stats()
    }

    /// Propose draft continuation tokens for `context_tokens` using the engine's
    /// zero-weight prompt-lookup proposer.
    pub fn propose_prompt_lookup_draft(
        &mut self,
        context_tokens: &[i32],
        max_draft: Option<usize>,
    ) -> PromptLookupDraft {
        self.prompt_lookup_proposer.propose(context_tokens, max_draft)
    }

    /// Configure opt-in agentic LPM scheduling, anti-starvation, and chunked-prefill
    /// decode-priority interleaving guard on the engine scheduler.
    pub fn set_agentic_scheduler_config(&mut self, config: AgenticSchedulerConfig) {
        self.scheduler.set_agentic_config(config);
    }

    /// Return current [`AgenticSchedulerStats`].
    pub fn agentic_scheduler_stats(&self) -> AgenticSchedulerStats {
        self.scheduler.agentic_stats()
    }

    /// Configure the bounded Host-RAM secondary KV offload pool on `CacheEngine`.
    pub fn configure_host_kv_cache(&mut self, host_kv_cache_bytes: usize) {
        if let Some(cache_engine) = self.driver_worker.cache_engine.as_mut() {
            cache_engine.configure_host_kv_cache(host_kv_cache_bytes);
        }
    }

    /// Return Host-RAM secondary KV offload metrics from `CacheEngine`, if allocated.
    pub fn host_kv_metrics(&self) -> Option<HostKvOffloadMetrics> {
        self.driver_worker
            .cache_engine
            .as_ref()
            .map(|ce| ce.host_kv_metrics())
    }

    /// Demote any newly evicted [`KvSegmentCache`] blocks to `CacheEngine`'s
    /// Host-RAM secondary KV pool and update `BlockManager` host-tier index.
    pub fn sync_evicted_kv_to_host(&mut self) {
        let Some(seg_cache) = self.kv_segment_cache.as_mut() else {
            return;
        };
        let evicted = seg_cache.drain_evicted_blocks();
        if evicted.is_empty() {
            return;
        }
        let host_enabled = self
            .driver_worker
            .cache_engine
            .as_ref()
            .is_some_and(|ce| ce.host_kv_pool.is_enabled());
        let mut to_free: Vec<usize> = Vec::with_capacity(evicted.len());
        if host_enabled {
            let Some(cache_engine) = self.driver_worker.cache_engine.as_mut() else {
                return;
            };
            let mut bm = self.block_manager.lock().unwrap();
            for ev in evicted {
                if !ev.is_suffix {
                    // Demote BEFORE releasing the block to the allocator. The
                    // segment cache keeps evicted blocks pinned (defer flag)
                    // until this point, so no reuse can race the D2H copy.
                    if let Ok(true) = cache_engine.demote_gpu_block_to_host(
                        ev.block_id,
                        ev.key,
                        ev.prefix_depth,
                        ev.priority as u8,
                    ) {
                        bm.register_host_prefix_hash(ev.key);
                    }
                }
                if ev.block_id > 0 {
                    to_free.push(ev.block_id);
                }
            }
            if !to_free.is_empty() {
                bm.free_blocks_nolock(&to_free);
            }
        } else {
            // Host/disk tier disabled (or disk-only states now report
            // is_enabled()): still release the deferred blocks.
            let ids: Vec<usize> = evicted
                .into_iter()
                .filter(|ev| ev.block_id > 0)
                .map(|ev| ev.block_id)
                .collect();
            if !ids.is_empty() {
                self.block_manager
                    .lock()
                    .unwrap()
                    .free_blocks_nolock(&ids);
            }
        }
    }

    /// Install a [`BudgetMeterRouter`] to route incoming requests and enforce token budgets.
    pub fn set_budget_router(&mut self, router: BudgetMeterRouter) {
        self.budget_router = Some(router);
    }

    /// Enable automatic `<think>...</think>` closure guards for newly added requests.
    pub fn enable_reasoning_readout_guard(
        &mut self,
        open_tokens: Vec<i32>,
        close_tokens: Vec<i32>,
        answer_reserve: usize,
    ) {
        self.default_readout_guard = Some((open_tokens, close_tokens, answer_reserve));
    }

    /// Audit critical control tags for multi-token BPE splits under this engine's tokenizer.
    pub fn audit_control_tags(&self, tags: &[&str]) -> Vec<ControlTagAudit> {
        audit_control_tag_bpe(self.tokenizer.as_ref(), tags)
    }

    /// Middle-history compaction is disabled for Qwen4's hybrid GDN+QSA cache
    /// because it invalidates causal GDN recurrent state; fails closed so the
    /// caller re-prefills safely instead.
    pub fn compact_sequence_context(
        &mut self,
        _request_id: &str,
        _drop_token_start: usize,
        _drop_token_end: usize,
        _summary_tokens: &[i32],
    ) -> Result<CompactionStats, String> {
        Err("compact_sequence_context is disabled: middle compaction invalidates causal GDN recurrent state; re-prefill safely instead".to_string())
    }

    /// `model_config.get_vocab_size()`.
    pub fn vocab_size(&self) -> usize {
        self.model_metadata.vocab_size.max(0) as usize
    }

    /// `get_hf_tokenizer()` accessor.
    pub fn get_tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    /// Inject a structured-output builder (`so_matcher_builder` property).
    pub fn set_so_matcher_builder(&mut self, builder: SOMatcherBuilder) {
        self.so_matcher_builder = Some(builder);
    }

    /// `so_builder_has_pending`.
    pub fn so_builder_has_pending(&self) -> bool {
        self.so_matcher_builder
            .as_ref()
            .map(SOMatcherBuilder::has_pending)
            .unwrap_or(false)
    }

    /// `add_request`.
    pub fn add_request(&mut self, request: AddRequest) -> Result<Option<SequencePtr>, String> {
        let _phase_t0 = std::time::Instant::now();
        let AddRequest {
            user_id,
            request_id,
            sampling_params,
            prompt_token_ids,
            arrival_time,
            extra,
            enqueue,
            chunk_checkpoints,
        } = request;

        let mut sampling_params = sampling_params.unwrap_or_default();
        sampling_params.eos_id = self.eos_id as i64;

        if let Some(router) = self.budget_router.as_mut() {
            let decision = router.route_and_clamp(prompt_token_ids.len(), &mut sampling_params)?;
            self.last_route_decisions
                .push((request_id.clone(), decision));
        }

        let arrival_time = arrival_time.unwrap_or_else(perf_counter);
        let _ = &extra;
        if prompt_token_ids.is_empty() {
            return Err("prompt must not be empty".to_string());
        }

        let vocab_size = self.vocab_size() as i32;
        let seq_id = self.seq_counter.next().expect("counter is infinite");
        let golden_token_ids = sampling_params.golden_token_ids.clone().unwrap_or_default();

        let max_valid_token_id = vocab_size + 5; // text-only; no vision token extension
        let min_token_id = *prompt_token_ids.iter().min().unwrap();
        let max_token_id = *prompt_token_ids.iter().max().unwrap();
        if min_token_id < 0 || max_token_id >= max_valid_token_id {
            crate::logger::print_error_line(&format!(
                "Drop request {request_id} from user_id={user_id} due to invalid token \
                 (min={min_token_id}, max={max_token_id}, expected in [0, {max_valid_token_id}))"
            ));
            return Ok(None);
        }

        // Admission / backpressure: reject cleanly instead of growing the
        // queue or entering the scheduler with a request that can never be
        // allocated. `max_queued_requests` bounds only queued (waiting)
        // requests; active sessions are already bounded by max_num_seqs and
        // the KV admission watermark.
        if enqueue
            && self.max_queued_requests > 0
            && self.scheduler.waiting.len() >= self.max_queued_requests
        {
            self.admission_rejections = self.admission_rejections.saturating_add(1);
            return Err(format!(
                "engine overloaded: queued request limit reached ({}/{}); retry later",
                self.scheduler.waiting.len(),
                self.max_queued_requests
            ));
        }
        if enqueue && self.max_queued_tokens > 0 {
            let queued_tokens: usize = self
                .scheduler
                .waiting
                .iter()
                .map(|s| s.borrow().get_len())
                .sum();
            if queued_tokens.saturating_add(prompt_token_ids.len()) > self.max_queued_tokens {
                self.admission_rejections = self.admission_rejections.saturating_add(1);
                return Err(format!(
                    "engine overloaded: queued token budget reached ({}+{} > {}); retry later",
                    queued_tokens,
                    prompt_token_ids.len(),
                    self.max_queued_tokens
                ));
            }
        }
        let admission_block_size = self.cache_config.block_size.max(1) as usize;
        let prompt_blocks = (prompt_token_ids.len() + admission_block_size - 1)
            / admission_block_size;
        if prompt_blocks >= self.kv_capacity_blocks {
            self.admission_rejections = self.admission_rejections.saturating_add(1);
            return Err(format!(
                "request {request_id} requires {prompt_blocks} KV blocks (prompt {} tokens), \
                 exceeding engine KV capacity of {} usable blocks",
                prompt_token_ids.len(),
                self.kv_capacity_blocks.saturating_sub(1)
            ));
        }

        let block_size = self.cache_config.block_size.max(1) as usize;
        let input = SequenceInput {
            tokens: SequenceData::new(prompt_token_ids),
            ..Default::default()
        };
        let cache = KvCacheState {
            block_size,
            state_id: -1,
            ..Default::default()
        };
        let seq = Sequence::new(
            SequenceRequest {
                seq_id,
                request_id: request_id.clone(),
                user_id: user_id.clone(),
                arrival_time,
            },
            input,
            sampling_params.clone(),
            cache,
            MtpState {
                golden_tokens: if golden_token_ids.is_empty() {
                    None
                } else {
                    Some(golden_token_ids)
                },
                ..Default::default()
            },
            StructuredOutputState::default(),
            SequenceScheduleState {
                schedulable: true,
                ..Default::default()
            },
        );
        let seq_ptr: SequencePtr = Rc::new(RefCell::new(seq));

        let mut so_pending = false;
        if let Some(so_args) = sampling_params.so_args.as_ref() {
            let raw = so_args.raw.clone().unwrap_or(serde_json::Value::Null);
            if !enqueue {
                // Callers that drive scheduling themselves cannot rely on `pump`.
                match self.so_matcher_builder.as_ref() {
                    Some(builder) => {
                        let matcher = builder
                            .build(&raw, &[])
                            .map_err(|err| format!("structured output build failed: {err}"))?;
                        seq_ptr.borrow_mut().structured_output.matcher =
                            Some(Arc::new(Mutex::new(matcher)));
                    }
                    None => {
                        return Err("structured output requires an injected SOMatcherBuilder \
                             (xgrammar is not linked); call set_so_matcher_builder first"
                            .to_string())
                    }
                }
            } else {
                // The async `submit` path needs `Send` sequences; build inline
                // (README/port report documents this deviation). Keep `status = 0`
                // until `is_last_prompt_chunk` in `step()`.
                match self.so_matcher_builder.as_ref() {
                    Some(builder) => {
                        let matcher = builder
                            .build(&raw, &[])
                            .map_err(|err| format!("structured output build failed: {err}"))?;
                        seq_ptr.borrow_mut().structured_output.matcher =
                            Some(Arc::new(Mutex::new(matcher)));
                    }
                    None => {
                        return Err("structured output requires an injected SOMatcherBuilder \
                             (xgrammar is not linked); call set_so_matcher_builder first"
                            .to_string())
                    }
                }
                so_pending = false;
            }
        }
        let _ = so_pending;

        if let Some(checkpoints) = chunk_checkpoints {
            let mut seq = seq_ptr.borrow_mut();
            seq.schedule.chunk_checkpoints = checkpoints.into_iter().collect::<VecDeque<_>>();
        }

        if enqueue {
            let aborted = seq_ptr
                .borrow()
                .structured_output
                .matcher
                .as_ref()
                .map(|matcher| matcher.lock().unwrap().is_aborted())
                .unwrap_or(false);
            if aborted {
                seq_ptr.borrow_mut().schedule.status = SequenceStatus::FinishedSoFailed;
            }
            if let Some((open_t, close_t, reserve)) = &self.default_readout_guard {
                self.readout_guards.insert(
                    request_id.clone(),
                    ReasoningReadoutGuard::new(open_t.clone(), close_t.clone(), *reserve),
                );
            }
            self.scheduler.add_sequence(seq_ptr.clone());
        }
        if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() {
            eprintln!("[phase] add_request done in {}ms req={request_id}", _phase_t0.elapsed().as_millis());
        }
        Ok(Some(seq_ptr))
    }

    /// `abort_request`. Returns `(num aborted seqs, sum aborted tokens)`.
    pub fn abort_request(&mut self, request_ids: &[String]) -> (usize, usize) {
        if !request_ids.is_empty()
            && self
                .scheduler
                .prefill_inflight
                .iter()
                .any(|seq| request_ids.contains(&seq.borrow().request.request_id))
        {
            // Finish local KV/state writes before aborting and returning image buffers.
            let _ = self.flush_inflight_reqs();
        }
        let mut candidate_state_ids: Vec<i64> = Vec::new();
        for seq in self
            .scheduler
            .waiting
            .iter()
            .chain(self.scheduler.running.iter())
            .chain(self.scheduler.prefill_inflight.iter())
        {
            let s = seq.borrow();
            if request_ids.contains(&s.request.request_id) && s.cache.state_id >= 0 {
                candidate_state_ids.push(s.cache.state_id);
            }
        }
        let seqs = self.scheduler.abort_sequence(request_ids);
        for sid in candidate_state_ids {
            let still_live = self
                .state_manager
                .as_ref()
                .is_some_and(|sm| sm.lock().unwrap().is_live_nolock(sid as usize));
            if !still_live {
                self.driver_worker.dflash2_reset_slot(sid as usize);
                self.driver_worker.native_mtp_reset_slot(sid as usize);
            }
        }
        let tokens = seqs.iter().map(|s| s.borrow().get_len()).sum();
        (seqs.len(), tokens)
    }

    /// `get_num_unfinished_requests`.
    pub fn get_num_unfinished_requests(&self) -> usize {
        self.scheduler.get_num_unfinished_seqs()
            + self
                .so_matcher_builder
                .as_ref()
                .map(SOMatcherBuilder::get_num_pending)
                .unwrap_or(0)
    }

    /// `has_unfinished_requests`. `FIXME(gpu)`: the DP all-reduce is a no-op.
    pub fn has_unfinished_requests(&self) -> bool {
        self.scheduler.has_unfinished_seqs() || self.so_builder_has_pending()
    }

    /// `get_nextn_pad_token_ids`.
    pub fn get_nextn_pad_token_ids(&self) -> Vec<i32> {
        get_nextn_pad_token_ids(self.vocab_size())
    }

    /// `_process_model_outputs`.
    pub fn _process_model_outputs(
        &mut self,
        output: &SamplerOutput,
        scheduler_outputs: &mut SchedulerOutputs,
    ) -> Result<Vec<RequestOutput>, String> {
        self.process_model_outputs_inner(output, scheduler_outputs, None)
    }

    fn process_model_outputs_inner(
        &mut self,
        output: &SamplerOutput,
        scheduler_outputs: &mut SchedulerOutputs,
        overlapped_state_ids: Option<&HashSet<i64>>,
    ) -> Result<Vec<RequestOutput>, String> {
        let num_reqs = output.token_ids().len();
        let nextn = self.scheduler.nextn.max(0);
        let use_nextn = Envs::dragha_engine_use_nextn_decode() > 0;

        let (flat_nextn, flat_confidence) = match output.next_n_token_ids() {
            Some(rows) => (
                rows.iter().flatten().copied().collect::<Vec<i32>>(),
                output.predict_tokens.flat_confidence_rates(),
            ),
            None => {
                let mut flat = Vec::new();
                if self.engine_type == EngineType::Normal {
                    let pad = self.get_nextn_pad_token_ids();
                    if nextn > 0 {
                        if use_nextn {
                            for _ in 0..num_reqs {
                                flat.extend_from_slice(&pad);
                            }
                        } else {
                            flat.extend_from_slice(&pad);
                        }
                    }
                }
                (flat, None)
            }
        };
        process_mtp_info(
            scheduler_outputs,
            use_nextn,
            &flat_nextn,
            nextn,
            flat_confidence.as_deref(),
        );

        let pre_finished_seqs: Vec<bool> = scheduler_outputs
            .scheduled_seqs
            .iter()
            .map(|s| s.borrow().is_finished())
            .collect();
        let accepted = output.accepted_token_ids().cloned().unwrap_or_default();
        let token_ids = output.token_ids().to_vec();
        let so_status = output.so_status.clone();
        let (first_token_latencies, pushed_tokens_before_finish) = self.scheduler.process_outputs(
            scheduler_outputs,
            &accepted,
            &token_ids,
            so_status.as_deref(),
        );

        // Accumulate prompt-logprob chunk rows (appended once per prefill
        // chunk, in schedule order) so chunked prefill yields the same
        // complete per-token scores as a single prefill. The runner emits, per
        // chunk, scores for prompt tokens (chunk_start, chunk_end].
        // Validation is per-request (see `accumulate_prompt_logprob_chunk`):
        // this runs after the scheduler has mutated state, so a missing or
        // short row discards only that request's scores instead of failing
        // the step for the whole batch. `build_request_outputs` stays
        // fail-closed: it attaches scores only when the accumulated count
        // is complete.
        if scheduler_outputs.prompt_run {
            let rows = output.prompt_logprobs.as_ref();
            for (i, seq_ptr) in scheduler_outputs.scheduled_seqs.iter().enumerate() {
                if pre_finished_seqs.get(i).copied().unwrap_or(false) {
                    continue;
                }
                let pushed = pushed_tokens_before_finish.get(i).copied().unwrap_or(0);
                let chunk_scores = rows
                    .and_then(|rows| rows.get(i))
                    .and_then(|row| row.as_deref());
                let mut seq = seq_ptr.borrow_mut();
                if seq.get_output_len() <= 1 {
                    accumulate_prompt_logprob_chunk(&mut seq, chunk_scores, pushed);
                }
            }
        }

        let now = perf_counter();
        let request_outputs =
            build_request_outputs(scheduler_outputs, output, &pushed_tokens_before_finish);
        for out in &request_outputs {
            if let Some(guard) = self.readout_guards.get_mut(&out.request_id) {
                guard.observe_token(out.token_id);
            }
            if out.finished {
                self.readout_guards.remove(&out.request_id);
            }
        }
        if self.prompt_lookup_proposer.is_enabled() {
            let no_mtp_weights = output.next_n_token_ids().is_none();
            for (idx, seq_ptr) in scheduler_outputs.scheduled_seqs.iter().enumerate() {
                let mut seq = seq_ptr.borrow_mut();
                let rid = seq.request.request_id.clone();
                let pushed = pushed_tokens_before_finish
                    .get(idx)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize;
                if pushed > 0 {
                    let toks = seq.get_token_ids();
                    let start = toks.len().saturating_sub(pushed);
                    self.prompt_lookup_proposer
                        .verify_request_tokens(&rid, &toks[start..]);
                }
                if seq.is_finished() {
                    self.prompt_lookup_proposer.clear_request(&rid);
                } else {
                    let draft = self.prompt_lookup_proposer.propose_for_sequence(&seq, None);
                    if self.scheduler.nextn > 0
                        && no_mtp_weights
                        && !draft.tokens.is_empty()
                        && !seq.mtp.draft_tokens.is_empty()
                    {
                        let copy_len = draft.tokens.len().min(seq.mtp.draft_tokens.len());
                        seq.mtp.draft_tokens[..copy_len]
                            .copy_from_slice(&draft.tokens[..copy_len]);
                    }
                }
            }
        }
        if let Some(seg_cache) = self.kv_segment_cache.as_mut() {
            let mut bm = self.block_manager.lock().unwrap();
            for seq_ptr in &scheduler_outputs.scheduled_seqs {
                let seq = seq_ptr.borrow();
                if seq.is_finished() && !seq.cache.block_table.is_empty() {
                    seg_cache.register_sequence_blocks_with_priority(
                        &mut bm,
                        seq.get_token_ids(),
                        &seq.cache.block_table,
                        seq.cache.block_size.max(1),
                        1,
                        RetentionPriority::High,
                    );
                }
            }
        }
        self.sync_evicted_kv_to_host();
        self.capture_hybrid_prefix_cache_entries(
            scheduler_outputs,
            overlapped_state_ids,
            &pre_finished_seqs,
        );
        let (_freed_finished, output_len, prompt_len, payload_len_x) =
            get_finished_seqs_info(scheduler_outputs);
        // `process_outputs` flips sequence status to FINISHED_*; the scheduler
        // then frees those sequences on the *next* schedule. Count only outputs
        // that finished in this step to avoid double counting on that later
        // placeholder step.
        let num_finished = request_outputs.iter().filter(|o| o.finished).count() as i32;
        if num_finished > 0 {
            self.num_finished_completion += num_finished as i64;
            self.finished_payload.push((
                now,
                (num_finished, output_len, prompt_len, payload_len_x),
                self.generate_step,
            ));
        }

        if self.log_stats {
            let step_stats = StepStats {
                prompt_run: scheduler_outputs.prompt_run,
                num_seqs: scheduler_outputs.num_scheduled_seqs() as i64,
                num_batched_tokens: scheduler_outputs.num_batched_tokens as i64,
                sum_seqlen_qxk: scheduler_outputs.sum_seqlen_qxk,
                max_seqlen_k: scheduler_outputs.max_seqlen_k as i64,
                min_seqlen_k: scheduler_outputs.min_seqlen_k as i64,
                attn_tflops: scheduler_outputs.attn_tflops,
                total_tflops: scheduler_outputs.total_tflops,
                first_token_latencies,
                num_cached_tokens_gpu: scheduler_outputs.num_cached_tokens_gpu as i64,
                num_generated_tokens: output.num_generated_tokens.clone(),
                num_verified_tokens: output.num_verified_tokens.clone(),
                predicted_accept_rates: output.predicted_accept_rates.clone(),
                moe_load_balance_ratio: output.moe_load_balance_ratio,
            };
            self.step_stats_history.push(step_stats);
        }

        // Pool lifetime: the returned values are released next step.
        self.request_output_pool.allocated += request_outputs.len();
        self.deferred_release
            .collect_request_outputs(request_outputs.clone());
        Ok(request_outputs)
    }

    /// `do_copy_state`: copy the given sequences' GPU state into `copy_state`.
    pub fn do_copy_state(&mut self, seqs: &[SequencePtr]) {
        let Some(copy_state) = self.copy_state.as_mut() else {
            return;
        };
        let Some(gpu_states) = self.driver_worker.gpu_states() else {
            return;
        };
        let slot = self
            .cache_config
            .bytes_of_state_per_seqs
            .unwrap_or(0)
            .max(0) as usize;
        if slot == 0 {
            return;
        }
        for seq in seqs {
            let state_id = seq.borrow().cache.state_id;
            if state_id != -1 {
                let id = state_id as usize;
                let start = id * slot;
                if start + slot <= copy_state.len() && start + slot <= gpu_states.len() {
                    copy_state[start..start + slot]
                        .copy_from_slice(&gpu_states[start..start + slot]);
                    let mut seq = seq.borrow_mut();
                    seq.cache.last_copy_state_token_idx = seq.cache.num_tokens;
                }
            }
        }
    }

    /// `init_pd_split`. Virtual hook; no PD split in the CPU port.
    pub fn init_pd_split(&mut self) {}

    /// `finalize_seq`: release a finished sequence's blocks/MTP slot.
    pub fn finalize_seq(&mut self, seq: &SequencePtr) {
        let (request_id, state_id) = {
            let s = seq.borrow();
            (s.request.request_id.clone(), s.cache.state_id)
        };
        if let Some(cache) = self.hybrid_prefix_cache.as_mut() {
            cache.remove_registered_checkpoints(&request_id);
        }
        self.scheduler.forget_request_metadata(&request_id);
        {
            let mut borrowed = seq.borrow_mut();
            self.scheduler.free_seq(&mut borrowed);
        }
        if state_id >= 0 {
            let still_live = self
                .state_manager
                .as_ref()
                .is_some_and(|sm| sm.lock().unwrap().is_live_nolock(state_id as usize));
            if !still_live {
                self.driver_worker.dflash2_reset_slot(state_id as usize);
                self.driver_worker.native_mtp_reset_slot(state_id as usize);
            }
        }
    }

    /// `post_schedule`. Virtual hook.
    pub fn post_schedule(&mut self, _scheduler_outputs: &SchedulerOutputs) {}

    /// `should_copy_state`. Virtual hook.
    pub fn should_copy_state(&self, _seq: &SequencePtr) -> bool {
        false
    }

    /// `do_save_kvcache`. Virtual hook (PE/CE save path).
    pub fn do_save_kvcache(&mut self, _scheduled: &[SequencePtr], _finished: &[SequencePtr]) {}

    /// `pe_prepare_save_kvcache`. Virtual hook.
    pub fn pe_prepare_save_kvcache(
        &mut self,
        _scheduled: &[SequencePtr],
        _finished: &[SequencePtr],
    ) {
    }

    /// `pe_do_save_kvcache`. Virtual hook.
    pub fn pe_do_save_kvcache(&mut self, _scheduled: &[SequencePtr], _finished: &[SequencePtr]) {}

    /// `process_output`. Virtual hook.
    pub fn process_output(&mut self, _output: &[u64]) {}

    /// `pre_sampler_sync`: release deferred resources, save KV cache, finalize
    /// finished sequences.
    pub fn pre_sampler_sync(&mut self, scheduler_outputs: &mut SchedulerOutputs) -> usize {
        let released = {
            let mut bm = self.block_manager.lock().unwrap();
            match self.state_manager.as_ref() {
                Some(state_manager) => {
                    let mut sm = state_manager.lock().unwrap();
                    self.deferred_release.release(&mut bm, Some(&mut sm))
                }
                None => self.deferred_release.release(&mut bm, None),
            }
        };
        self.request_output_pool.released += released;

        let scheduled = scheduler_outputs.scheduled_seqs.clone();
        let finished = scheduler_outputs.finished_seqs.clone();
        if !scheduler_outputs.prompt_run {
            self.do_save_kvcache(&scheduled, &finished);
        } else {
            self.pe_prepare_save_kvcache(&scheduled, &finished);
        }

        if let Some(builder) = self.so_matcher_builder.as_mut() {
            builder.pump();
        }

        if matches!(
            self.engine_type,
            EngineType::Completion | EngineType::Normal
        ) {
            for seq in &scheduler_outputs.finished_seqs {
                self.finalize_seq(seq);
            }
            for seq in &scheduler_outputs.ignored_seqs {
                self.finalize_seq(seq);
            }
        }
        released
    }

    /// `send_processed_prompts`. Virtual hook (PD split).
    pub fn send_processed_prompts(&mut self) {}

    /// `get_num_pendings`.
    pub fn get_num_pendings(&self) -> usize {
        self.scheduler.get_sum_prompt_len_waiting().0
    }

    /// `post_process_model_outputs`. Virtual hook.
    pub fn post_process_model_outputs(&mut self) {}

    /// Elastic KV: commit physical pages for every block id the scheduler is
    /// about to touch (scheduled seqs + clone sources/destinations). No-op
    /// when the flag is off. A grow failure returns `Err` before any kernel
    /// can touch unmapped memory; `step()` catches it and fails only the
    /// affected scheduled requests cleanly via
    /// `fail_scheduled_step_on_kv_error` (never a fatal engine error).
    fn grow_elastic_kv_for_outputs(
        &mut self,
        outputs: &SchedulerOutputs,
    ) -> Result<(), String> {
        if !crate::environ::Envs::dragha_engine_kv_elastic_growth() {
            return Ok(());
        }
        let mut required = 0usize;
        for seq in &outputs.scheduled_seqs {
            for &b in &seq.borrow().cache.block_table {
                required = required.max(b + 1);
            }
        }
        for &b in &outputs.clone_blocks {
            if b > 0 {
                required = required.max(b as usize + 1);
            }
        }
        if required > 0 {
            self.driver_worker.ensure_kv_blocks_committed(required)?;
        }
        Ok(())
    }

    /// Clean per-request failure path for an elastic KV growth error raised
    /// after `scheduler.schedule()` and before any forward kernel ran.
    ///
    /// The affected scheduled sequences are failed with
    /// `insufficient_system_resource`, removed from the scheduler queues,
    /// freed (KV blocks, state slots, MTP slots) and returned as normal
    /// finished `RequestOutput`s. Other queued requests stay intact and the
    /// engine remains usable for the next step; `step()` never returns a
    /// fatal `Err` for a capacity/growth failure.
    fn fail_scheduled_step_on_kv_error(
        &mut self,
        scheduler_outputs: &mut SchedulerOutputs,
        err: &str,
    ) -> Vec<RequestOutput> {
        self.kv_grow_failures = self.kv_grow_failures.saturating_add(1);
        crate::logger::print_error_line(&format!(
            "elastic KV growth failed: {err}; failing {} scheduled request(s) cleanly",
            scheduler_outputs.scheduled_seqs.len()
        ));
        let mut outputs = Vec::new();
        if self.driver_worker.has_prev_step_state() {
            match self.flush_inflight_reqs() {
                Ok(mut flushed) => outputs.append(&mut flushed),
                Err(flush_err) => crate::logger::print_error_line(&format!(
                    "flush after KV growth failure also failed: {flush_err}"
                )),
            }
        }
        let already_finished: HashSet<String> = outputs
            .iter()
            .filter(|o| o.finished)
            .map(|o| o.request_id.clone())
            .collect();
        let failed: Vec<SequencePtr> = scheduler_outputs.scheduled_seqs.clone();
        let is_failed = |s: &SequencePtr| failed.iter().any(|f| Rc::ptr_eq(s, f));
        self.scheduler.running.retain(|s| !is_failed(s));
        self.scheduler.waiting.retain(|s| !is_failed(s));
        self.scheduler.prompted.retain(|(s, _)| !is_failed(s));
        self.scheduler.prefill_inflight.retain(|s| !is_failed(s));
        if self.scheduler.prefill_inflight.is_empty() {
            self.scheduler.prefill_inflight_step_id = 0;
        }
        let ignored = std::mem::take(&mut scheduler_outputs.ignored_seqs);
        for seq_ptr in ignored {
            let (request_id, token_id, so_status, reason) = {
                let seq = seq_ptr.borrow();
                (
                    seq.request.request_id.clone(),
                    seq.get_last_token_id(),
                    seq.structured_output.status,
                    get_finished_reason(seq.schedule.status).to_string(),
                )
            };
            if !already_finished.contains(&request_id) {
                outputs.push(RequestOutput {
                    request_id,
                    token_id,
                    token_logprob: 0.0,
                    top_logprobs: None,
                    finish_reason: Some(reason),
                    finished: true,
                    prompt_logprobs: None,
                    so_status,
                });
            }
            self.finalize_seq(&seq_ptr);
        }
        let finished = std::mem::take(&mut scheduler_outputs.finished_seqs);
        for seq_ptr in finished {
            self.finalize_seq(&seq_ptr);
        }
        for seq_ptr in &failed {
            let (request_id, token_id, so_status) = {
                let mut seq = seq_ptr.borrow_mut();
                if !seq.is_finished() {
                    seq.schedule.status = SequenceStatus::FinishedPreempted;
                }
                seq.schedule.total_inflight_tokens = 0;
                seq.schedule.last_inflight_tokens = 0;
                seq.schedule.chunked_rest_len = 0;
                (
                    seq.request.request_id.clone(),
                    seq.get_last_token_id(),
                    seq.structured_output.status,
                )
            };
            if !already_finished.contains(&request_id) {
                outputs.push(RequestOutput {
                    request_id,
                    token_id,
                    token_logprob: 0.0,
                    top_logprobs: None,
                    finish_reason: Some(
                        get_finished_reason(SequenceStatus::FinishedPreempted).to_string(),
                    ),
                    finished: true,
                    prompt_logprobs: None,
                    so_status,
                });
            }
            self.finalize_seq(seq_ptr);
        }
        scheduler_outputs.scheduled_seqs.clear();
        scheduler_outputs.ignored_seqs.clear();
        scheduler_outputs.finished_seqs.clear();
        scheduler_outputs.clone_states.clear();
        scheduler_outputs.clone_blocks.clear();
        scheduler_outputs.zero_states.clear();
        // Release any deferred clone unpins / previous-step output pool refs
        // collected before the failure so no GPU-side pins linger.
        {
            let mut bm = self.block_manager.lock().unwrap();
            match self.state_manager.as_ref() {
                Some(sm) => {
                    let mut sm = sm.lock().unwrap();
                    let _ = self.deferred_release.release(&mut bm, Some(&mut sm));
                }
                None => {
                    let _ = self.deferred_release.release(&mut bm, None);
                }
            }
        }
        outputs
    }

    /// Elastic KV reclaim: after `ELASTIC_KV_RECLAIM_IDLE_STEPS` consecutive
    /// idle engine steps with no running/waiting requests and no deferred
    /// ZOS work, unmap mapped elastic chunks above the live high-water mark
    /// (floored at the plan's `initial_blocks`). No-op unless both
    /// `DRAGHAENGINE_KV_ELASTIC_GROWTH` and `DRAGHAENGINE_KV_ELASTIC_RECLAIM` are on.
    /// Release all idle prefix-cache pins (hybrid Pool A/B entries and
    /// segment-cache pins) so their blocks can be unmapped by elastic KV
    /// reclaim. Returns the number of hybrid entries removed. No-op on the
    /// hot path; only called from idle reclaim.
    fn evict_idle_prefix_caches(&mut self) -> usize {
        let mut removed = 0usize;
        {
            let mut bm = self.block_manager.lock().unwrap();
            if let Some(cache) = self.hybrid_prefix_cache.as_mut() {
                removed += cache.clear_entries(&mut bm);
            }
            if let Some(seg_cache) = self.kv_segment_cache.as_mut() {
                seg_cache.clear(&mut bm);
            }
        }
        self.release_freed_prefix_cache_gpu_slots();
        removed
    }

    fn maybe_reclaim_elastic_kv(&mut self) {
        const ELASTIC_KV_RECLAIM_IDLE_STEPS: usize = 4;
        if !crate::environ::Envs::dragha_engine_kv_elastic_growth()
            || !crate::environ::Envs::dragha_engine_kv_elastic_reclaim()
        {
            return;
        }
        let Some(initial_blocks) = self
            .driver_worker
            .cache_engine
            .as_ref()
            .and_then(|e| e.elastic_plan.as_ref())
            .map(|p| p.initial_blocks.max(1))
        else {
            return;
        };
        let queues_idle = self.scheduler.running.is_empty()
            && self.scheduler.waiting.is_empty()
            && !self.driver_worker.has_prev_step_state();
        if !queues_idle {
            self.elastic_kv_idle_steps = 0;
            return;
        }
        self.elastic_kv_idle_steps = self.elastic_kv_idle_steps.saturating_add(1);
        if self.elastic_kv_idle_steps < ELASTIC_KV_RECLAIM_IDLE_STEPS {
            return;
        }
        self.elastic_kv_idle_steps = 0;
        // Idle sessions must not keep HBM pinned: drop idle prefix-cache
        // entries before computing the live high-water mark, otherwise a
        // single cached 425K/1M prefix can hold GiBs forever and block shrink.
        let evicted_idle = self.evict_idle_prefix_caches();
        let committed = self.driver_worker.committed_kv_blocks();
        if committed <= initial_blocks {
            return;
        }
        let max_in_use = {
            let bm = self.block_manager.lock().unwrap();
            bm.max_in_use_block_id()
        };
        // Block 0 is reserved; blocks `[0, keep)` remain addressable.
        let keep = initial_blocks.max(max_in_use.saturating_add(1)).min(committed);
        if keep >= committed {
            return;
        }
        match self.driver_worker.shrink_kv_cache(keep) {
            Ok((new_committed, unmapped_bytes)) => {
                crate::logger::init_logger("dragha_engine.engine").info(
                    file!(),
                    line!(),
                    &format!(
                        "elastic KV reclaim: committed {committed} -> {new_committed} blocks \
                         (unmapped {} MiB, live_high_water={max_in_use}, idle_prefix_entries_evicted={evicted_idle})",
                        unmapped_bytes / (1 << 20)
                    ),
                );
            }
            Err(err) => {
                crate::logger::init_logger("dragha_engine.engine").warning(
                    file!(),
                    line!(),
                    &format!("elastic KV reclaim skipped: {err}"),
                );
            }
        }
    }

    /// `step`.
    pub fn step(&mut self) -> Result<Vec<RequestOutput>, String> {
        if self.parallel_config.context_parallel_size > 1 {
            return Err(
                "context-parallel workers are initialized, but request metadata/forward fan-out \
                 to follower ranks is not implemented yet"
                    .to_string(),
            );
        }
        self.step_start = perf_counter();
        self.step_profile_manager();
        if let Some(prev) = self.prev_step_start {
            self.last_step_interval = self.step_start - prev;
        }
        self.prev_step_start = Some(self.step_start);

        let _st_t0 = std::time::Instant::now();
        self.prepare_hybrid_prefix_cache_before_schedule();
        let _st_t1 = std::time::Instant::now();
        let (mut seq_metadata_list, mut scheduler_outputs) = self.scheduler.schedule();
        let _st_t2 = std::time::Instant::now();
        if scheduler_outputs.prompt_run {
            for meta in &seq_metadata_list {
                // Cold prompt start (cached == 0 -> start_pos == 0): reset the DFlash 2
                // KV ring slot so a newly allocated slot never inherits stale ring data.
                if meta.state_id >= 0 && meta.seqlen_q > 0 && meta.seqlen_k == meta.seqlen_q {
                    self.driver_worker.dflash2_reset_slot(meta.state_id as usize);
                    self.driver_worker.native_mtp_reset_slot(meta.state_id as usize);
                }
            }
        }
        // Elastic KV must commit pages before clone/zero or forward touches them.
        if let Err(err) = self.grow_elastic_kv_for_outputs(&scheduler_outputs) {
            let outputs = self.fail_scheduled_step_on_kv_error(&mut scheduler_outputs, &err);
            self.generate_step += 1;
            self.last_step_time = perf_counter();
            self.maybe_reclaim_elastic_kv();
            return Ok(outputs);
        }
        if scheduler_outputs.has_clone_or_zero() {
            let (to_release, to_release2) = self
                .driver_worker
                .clone_and_zero_states_and_blocks(
                    &scheduler_outputs.clone_states,
                    &scheduler_outputs.clone_blocks,
                    &scheduler_outputs.zero_states,
                )?;
            for &sid in &scheduler_outputs.zero_states {
                if sid >= 0 {
                    self.driver_worker.dflash2_reset_slot(sid as usize);
                    self.driver_worker.native_mtp_reset_slot(sid as usize);
                }
            }
            self.deferred_release
                .collect_clone_unpins(to_release, to_release2)?;
        }
        self.servecast_last_batch =
            crate::engine::servecast::batch_from_scheduler_outputs(&scheduler_outputs);
        let zos_step_transition = crate::environ::Envs::dragha_engine_zero_overhead_scheduling()
            && self
                .servecast_last_step_is_prompt
                .is_some_and(|prev| prev != scheduler_outputs.prompt_run);
        self.servecast_last_step_is_prompt = Some(scheduler_outputs.prompt_run);
        let _st_t3 = std::time::Instant::now();
        self.post_schedule(&scheduler_outputs);
        let _st_t4 = std::time::Instant::now();
        if scheduler_outputs.prompt_run {
            for (seq, seq_metadata) in scheduler_outputs
                .scheduled_seqs
                .iter()
                .zip(seq_metadata_list.iter_mut())
            {
                if seq_metadata.is_last_prompt_chunk()
                    && seq_metadata.sampling_params.so_args.is_some()
                {
                    if seq_metadata.so_status == 0 && seq_metadata.so_matcher.is_some() {
                        seq_metadata.so_status = 1;
                        seq.borrow_mut().structured_output.status = 1;
                    } else {
                        crate::logger::print_error_line(&format!(
                            "[SO] last prefill chunk with unexpected so_status {} (matcher is None: {}), killing request {}",
                            seq_metadata.so_status,
                            seq_metadata.so_matcher.is_none(),
                            seq_metadata.request_id,
                        ));
                        seq_metadata.so_status = -1;
                        seq.borrow_mut().schedule.status = SequenceStatus::FinishedSoFailed;
                    }
                }
            }
        }
        // Python runs an empty (placeholder) step instead of returning early:
        // finished sequences freed by this schedule are only accounted for in
        // `_process_model_outputs` below.
        let is_placeholder = scheduler_outputs.is_empty();
        let is_prompt = scheduler_outputs.prompt_run;

        if !is_placeholder && self.engine_type == EngineType::Prompt {
            assert!(is_prompt, "Prompt engines should not perform decoding");
            assert!(
                seq_metadata_list.first().map_or(false, |s| s.seqlen_q > 0),
                "seqlen_q should be > 0"
            );
        }

        // 1. forward + sample current step (or DFlash 2 multi-token block verify when eligible)
        let dflash2_block_size = self.driver_worker.dflash2_block_size();
        let dflash2_eligible = !is_prompt
            && !is_placeholder
            && !self.driver_worker.tiered_kv_active()
            && self.driver_worker.has_dflash2()
            && dflash2_block_size >= 2
            && !self.driver_worker.has_prev_step_state()
            && !seq_metadata_list.is_empty()
            && seq_metadata_list.len() <= 8
            && seq_metadata_list.iter().all(|s| {
                s.sampling.temperature <= crate::sampling_params::SAMPLING_EPS
                    && (s.sampling.top_p - 1.0).abs() < 1e-6
                    && s.sampling.top_k < 0
                    && s.sampling.first_n_token_no_eos <= 0
                    && (s.sampling.ignore_eos
                        || (s.seq_data.get_output_len() as i32) >= s.sampling_params.min_tokens)
                    && s.sampling.top_logprobs == 0
                    && s.sampling_params.so_args.is_none()
                    && s.sampling_params.golden_token_ids.is_none()
                    && !s.sampling_params.has_penalties()
                    && s.state_id >= 0
            });
        let use_dflash2 = if dflash2_eligible {
            let mut missing_per_seq = Vec::with_capacity(scheduler_outputs.scheduled_seqs.len());
            let mut total_missing = 0usize;
            for (i, seq_ptr) in scheduler_outputs.scheduled_seqs.iter().enumerate() {
                let seq = seq_ptr.borrow();
                let kv_bs = seq.cache.block_size.max(1);
                let start_pos = seq_metadata_list[i].seqlen_k.saturating_sub(1);
                let needed_blocks = (start_pos + dflash2_block_size).div_ceil(kv_bs);
                let missing = needed_blocks.saturating_sub(seq.cache.block_table.len());
                missing_per_seq.push(missing);
                total_missing += missing;
            }
            if total_missing == 0 {
                true
            } else {
                let mut bm = self.block_manager.lock().unwrap();
                if bm.get_num_free_blocks() >= total_missing {
                    for (i, &missing) in missing_per_seq.iter().enumerate() {
                        if missing > 0 {
                            let new_blocks = bm.allocate_nolock(missing);
                            let mut seq = scheduler_outputs.scheduled_seqs[i].borrow_mut();
                            seq.cache.block_table.extend_from_slice(&new_blocks);
                            seq_metadata_list[i].block_table = seq.cache.block_table.clone();
                        }
                    }
                    true
                } else {
                    false
                }
            }
        } else {
            false
        };
        let native_mtp_spec_steps = self.driver_worker.native_mtp_spec_steps();
        let max_model_len_usize = self
            .scheduler
            .max_model_len
            .min(self.scheduler.runtime_max_model_len)
            .max(0) as usize;
        let native_mtp_eligible = !is_prompt
            && !is_placeholder
            && !use_dflash2
            && !self.driver_worker.tiered_kv_active()
            && self.driver_worker.has_native_mtp()
            && native_mtp_spec_steps >= 1
            && !self.driver_worker.has_prev_step_state()
            && !seq_metadata_list.is_empty()
            && seq_metadata_list.len()
                <= crate::model_executor::models::qwen4::mtp::MTP_MAX_BATCH
            && !self.driver_worker.model_runner.sampler.need_sum_smaller_probs
            && self
                .driver_worker
                .model_runner
                .sampler
                .decode_token_blacklist
                .is_empty()
            && seq_metadata_list.iter().all(|s| {
                let start_pos = s.seqlen_k.saturating_sub(1);
                start_pos >= 1
                    && start_pos + native_mtp_spec_steps + 1 <= max_model_len_usize
                    && s.sampling_params.so_args.is_none()
                    && s.sampling.top_logprobs == 0
                    && s.sampling_params.golden_token_ids.is_none()
                    && !s.sampling_params.has_penalties()
                    && s.sampling.first_n_token_no_eos <= 0
                    && s.state_id >= 0
            });
        let use_native_mtp = if native_mtp_eligible {
            let mut missing_per_seq = Vec::with_capacity(scheduler_outputs.scheduled_seqs.len());
            let mut total_missing = 0usize;
            for (i, seq_ptr) in scheduler_outputs.scheduled_seqs.iter().enumerate() {
                let seq = seq_ptr.borrow();
                let kv_bs = seq.cache.block_size.max(1);
                let start_pos = seq_metadata_list[i].seqlen_k.saturating_sub(1);
                let needed_blocks = (start_pos + native_mtp_spec_steps + 1).div_ceil(kv_bs);
                let missing = needed_blocks.saturating_sub(seq.cache.block_table.len());
                missing_per_seq.push(missing);
                total_missing += missing;
            }
            if total_missing == 0 {
                true
            } else {
                let mut bm = self.block_manager.lock().unwrap();
                if bm.get_num_free_blocks() >= total_missing {
                    for (i, &missing) in missing_per_seq.iter().enumerate() {
                        if missing > 0 {
                            let new_blocks = bm.allocate_nolock(missing);
                            let mut seq = scheduler_outputs.scheduled_seqs[i].borrow_mut();
                            seq.cache.block_table.extend_from_slice(&new_blocks);
                            seq_metadata_list[i].block_table = seq.cache.block_table.clone();
                        }
                    }
                    true
                } else {
                    false
                }
            }
        } else {
            false
        };
        if !is_placeholder {
            if let Some(prev) = self.driver_worker.prev_step_state.as_ref() {
                stage_zos_inflight_tokens(&mut seq_metadata_list, prev);
            }
        }
        let curr_step_state = if use_dflash2 {
            if let Err(err) = self.grow_elastic_kv_for_outputs(&scheduler_outputs) {
                let outputs = self.fail_scheduled_step_on_kv_error(&mut scheduler_outputs, &err);
                self.generate_step += 1;
                self.last_step_time = perf_counter();
                self.maybe_reclaim_elastic_kv();
                return Ok(outputs);
            }
            self.driver_worker.execute_dflash2_decode_step(
                seq_metadata_list,
                &mut scheduler_outputs,
                self.scheduler.eos_token_id,
                self.scheduler.max_model_len,
            )?
        } else if use_native_mtp {
            if let Err(err) = self.grow_elastic_kv_for_outputs(&scheduler_outputs) {
                let outputs = self.fail_scheduled_step_on_kv_error(&mut scheduler_outputs, &err);
                self.generate_step += 1;
                self.last_step_time = perf_counter();
                self.maybe_reclaim_elastic_kv();
                return Ok(outputs);
            }
            self.driver_worker.execute_native_mtp_decode_step(
                seq_metadata_list,
                &mut scheduler_outputs,
                self.scheduler.eos_token_id,
                self.scheduler.max_model_len,
            )?
        } else if is_prompt && !is_placeholder && !seq_metadata_list.is_empty() {
            let mut nearest_dflash2_boundary_dist = Vec::with_capacity(seq_metadata_list.len());
            let mut all_intermediate_greedy = self.engine_type == EngineType::Normal
                && scheduler_outputs.scheduled_seqs.len() == seq_metadata_list.len();
            for (seq_ptr, meta) in scheduler_outputs
                .scheduled_seqs
                .iter()
                .zip(seq_metadata_list.iter())
            {
                let seq = seq_ptr.borrow();
                let end_pos = meta.seqlen_k;
                let prompt_len = seq.input.tokens.get_len();
                let mut dist = if !meta.is_prompt || meta.is_last_prompt_chunk() {
                    0usize
                } else {
                    prompt_len.saturating_sub(end_pos)
                };
                if let Some(ckpt) = self
                    .hybrid_prefix_cache
                    .as_ref()
                    .and_then(|c| c.nearest_checkpoint_at_or_after(&meta.request_id, end_pos))
                {
                    dist = dist.min(ckpt.saturating_sub(end_pos));
                }
                if let Some(ckpt) = seq
                    .schedule
                    .chunk_checkpoints
                    .iter()
                    .copied()
                    .filter(|&c| c >= end_pos)
                    .min()
                {
                    dist = dist.min(ckpt.saturating_sub(end_pos));
                }
                nearest_dflash2_boundary_dist.push(dist);

                let is_ckpt_here = self
                    .hybrid_prefix_cache
                    .as_ref()
                    .is_some_and(|c| c.is_registered_checkpoint(&meta.request_id, end_pos));
                // When GPU-resident Pool B snapshots are active (and DFlash2 is off),
                // multi-seq checkpoint captures enqueue async D2D copies strictly on
                // `compute_stream` after the forward pass — no host read or `lm_head`
                // sync is needed on intermediate checkpoint chunks.
                let async_gpu_ckpt_ok = is_ckpt_here
                    && self.driver_worker.pool_b_snapshot_pool_capacity() > 0
                    && !self.driver_worker.has_dflash2()
                    && scheduler_outputs.scheduled_seqs.len() > 1;
                let greedy_chunk_ok = meta.is_prompt
                    && !meta.is_last_prompt_chunk()
                    && (!is_ckpt_here || async_gpu_ckpt_ok)
                    && !seq.is_finished()
                    && !meta.sampling_params.prompt_logprobs
                    && !meta.sampling.need_prompt_logprobs
                    && meta.sampling_params.so_args.is_none()
                    && meta.sampling.top_logprobs <= 0
                    && meta.sampling.temperature <= crate::sampling_params::SAMPLING_EPS
                    && (meta.sampling.top_p - 1.0).abs() < 1e-6
                    && meta.sampling.top_k < 0
                    && meta.sampling.first_n_token_no_eos <= 0
                    && (meta.sampling.ignore_eos
                        || (meta.seq_data.get_output_len() as i32)
                            >= meta.sampling_params.min_tokens)
                    && meta.sampling_params.golden_token_ids.is_none();
                if !greedy_chunk_ok {
                    all_intermediate_greedy = false;
                }
            }
            let hint = crate::model_executor::models::qwen4::cuda_backend::PrefillChunkHint {
                nearest_dflash2_boundary_dist,
                skip_intermediate_sample: all_intermediate_greedy,
            };
            crate::model_executor::models::qwen4::cuda_backend::with_prefill_chunk_hint(hint, || {
                self.driver_worker.execute_forward_and_sample(
                    is_prompt,
                    is_placeholder,
                    seq_metadata_list,
                    &scheduler_outputs,
                )
            })?
        } else {
            self.driver_worker.execute_forward_and_sample(
                is_prompt,
                is_placeholder,
                seq_metadata_list,
                &scheduler_outputs,
            )?
        };

        let curr_stepped_state_ids: HashSet<i64> = if !curr_step_state.is_placeholder {
            curr_step_state
                .seq_metadata_list
                .iter()
                .map(|m| m.state_id)
                .filter(|&id| id >= 0)
                .collect()
        } else {
            HashSet::new()
        };

        // 2. post-process the previous (ZOS-deferred) step
        let mut request_outputs = Vec::new();
        if let Some(prev) = self.driver_worker.take_prev_step_state() {
            self.driver_worker.model_runner.post_process(
                &prev.seq_metadata_list,
                &prev.sampler_output,
                prev.is_prompt,
            );
            let overlapped = if curr_stepped_state_ids.is_empty() {
                None
            } else {
                Some(&curr_stepped_state_ids)
            };
            request_outputs.extend(self.post_process_step_with_overlapped_states(prev, overlapped)?);
        }

        // 3. pre_sampler_sync releases step N-1 resources
        self.pre_sampler_sync(&mut scheduler_outputs);
        self.driver_worker.maybe_gc_collect();

        // 4. post-process current step now, or defer under ZOS
        //
        // The ZOS pipeline only applies to decode steps; a prompt (or
        // placeholder-decode) step must flush the previous state first, which
        // step 2 already did. When hybrid prefix caching is enabled, also
        // flush a decode step immediately if any scheduled sequence finishes
        // on this step so its post-turn Pool B / PLE snapshot is captured
        // before another decode step advances the same state_id.
        if self.driver_worker.post_process_now(is_prompt) {
            request_outputs.extend(self.post_process_step(curr_step_state)?);
        } else if self.step_state_will_finish_any_seq(&curr_step_state) {
            self.driver_worker.model_runner.post_process(
                &curr_step_state.seq_metadata_list,
                &curr_step_state.sampler_output,
                curr_step_state.is_prompt,
            );
            request_outputs.extend(self.post_process_step(curr_step_state)?);
        } else {
            self.driver_worker.set_prev_step_state(curr_step_state);
        }

        self.generate_step += 1;
        self.last_step_time = perf_counter();
        if self.servecast_runtime.is_some() && !zos_step_transition {
            let predictor = self
                .servecast_runtime
                .as_ref()
                .map(|runtime| &runtime.predictor);
            let prediction = self
                .servecast_last_batch
                .as_ref()
                .and_then(|batch| predictor.and_then(|predictor| predictor.predict(batch).ok()));
            if let Some(prediction) = prediction {
                let measured = (self.last_step_time - self.step_start).max(0.0);
                if measured.is_finite() && prediction.duration_seconds > 0.0 {
                    let relative_error = (measured - prediction.duration_seconds).abs()
                        / prediction.duration_seconds;
                    self.servecast_error_ewma = if self.servecast_observations == 0 {
                        relative_error
                    } else {
                        0.9 * self.servecast_error_ewma + 0.1 * relative_error
                    };
                    self.servecast_observations = self.servecast_observations.saturating_add(1);
                    if self.servecast_observations >= 200
                        && self.servecast_error_ewma > 0.25
                        && self
                            .servecast_runtime
                            .as_ref()
                            .is_some_and(|runtime| runtime.scheduling == crate::engine::servecast::runtime::SchedulingActivation::Enabled)
                    {
                        self.scheduler.revert_servecast_decode_curve();
                        self.scheduler.set_predicted_admission_policy(None);
                        self.servecast_observations = 0;
                        self.servecast_error_ewma = 0.0;
                        self.servecast_last_batch = None;
                        crate::logger::print_error_line(
                            "ServeCast prediction drift exceeded 25%; reverted to measured decode curve",
                        );
                        if let Some(runtime) = self.servecast_runtime.as_mut() {
                            runtime.scheduling = crate::engine::servecast::runtime::SchedulingActivation::PredictionOnly;
                            runtime.admission_enabled = false;
                            runtime.predicted_curve_enabled = false;
                            runtime.curve_context_tokens = 0;
                            runtime.rejection_reason = Some(
                                "prediction drift disabled ServeCast scheduling after 200 observations"
                                    .into(),
                            );
                        }
                        if let Ok(mut state) = self.servecast_http_state.write() {
                            if let Some(runtime) = state.runtime.as_mut() {
                                runtime.scheduling = crate::engine::servecast::runtime::SchedulingActivation::PredictionOnly;
                                runtime.admission_enabled = false;
                                runtime.predicted_curve_enabled = false;
                                runtime.curve_context_tokens = 0;
                                runtime.rejection_reason = Some(
                                    "prediction drift disabled ServeCast scheduling after 200 observations"
                                        .into(),
                                );
                            }
                        }
                    }
                }
            }
        }
        if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() && scheduler_outputs.prompt_run {
            eprintln!("[phase-step] prep_hybrid={}us schedule={}us growclone_presched={}us postsched={}us rest={}us batched={}", _st_t1.duration_since(_st_t0).as_micros(), _st_t2.duration_since(_st_t1).as_micros(), _st_t3.duration_since(_st_t2).as_micros(), _st_t4.duration_since(_st_t3).as_micros(), _st_t4.elapsed().as_micros().saturating_sub(_st_t4.duration_since(_st_t0).as_micros()), scheduler_outputs.num_batched_tokens);
        }
        self.maybe_reclaim_elastic_kv();
        Ok(request_outputs)
    }

    /// Resolve the operator-declared model/GPU/clock and opt-in artifact at
    /// construction. There is deliberately no GPU discovery or CPU fallback.
    pub fn configure_servecast_from_environment(
        &mut self,
    ) -> Result<Option<crate::engine::servecast::runtime::ServeCastRuntime>, String> {
        let config = crate::engine::servecast::runtime::ServeCastRuntimeConfig::from_environment()?;
        self.configure_servecast(config)
    }

    pub fn configure_servecast(
        &mut self,
        config: crate::engine::servecast::runtime::ServeCastRuntimeConfig,
    ) -> Result<Option<crate::engine::servecast::runtime::ServeCastRuntime>, String> {
        let runtime = crate::engine::servecast::runtime::configure_engine(self, config)?;
        if self.profile_http_thread.is_none() && Envs::dragha_engine_profile_http_enable() {
            let manager = crate::engine::profile_server::ProfileManager::new(
                self.driver_worker.device_id()? as usize,
                self.driver_worker.global_rank,
            )
            .with_servecast(self.servecast_http_state.clone());
            let manager = Arc::new(manager);
            self.profile_http_thread = manager
                .start_http_server()
                .map_err(|error| format!("failed to start profile HTTP server: {error}"))?;
            self.profile_manager = Some(manager);
        }
        Ok(runtime)
    }

    /// Process any profiler request at the existing engine-step cadence.
    pub fn step_profile_manager(&self) {
        if let Some(manager) = &self.profile_manager {
            manager.step();
        }
    }

    pub fn predict_servecast_workload(
        &self,
        workload: &crate::engine::servecast::advisor::WorkloadShape,
    ) -> Result<crate::engine::servecast::advisor::AdvisorEstimate, String> {
        let predictor = self
            .servecast_runtime
            .as_ref()
            .map(|runtime| &runtime.predictor)
            .ok_or_else(|| "ServeCast requires an explicit runtime configuration".to_string())?;
        crate::engine::servecast::advisor::estimate_workload(predictor, workload)
    }

    pub fn servecast_kv_capacity(&self) -> Option<crate::engine::profile_server::KvCapacity> {
        let blocks = u64::try_from(self.cache_config.num_gpu_blocks?).ok()?;
        let tokens_per_block = u64::try_from(self.cache_config.block_size).ok()?;
        if tokens_per_block == 0 {
            return None;
        }
        let k_width = (self
            .servecast_runtime
            .as_ref()?
            .predictor
            .model
            .num_kv_heads)
            .checked_mul(
                self.servecast_runtime.as_ref()?.predictor.model.hidden_size
                    / self
                        .servecast_runtime
                        .as_ref()?
                        .predictor
                        .model
                        .num_query_heads,
            )?;
        let bytes_per_token = 2u64
            .checked_mul(k_width)?
            .checked_mul(self.servecast_runtime.as_ref()?.predictor.model.num_layers)?
            .checked_mul(
                self.servecast_runtime
                    .as_ref()?
                    .predictor
                    .model
                    .kv_cache_bytes_per_element
                    .round() as u64,
            )?;
        Some(crate::engine::profile_server::KvCapacity {
            configured_blocks: blocks,
            tokens_per_block,
            configured_token_capacity: blocks.checked_mul(tokens_per_block)?,
            full_attention_bytes: blocks
                .checked_mul(tokens_per_block)?
                .checked_mul(bytes_per_token)?,
        })
    }

    pub fn set_servecast_runtime(
        &mut self,
        runtime: Option<crate::engine::servecast::runtime::ServeCastRuntime>,
    ) {
        self.servecast_runtime = runtime;
        let kv_capacity = self.servecast_kv_capacity();
        if let Ok(mut state) = self.servecast_http_state.write() {
            state.runtime = self.servecast_runtime.clone();
            state.kv_capacity = kv_capacity;
        }
        self.servecast_error_ewma = 0.0;
        self.servecast_observations = 0;
    }

    /// `_post_process_step`: synchronize, run the model post-process and the
    /// engine's `_process_model_outputs`.
    pub fn post_process_step(
        &mut self,
        step_state: WorkerStepState,
    ) -> Result<Vec<RequestOutput>, String> {
        self.post_process_step_with_overlapped_states(step_state, None)
    }

    fn post_process_step_with_overlapped_states(
        &mut self,
        step_state: WorkerStepState,
        overlapped_state_ids: Option<&HashSet<i64>>,
    ) -> Result<Vec<RequestOutput>, String> {
        let _pp_t0 = std::time::Instant::now();
        step_state.sample_end_evt.synchronize();
        let _pp_t_sync = std::time::Instant::now();
        let mut scheduler_outputs = step_state
            .scheduler_outputs
            .clone()
            .ok_or_else(|| "step state without scheduler outputs".to_string())?;
        // Python: `output = step_state.sampler_output if not is_placeholder else
        // None`; `_process_model_outputs` substitutes `SamplerOutput()`. The
        // placeholder's sampled token belongs to the synthetic padding request
        // and must not reach `process_outputs`.
        let empty_output = SamplerOutput::default();
        let output = if step_state.is_placeholder {
            &empty_output
        } else {
            &step_state.sampler_output
        };
        let num_seqs = step_state.seq_metadata_list.len() as i32;
        let graph_size = step_state.graph_size as i32;
        let forward_ms = step_state.forward_ms;
        let sample_ms = step_state.sample_ms;
        let outputs = self.process_model_outputs_inner(
            output,
            &mut scheduler_outputs,
            overlapped_state_ids,
        )?;
        if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() && step_state.is_prompt {
            eprintln!("[phase-post] sync={}us inner={}us is_prompt={}", _pp_t_sync.duration_since(_pp_t0).as_micros(), _pp_t0.elapsed().as_micros().saturating_sub(_pp_t_sync.duration_since(_pp_t0).as_micros()), step_state.is_prompt);
        }
        if let (Some(fwd_ms), Some(smp_ms)) = (forward_ms, sample_ms) {
            if !step_state.is_placeholder && !step_state.is_prompt {
                self.scheduler
                    .update_mtp_runtime(num_seqs, graph_size, fwd_ms, smp_ms);
            }
        }
        Ok(outputs)
    }

    /// `flush_inflight_reqs`: post-process the ZOS-deferred step, if any.
    pub fn flush_inflight_reqs(&mut self) -> Result<Vec<RequestOutput>, String> {
        match self.driver_worker.flush_inflight_reqs() {
            None => Ok(Vec::new()),
            Some(state) => {
                self.driver_worker.model_runner.post_process(
                    &state.seq_metadata_list,
                    &state.sampler_output,
                    state.is_prompt,
                );
                self.post_process_step(state)
            }
        }
    }

    /// `close`.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        if let Some(mut seg_cache) = self.kv_segment_cache.take() {
            let mut bm = self.block_manager.lock().unwrap();
            seg_cache.clear(&mut bm);
        }
        if let Some(mut prefix_cache) = self.hybrid_prefix_cache.take() {
            let mut bm = self.block_manager.lock().unwrap();
            prefix_cache.clear(&mut bm);
        }
        if let Some(builder) = self.so_matcher_builder.as_mut() {
            builder.shutdown();
        }
        if !self.rank_workers.is_empty() || self.driver_worker.rank_topology.world_size > 1 {
            if let Err(err) = run_worker_command(
                &mut self.driver_worker,
                &mut self.rank_workers,
                WorkerCommand::Barrier,
            ) {
                crate::logger::print_error_line(&format!(
                    "distributed worker barrier failed during shutdown: {err}"
                ));
            }
            if let Err(err) = run_worker_command(
                &mut self.driver_worker,
                &mut self.rank_workers,
                WorkerCommand::Stop,
            ) {
                crate::logger::print_error_line(&format!(
                    "failed to shut down distributed workers: {err}"
                ));
                self.rank_workers.clear();
                self.driver_worker.shutdown_distributed();
            }
        }
        self.rank_workers.clear();
        self.closed = true;
    }
}

impl Drop for LLMEngine {
    fn drop(&mut self) {
        self.close();
    }
}

fn engine_type_string(engine_type: EngineType) -> &'static str {
    match engine_type {
        EngineType::Normal => "NORMAL",
        EngineType::Prompt => "PROMPT",
        EngineType::Completion => "COMPLETION",
    }
}

/// Stage tokens sampled on the previous ZOS-deferred decode step into the next
/// step's cloned [`SequenceMetadata`] before `InputMetadataV4::build_with_engram_width`
/// runs. Because ZOS schedules step `N` before step `N-1` is post-processed,
/// `seq.input.tokens` lags `seqlen_k` by `total_inflight_tokens`; staging the
/// previous step's sampled/verified tokens keeps `input_ids`, PLE n-grams, and
/// `last_output_token` exact without waiting for step `N-1` post-processing.
fn stage_zos_inflight_tokens(
    seq_metadata_list: &mut [crate::engine::sequence::SequenceMetadata],
    prev: &WorkerStepState,
) {
    if prev.is_placeholder || prev.seq_metadata_list.is_empty() {
        return;
    }
    let output = &prev.sampler_output;
    let sampled_ids = output.token_ids();
    let accepted = output
        .accepted_token_ids()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let has_accepted = !accepted.is_empty();
    let seqlens_q = prev
        .scheduler_outputs
        .as_ref()
        .map(|s| s.seqlens_q.as_slice());

    let mut staged_by_seq: HashMap<i64, Vec<i32>> =
        HashMap::with_capacity(prev.seq_metadata_list.len());
    let mut flat_offset = 0usize;
    for (i, prev_meta) in prev.seq_metadata_list.iter().enumerate() {
        let seqlen_q = seqlens_q
            .and_then(|v| v.get(i).copied())
            .unwrap_or(prev_meta.seqlen_q as i32)
            .max(1) as usize;
        let mut toks = Vec::new();
        if has_accepted {
            let num_draft = seqlen_q.saturating_sub(1);
            for j in 0..num_draft {
                let Some(&tid) = accepted.get(flat_offset + j) else {
                    break;
                };
                if tid == -1 {
                    break;
                }
                toks.push(tid);
            }
            flat_offset += seqlen_q;
        }
        if let Some(&tid) = sampled_ids.get(i) {
            if tid >= 0 {
                toks.push(tid);
            }
        }
        if !toks.is_empty() {
            staged_by_seq.insert(prev_meta.seq_id, toks);
        }
    }

    for meta in seq_metadata_list.iter_mut() {
        let cur_len = meta.seq_data.get_len();
        if cur_len >= meta.seqlen_k {
            continue;
        }
        let missing = meta.seqlen_k - cur_len;
        if let Some(toks) = staged_by_seq.get(&meta.seq_id) {
            for &tid in toks.iter().take(missing) {
                meta.seq_data.append_token_id(tid);
                meta.last_output_token = tid;
            }
        }
    }
}

/// `XGrammarMatcher` re-export so callers can inspect a sequence's matcher.
pub type Matcher = Arc<XGrammarMatcher>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::arg_utils::CacheConfig;
    use crate::model_executor::model_loader::ByteTokenizer;
    use crate::model_executor::model_metadata_utils::test_support;

    fn multi_gpu_backend_available(min_count: usize) -> bool {
        if min_count == 0 {
            return false;
        }

        #[cfg(feature = "cuda")]
        {
            let Ok(last_device_id) = i32::try_from(min_count - 1) else {
                return false;
            };
            crate::device::cuda::ffi::cuda_available()
                && crate::device::cuda::ffi::query_device_properties(last_device_id).is_ok()
                && crate::device::cuda::ffi::NcclApi::load().is_ok()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn test_engine() -> LLMEngine {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        std::env::remove_var("DRAGHAENGINE_MAX_BACKTRACKING_TOKENS");
        std::env::remove_var("DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE");
        std::env::remove_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        std::env::remove_var("DRAGHAENGINE_YOCO_PREFILL_TRUNCATION_MODE");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let cache = CacheConfig::new(4, 0.9, 0).unwrap();
        LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            // eos = -1: no token can stop a request early, so finish reasons are
            // purely length driven and the assertions below are deterministic.
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        )
        .unwrap()
    }

    #[test]
    fn engine_spawns_context_worker_and_coordinates_lifecycle() {
        if !multi_gpu_backend_available(2) {
            eprintln!("skipping multi-rank lifecycle test without two CUDA devices and NCCL");
            return;
        }
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        std::env::remove_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 2, 2, 0, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let cache = CacheConfig::new(4, 0.9, 0).unwrap();
        let engine_result = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        );
        let mut engine = match engine_result {
            Ok(engine) => engine,
            Err(err) => panic!("context-rank startup failed: {err}"),
        };

        assert_eq!(engine.rank_workers.len(), 1);
        assert_eq!(engine.rank_workers[0].global_rank, 1);
        assert_eq!(engine.driver_worker.rank_topology.global_rank, 0);
        assert_eq!(engine.scheduler.cp_align, 4);
        assert_eq!(engine.dp_rank, 0);
        engine.close();
        assert!(engine.rank_workers.is_empty());
    }

    #[test]
    fn engine_spawns_two_context_workers_in_deterministic_rank_order() {
        if !multi_gpu_backend_available(3) {
            eprintln!("skipping multi-rank lifecycle test without three CUDA devices and NCCL");
            return;
        }
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        std::env::remove_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 3, 3, 0, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let engine_result = LLMEngine::new(
            model_config,
            cfg,
            CacheConfig::new(4, 0.9, 0).unwrap(),
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        );
        let mut engine = match engine_result {
            Ok(engine) => engine,
            Err(err) => panic!("context-rank startup failed: {err}"),
        };
        assert_eq!(
            engine
                .rank_workers
                .iter()
                .map(|worker| worker.global_rank)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(engine.scheduler.cp_align, 6);
        engine.close();
    }

    #[test]
    fn engine_spawns_context_workers_for_external_dp_engine_rank() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        std::env::remove_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(2, 2, 2, 0, 1, 1, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let error = match LLMEngine::new(
            model_config,
            cfg,
            CacheConfig::new(4, 0.9, 0).unwrap(),
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        ) {
            Ok(_) => panic!("nonzero DP engine rank must be externally orchestrated"),
            Err(error) => error,
        };
        assert!(error.contains("engine_rank=0"), "{error}");
    }

    #[test]
    fn engine_rejects_context_parallel_step_until_fanout_is_ready() {
        if !multi_gpu_backend_available(2) {
            eprintln!("skipping CP step guard test without two CUDA devices and NCCL");
            return;
        }
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        std::env::remove_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 2, 2, 0, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let result = LLMEngine::new(
            model_config,
            cfg,
            CacheConfig::new(4, 0.9, 0).unwrap(),
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        );
        let mut engine = match result {
            Ok(engine) => engine,
            Err(err) => panic!("CP startup failed unexpectedly: {err}"),
        };
        let error = engine.step().unwrap_err();
        assert!(error.contains("fan-out"), "{error}");
        engine.close();
    }

    #[test]
    fn engine_rejects_context_worker_without_cuda_support() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cfg = test_support::swa_cfg(64, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 2, 2, 0, 0, 0, EngineType::Normal).unwrap();
        let error = match LLMEngine::new(
            model_config,
            cfg,
            CacheConfig::new(4, 0.9, 0).unwrap(),
            parallel,
            SchedulerConfig::default(),
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        ) {
            Ok(_) => panic!("expected non-CUDA multi-rank startup to fail"),
            Err(error) => error,
        };
        let error = error.to_ascii_lowercase();
        assert!(error.contains("cuda"), "{error}");
    }

    #[test]
    fn engine_keeps_data_parallel_engines_external() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cfg = test_support::swa_cfg(64, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(2, 1, 1, 0, 0, 0, EngineType::Normal).unwrap();
        let error = match LLMEngine::new(
            model_config,
            cfg,
            CacheConfig::new(4, 0.9, 0).unwrap(),
            parallel,
            SchedulerConfig::default(),
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        ) {
            Ok(_) => panic!("in-process data-parallel engine groups are unsupported"),
            Err(error) => error,
        };
        assert!(error.contains("data-parallel"), "{error}");
    }

    fn add(engine: &mut LLMEngine, request_id: &str, prompt: Vec<i32>) -> SequencePtr {
        engine
            .add_request(AddRequest {
                user_id: "user".to_string(),
                request_id: request_id.to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .expect("request accepted")
    }

    #[test]
    fn e2e_two_requests_two_steps_finish_reasons() {
        let mut engine = test_engine();
        let seq_a = add(&mut engine, "a", vec![10, 11]);
        let seq_b = add(&mut engine, "b", vec![20, 21, 22]);
        assert_eq!(engine.get_num_unfinished_requests(), 2);

        // ---- step 1: prefill both requests ----
        let outputs = engine.step().unwrap();
        assert_eq!(outputs.len(), 2, "one sampled token per prompt");
        for output in &outputs {
            assert!(!output.finished);
            assert!(output.token_id > 0 || output.token_id == 0);
            assert!(output.token_logprob.is_finite());
        }
        assert_eq!(seq_a.borrow().get_output_len(), 1);
        assert_eq!(seq_b.borrow().get_output_len(), 1);
        let step1_tokens: Vec<i32> = outputs.iter().map(|o| o.token_id).collect();

        // ---- step 2: decode both requests (second token hits max_tokens) ----
        let outputs = engine.step().unwrap();
        assert_eq!(outputs.len(), 2, "one token per running request");
        let mut ids: Vec<&str> = outputs.iter().map(|o| o.request_id.as_str()).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec!["a", "b"]);
        for output in &outputs {
            assert!(output.finished, "{} must be finished", output.request_id);
            assert_eq!(output.finish_reason.as_deref(), Some("length"));
            assert!(output.token_logprob.is_finite());
        }
        assert_eq!(seq_a.borrow().get_output_len(), 2);
        assert_eq!(seq_b.borrow().get_output_len(), 2);
        assert_eq!(seq_a.borrow().get_output_token_ids()[0], step1_tokens[0]);
        assert_eq!(seq_b.borrow().get_output_token_ids()[0], step1_tokens[1]);
        assert!(seq_a.borrow().is_finished());
        assert!(seq_b.borrow().is_finished());

        // ---- step 3: finished sequences are freed and no work remains ----
        let outputs = engine.step().unwrap();
        assert!(outputs.is_empty());
        assert!(!engine.has_unfinished_requests());
        assert_eq!(engine.num_finished_completion, 2);
        assert_eq!(engine.generate_step, 3);
        let (num_finished, _, _, _) = (
            engine.finished_payload.len(),
            engine.finished_payload.first().map(|p| p.1),
            engine.num_finished_completion,
            engine.request_output_pool.allocated,
        );
        assert_eq!(num_finished, 1, "one finished batch recorded");
        assert_eq!(engine.request_output_pool.released, 4);
    }

    #[test]
    fn abort_request_reports_seq_and_token_counts() {
        let mut engine = test_engine();
        add(&mut engine, "a", vec![1, 2, 3]);
        let (num, tokens) = engine.abort_request(&["a".to_string()]);
        assert_eq!(num, 1);
        assert_eq!(tokens, 3);
    }

    #[test]
    fn abort_request_flushes_inflight_prefill_before_aborting() {
        let mut engine = test_engine();
        add(&mut engine, "inflight-a", vec![1, 2, 3, 4]);
        let (seq_metadata_list, scheduler_outputs) = engine.scheduler.schedule();
        assert!(scheduler_outputs.prompt_run);
        assert_eq!(engine.scheduler.prefill_inflight.len(), 1);
        let state = engine
            .driver_worker
            .execute_forward_and_sample(true, false, seq_metadata_list, &scheduler_outputs)
            .unwrap();
        engine.driver_worker.set_prev_step_state(state);

        // Aborting while prefill is in flight flushes first, avoiding the scheduler panic.
        let (num, _tokens) = engine.abort_request(&["inflight-a".to_string()]);
        assert_eq!(num, 1);
        assert!(engine.scheduler.prefill_inflight.is_empty());
    }

    #[test]
    fn invalid_token_ids_drop_the_request() {
        let mut engine = test_engine();
        let dropped = engine
            .add_request(AddRequest {
                user_id: "user".to_string(),
                request_id: "bad".to_string(),
                sampling_params: Some(SamplingParams::new()),
                prompt_token_ids: vec![1, 999],
                enqueue: true,
                ..Default::default()
            })
            .unwrap();
        assert!(dropped.is_none());
        assert_eq!(engine.get_num_unfinished_requests(), 0);
    }

    #[test]
    fn empty_prompt_is_rejected() {
        let mut engine = test_engine();
        let err = engine
            .add_request(AddRequest {
                user_id: "user".to_string(),
                request_id: "empty".to_string(),
                sampling_params: Some(SamplingParams::new()),
                prompt_token_ids: Vec::new(),
                enqueue: true,
                ..Default::default()
            })
            .err()
            .expect("expected an error");
        assert!(err.contains("prompt must not be empty"), "{err}");
    }

    #[test]
    fn deferred_release_tracks_request_outputs() {
        let mut release = DeferredRelease::new();
        release.collect_request_outputs(vec![RequestOutput {
            request_id: "a".into(),
            token_id: 1,
            token_logprob: 0.0,
            top_logprobs: None,
            finish_reason: None,
            finished: false,
            prompt_logprobs: None,
            so_status: 0,
        }]);
        let mut bm = BlockManager::new(4);
        assert_eq!(release.release(&mut bm, None), 1);
        assert!(release.request_outputs_to_release.is_empty());
        assert_eq!(release.released_steps, 1);
    }

    #[test]
    fn engine_integrates_budget_router_segment_cache_and_readout_guard() {
        let mut engine = test_engine();
        engine.enable_kv_segment_cache(32);
        engine.set_budget_router(BudgetMeterRouter::new(crate::engine::router::BudgetMeter {
            remaining_tokens: 12,
            tier1_cap: 8,
            tier2_cap: 8,
            tier3_cap: 16,
            complex_prompt_threshold: 32,
            latency_budget_ms: 500.0,
        }));
        engine.enable_reasoning_readout_guard(vec![10], vec![11], 1);

        let seq_a = engine
            .add_request(AddRequest {
                user_id: "u".into(),
                request_id: "r1".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(32)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        // Router clamped max_tokens from 32 -> 12 (remaining budget).
        assert_eq!(seq_a.borrow().generation.stopping.max_tokens, 12);
        assert_eq!(engine.last_route_decisions.len(), 1);
        assert!(engine.last_route_decisions[0].1.clamped_by_budget);

        let audits = engine.audit_control_tags(&["</think>", "a"]);
        assert_eq!(audits.len(), 2);
        assert!(audits[1].is_atomic);

        // Run through completion (max_tokens=12), triggering KV segment registration.
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        assert!(!engine.allow_prefix_hit());
        let stats = engine.kv_segment_cache_stats().unwrap();
        assert!(stats.cached_entries > 0);
        assert_eq!(stats.suffix_hits, 0);
        engine.close();
    }

    #[test]
    fn engine_agentic_prompt_lookup_lpm_and_host_kv_integration() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        crate::environ::Envs::refresh_cache();

        let mut cfg = test_support::default_cfg(256, 1);
        cfg.set("use_ape", serde_json::json!(false));
        cfg.set(
            "attn_module_list",
            serde_json::json!([
                {"cfg": {"kv_compress_ratio": 2, "sink_mode": "", "index_topk": 0}},
                {}
            ]),
        );
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            CacheConfig::new(4, 0.9, 0).unwrap(),
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        )
        .unwrap();

        engine.enable_prompt_lookup_spec(PromptLookupConfig {
            enabled: true,
            min_ngram: 2,
            max_ngram: 4,
            max_draft_len: 4,
            search_window: 1024,
            prefer_most_recent: true,
        });
        engine.set_agentic_scheduler_config(AgenticSchedulerConfig {
            policy: crate::engine::scheduler::WaitingQueuePolicy::LongestPrefixMatch,
            max_wait_age: 4,
            decode_priority_interleave_steps: 1,
        });
        engine.enable_kv_segment_cache(4); // small VRAM cache to trigger eviction -> Host RAM offload
        engine.configure_host_kv_cache(1024 * 1024);

        let _seq = engine
            .add_request(AddRequest {
                user_id: "u".into(),
                request_id: "agent-turn-1".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(6)
                        .build()
                        .unwrap(),
                ),
                // Repeated n-gram pattern ending in [0, 0] (matching dummy output token 0).
                prompt_token_ids: vec![0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 1, 2, 3, 0],
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        let draft = engine.propose_prompt_lookup_draft(
            &[10, 20, 30, 40, 50, 60, 10, 20, 30],
            None,
        );
        assert_eq!(draft.tokens, vec![40, 50, 60, 10]);

        let spec_stats = engine.prompt_lookup_stats();
        assert!(spec_stats.calls >= 6);
        assert!(spec_stats.hits >= 1);
        assert!(spec_stats.proposed_tokens >= 4);

        let host_metrics = engine.host_kv_metrics().unwrap();
        assert!(host_metrics.host_kv_demotions >= 1);
        assert_eq!(host_metrics.capacity_bytes, 1024 * 1024);
        engine.close();
    }

    #[test]
    fn engine_middle_compaction_fails_closed_without_corrupting_sequence() {
        let mut engine = test_engine();
        let prompt: Vec<i32> = (0..16).collect();
        let seq = add(&mut engine, "compact", prompt);
        // Step 1 prefills 16 tokens across 4 blocks (block_size=4) + emits 1 token.
        let outs = engine.step().unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(seq.borrow().cache.block_table.len(), 4);
        let len_before = seq.borrow().get_len();

        let err = engine
            .compact_sequence_context("compact", 4, 12, &[99, 98, 97, 96])
            .unwrap_err();
        assert!(err.contains("disabled"), "{err}");
        assert_eq!(seq.borrow().get_len(), len_before);
        assert_eq!(seq.borrow().cache.block_table.len(), 4);

        // Sequence continues decoding cleanly through completion.
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        engine.close();
    }

    #[test]
    fn ignored_seq_is_finalized_in_pre_sampler_sync() {
        let mut engine = test_engine();
        let seq = add(&mut engine, "ign", vec![1, 2, 3, 4]);
        let blk = engine.block_manager.lock().unwrap().allocate_single_nolock();
        seq.borrow_mut().cache.block_table.push(blk);
        let free_before = engine.block_manager.lock().unwrap().get_num_free_blocks();
        let mut out = SchedulerOutputs::new(
            Vec::new(),
            false,
            0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        out.ignored_seqs.push(seq.clone());
        engine.pre_sampler_sync(&mut out);
        assert!(seq.borrow().cache.block_table.is_empty());
        assert_eq!(
            engine.block_manager.lock().unwrap().get_num_free_blocks(),
            free_before + 1
        );
        engine.close();
    }

    fn test_servecast_target_artifact(
        engine: &LLMEngine,
        holdout_mape: Option<f64>,
        c0_cycles: f64,
        graph_batch_sizes: Vec<u64>,
    ) -> crate::engine::servecast::runtime::CalibrationArtifact {
        use crate::engine::servecast::advisor::{
            hardware_from_sku, model_from_attrdict, PrecisionConfig, StoragePrecision,
        };
        use crate::engine::servecast::fit::{FitQuality, MeasuredFitResult};
        use crate::engine::servecast::runtime::CalibrationArtifact;
        use crate::engine::servecast::{ServeCast, TimingCoefficients};

        let model = model_from_attrdict(
            &engine.model_cfg,
            PrecisionConfig::uniform(StoragePrecision::Bf16),
        )
        .unwrap()
        .params;
        let hardware = hardware_from_sku(
            "rtx-5070-ti",
            StoragePrecision::Bf16,
            None,
            graph_batch_sizes,
        )
        .unwrap();
        let timing = TimingCoefficients {
            eta_c: 0.75,
            c0_cycles,
            cd_cycles_per_decode: 100.0,
        };
        let predictor = ServeCast::new(model, hardware, timing, holdout_mape).unwrap();
        CalibrationArtifact::new(MeasuredFitResult {
            coefficients: timing,
            training_quality: FitQuality {
                weighted_mape: 0.02,
                observations: 4,
                iterations: 1,
                converged: true,
            },
            holdout_mape,
            holdout_observations: usize::from(holdout_mape.is_some()),
            predictor,
            prepared: Vec::new(),
        })
    }

    #[test]
    fn cast002_and_cast004_absent_stale_mape_and_200_step_drift_fallback() {
        use crate::engine::servecast::advisor::{
            estimate_workload, hardware_from_sku, model_from_attrdict, PrecisionConfig,
            StoragePrecision, WorkloadShape,
        };
        use crate::engine::servecast::runtime::{
            configure_engine_with_parameters, SchedulingActivation, ServeCastRuntimeConfig,
        };
        use crate::engine::servecast::TimingCoefficients;

        let dir =
            std::env::temp_dir().join(format!("dragha_engine_servecast_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Absent calibration file fails closed; no hooks activated.
        let mut engine = test_engine();
        let missing_cfg = ServeCastRuntimeConfig {
            calibration_path: Some(dir.join("does_not_exist.json")),
            enable_predicted_curve: true,
            admission_tpot_seconds: Some(0.05),
            gpu_sku: Some("rtx-5070-ti".into()),
            ..Default::default()
        };
        assert!(engine.configure_servecast(missing_cfg).is_err());
        assert!(engine.servecast_runtime.is_none());
        assert!(engine.scheduler.predicted_admission.is_none());

        // 2. Stale calibration (mismatched model/clock/graph ladder) fails closed.
        let stale_path = dir.join("stale_calib.json");
        let mut stale = test_servecast_target_artifact(&engine, Some(0.05), 100.0, vec![1, 2, 4]);
        stale.hardware.core_clock_hz *= 0.8;
        stale.fit.predictor.hardware.core_clock_hz = stale.hardware.core_clock_hz;
        std::fs::write(&stale_path, serde_json::to_vec(&stale).unwrap()).unwrap();
        let stale_cfg = ServeCastRuntimeConfig {
            calibration_path: Some(stale_path),
            enable_predicted_curve: true,
            admission_tpot_seconds: Some(0.05),
            gpu_sku: Some("rtx-5070-ti".into()),
            ..Default::default()
        };
        assert!(engine.configure_servecast(stale_cfg).is_err());
        assert!(engine.servecast_runtime.is_none());

        // 3. Held-out MAPE >= 15% keeps hooks disabled in PredictionOnly mode and
        // preserves the measured MTP curve, while sharing the exact predictor with HTTP /predict.
        let high_mape_path = dir.join("high_mape_calib.json");
        let high_mape = test_servecast_target_artifact(&engine, Some(0.15), 100.0, Vec::new());
        std::fs::write(&high_mape_path, serde_json::to_vec(&high_mape).unwrap()).unwrap();
        let measured_curve = vec![(1, 2.5), (2, 3.0), (4, 4.0)];
        engine
            .scheduler
            .mtp_varlen
            .set_decode_perf_curve(measured_curve.clone());
        let high_cfg = ServeCastRuntimeConfig {
            calibration_path: Some(high_mape_path),
            enable_predicted_curve: true,
            admission_tpot_seconds: Some(0.05),
            gpu_sku: Some("rtx-5070-ti".into()),
            ..Default::default()
        };
        let rt = engine.configure_servecast(high_cfg).unwrap().unwrap();
        assert_eq!(rt.scheduling, SchedulingActivation::PredictionOnly);
        assert!(!rt.admission_enabled);
        assert!(!rt.predicted_curve_enabled);
        assert!(engine.scheduler.predicted_admission.is_none());
        assert_eq!(
            engine.scheduler.mtp_varlen.curve_source(),
            crate::engine::mtp_varlen::CurveSource::Measured
        );
        let http_reply = engine.servecast_http_state.read().unwrap().route_predict(
            "POST",
            "/predict",
            br#"{"requests":2,"input_tokens":8,"output_tokens":4,"prefill_chunk_tokens":8}"#,
        );
        assert_eq!(http_reply.status, 200);
        let expected = estimate_workload(
            &rt.predictor,
            &WorkloadShape {
                requests: 2,
                input_tokens: 8,
                cached_tokens: 0,
                output_tokens: 4,
                prefill_chunk_tokens: 8,
                mixed_decode_batch: None,
            },
        )
        .unwrap();
        assert_eq!(
            http_reply.body["prediction"]["prediction"]["estimate"],
            serde_json::to_value(expected.estimate).unwrap()
        );
        assert!(
            http_reply.body["prediction"]["kv_capacity"]["configured_blocks"]
                .as_u64()
                .is_some()
        );

        // 4. Held-out MAPE < 15% activates both predicted admission and predicted MTP curve,
        // and >25% drift after 200 observations reverts to PredictionOnly + measured curve.
        let good_path = dir.join("good_calib.json");
        let good = test_servecast_target_artifact(&engine, Some(0.05), 2.452e11, vec![1, 2, 4]);
        std::fs::write(&good_path, serde_json::to_vec(&good).unwrap()).unwrap();
        let model = model_from_attrdict(
            &engine.model_cfg,
            PrecisionConfig::uniform(StoragePrecision::Bf16),
        )
        .unwrap()
        .params;
        let hardware =
            hardware_from_sku("rtx-5070-ti", StoragePrecision::Bf16, None, vec![1, 2, 4]).unwrap();
        let good_cfg = ServeCastRuntimeConfig {
            calibration_path: Some(good_path),
            enable_predicted_curve: true,
            admission_tpot_seconds: Some(200.0),
            gpu_sku: Some("rtx-5070-ti".into()),
            ..Default::default()
        };
        let active_rt = configure_engine_with_parameters(&mut engine, good_cfg, model, hardware)
            .unwrap()
            .unwrap();
        assert_eq!(active_rt.scheduling, SchedulingActivation::Enabled);
        assert!(active_rt.admission_enabled);
        assert!(active_rt.predicted_curve_enabled);
        assert!(engine.scheduler.predicted_admission.is_some());
        assert_eq!(
            engine.scheduler.mtp_varlen.curve_source(),
            crate::engine::mtp_varlen::CurveSource::Predicted
        );

        for batch_idx in 0..4 {
            let _ = engine
                .add_request(AddRequest {
                    user_id: "drift".into(),
                    request_id: format!("drift-req-{batch_idx}"),
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(0.0)
                            .max_tokens(55)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: vec![1, 2, 3, 4],
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();
            while engine.has_unfinished_requests() && engine.servecast_observations < 199 {
                let _ = engine.step().unwrap();
            }
            if engine.servecast_observations >= 199 {
                break;
            }
        }
        assert_eq!(engine.servecast_observations, 199);
        assert_eq!(
            engine.servecast_runtime.as_ref().unwrap().scheduling,
            SchedulingActivation::Enabled
        );
        // Observation 200 triggers the >25% EWMA drift gate.
        let _ = engine.step().unwrap();
        let drifted = engine.servecast_runtime.as_ref().unwrap();
        assert_eq!(drifted.scheduling, SchedulingActivation::PredictionOnly);
        assert!(!drifted.admission_enabled);
        assert!(!drifted.predicted_curve_enabled);
        assert!(engine.scheduler.predicted_admission.is_none());
        assert_eq!(
            engine.scheduler.mtp_varlen.curve_source(),
            crate::engine::mtp_varlen::CurveSource::Measured
        );
        assert_eq!(
            engine.scheduler.mtp_varlen.decode_perf_curve(),
            measured_curve.as_slice()
        );
        // /predict continues serving in PredictionOnly mode after fallback.
        let post_drift_reply = engine.servecast_http_state.read().unwrap().route_predict(
            "POST",
            "/predict",
            br#"{"requests":1,"input_tokens":4,"output_tokens":4,"prefill_chunk_tokens":4}"#,
        );
        assert_eq!(post_drift_reply.status, 200);
        assert_eq!(
            post_drift_reply.body["prediction"]["scheduling"],
            serde_json::json!("prediction_only")
        );

        // Operator-declared manual coefficients are never scheduling eligible.
        let manual_cfg = ServeCastRuntimeConfig {
            coefficients: Some(TimingCoefficients::default()),
            gpu_sku: Some("rtx-5070-ti".into()),
            ..Default::default()
        };
        let manual_rt = engine.configure_servecast(manual_cfg).unwrap().unwrap();
        assert_eq!(manual_rt.scheduling, SchedulingActivation::PredictionOnly);
        assert!(!manual_rt.admission_enabled);
        assert!(!manual_rt.predicted_curve_enabled);

        engine.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hybrid_prefix_cache_reuses_multi_turn_prefix() {
        let mut engine = test_engine();
        engine.enable_hybrid_prefix_cache(4);

        let prompt1: Vec<i32> = (10..50).collect(); // 40 tokens, block_size = 4 -> 10 blocks
        engine
            .add_request(AddRequest {
                request_id: "turn-1".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(4)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt1.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        let mut turn1_tokens = Vec::new();
        while engine.has_unfinished_requests() {
            for out in engine.step().unwrap() {
                if out.request_id == "turn-1" && out.token_id >= 0 {
                    turn1_tokens.push(out.token_id);
                }
            }
        }
        assert_eq!(turn1_tokens.len(), 4);

        // Turn 2 appends Turn 1 prompt + generated tokens that were forward-passed
        // (`turn1_tokens[..len-1]`) plus a follow-up user turn.
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&turn1_tokens[..turn1_tokens.len() - 1]);
        prompt2.extend_from_slice(&[90, 91, 92, 93, 94, 95]);

        engine
            .add_request(AddRequest {
                request_id: "turn-2".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(4)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt2,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        let mut turn2_tokens = Vec::new();
        while engine.has_unfinished_requests() {
            for out in engine.step().unwrap() {
                if out.request_id == "turn-2" && out.token_id >= 0 {
                    turn2_tokens.push(out.token_id);
                }
            }
        }
        assert_eq!(turn2_tokens.len(), 4);

        let stats = engine.hybrid_prefix_cache_stats().unwrap();
        assert!(stats.hits >= 1, "expected at least 1 prefix cache hit, got {stats:?}");
        assert!(
            stats.cached_tokens_reused >= 40,
            "expected >= 40 reused tokens, got {stats:?}"
        );
        assert!(
            engine.take_request_cached_tokens("turn-2") >= 40,
            "expected recorded cached_tokens for turn-2"
        );

        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    fn prompt_logprobs_test_engine(
        max_num_batched_tokens: i32,
        chunked_prefill: bool,
    ) -> LLMEngine {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        std::env::remove_var("DRAGHAENGINE_MAX_BACKTRACKING_TOKENS");
        std::env::remove_var("DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE");
        std::env::remove_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        std::env::remove_var("DRAGHAENGINE_YOCO_PREFILL_TRUNCATION_MODE");
        crate::environ::Envs::refresh_cache();
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let cache = CacheConfig::new(4, 0.9, 0).unwrap();
        LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 256))),
        )
        .unwrap()
    }

    fn run_scoring_request(
        engine: &mut LLMEngine,
        request_id: &str,
        prompt: Vec<i32>,
        max_tokens: i32,
    ) -> (Vec<i32>, Vec<f32>) {
        engine
            .add_request(AddRequest {
                request_id: request_id.to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(max_tokens)
                        .ignore_eos(true)
                        .prompt_logprobs(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .expect("scoring request accepted");
        let mut tokens = Vec::new();
        let mut scores: Option<Vec<f32>> = None;
        let mut steps = 0usize;
        while engine.has_unfinished_requests() {
            steps += 1;
            assert!(steps <= 256, "scoring request {request_id} did not finish");
            for out in engine.step().unwrap() {
                if out.request_id == request_id {
                    if out.token_id >= 0 {
                        tokens.push(out.token_id);
                    }
                    if out.prompt_logprobs.is_some() {
                        scores = out.prompt_logprobs.clone();
                    }
                }
            }
        }
        (tokens, scores.expect("complete prompt scores attached to output"))
    }

    #[test]
    fn prompt_logprobs_chunked_prefill_matches_single_prefill() {
        let prompt: Vec<i32> = (10..34).collect(); // 24 tokens

        let mut plain = prompt_logprobs_test_engine(64, false);
        let (_, single) = run_scoring_request(&mut plain, "single", prompt.clone(), 1);
        plain.close();

        // Budget 8 forces 8-token prefill chunks under chunked prefill.
        let mut chunked = prompt_logprobs_test_engine(8, true);
        let (_, chunked_scores) = run_scoring_request(&mut chunked, "chunked", prompt.clone(), 1);
        chunked.close();

        assert_eq!(single.len(), prompt.len() - 1);
        assert_eq!(chunked_scores.len(), prompt.len() - 1);
        for (a, b) in single.iter().zip(chunked_scores.iter()) {
            assert!(a.is_finite() && *a <= 0.0, "score {a} must be a logprob");
            assert!(
                (a - b).abs() < 1e-4,
                "chunked score {b} diverged from single-prefill {a}"
            );
        }
    }

    #[test]
    fn prompt_logprobs_single_token_prompt_has_no_scores() {
        let mut engine = prompt_logprobs_test_engine(64, false);
        let (_, scores) = run_scoring_request(&mut engine, "one", vec![42], 1);
        engine.close();
        assert!(scores.is_empty());
    }

    #[test]
    fn prompt_logprobs_not_skipped_by_hybrid_prefix_restore() {
        let mut engine = prompt_logprobs_test_engine(64, false);
        engine.enable_hybrid_prefix_cache(4);
        let prompt1: Vec<i32> = (10..50).collect();
        let (tokens1, scores1) =
            run_scoring_request(&mut engine, "score-1", prompt1.clone(), 4);
        assert_eq!(scores1.len(), prompt1.len() - 1);

        // Same multi-turn shape the hybrid cache captures: a restore here would
        // skip scoring the shared prefix tokens.
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&tokens1[..tokens1.len() - 1]);
        let hits_before = engine.hybrid_prefix_cache_stats().unwrap().hits;
        let (_, scores2) = run_scoring_request(&mut engine, "score-2", prompt2.clone(), 1);
        let hits_after = engine.hybrid_prefix_cache_stats().unwrap().hits;
        engine.close();

        assert_eq!(scores2.len(), prompt2.len() - 1);
        for (a, b) in scores1.iter().zip(scores2.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "prefix score {b} diverged from first-request {a}"
            );
        }
        assert_eq!(
            hits_after, hits_before,
            "a prompt_logprobs request must not reuse a restored prefix"
        );
    }

    fn scoring_sequence(
        request_id: &str,
        prompt_len: usize,
        num_tokens: usize,
        block_table: Vec<usize>,
        status: SequenceStatus,
    ) -> Sequence {
        Sequence::new(
            SequenceRequest {
                seq_id: 1,
                request_id: request_id.into(),
                user_id: String::new(),
                arrival_time: 0.0,
            },
            SequenceInput {
                tokens: SequenceData::new((0..prompt_len as i32).collect()),
                ..Default::default()
            },
            SamplingParams::builder()
                .prompt_logprobs(true)
                .build()
                .unwrap(),
            KvCacheState {
                block_size: 4,
                num_tokens,
                block_table,
                ..Default::default()
            },
            MtpState::default(),
            StructuredOutputState::default(),
            SequenceScheduleState {
                status,
                ..Default::default()
            },
        )
    }

    #[test]
    fn prompt_logprob_chunk_mismatch_clears_only_that_request() {
        // Complete final chunk for a 5-token prompt: 4 scores.
        let mut good = scoring_sequence("good", 5, 5, vec![0], SequenceStatus::Running);
        accumulate_prompt_logprob_chunk(&mut good, Some(&[-0.1, -0.2, -0.3, -0.4]), 1);
        assert_eq!(good.generation.prompt_logprobs.as_ref().unwrap().len(), 4);

        // Missing row on the final chunk: only this request's accumulator is
        // cleared (so `build_request_outputs` attaches no partial scores);
        // the valid request beside it is untouched.
        let mut missing = scoring_sequence("missing", 5, 5, vec![0], SequenceStatus::Running);
        missing.generation.prompt_logprobs = Some(vec![9.0, 9.0]);
        accumulate_prompt_logprob_chunk(&mut missing, None, 1);
        assert!(missing.generation.prompt_logprobs.is_none());
        assert_eq!(good.generation.prompt_logprobs.as_ref().unwrap().len(), 4);

        // Short row on the final chunk likewise clears only its own scores.
        let mut short = scoring_sequence("short", 5, 5, vec![0], SequenceStatus::Running);
        accumulate_prompt_logprob_chunk(&mut short, Some(&[-0.1, -0.2]), 1);
        assert!(short.generation.prompt_logprobs.is_none());
        assert_eq!(good.generation.prompt_logprobs.as_ref().unwrap().len(), 4);
    }

    #[test]
    fn prompt_logprob_chunk_discards_waiting_empty_step() {
        // Mirrors the scheduler discard: Waiting + empty block table means
        // the step is dropped without advancing, so its rows are neither
        // appended nor validated against the un-advanced cache state.
        let mut discarded =
            scoring_sequence("discarded", 5, 0, Vec::new(), SequenceStatus::Waiting);
        discarded.generation.prompt_logprobs = Some(vec![1.0, 2.0]);
        accumulate_prompt_logprob_chunk(&mut discarded, Some(&[3.0, 4.0, 5.0]), 0);
        assert_eq!(
            discarded.generation.prompt_logprobs,
            Some(vec![1.0, 2.0]),
            "discarded Waiting+empty step must leave the accumulator untouched"
        );

        // Waiting with blocks allocated is not discarded: an intermediate
        // chunk appends and validates normally.
        let mut live = scoring_sequence("live", 5, 3, vec![0], SequenceStatus::Waiting);
        accumulate_prompt_logprob_chunk(&mut live, Some(&[-0.1, -0.2, -0.3]), 0);
        assert_eq!(live.generation.prompt_logprobs.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn hybrid_prefix_cache_evicts_under_block_pressure() {
        let mut engine = test_engine();
        engine.enable_hybrid_prefix_cache(16);

        // `test_engine` has max_model_len=64 and 64 blocks (63 usable) of block_size=4.
        // Cache 3 distinct 44-token requests (11 blocks post-prefill + 12 blocks post-turn
        // share underlying blocks via refcounts, totaling >33 pinned block slots / leaving
        // fewer free blocks than the 15 blocks needed by the next 60-token prompt).
        for idx in 0..4usize {
            let base = ((idx * 40) % 200) as i32;
            let prompt: Vec<i32> = (0..48).map(|j| base + (j % 40)).collect();
            let rid = format!("heavy-prefix-{idx}");
            engine
                .add_request(AddRequest {
                    request_id: rid,
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(0.0)
                            .max_tokens(2)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: prompt,
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();
            while engine.has_unfinished_requests() {
                let _ = engine.step().unwrap();
            }
        }
        assert!(engine.hybrid_prefix_cache_stats().unwrap().pinned_blocks > 0);

        // Submit an unrelated 60-token prompt (15 blocks), forcing LRU eviction.
        let prompt2: Vec<i32> = (0..60).map(|i| 180 + (i % 60)).collect();
        engine
            .add_request(AddRequest {
                request_id: "unrelated-prompt".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt2,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        let mut got_unrelated = 0;
        while engine.has_unfinished_requests() {
            for out in engine.step().unwrap() {
                if out.request_id == "unrelated-prompt" && out.token_id >= 0 {
                    got_unrelated += 1;
                }
            }
        }
        assert_eq!(got_unrelated, 2);

        let stats = engine.hybrid_prefix_cache_stats().unwrap();
        assert!(stats.evictions >= 1, "expected eviction under block pressure, got {stats:?}");

        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    struct EnvVarGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
            crate::environ::Envs::refresh_cache();
            Self { key, prev }
        }

        fn remove(key: &'static str) -> Self {
            let prev = std::env::var_os(key);
            std::env::remove_var(key);
            crate::environ::Envs::refresh_cache();
            Self { key, prev }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            if let Some(prev) = &self.prev {
                std::env::set_var(self.key, prev);
            } else {
                std::env::remove_var(self.key);
            }
            crate::environ::Envs::refresh_cache();
        }
    }

    fn qwen4_test_cfg(vocab_size: usize, n_layer: usize) -> crate::attrdict::AttrDict {
        let mut cfg = test_support::swa_cfg(vocab_size, n_layer, 4);
        let layer_types: Vec<serde_json::Value> = (0..n_layer)
            .map(|l| {
                if l % 4 == 3 {
                    serde_json::Value::String("full_attention".into())
                } else {
                    serde_json::Value::String("linear_attention".into())
                }
            })
            .collect();
        let extras = serde_json::json!({
            "dtype": "bfloat16",
            "hidden_act": "silu",
            "attention_bias": false,
            "attention_dropout": 0.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {
                "rope_type": "mrope",
                "rope_theta": 10000000.0,
                "mrope_section": [2, 2, 0],
                "mrope_interleaved": true
            },
            "output_gate_type": "sigmoid",
            "layer_types": layer_types,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 32,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "split_ngram_parts": 4,
            "heads_per_ngram": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "norm_topk_prob": true
        });
        if let Some(obj) = extras.as_object() {
            for (k, v) in obj {
                cfg.set(k, v.clone());
            }
        }
        cfg
    }

    fn qwen4_test_engine(eos_id: i32, zos_enabled: bool) -> (LLMEngine, Vec<EnvVarGuard>) {
        let mut guards = vec![
            EnvVarGuard::set("DRAGHAENGINE_USE_NEXTN_DECODE", "0"),
            EnvVarGuard::set("DRAGHAENGINE_ENFORCE_EAGER", "1"),
            EnvVarGuard::set("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64"),
            EnvVarGuard::set(
                "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
                if zos_enabled { "1" } else { "0" },
            ),
        ];
        std::env::remove_var("DRAGHAENGINE_MAX_BACKTRACKING_TOKENS");
        std::env::remove_var("DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE");
        std::env::remove_var("DRAGHAENGINE_YOCO_PREFILL_TRUNCATION_MODE");
        crate::environ::Envs::refresh_cache();

        let cfg = qwen4_test_cfg(256, 4);
        let model_config = ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(256),
            Some(256),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 256,
            runtime_max_model_len: 256,
            max_num_batched_tokens: 256,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let cache = CacheConfig::new(16, 0.9, 0).unwrap();
        let engine = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(eos_id, 256))),
        )
        .unwrap();
        let _ = &mut guards;
        (engine, guards)
    }

    #[test]
    fn zos_eos_and_max_tokens_flush_immediately_and_align_post_turn_cache() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // Probe the deterministic decode token produced on step 2 for `eos_prompt`
        // so we can configure it as `eos_id` in the ZOS=1 test engine.
        let eos_prompt: Vec<i32> = (10..30).collect(); // 20 tokens (non-block-aligned for block_size=16)
        let decode_tok = {
            let (mut probe, _probe_guards) = qwen4_test_engine(-1, false);
            probe
                .add_request(AddRequest {
                    request_id: "probe".to_string(),
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(0.0)
                            .max_tokens(2)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: eos_prompt.clone(),
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();
            let _ = probe.step().unwrap();
            let out2 = probe.step().unwrap();
            let tok = out2[0].token_id;
            probe.close();
            tok
        };

        let (mut engine, _env_guards) = qwen4_test_engine(decode_tok, true);
        engine.enable_hybrid_prefix_cache(8);
        assert!(engine.state_manager.is_some());

        // Case A: Finish via EOS on decode step under ZOS=1 (`first_n_token_no_eos=1`
        // ensures prefill does not stop early even if prefill token == decode_tok).
        let eos_seq = engine
            .add_request(AddRequest {
                request_id: "zos-eos".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(10)
                        .ignore_eos(false)
                        .first_n_token_no_eos(1)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: eos_prompt.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        // Step 1 (prefill): post-processed immediately.
        let out1 = engine.step().unwrap();
        assert_eq!(out1.len(), 1);
        assert!(!out1[0].finished);
        assert!(engine.driver_worker.prev_step_state.is_none());

        // Step 2 (decode): emits `decode_tok == eos_id` -> must flush immediately (no stale prev_step_state).
        let out2 = engine.step().unwrap();
        assert_eq!(out2.len(), 1);
        assert_eq!(out2[0].token_id, decode_tok);
        assert!(out2[0].finished);
        assert_eq!(out2[0].finish_reason.as_deref(), Some("stop"));
        assert!(
            engine.driver_worker.prev_step_state.is_none(),
            "EOS boundary decode step under ZOS=1 must flush immediately"
        );
        assert!(eos_seq.borrow().is_finished());
        let eos_cached_len = eos_seq.borrow().cache.num_tokens;
        assert_eq!(eos_cached_len, 21);
        let eos_expected_tokens = eos_seq.borrow().get_token_ids()[..eos_cached_len].to_vec();
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            let post_turn = cache
                .entries
                .iter()
                .find(|e| e.tokens == eos_expected_tokens)
                .expect("expected post_turn entry aligned to seq.cache.num_tokens");
            assert_eq!(post_turn.tokens.len(), eos_cached_len);
            assert!(!post_turn.pool_b_state.is_empty());
        }

        // Case B: Turn 2 hits the `post_turn` entry (21 tokens) and finishes via `max_tokens=2` under ZOS=1.
        let mut turn2_prompt = eos_expected_tokens.clone();
        turn2_prompt.extend_from_slice(&[70, 71, 72, 73]); // 25 tokens total
        let max_tok_seq = engine
            .add_request(AddRequest {
                request_id: "zos-max-tokens".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: turn2_prompt,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        let m1 = engine.step().unwrap();
        assert_eq!(m1.len(), 1);
        assert!(!m1[0].finished);
        assert!(engine.driver_worker.prev_step_state.is_none());
        assert_eq!(engine.take_request_cached_tokens("zos-max-tokens"), 21);

        let m2 = engine.step().unwrap();
        assert_eq!(m2.len(), 1);
        assert!(m2[0].finished);
        assert_eq!(m2[0].finish_reason.as_deref(), Some("length"));
        assert!(
            engine.driver_worker.prev_step_state.is_none(),
            "max_tokens boundary decode step under ZOS=1 must flush immediately"
        );
        assert!(max_tok_seq.borrow().is_finished());
        let max_cached_len = max_tok_seq.borrow().cache.num_tokens;
        assert_eq!(max_cached_len, 26);
        let max_expected_tokens = max_tok_seq.borrow().get_token_ids()[..max_cached_len].to_vec();
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            let post_turn = cache
                .entries
                .iter()
                .find(|e| e.tokens == max_expected_tokens)
                .expect("expected max_tokens post_turn entry aligned to seq.cache.num_tokens");
            assert_eq!(post_turn.tokens.len(), max_cached_len);
        }

        // Case C: Verify `step_state_will_finish_any_seq` returns false for non-finishing decode
        // and true for EOS, max_tokens, max_model_len, so_status=-1, and accepted draft EOS.
        let mut probe_turn = max_expected_tokens.clone();
        probe_turn.extend_from_slice(&[80, 81, 82, 83]); // 30 tokens total
        engine
            .add_request(AddRequest {
                request_id: "zos-defer-check".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(5)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: probe_turn,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap(); // prefill -> output_len=1
        let d_defer = engine.step().unwrap(); // non-finishing decode -> deferred
        assert!(d_defer.is_empty());
        let deferred = engine.driver_worker.take_prev_step_state().unwrap();
        assert!(
            !engine.step_state_will_finish_any_seq(&deferred),
            "non-finishing decode step must remain deferred"
        );
        // Check EOS detection on step_state_will_finish_any_seq.
        let mut eos_state = deferred.clone();
        eos_state.sampler_output.sampled_token.token_ids[0] = decode_tok;
        assert!(engine.step_state_will_finish_any_seq(&eos_state));
        // Check so_status == -1 detection.
        let mut so_state = deferred.clone();
        so_state.sampler_output.so_status = Some(vec![-1]);
        assert!(engine.step_state_will_finish_any_seq(&so_state));
        // Check accepted draft token hitting EOS.
        let mut draft_state = deferred.clone();
        if let Some(so) = draft_state.scheduler_outputs.as_mut() {
            so.seqlens_q[0] = 2;
        }
        draft_state.sampler_output.verified_tokens.token_ids = vec![decode_tok, -1];
        assert!(engine.step_state_will_finish_any_seq(&draft_state));
        // Flush deferred cleanly, abort the probe sequence, and drain before closing.
        engine.driver_worker.set_prev_step_state(deferred);
        let _ = engine.flush_inflight_reqs().unwrap();
        let _ = engine.abort_request(&["zos-defer-check".to_string()]);
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }

        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    #[test]
    fn zos_multi_step_decode_without_drafter_matches_non_zos_bit_exact() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let prompt: Vec<i32> = (10..26).collect();
        let run_with_zos = |zos: bool| -> (Vec<i32>, usize) {
            let (mut engine, _env_guards) = qwen4_test_engine(2, zos);
            engine
                .add_request(AddRequest {
                    request_id: "zos-parity".to_string(),
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(0.0)
                            .max_tokens(8)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: prompt.clone(),
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();

            let mut tokens = Vec::new();
            let mut deferred_steps = 0usize;
            for _ in 0..32 {
                if !engine.has_unfinished_requests() {
                    break;
                }
                let outs = engine.step().unwrap();
                if engine.driver_worker.has_prev_step_state() {
                    deferred_steps += 1;
                }
                for out in outs {
                    if out.request_id == "zos-parity" {
                        tokens.push(out.token_id);
                    }
                }
            }
            for out in engine.flush_inflight_reqs().unwrap() {
                if out.request_id == "zos-parity" {
                    tokens.push(out.token_id);
                }
            }
            engine.close();
            (tokens, deferred_steps)
        };

        let (base_tokens, base_deferred) = run_with_zos(false);
        let (zos_tokens, zos_deferred) = run_with_zos(true);
        assert_eq!(base_deferred, 0);
        assert!(
            zos_deferred >= 5,
            "expected ZOS to defer non-finishing decode steps, got {zos_deferred}"
        );
        assert_eq!(base_tokens.len(), 8);
        assert_eq!(
            zos_tokens, base_tokens,
            "ZOS multi-step decode without drafter must match non-ZOS bit-for-bit"
        );
    }

    #[test]
    fn mixed_prefill_decode_matches_non_mixed_bit_exact_with_zos_and_prefix_cache() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let prompt_a: Vec<i32> = (10..26).collect(); // 16 tokens
        let prompt_b: Vec<i32> = (30..78).collect(); // 48 tokens (multiple chunks at chunk_cap=16)

        let run = |mixed: bool, zos: bool| -> (Vec<i32>, Vec<i32>, usize) {
            let (mut engine, _env_guards) = qwen4_test_engine(2, zos);
            engine.enable_hybrid_prefix_cache(8);
            engine.scheduler.chunked_prefill = true;
            engine.scheduler.max_num_batched_tokens = 32;
            engine.scheduler.decode_interleave_chunk_tokens = 16;
            engine.scheduler.mixed_prefill_decode = mixed;

            engine
                .add_request(AddRequest {
                    request_id: "req-a".to_string(),
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(0.0)
                            .max_tokens(10)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: prompt_a.clone(),
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();

            let mut out_a = Vec::new();
            let mut out_b = Vec::new();
            let mut mixed_steps = 0usize;
            let mut added_b = false;

            for step in 0..80 {
                if step == 3 && !added_b {
                    engine
                        .add_request(AddRequest {
                            request_id: "req-b".to_string(),
                            sampling_params: Some(
                                SamplingParams::builder()
                                    .temperature(0.0)
                                    .max_tokens(6)
                                    .ignore_eos(true)
                                    .build()
                                    .unwrap(),
                            ),
                            prompt_token_ids: prompt_b.clone(),
                            enqueue: true,
                            ..Default::default()
                        })
                        .unwrap()
                        .unwrap();
                    added_b = true;
                }
                if !engine.has_unfinished_requests() && added_b {
                    break;
                }
                let outs = engine.step().unwrap();
                if mixed
                    && engine.servecast_last_step_is_prompt == Some(true)
                    && outs.iter().any(|o| o.request_id == "req-a")
                {
                    mixed_steps += 1;
                }
                for out in outs {
                    if out.request_id == "req-a" {
                        out_a.push(out.token_id);
                    } else if out.request_id == "req-b" {
                        out_b.push(out.token_id);
                    }
                }
            }
            for out in engine.flush_inflight_reqs().unwrap() {
                if out.request_id == "req-a" {
                    out_a.push(out.token_id);
                } else if out.request_id == "req-b" {
                    out_b.push(out.token_id);
                }
            }
            engine.close();
            (out_a, out_b, mixed_steps)
        };

        let (base_a, base_b, _) = run(false, false);
        let (mix_a, mix_b, mix_steps) = run(true, false);
        let (mix_zos_a, mix_zos_b, mix_zos_steps) = run(true, true);

        assert_eq!(base_a.len(), 10);
        assert_eq!(base_b.len(), 6);
        assert!(
            mix_steps >= 2,
            "expected mixed prefill+decode steps to advance req-a during req-b prefill, got {mix_steps}"
        );
        assert!(
            mix_zos_steps >= 2,
            "expected mixed+ZOS steps to advance req-a during req-b prefill, got {mix_zos_steps}"
        );
        assert_eq!(mix_a, base_a, "mixed req-a tokens must match non-mixed bit-exact");
        assert_eq!(mix_b, base_b, "mixed req-b tokens must match non-mixed bit-exact");
        assert_eq!(mix_zos_a, base_a, "mixed+ZOS req-a tokens must match bit-exact");
        assert_eq!(mix_zos_b, base_b, "mixed+ZOS req-b tokens must match bit-exact");
    }

    #[test]
    fn defense_in_depth_skips_post_turn_capture_for_overlapped_state_id() {
        let _guard = RANK_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (mut engine, _env_guards) = qwen4_test_engine(2, true);
        engine.enable_hybrid_prefix_cache(8);

        let prompt: Vec<i32> = (10..42).collect(); // 32 tokens (block-aligned for block_size=16)
        let seq = engine
            .add_request(AddRequest {
                request_id: "overlap-test".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(10)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        // Step 1 (prefill): captures post_prefill len=32.
        let out1 = engine.step().unwrap();
        assert_eq!(out1.len(), 1);
        let sid = seq.borrow().cache.state_id;
        assert!(sid >= 0);

        // Step 2 (decode 1): non-finishing -> deferred to prev_step_state.
        let out2 = engine.step().unwrap();
        assert!(out2.is_empty());
        let mut prev = engine.driver_worker.take_prev_step_state().unwrap();

        // Simulate `curr_step_state` having already stepped `sid` before `prev` finishes `seq`:
        // `post_process_step_with_overlapped_states` must skip capturing the overlapped `post_turn` entry.
        prev.sampler_output.sampled_token.token_ids[0] = 2; // EOS
        let mut overlapped = HashSet::new();
        overlapped.insert(sid);
        let outs = engine
            .post_process_step_with_overlapped_states(prev, Some(&overlapped))
            .unwrap();
        assert_eq!(outs.len(), 1);
        assert!(outs[0].finished);
        assert!(seq.borrow().is_finished());
        assert_eq!(seq.borrow().cache.num_tokens, 33);

        let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
        assert_eq!(
            cache.entries.len(),
            1,
            "expected only the initial post_prefill entry; overlapped post_turn must be skipped"
        );
        assert_eq!(cache.entries[0].tokens.len(), 32);

        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    #[test]
    fn post_prefill_partial_tail_block_is_cow_cloned_and_eviction_has_no_leaks() {
        let mut engine = test_engine();
        engine.enable_hybrid_prefix_cache(4);

        let block_size = engine.cache_config.block_size as usize;
        assert_eq!(block_size, 4);

        // 10 tokens -> 2 full blocks + 1 partial tail block (10 % 4 = 2).
        let prompt: Vec<i32> = (10..20).collect();
        let seq = engine
            .add_request(AddRequest {
                request_id: "partial-prefill".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(4)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        // Step 1 (prefill): seq has 10 cached tokens across 3 blocks.
        let out1 = engine.step().unwrap();
        assert_eq!(out1.len(), 1);
        assert!(!out1[0].finished);
        let live_blocks = seq.borrow().cache.block_table.clone();
        assert_eq!(live_blocks.len(), 3);
        let orig_tail = live_blocks[2];

        let snapshot_tail = {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            assert_eq!(cache.entries.len(), 1);
            let entry = &cache.entries[0];
            assert_eq!(entry.tokens, prompt);
            assert_eq!(entry.pinned_blocks.len(), 3);
            assert_eq!(&entry.pinned_blocks[..2], &live_blocks[..2]);
            assert_ne!(
                entry.pinned_blocks[2], orig_tail,
                "post_prefill partial tail block must be CoW-cloned, not pinned directly"
            );
            entry.pinned_blocks[2]
        };

        // Verify exact refcounts via shared/live invariants:
        // full blocks are pinned (refcount > 1), while live tail and snapshot tail are unshared (refcount == 1).
        {
            let bm = engine.block_manager.lock().unwrap();
            assert!(bm.is_shared_nolock(live_blocks[0]));
            assert!(bm.is_shared_nolock(live_blocks[1]));
            assert!(bm.is_live_nolock(orig_tail));
            assert!(!bm.is_shared_nolock(orig_tail));
            assert!(bm.is_live_nolock(snapshot_tail));
            assert!(!bm.is_shared_nolock(snapshot_tail));
        }

        // Snapshot the KV bytes of `snapshot_tail`, mutate `orig_tail` via decode + explicit
        // sentinel writes, and confirm `snapshot_tail` remains byte-for-byte immutable.
        let block_bytes = engine
            .driver_worker
            .cache_engine
            .as_ref()
            .unwrap()
            .gpu_cache
            .block_bytes;
        let snapshot_before = engine.driver_worker.cache_engine.as_ref().unwrap().gpu_blocks
            [snapshot_tail * block_bytes..(snapshot_tail + 1) * block_bytes]
            .to_vec();
        {
            let ce = engine.driver_worker.cache_engine.as_mut().unwrap();
            let orig_slice = &mut ce.gpu_blocks[orig_tail * block_bytes..(orig_tail + 1) * block_bytes];
            for (i, b) in orig_slice.iter_mut().enumerate() {
                *b ^= (i as u8).wrapping_add(0x5A);
            }
        }
        // Also run a decode step that writes into the live sequence's partial tail block.
        let _ = engine.step().unwrap();
        let snapshot_after = &engine.driver_worker.cache_engine.as_ref().unwrap().gpu_blocks
            [snapshot_tail * block_bytes..(snapshot_tail + 1) * block_bytes];
        assert_eq!(
            snapshot_before.as_slice(),
            snapshot_after,
            "snapshot_tail must remain unmutated after writes to live sequence's orig_tail"
        );

        // Drain the rest of the sequence.
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }

        // Evict all entries and verify every block (including snapshot_tail) is freed with zero leaks.
        {
            let cache = engine.hybrid_prefix_cache.as_mut().unwrap();
            let mut bm = engine.block_manager.lock().unwrap();
            while cache.evict_lru_except(&mut bm, None).is_some() {}
            assert_eq!(cache.stats.pinned_blocks, 0);
            assert!(!bm.is_live_nolock(live_blocks[0]));
            assert!(!bm.is_live_nolock(live_blocks[1]));
            assert!(!bm.is_live_nolock(orig_tail));
            assert!(!bm.is_live_nolock(snapshot_tail));
            assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
        }

        // Also verify graceful skip when no free block is available for snapshot_tail.
        let seq2 = engine
            .add_request(AddRequest {
                request_id: "no-free-block".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: (50..60).collect(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let (seq_metadata_list, mut scheduler_outputs) = engine.scheduler.schedule();
        assert!(scheduler_outputs.prompt_run);
        let state = engine
            .driver_worker
            .execute_forward_and_sample(true, false, seq_metadata_list, &scheduler_outputs)
            .unwrap();
        // Exhaust all remaining free blocks temporarily.
        let drained = {
            let mut bm = engine.block_manager.lock().unwrap();
            let rem = bm.get_num_free_blocks();
            bm.allocate_nolock(rem)
        };
        let outs = engine
            ._process_model_outputs(&state.sampler_output, &mut scheduler_outputs)
            .unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(seq2.borrow().cache.num_tokens, 10);
        assert_eq!(
            engine.hybrid_prefix_cache.as_ref().unwrap().entries.len(),
            0,
            "post_prefill partial tail capture must skip cleanly when no free block is available"
        );
        engine
            .block_manager
            .lock()
            .unwrap()
            .free_blocks_nolock(&drained);
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }

        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    struct ImStartTestTokenizer {
        im_start_id: i32,
        inner: ByteTokenizer,
    }

    impl Tokenizer for ImStartTestTokenizer {
        fn encode(&self, text: &str) -> Vec<i32> {
            if text == "<|im_start|>" {
                vec![self.im_start_id]
            } else {
                self.inner.encode(text)
            }
        }

        fn decode(&self, token_ids: &[i32]) -> String {
            self.inner.decode(token_ids)
        }

        fn eos_token_id(&self) -> i32 {
            self.inner.eos_token_id()
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
    }

    fn chunked_test_engine(tokenizer: Box<dyn Tokenizer>) -> LLMEngine {
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let cache = CacheConfig::new(4, 0.9, 0).unwrap();
        LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(tokenizer),
        )
        .unwrap()
    }

    #[test]
    fn hybrid_prefix_cache_turn_boundary_checkpoint_hits_on_tail_mismatch() {
        let _env_lock = crate::environ::environment_test_lock();
        let _g0 = EnvVarGuard::set("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        let _g1 = EnvVarGuard::set("DRAGHAENGINE_ENFORCE_EAGER", "1");
        let _g2 = EnvVarGuard::set("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        let _g3 = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS", "16384");

        let im_start_id = 250;
        let mut engine = chunked_test_engine(Box::new(ImStartTestTokenizer {
            im_start_id,
            inner: ByteTokenizer::new(-1, 256),
        }));
        assert_eq!(engine.im_start_token_id, Some(im_start_id));
        engine.enable_hybrid_prefix_cache(16);

        // 21-token shared history (non-block-aligned: 21 % 4 = 1, exercising CoW partial-tail clone!)
        // followed by <|im_start|> assistant \n <think>.
        let shared_prefix: Vec<i32> = (10..31).collect();
        let mut prompt1 = shared_prefix.clone();
        prompt1.extend_from_slice(&[im_start_id, 101, 102, 103]);

        let seq1 = engine
            .add_request(AddRequest {
                request_id: "w4-turn-1".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt1.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        // Step 1 should stop at the turn-boundary checkpoint (len 21) while still Waiting,
        // capturing the partial-tail checkpoint mid-chunked prefill.
        let out1 = engine.step().unwrap();
        assert!(out1.is_empty(), "checkpoint chunk must not emit decode token yet");
        assert_eq!(seq1.borrow().cache.num_tokens, 21);
        assert_eq!(seq1.borrow().schedule.status, SequenceStatus::Waiting);
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            assert!(
                cache.entries.iter().any(|e| e.tokens == shared_prefix),
                "expected mid-chunked turn-boundary checkpoint of length 21 to be captured"
            );
        }

        // Drain the rest of Turn 1 (remaining 4 prompt tokens + 2 decode tokens).
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        assert!(
            engine
                .hybrid_prefix_cache
                .as_ref()
                .unwrap()
                .registered_checkpoints
                .is_empty(),
            "registered checkpoints must be cleaned up once request finishes"
        );

        // Turn 2 (W4 reasoning=False): drops `<think>` -> 2-token tail mismatch vs Turn 1 full prompt,
        // but exact match on the 21-token turn-boundary checkpoint!
        let mut prompt2 = shared_prefix.clone();
        prompt2.extend_from_slice(&[im_start_id, 101, 102]);
        engine
            .add_request(AddRequest {
                request_id: "w4-turn-2".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt2,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        assert_eq!(
            engine.take_request_cached_tokens("w4-turn-2"),
            21,
            "W4 reasoning=False turn must hit the 21-token turn-boundary checkpoint"
        );

        // Turn 3 (W3b Round 2): appends `<|im_start|> user \n ...` instead of assistant+<think>,
        // causing a 4-token role tail mismatch vs Turn 1, yet still hitting the 21-token checkpoint!
        let mut prompt3 = shared_prefix.clone();
        prompt3.extend_from_slice(&[im_start_id, 201, 202, 203, 204, 205]);
        engine
            .add_request(AddRequest {
                request_id: "w3b-round-2".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt3,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        assert_eq!(
            engine.take_request_cached_tokens("w3b-round-2"),
            21,
            "W3b Round 2 role-tail mismatch must hit the 21-token turn-boundary checkpoint"
        );

        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    #[test]
    fn hybrid_prefix_cache_periodic_checkpoints_and_configurable_capacity() {
        let _env_lock = crate::environ::environment_test_lock();
        let _g0 = EnvVarGuard::set("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        let _g1 = EnvVarGuard::set("DRAGHAENGINE_ENFORCE_EAGER", "1");
        let _g2 = EnvVarGuard::set("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        let _g3 = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS", "8");
        let _g4 = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES", "12");

        let mut engine = chunked_test_engine(Box::new(ByteTokenizer::new(-1, 256)));
        assert_eq!(engine.im_start_token_id, None);
        engine.enable_hybrid_prefix_cache(4);
        assert_eq!(
            engine.hybrid_prefix_cache.as_ref().unwrap().max_entries,
            12,
            "DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES must override enable_hybrid_prefix_cache arg"
        );

        // 28-token prompt with periodic checkpoint every 8 tokens -> checkpoints at 8, 16, 24.
        let prompt1: Vec<i32> = (10..38).collect();
        engine
            .add_request(AddRequest {
                request_id: "periodic-1".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt1.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            for ckpt in [8usize, 16, 24] {
                assert!(
                    cache.entries.iter().any(|e| e.tokens == prompt1[..ckpt]),
                    "expected periodic checkpoint at {ckpt} tokens"
                );
            }
        }

        // Follow-up prompt diverges at token 17 (matches 0..16 only) -> must hit the 16-token periodic checkpoint!
        let mut prompt2 = prompt1[..16].to_vec();
        prompt2.extend_from_slice(&[200, 201, 202, 203, 204, 205]);
        engine
            .add_request(AddRequest {
                request_id: "periodic-2".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt2,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        assert_eq!(
            engine.take_request_cached_tokens("periodic-2"),
            16,
            "divergent follow-up must hit the 16-token periodic checkpoint"
        );

        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    #[test]
    fn hybrid_prefix_cache_sys_boundary_checkpoint_reuses_system_prefix_across_conversations() {
        let _env_lock = crate::environ::environment_test_lock();
        let _g0 = EnvVarGuard::set("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        let _g1 = EnvVarGuard::set("DRAGHAENGINE_ENFORCE_EAGER", "1");
        let _g2 = EnvVarGuard::set("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        let _g3 = EnvVarGuard::set("DRAGHAENGINE_ENABLE_PREFIX_CACHE", "1");
        let _g4 = EnvVarGuard::remove("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES");
        // Set periodic cadence to 550 so m=550 is kept, while m=1100 is within
        // min_prefix=16 of sys_boundary=1105 and must be suppressed in favor of 1105.
        let _g5 = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS", "550");

        let im_start_id = 250;
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(2048),
            Some(2048),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 2048,
            runtime_max_model_len: 2048,
            max_num_batched_tokens: 2048,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut cache = CacheConfig::new(16, 0.9, 0).unwrap();
        cache.num_gpu_blocks = Some(512);
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ImStartTestTokenizer {
                im_start_id,
                inner: ByteTokenizer::new(-1, 256),
            })),
        )
        .unwrap();

        assert_eq!(engine.im_start_token_id, Some(im_start_id));
        assert_eq!(
            engine.hybrid_prefix_cache.as_ref().unwrap().max_entries,
            256,
            "default HybridPrefixCache capacity in LLMEngine::new must be 256"
        );

        // Qwen4 ChatML layout:
        // - Msg 0 [0..12):    <|im_start|> system reasoning effort (~12 tokens)
        // - Msg 1 [12..1105): <|im_start|> shared system+tools prompt (non-block-aligned: 1105 % 16 == 1)
        // - Msg 2 [1105..1165): <|im_start|> user message (diverges across conversations)
        // - Tail  [1165..1169): <|im_start|> assistant \n <think>
        let mut shared_sys_prefix: Vec<i32> = Vec::with_capacity(1105);
        shared_sys_prefix.push(im_start_id);
        for i in 1..12 {
            shared_sys_prefix.push(10 + (i % 40));
        }
        shared_sys_prefix.push(im_start_id);
        for i in 13..1105 {
            shared_sys_prefix.push(50 + (i % 100));
        }
        assert_eq!(shared_sys_prefix.len(), 1105);

        let mut prompt_conv1 = shared_sys_prefix.clone();
        prompt_conv1.push(im_start_id); // index 1105 -> sys_boundary!
        for i in 0..59 {
            prompt_conv1.push(160 + (i % 20));
        }
        prompt_conv1.extend_from_slice(&[im_start_id, 101, 102, 103]); // index 1165 -> turn_boundary!
        assert_eq!(prompt_conv1.len(), 1169);

        let seq1 = engine
            .add_request(AddRequest {
                request_id: "conv-1".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt_conv1.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        // Step 1: periodic checkpoint at 550.
        let out1 = engine.step().unwrap();
        assert!(out1.is_empty());
        assert_eq!(seq1.borrow().cache.num_tokens, 550);
        assert_eq!(seq1.borrow().schedule.status, SequenceStatus::Waiting);

        // Step 2: must stop at sys_boundary=1105 (NOT 1100, which is within min_prefix=16 of 1105).
        let out2 = engine.step().unwrap();
        assert!(out2.is_empty());
        assert_eq!(seq1.borrow().cache.num_tokens, 1105);
        assert_eq!(seq1.borrow().schedule.status, SequenceStatus::Waiting);
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            assert!(
                cache.entries.iter().any(|e| e.tokens == shared_sys_prefix),
                "expected sys_boundary checkpoint of length 1105 to be captured"
            );
            assert!(
                !cache.entries.iter().any(|e| e.tokens.len() == 1100),
                "periodic checkpoint 1100 within min_prefix of sys_boundary 1105 must be skipped"
            );
        }

        // Step 3: turn_boundary at 1165.
        let out3 = engine.step().unwrap();
        assert!(out3.is_empty());
        assert_eq!(seq1.borrow().cache.num_tokens, 1165);
        assert_eq!(seq1.borrow().schedule.status, SequenceStatus::Waiting);

        // Drain the rest of conv-1.
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }

        // Conversation 2 (e.g. W3b Round 1): shares the exact 1105-token system+tools prefix,
        // followed by a completely different user message and assistant tail.
        let mut prompt_conv2 = shared_sys_prefix.clone();
        prompt_conv2.push(im_start_id);
        for i in 0..45 {
            prompt_conv2.push(200 + (i % 20));
        }
        prompt_conv2.extend_from_slice(&[im_start_id, 101, 102, 103]);

        engine
            .add_request(AddRequest {
                request_id: "conv-2".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt_conv2,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }

        assert_eq!(
            engine.take_request_cached_tokens("conv-2"),
            1105,
            "different conversation sharing system+tools prompt must hit the 1105-token sys_boundary checkpoint"
        );

        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    #[test]
    fn hybrid_prefix_cache_skip_nonboundary_env_preserves_boundary_hits() {
        let _env_lock = crate::environ::environment_test_lock();
        let _g0 = EnvVarGuard::set("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        let _g1 = EnvVarGuard::set("DRAGHAENGINE_ENFORCE_EAGER", "1");
        let _g2 = EnvVarGuard::set("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        let _g3 = EnvVarGuard::set("DRAGHAENGINE_ENABLE_PREFIX_CACHE", "1");
        let _g4 = EnvVarGuard::remove("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES");
        let _g5 = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS", "550");
        let _g6 = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY", "1");

        assert!(prefix_checkpoint_skip_nonboundary());

        let im_start_id = 250;
        let cfg = test_support::swa_cfg(256, 1, 4);
        let model_config = ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(2048),
            Some(2048),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 2048,
            runtime_max_model_len: 2048,
            max_num_batched_tokens: 2048,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut cache = CacheConfig::new(16, 0.9, 0).unwrap();
        cache.num_gpu_blocks = Some(512);
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ImStartTestTokenizer {
                im_start_id,
                inner: ByteTokenizer::new(-1, 256),
            })),
        )
        .unwrap();

        let mut shared_sys_prefix: Vec<i32> = Vec::with_capacity(1105);
        shared_sys_prefix.push(im_start_id);
        for i in 1..12 {
            shared_sys_prefix.push(10 + (i % 40));
        }
        shared_sys_prefix.push(im_start_id);
        for i in 13..1105 {
            shared_sys_prefix.push(50 + (i % 100));
        }

        let mut prompt1 = shared_sys_prefix.clone();
        prompt1.push(im_start_id); // 1105 -> sys_boundary
        for i in 0..59 {
            prompt1.push(160 + (i % 20));
        }
        prompt1.extend_from_slice(&[im_start_id, 101, 102, 103]); // 1165 -> turn_boundary

        let seq1 = engine
            .add_request(AddRequest {
                request_id: "skip-nb-1".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt1,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        // Step 1 must skip periodic 550 and jump straight to sys_boundary=1105!
        let out1 = engine.step().unwrap();
        assert!(out1.is_empty());
        assert_eq!(seq1.borrow().cache.num_tokens, 1105);
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            assert!(
                !cache.entries.iter().any(|e| e.tokens.len() == 550),
                "non-boundary periodic checkpoint at 550 must be skipped when SKIP_NONBOUNDARY=1"
            );
            assert!(
                cache.entries.iter().any(|e| e.tokens == shared_sys_prefix),
                "sys_boundary checkpoint at 1105 must still be captured"
            );
        }

        // Step 2 stops at turn_boundary=1165.
        let out2 = engine.step().unwrap();
        assert!(out2.is_empty());
        assert_eq!(seq1.borrow().cache.num_tokens, 1165);

        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }

        // Follow-up conversation still hits sys_boundary=1105.
        let mut prompt2 = shared_sys_prefix;
        prompt2.push(im_start_id);
        for i in 0..45 {
            prompt2.push(200 + (i % 20));
        }
        prompt2.extend_from_slice(&[im_start_id, 101, 102, 103]);
        engine
            .add_request(AddRequest {
                request_id: "skip-nb-2".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prompt2,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }
        assert_eq!(engine.take_request_cached_tokens("skip-nb-2"), 1105);

        // Verify kill-switch DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY=0 disables skipping.
        let _g7 = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY", "0");
        assert!(!prefix_checkpoint_skip_nonboundary());

        engine.close();
    }

    #[test]
    fn dflash2_multi_token_decode_emits_exact_tokens_and_allocates_blocks() {
        use crate::engine::sequence::SequenceMetadata;
        use crate::model_executor::model_loader::{DFlash2VerifyResult, ModelBackend};
        use crate::model_executor::model_metadata_utils::{InputMetadataV4, ModelMetadata};
        use crate::model_executor::model_output::CausalLMForwardOutput;
        use crate::worker::cache_engine::GPUCacheInterface;

        struct MockDFlash2Backend {
            inner: Box<dyn ModelBackend>,
            scripted: std::collections::VecDeque<(Vec<i32>, i32)>,
            reset_slots: Vec<usize>,
            verify_calls: usize,
        }

        impl ModelBackend for MockDFlash2Backend {
            fn metadata(&self) -> &ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::attrdict::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                kv_caches: &GPUCacheInterface,
                input_metadata: &InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(kv_caches, input_metadata)
            }
            fn logits(&self, hidden_states: &[f32], num_tokens: usize) -> Vec<f32> {
                self.inner.logits(hidden_states, num_tokens)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
            fn has_dflash2(&self) -> bool {
                true
            }
            fn dflash2_block_size(&self) -> usize {
                8
            }
            fn dflash2_reset_slot(&mut self, state_slot: usize) {
                self.reset_slots.push(state_slot);
            }
            fn execute_dflash2_verify_step(
                &mut self,
                _kv_caches: &GPUCacheInterface,
                seq_metadata_list: &[SequenceMetadata],
                kv_block_size: usize,
                _eos_token_id: i32,
                _max_model_len: i32,
            ) -> Result<DFlash2VerifyResult, String> {
                self.verify_calls += 1;
                assert_eq!(seq_metadata_list.len(), 1);
                let seq = &seq_metadata_list[0];
                let start_pos = seq.seqlen_k.saturating_sub(1);
                let needed_blocks = (start_pos + 8).div_ceil(kv_block_size.max(1));
                assert!(
                    seq.block_table.len() >= needed_blocks,
                    "LLMEngine must allocate KV blocks for full 8-token verify window: have {} need {needed_blocks}",
                    seq.block_table.len()
                );
                let (accepted, bonus) = self
                    .scripted
                    .pop_front()
                    .unwrap_or_else(|| (Vec::new(), 7));
                Ok(DFlash2VerifyResult {
                    accepted_drafts: vec![accepted],
                    bonus_tokens: vec![bonus],
                    block_size: 8,
                })
            }
        }

        let _guard = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_CPU_NUM_GPU_BLOCKS",
        ]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "1");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "128");
        crate::environ::rearm_all();

        let cfg = test_support::swa_cfg(128, 1, 4);
        let model_config = ModelConfig::new(
            "dummy",
            "dummy",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(512),
            Some(512),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 512,
            runtime_max_model_len: 512,
            max_num_batched_tokens: 512,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut cache = CacheConfig::new(16, 0.9, 0).unwrap();
        cache.num_gpu_blocks = Some(128);
        let eos_id = 127i32;
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(eos_id, 128))),
        )
        .unwrap();

        let orig_model = engine.driver_worker.model_runner.model.take().unwrap();
        let scripted = std::collections::VecDeque::from(vec![
            // Step 1: 3 drafts accepted + bonus = 4 tokens (crosses block boundary 16!)
            (vec![11, 12, 13], 14),
            // Step 2: 0 drafts accepted + bonus = 1 token
            (vec![], 15),
            // Step 3: all 7 drafts accepted + bonus = 8 tokens
            (vec![21, 22, 23, 24, 25, 26, 27], 28),
            // Step 4: 2 drafts accepted + EOS bonus = 3 tokens -> finished!
            (vec![31, 32], eos_id),
        ]);
        engine.driver_worker.model_runner.model = Some(Box::new(MockDFlash2Backend {
            inner: orig_model,
            scripted,
            reset_slots: Vec::new(),
            verify_calls: 0,
        }));

        // Prompt of 13 tokens -> prefill emits 1st output token (num_tokens=13, total=14).
        // Next DFlash 2 step needs positions [13..21) -> crosses block_size=16 boundary!
        let seq = engine
            .add_request(AddRequest {
                request_id: "df2-req-1".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(32)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: (1..=13).collect(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        // Step 0: prefill
        let out0 = engine.step().unwrap();
        assert_eq!(out0.len(), 1);
        assert!(!out0[0].finished);
        assert_eq!(seq.borrow().cache.num_tokens, 13);

        // Step 1: 4 tokens emitted [11, 12, 13, 14]
        let out1 = engine.step().unwrap();
        let ids1: Vec<i32> = out1.iter().map(|o| o.token_id).collect();
        assert_eq!(ids1, vec![11, 12, 13, 14]);
        assert!(out1.iter().all(|o| !o.finished));
        assert_eq!(seq.borrow().cache.num_tokens, 17);

        // Step 2: 1 token emitted [15]
        let out2 = engine.step().unwrap();
        let ids2: Vec<i32> = out2.iter().map(|o| o.token_id).collect();
        assert_eq!(ids2, vec![15]);
        assert_eq!(seq.borrow().cache.num_tokens, 18);

        // Step 3: 8 tokens emitted [21..=28]
        let out3 = engine.step().unwrap();
        let ids3: Vec<i32> = out3.iter().map(|o| o.token_id).collect();
        assert_eq!(ids3, vec![21, 22, 23, 24, 25, 26, 27, 28]);
        assert_eq!(seq.borrow().cache.num_tokens, 26);

        // Step 4: 3 tokens emitted [31, 32, eos_id], finished on last token
        let out4 = engine.step().unwrap();
        let ids4: Vec<i32> = out4.iter().map(|o| o.token_id).collect();
        assert_eq!(ids4, vec![31, 32, eos_id]);
        assert!(!out4[0].finished);
        assert!(!out4[1].finished);
        assert!(out4[2].finished);
        assert_eq!(out4[2].finish_reason.as_deref(), Some("stop"));
        assert_eq!(seq.borrow().cache.num_tokens, 29);

        // Final placeholder step frees blocks cleanly.
        let _ = engine.step().unwrap();
        assert!(!engine.has_unfinished_requests());
        engine.close();
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
    }

    #[test]
    fn dflash2_prefix_cache_snapshots_restores_resets_and_caps_at_64() {
        use crate::engine::sequence::SequenceMetadata;
        use crate::model_executor::model_loader::{DFlash2VerifyResult, ModelBackend};
        use crate::model_executor::model_metadata_utils::{InputMetadataV4, ModelMetadata};
        use crate::model_executor::model_output::CausalLMForwardOutput;
        use crate::worker::cache_engine::GPUCacheInterface;

        #[derive(Default)]
        struct RecordedOps {
            snapshots: Vec<usize>,
            restores: Vec<(usize, i32, i32)>,
            resets: Vec<usize>,
            slot_prefix_lens: HashMap<usize, i32>,
        }

        struct MockDFlash2RingBackend {
            inner: Box<dyn ModelBackend>,
            ops: Arc<Mutex<RecordedOps>>,
        }

        impl ModelBackend for MockDFlash2RingBackend {
            fn metadata(&self) -> &ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::attrdict::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                kv_caches: &GPUCacheInterface,
                input_metadata: &InputMetadataV4,
            ) -> CausalLMForwardOutput {
                if input_metadata.is_prompt {
                    let mut ops = self.ops.lock().unwrap();
                    for r in 0..input_metadata.num_reqs {
                        if let Some(&sid) = input_metadata.state_ids.get(r) {
                            if sid >= 0 {
                                let qe = input_metadata
                                    .query_start_loc
                                    .get(r + 1)
                                    .copied()
                                    .unwrap_or(input_metadata.total_q as i32)
                                    as usize;
                                if qe > 0 {
                                    let end_pos = input_metadata.positions[qe - 1] + 1;
                                    ops.slot_prefix_lens.insert(sid as usize, end_pos);
                                }
                            }
                        }
                    }
                }
                self.inner.forward(kv_caches, input_metadata)
            }
            fn logits(&self, hidden_states: &[f32], num_tokens: usize) -> Vec<f32> {
                self.inner.logits(hidden_states, num_tokens)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
            fn has_dflash2(&self) -> bool {
                true
            }
            fn dflash2_block_size(&self) -> usize {
                8
            }
            fn dflash2_reset_slot(&mut self, state_slot: usize) {
                let mut ops = self.ops.lock().unwrap();
                ops.resets.push(state_slot);
                ops.slot_prefix_lens.insert(state_slot, 0);
            }
            fn dflash2_snapshot_slot(
                &self,
                state_slot: usize,
            ) -> Result<Option<DFlash2RingSnapshot>, String> {
                let mut ops = self.ops.lock().unwrap();
                ops.snapshots.push(state_slot);
                let prefix_len = ops.slot_prefix_lens.get(&state_slot).copied().unwrap_or(0);
                if prefix_len <= 0 {
                    return Ok(None);
                }
                Ok(Some(DFlash2RingSnapshot {
                    prefix_len,
                    valid_start: (prefix_len - 2048).max(0),
                    layers: vec![(vec![1, 2], vec![3, 4])],
                }))
            }
            fn dflash2_restore_slot(
                &mut self,
                state_slot: usize,
                snap: &DFlash2RingSnapshot,
            ) -> Result<(), String> {
                let mut ops = self.ops.lock().unwrap();
                ops.restores
                    .push((state_slot, snap.prefix_len, snap.valid_start));
                ops.slot_prefix_lens.insert(state_slot, snap.prefix_len);
                Ok(())
            }
            fn execute_dflash2_verify_step(
                &mut self,
                _kv_caches: &GPUCacheInterface,
                seq_metadata_list: &[SequenceMetadata],
                _kv_block_size: usize,
                eos_token_id: i32,
                _max_model_len: i32,
            ) -> Result<DFlash2VerifyResult, String> {
                let mut ops = self.ops.lock().unwrap();
                for s in seq_metadata_list {
                    if s.state_id >= 0 {
                        let start_pos = s.seqlen_k.saturating_sub(1) as i32;
                        ops.slot_prefix_lens.insert(s.state_id as usize, start_pos + 1);
                    }
                }
                Ok(DFlash2VerifyResult {
                    accepted_drafts: vec![Vec::new(); seq_metadata_list.len()],
                    bonus_tokens: vec![eos_token_id; seq_metadata_list.len()],
                    block_size: 8,
                })
            }
        }

        let _guard = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_CPU_NUM_GPU_BLOCKS",
            "DRAGHAENGINE_ENABLE_PREFIX_CACHE",
            "DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES",
        ]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "1");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "128");
        std::env::set_var("DRAGHAENGINE_ENABLE_PREFIX_CACHE", "1");
        std::env::set_var("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES", "128");
        crate::environ::rearm_all();

        let cfg = test_support::swa_cfg(128, 1, 4);
        let model_config = ModelConfig::new(
            "dummy",
            "dummy",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(512),
            Some(512),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 512,
            runtime_max_model_len: 512,
            max_num_batched_tokens: 512,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut cache_cfg = CacheConfig::new(16, 0.9, 0).unwrap();
        cache_cfg.num_gpu_blocks = Some(128);
        let eos_id = 127i32;
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            cache_cfg,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(eos_id, 128))),
        )
        .unwrap();

        let ops = Arc::new(Mutex::new(RecordedOps::default()));
        let orig_model = engine.driver_worker.model_runner.model.take().unwrap();
        engine.driver_worker.model_runner.model = Some(Box::new(MockDFlash2RingBackend {
            inner: orig_model,
            ops: Arc::clone(&ops),
        }));

        // Turn 1 (cold): 24 prompt tokens -> cold start resets slot, post-prefill snapshots ring.
        let base_prompt: Vec<i32> = (1..=24).collect();
        engine
            .add_request(AddRequest {
                request_id: "df2-turn-1".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(4)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: base_prompt.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap(); // prefill
        assert!(
            !ops.lock().unwrap().resets.is_empty(),
            "cold request start must reset DFlash2 slot"
        );
        assert!(
            !ops.lock().unwrap().snapshots.is_empty(),
            "post-prefill prefix cache save must snapshot DFlash2 ring"
        );
        {
            let pc = engine.hybrid_prefix_cache.as_ref().unwrap();
            let entry = pc
                .entries
                .iter()
                .find(|e| e.tokens == base_prompt)
                .expect("base_prompt entry captured");
            let snap = entry
                .dflash2_ring
                .as_ref()
                .expect("DFlash2 ring snapshot stored");
            assert_eq!(snap.prefix_len, 24);
        }
        let _ = engine.step().unwrap(); // decode -> finishes with eos
        let _ = engine.step().unwrap(); // placeholder frees slot

        // Turn 2 (prefix hit WITH ring snapshot): restores ring instead of resetting!
        ops.lock().unwrap().restores.clear();
        ops.lock().unwrap().resets.clear();
        let mut turn2_prompt = base_prompt.clone();
        turn2_prompt.extend_from_slice(&[50, 51, 52, 53]);
        engine
            .add_request(AddRequest {
                request_id: "df2-turn-2".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(4)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: turn2_prompt,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap(); // prefix-cached delta prefill
        {
            let recorded = ops.lock().unwrap();
            assert_eq!(
                recorded.restores.len(),
                1,
                "prefix hit with ring snapshot must call dflash2_restore_slot"
            );
            assert_eq!(recorded.restores[0].1, 24);
            assert!(
                recorded.resets.is_empty(),
                "prefix hit with ring snapshot must NOT reset slot before delta prefill"
            );
        }
        let _ = engine.step().unwrap(); // decode -> finishes
        let _ = engine.step().unwrap(); // finalize_seq releases & resets slot
        assert!(
            !ops.lock().unwrap().resets.is_empty(),
            "state slot release in finalize_seq must reset DFlash2 slot"
        );

        // Turn 3 (prefix hit WITHOUT ring snapshot): must call dflash2_reset_slot!
        {
            let pc = engine.hybrid_prefix_cache.as_mut().unwrap();
            for e in &mut pc.entries {
                e.dflash2_ring = None;
            }
        }
        ops.lock().unwrap().restores.clear();
        ops.lock().unwrap().resets.clear();
        let mut turn3_prompt = base_prompt.clone();
        turn3_prompt.extend_from_slice(&[60, 61, 62, 63]);
        engine
            .add_request(AddRequest {
                request_id: "df2-turn-3".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(4)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: turn3_prompt,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap(); // prefix-cached delta prefill without ring snapshot
        {
            let recorded = ops.lock().unwrap();
            assert!(
                recorded.restores.is_empty(),
                "prefix hit without ring snapshot must not call restore"
            );
            assert!(
                !recorded.resets.is_empty(),
                "prefix hit without ring snapshot must call dflash2_reset_slot"
            );
        }

        // Verify the 64-entry host-RAM cap drops oldest-LRU rings WITHOUT evicting Pool A/B entries.
        {
            let mut pc = HybridPrefixCache::new(128);
            for i in 0..70usize {
                pc.clock += 1;
                let toks = vec![i as i32; 16];
                let first_block_hash = prefix_first_block_hash(&toks);
                pc.entries.push(HybridPrefixCacheEntry {
                    tokens: toks,
                    first_block_hash,
                    pinned_blocks: Vec::new(),
                    pool_b_state: PoolBSnapshotBacking::Empty,
                    ple_history: Vec::new(),
                    dflash2_ring: Some(Arc::new(DFlash2RingSnapshot {
                        prefix_len: 16,
                        valid_start: 0,
                        layers: vec![(vec![0u8; 4], vec![0u8; 4])],
                    })),
                    mtp_last_hidden: None,
                    mtp_last_hidden_gpu_slot: None,
                    last_used: pc.clock,
                });
                pc.enforce_dflash2_ring_cap();
            }
            assert_eq!(
                pc.entries.len(),
                70,
                "Pool A/B prefix entries must NOT be evicted when capping DFlash2 rings"
            );
            let with_ring = pc
                .entries
                .iter()
                .filter(|e| e.dflash2_ring.is_some())
                .count();
            assert_eq!(with_ring, MAX_DFLASH2_RING_SNAPSHOTS);
            for i in 0..6 {
                assert!(
                    pc.entries[i].dflash2_ring.is_none(),
                    "oldest-LRU entry {i} must have its dflash2_ring dropped"
                );
            }
            for i in 6..70 {
                assert!(
                    pc.entries[i].dflash2_ring.is_some(),
                    "newer entry {i} must retain its dflash2_ring"
                );
            }
        }

        engine.close();
    }

    #[test]
    fn native_mtp_multi_token_decode_truncates_exact_max_tokens_eos_and_supports_wchat_batch64() {
        use crate::engine::sequence::SequenceMetadata;
        use crate::model_executor::model_loader::{ModelBackend, MtpVerifyResult};
        use crate::model_executor::model_metadata_utils::{InputMetadataV4, ModelMetadata};
        use crate::model_executor::model_output::CausalLMForwardOutput;
        use crate::worker::cache_engine::GPUCacheInterface;

        struct MockNativeMtpBackend {
            inner: Box<dyn ModelBackend>,
            scripted: std::collections::VecDeque<(Vec<i32>, i32)>,
            mtp_calls: Arc<Mutex<Vec<usize>>>,
        }

        impl ModelBackend for MockNativeMtpBackend {
            fn metadata(&self) -> &ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                c: &GPUCacheInterface,
                m: &InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(c, m)
            }
            fn logits(&self, hidden: &[f32], num_tokens: usize) -> Vec<f32> {
                self.inner.logits(hidden, num_tokens)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
            fn has_native_mtp(&self) -> bool {
                true
            }
            fn native_mtp_spec_steps(&self) -> usize {
                2
            }
            fn execute_native_mtp_step(
                &mut self,
                _kv_caches: &GPUCacheInterface,
                seq_metadata_list: &[SequenceMetadata],
                kv_block_size: usize,
                _eos_token_id: i32,
                _max_model_len: i32,
            ) -> Result<MtpVerifyResult, String> {
                self.mtp_calls.lock().unwrap().push(seq_metadata_list.len());
                let mut accepted_drafts = Vec::with_capacity(seq_metadata_list.len());
                let mut bonus_tokens = Vec::with_capacity(seq_metadata_list.len());
                for seq in seq_metadata_list {
                    let start_pos = seq.seqlen_k.saturating_sub(1);
                    let needed = (start_pos + 3).div_ceil(kv_block_size);
                    assert!(
                        seq.block_table.len() >= needed,
                        "LLMEngine must pre-allocate KV blocks for native MTP-2: have {} < need {needed}",
                        seq.block_table.len()
                    );
                    let (acc, bonus) = self
                        .scripted
                        .pop_front()
                        .unwrap_or_else(|| (vec![41, 42], 43));
                    accepted_drafts.push(acc);
                    bonus_tokens.push(bonus);
                }
                Ok(MtpVerifyResult {
                    accepted_drafts,
                    bonus_tokens,
                    spec_steps: 2,
                })
            }
        }

        let _lock = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_ENABLE_PREFIX_CACHE",
        ]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "1");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_ENABLE_PREFIX_CACHE", "0");
        crate::environ::Envs::refresh_cache();

        let max_batch = crate::model_executor::models::qwen4::mtp::MTP_MAX_BATCH;
        let cfg = test_support::swa_cfg(128, 1, 4);
        let model_config = ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            (max_batch + 2) as i64,
            None,
            None,
            Some(256),
            Some(4096),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 256,
            runtime_max_model_len: 256,
            max_num_batched_tokens: 4096,
            max_num_seqs: (max_batch + 2) as i32,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut cache = CacheConfig::new(16, 0.9, 0).unwrap();
        cache.num_gpu_blocks = Some(512);
        let eos_id = 127;
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(eos_id, 128))),
        )
        .unwrap();

        let mtp_calls = Arc::new(Mutex::new(Vec::<usize>::new()));
        let base_model = engine.driver_worker.model_runner.model.take().unwrap();
        // Scripted responses:
        // 1. req-max2 (prefill emits 1 token, max_tokens=2 -> 1 remaining): backend returns 2 drafts [10, 11] + bonus 12 -> MUST emit ONLY [10], finish length!
        // 2. req-max3 (prefill emits 1 token, max_tokens=3 -> 2 remaining): backend returns 2 drafts [20, 21] + bonus 22 -> MUST emit ONLY [20, 21], finish length!
        // 3. req-eos  (prefill emits 1 token, max_tokens=10, ignore_eos=false): backend returns [eos_id, 31] + bonus 32 -> MUST emit ONLY [eos_id], finish stop!
        // 4. req-wchat (T=1.0, top_p=0.95, top_k=20, min_tokens=2, prompt_len=14 crossing block_size=16): backend returns [50, 51] + bonus 52 -> emits [50, 51, 52]!
        let scripted = std::collections::VecDeque::from(vec![
            (vec![10, 11], 12),
            (vec![20, 21], 22),
            (vec![eos_id, 31], 32),
            (vec![50, 51], 52),
        ]);
        engine.driver_worker.model_runner.model = Some(Box::new(MockNativeMtpBackend {
            inner: base_model,
            scripted,
            mtp_calls: Arc::clone(&mtp_calls),
        }));

        // Case 1: max_tokens hit on accepted draft 0 (1 remaining out of 3 candidate tokens).
        let _ = engine
            .add_request(AddRequest {
                request_id: "req-max2".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(2)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![1, 2, 3, 4],
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let prefill_out = engine.step().unwrap();
        assert_eq!(prefill_out.len(), 1);
        assert!(!prefill_out[0].finished);
        let dec_out = engine.step().unwrap();
        assert_eq!(
            dec_out.iter().map(|o| o.token_id).collect::<Vec<_>>(),
            vec![10],
            "early max_tokens on draft 0 must emit accepted draft 0, NOT bonus token"
        );
        assert!(dec_out[0].finished);
        assert_eq!(dec_out[0].finish_reason.as_deref(), Some("length"));

        // Case 2: max_tokens hit on accepted draft 1 (2 remaining out of 3 candidate tokens).
        let _ = engine
            .add_request(AddRequest {
                request_id: "req-max3".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(3)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![5, 6, 7, 8],
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap();
        let dec_out2 = engine.step().unwrap();
        assert_eq!(
            dec_out2.iter().map(|o| o.token_id).collect::<Vec<_>>(),
            vec![20, 21],
            "early max_tokens on draft 1 must emit [draft0, draft1], NOT bonus token"
        );
        assert!(!dec_out2[0].finished);
        assert!(dec_out2[1].finished);
        assert_eq!(dec_out2[1].finish_reason.as_deref(), Some("length"));

        // Case 3: EOS hit on accepted draft 0 (ignore_eos=false).
        let _ = engine
            .add_request(AddRequest {
                request_id: "req-eos".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(10)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![9, 10, 11, 12],
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap();
        let dec_eos = engine.step().unwrap();
        assert_eq!(
            dec_eos.iter().map(|o| o.token_id).collect::<Vec<_>>(),
            vec![eos_id],
            "early EOS on draft 0 must emit EOS, NOT bonus token"
        );
        assert!(dec_eos[0].finished);
        assert_eq!(dec_eos[0].finish_reason.as_deref(), Some("stop"));

        // Case 4: W-chat stochastic params (T=1.0, top_p=0.95, top_k=20, min_tokens=2) crossing block boundary!
        let _ = engine
            .add_request(AddRequest {
                request_id: "req-wchat".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(1.0)
                        .top_p(0.95)
                        .top_k(20)
                        .min_tokens(2)
                        .max_tokens(4)
                        .ignore_eos(false)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: (1..=14).collect(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap();
        let dec_chat = engine.step().unwrap();
        assert_eq!(
            dec_chat.iter().map(|o| o.token_id).collect::<Vec<_>>(),
            vec![50, 51, 52],
            "W-chat sampling params must be eligible for native MTP-2"
        );
        assert!(dec_chat[2].finished);
        assert_eq!(dec_chat[2].finish_reason.as_deref(), Some("length"));

        // Case 5: Batch size C=MTP_MAX_BATCH dispatches to native MTP-2; C=MTP_MAX_BATCH+1 falls back to 1-token decode.
        mtp_calls.lock().unwrap().clear();
        for i in 0..max_batch {
            let _ = engine
                .add_request(AddRequest {
                    request_id: format!("cmax-{i}"),
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(1.0)
                            .top_p(0.95)
                            .top_k(20)
                            .max_tokens(4)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: vec![1, 2, 3, 4],
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();
        }
        // Prefill all max_batch, then decode step runs C=max_batch via native MTP-2.
        let _ = engine.step().unwrap();
        let cmax_dec = engine.step().unwrap();
        assert_eq!(cmax_dec.len(), max_batch * 3);
        assert_eq!(*mtp_calls.lock().unwrap(), vec![max_batch]);
        // Drain finished step.
        while engine.has_unfinished_requests() {
            let _ = engine.step().unwrap();
        }

        // Now C=max_batch+1 must fall back to 1-token decode without invoking execute_native_mtp_step.
        mtp_calls.lock().unwrap().clear();
        let over_batch = max_batch + 1;
        for i in 0..over_batch {
            let _ = engine
                .add_request(AddRequest {
                    request_id: format!("cover-{i}"),
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(0.0)
                            .max_tokens(2)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: vec![1, 2, 3, 4],
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();
        }
        let _ = engine.step().unwrap();
        let cover_dec = engine.step().unwrap();
        assert_eq!(cover_dec.len(), over_batch);
        assert!(
            mtp_calls.lock().unwrap().is_empty(),
            "batch > MTP_MAX_BATCH must fall back to 1-token decode"
        );

        engine.close();
    }

    #[test]
    fn native_mtp_prefix_cache_snapshots_restores_resets_and_cow_clones_aligned_last_block() {
        use crate::engine::sequence::SequenceMetadata;
        use crate::model_executor::model_loader::{ModelBackend, MtpVerifyResult};
        use crate::model_executor::model_metadata_utils::{InputMetadataV4, ModelMetadata};
        use crate::model_executor::model_output::CausalLMForwardOutput;
        use crate::worker::cache_engine::GPUCacheInterface;

        #[derive(Default)]
        struct MtpOps {
            resets: Vec<usize>,
            snapshots: Vec<usize>,
            restores: Vec<(usize, Vec<u8>)>,
        }

        struct MockNativeMtpPrefixBackend {
            inner: Box<dyn ModelBackend>,
            ops: Arc<Mutex<MtpOps>>,
            payload: Vec<u8>,
        }

        impl ModelBackend for MockNativeMtpPrefixBackend {
            fn metadata(&self) -> &ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                c: &GPUCacheInterface,
                m: &InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(c, m)
            }
            fn logits(&self, hidden: &[f32], num_tokens: usize) -> Vec<f32> {
                self.inner.logits(hidden, num_tokens)
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
            fn has_native_mtp(&self) -> bool {
                true
            }
            fn native_mtp_spec_steps(&self) -> usize {
                2
            }
            fn native_mtp_reset_slot(&mut self, state_slot: usize) {
                self.ops.lock().unwrap().resets.push(state_slot);
            }
            fn native_mtp_snapshot_slot(&self, state_slot: usize) -> Result<Option<Vec<u8>>, String> {
                self.ops.lock().unwrap().snapshots.push(state_slot);
                Ok(Some(self.payload.clone()))
            }
            fn native_mtp_restore_slot(
                &mut self,
                state_slot: usize,
                hidden_bytes: &[u8],
            ) -> Result<(), String> {
                self.ops
                    .lock()
                    .unwrap()
                    .restores
                    .push((state_slot, hidden_bytes.to_vec()));
                Ok(())
            }
            fn execute_native_mtp_step(
                &mut self,
                _kv_caches: &GPUCacheInterface,
                seq_metadata_list: &[SequenceMetadata],
                _kv_block_size: usize,
                _eos_token_id: i32,
                _max_model_len: i32,
            ) -> Result<MtpVerifyResult, String> {
                Ok(MtpVerifyResult {
                    accepted_drafts: vec![vec![7]; seq_metadata_list.len()],
                    bonus_tokens: vec![8; seq_metadata_list.len()],
                    spec_steps: 2,
                })
            }
        }

        let _lock = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_ENABLE_PREFIX_CACHE",
            "DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES",
        ]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_ENABLE_PREFIX_CACHE", "1");
        std::env::set_var("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES", "64");
        crate::environ::Envs::refresh_cache();

        let cfg = test_support::swa_cfg(128, 1, 4);
        let model_config = ModelConfig::new(
            "cpu-ref",
            "cpu-ref",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(256),
            Some(256),
            0,
            "cpu-ref",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 256,
            runtime_max_model_len: 256,
            max_num_batched_tokens: 256,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut cache = CacheConfig::new(16, 0.9, 0).unwrap();
        cache.num_gpu_blocks = Some(64);
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            Some(Box::new(ByteTokenizer::new(-1, 128))),
        )
        .unwrap();

        let ops = Arc::new(Mutex::new(MtpOps::default()));
        let expected_payload = vec![0x5Au8; 64];
        let base_model = engine.driver_worker.model_runner.model.take().unwrap();
        engine.driver_worker.model_runner.model = Some(Box::new(MockNativeMtpPrefixBackend {
            inner: base_model,
            ops: Arc::clone(&ops),
            payload: expected_payload.clone(),
        }));

        // Turn 1: prompt_len = 16 (exact multiple of block_size=16 -> aligned boundary).
        let prefix: Vec<i32> = (1..=16).collect();
        let _ = engine
            .add_request(AddRequest {
                request_id: "mtp-pc-1".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(1)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: prefix.clone(),
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap();
        let pinned_last_block = {
            let recorded = ops.lock().unwrap();
            assert!(!recorded.resets.is_empty(), "cold prompt must reset MTP slot");
            assert!(
                !recorded.snapshots.is_empty(),
                "post-prefill prefix cache capture must snapshot MTP hidden state"
            );
            let pc = engine.hybrid_prefix_cache.as_ref().unwrap();
            let entry = pc
                .entries
                .iter()
                .find(|e| e.tokens == prefix)
                .expect("prefix entry stored at aligned length 16");
            assert_eq!(
                entry.mtp_last_hidden.as_deref(),
                Some(&expected_payload),
                "captured MTP hidden snapshot must match backend bytes"
            );
            assert_eq!(entry.pinned_blocks.len(), 1);
            entry.pinned_blocks[0]
        };

        // Drain finalize_seq of Turn 1.
        let _ = engine.step().unwrap();

        // Turn 2: prefix hit at aligned cached_len=16 -> MUST COW-clone pinned_last_block and restore MTP hidden!
        {
            let mut recorded = ops.lock().unwrap();
            recorded.resets.clear();
            recorded.restores.clear();
        }
        let mut turn2 = prefix.clone();
        turn2.extend_from_slice(&[20, 21, 22, 23]);
        let seq2 = engine
            .add_request(AddRequest {
                request_id: "mtp-pc-2".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(1)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: turn2,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap();
        assert_eq!(engine.take_request_cached_tokens("mtp-pc-2"), 16);
        assert_ne!(
            seq2.borrow().cache.block_table[0],
            pinned_last_block,
            "aligned native MTP prefix hit must COW-clone the last full block so slot N-1 never mutates a shared block"
        );
        {
            let recorded = ops.lock().unwrap();
            assert_eq!(recorded.restores.len(), 1);
            assert_eq!(recorded.restores[0].1, expected_payload);
            assert!(recorded.resets.is_empty());
        }
        // Finalize Turn 2 -> resets MTP slot.
        let _ = engine.step().unwrap();
        assert!(
            !ops.lock().unwrap().resets.is_empty(),
            "finalize_seq must reset native MTP slot"
        );

        // Turn 3: prefix hit WITHOUT mtp_last_hidden -> must reset MTP slot and not call restore.
        {
            let pc = engine.hybrid_prefix_cache.as_mut().unwrap();
            for e in &mut pc.entries {
                e.mtp_last_hidden = None;
            }
            let mut recorded = ops.lock().unwrap();
            recorded.resets.clear();
            recorded.restores.clear();
        }
        let mut turn3 = prefix;
        turn3.extend_from_slice(&[30, 31, 32, 33]);
        let _ = engine
            .add_request(AddRequest {
                request_id: "mtp-pc-3".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(1)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: turn3,
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();
        let _ = engine.step().unwrap();
        {
            let recorded = ops.lock().unwrap();
            assert!(recorded.restores.is_empty());
            assert!(
                !recorded.resets.is_empty(),
                "prefix hit without MTP hidden snapshot must reset slot"
            );
        }

        engine.close();
    }

    #[test]
    fn native_mtp_adaptive_k_variable_spec_steps_including_zero_emits_exact_tokens() {
        use crate::engine::sequence::SequenceMetadata;
        use crate::model_executor::model_loader::{ModelBackend, MtpVerifyResult};
        use crate::model_executor::model_metadata_utils::{InputMetadataV4, ModelMetadata};
        use crate::model_executor::model_output::CausalLMForwardOutput;
        use crate::worker::cache_engine::GPUCacheInterface;

        let _env = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_MTP_SPEC_STEPS",
            "DRAGHAENGINE_MTP_ADAPTIVE_K",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
            "DRAGHAENGINE_CPU_NUM_GPU_BLOCKS",
            "DRAGHAENGINE_ENABLE_PREFIX_CACHE",
            "DRAGHAENGINE_PROFILE",
        ]);
        std::env::remove_var("DRAGHAENGINE_PROFILE");
        std::env::set_var("DRAGHAENGINE_MTP_SPEC_STEPS", "2");
        std::env::set_var("DRAGHAENGINE_MTP_ADAPTIVE_K", "1");
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
        std::env::set_var("DRAGHAENGINE_ENABLE_PREFIX_CACHE", "0");
        crate::environ::Envs::refresh_cache();

        // Stub backend simulating C3 adaptive K stepping across 2 -> 1 -> 0 -> 2.
        struct AdaptiveKStub {
            inner: Box<dyn ModelBackend>,
            vocab_size: usize,
            step_idx: usize,
        }
        impl ModelBackend for AdaptiveKStub {
            fn metadata(&self) -> &ModelMetadata {
                self.inner.metadata()
            }
            fn cfg(&self) -> &crate::AttrDict {
                self.inner.cfg()
            }
            fn forward(
                &mut self,
                c: &GPUCacheInterface,
                m: &InputMetadataV4,
            ) -> CausalLMForwardOutput {
                self.inner.forward(c, m)
            }
            fn logits(&self, _hidden_states: &[f32], num_tokens: usize) -> Vec<f32> {
                let mut out = vec![0.0f32; num_tokens * self.vocab_size];
                for r in 0..num_tokens {
                    out[r * self.vocab_size + 10] = 5.0; // prefill token = 10
                }
                out
            }
            fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
                self.inner.allocate_output(max_batch_size)
            }
            fn has_native_mtp(&self) -> bool {
                true
            }
            fn native_mtp_spec_steps(&self) -> usize {
                2
            }
            fn execute_native_mtp_step(
                &mut self,
                _kv_caches: &GPUCacheInterface,
                seq_metadata_list: &[SequenceMetadata],
                _block_size: usize,
                _eos_token_id: i32,
                _max_model_len: i32,
            ) -> Result<MtpVerifyResult, String> {
                let b = seq_metadata_list.len();
                let res = match self.step_idx {
                    0 => MtpVerifyResult {
                        // K_eff = 2, accept 1 draft + bonus
                        accepted_drafts: vec![vec![11]; b],
                        bonus_tokens: vec![12; b],
                        spec_steps: 2,
                    },
                    1 => MtpVerifyResult {
                        // K_eff = 1, accept 1 draft + bonus
                        accepted_drafts: vec![vec![13]; b],
                        bonus_tokens: vec![14; b],
                        spec_steps: 1,
                    },
                    2 => MtpVerifyResult {
                        // K_eff = 0 (adaptive backoff to 1-token decode)
                        accepted_drafts: vec![vec![]; b],
                        bonus_tokens: vec![15; b],
                        spec_steps: 0,
                    },
                    _ => MtpVerifyResult {
                        // K_eff = 2 re-engaged, accept 2 drafts + bonus (truncated to max_tokens=7)
                        accepted_drafts: vec![vec![16, 17]; b],
                        bonus_tokens: vec![18; b],
                        spec_steps: 2,
                    },
                };
                self.step_idx += 1;
                Ok(res)
            }
        }

        let cfg = test_support::swa_cfg(64, 1, 4);
        let model_config = ModelConfig::new(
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
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler_config = SchedulerConfig {
            max_model_len: 64,
            runtime_max_model_len: 64,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let cache = CacheConfig::new(4, 0.9, 0).unwrap();
        let mut engine = LLMEngine::new(
            model_config,
            cfg,
            cache,
            parallel,
            scheduler_config,
            false,
            EngineType::Normal,
            true,
            None,
        )
        .unwrap();
        let vocab_size = engine.driver_worker.model_runner.vocab_size;
        let inner = engine.driver_worker.model_runner.model.take().unwrap();
        engine.driver_worker.model_runner.model = Some(Box::new(AdaptiveKStub {
            inner,
            vocab_size,
            step_idx: 0,
        }));

        let _ = engine
            .add_request(AddRequest {
                request_id: "adaptive-k".into(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(7)
                        .ignore_eos(true)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![1, 2, 3],
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .unwrap();

        let mut emitted = Vec::new();
        let mut finished = false;
        for _ in 0..10 {
            let outs = engine.step().unwrap();
            for o in outs {
                emitted.push(o.token_id);
                if o.finished {
                    finished = true;
                }
            }
            if finished {
                break;
            }
        }
        assert!(finished);
        // Prefill: [10], step0(K=2): [11, 12], step1(K=1): [13, 14], step2(K=0): [15], step3(K=2, truncated to 7): [16]
        assert_eq!(emitted, vec![10, 11, 12, 13, 14, 15, 16]);
        engine.close();
    }

    // ---- admission / concurrency / pressure cleanup ----

    #[test]
    fn admission_queue_limit_rejects_cleanly_and_recovers() {
        let mut engine = test_engine();
        engine.max_queued_requests = 2;
        add(&mut engine, "a", vec![10, 11]);
        add(&mut engine, "b", vec![20, 21]);
        let err = engine
            .add_request(AddRequest {
                request_id: "c".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(1)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![30, 31],
                enqueue: true,
                ..Default::default()
            })
            .err()
            .expect("queue limit must reject");
        assert!(err.contains("engine overloaded"), "{err}");
        assert_eq!(engine.admission_rejections, 1);
        assert_eq!(engine.scheduler.waiting.len(), 2);
        // Token-budget admission also rejects cleanly without enqueueing.
        engine.max_queued_requests = 10;
        engine.max_queued_tokens = 3;
        let token_err = engine
            .add_request(AddRequest {
                request_id: "tokens".to_string(),
                sampling_params: None,
                prompt_token_ids: vec![1, 2, 3],
                enqueue: true,
                ..Default::default()
            })
            .err()
            .expect("queued token budget must reject");
        assert!(token_err.contains("queued token budget"), "{token_err}");
        assert_eq!(engine.admission_rejections, 2);
        assert_eq!(engine.scheduler.waiting.len(), 2);
        engine.max_queued_tokens = 64_000_000;
        engine.max_queued_requests = 2;

        for _ in 0..16 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        assert!(!engine.has_unfinished_requests());
        let accepted = engine
            .add_request(AddRequest {
                request_id: "c".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(1)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![30, 31],
                enqueue: true,
                ..Default::default()
            })
            .unwrap()
            .expect("request accepted after queue drains");
        assert_eq!(accepted.borrow().request.request_id, "c");
        engine.close();
    }

    #[test]
    fn admission_rejects_prompt_exceeding_kv_capacity_without_enqueueing() {
        let mut engine = test_engine();
        engine.kv_capacity_blocks = 4; // 3 usable blocks x 4 tokens = 12 tokens
        let err = engine
            .add_request(AddRequest {
                request_id: "too-big".to_string(),
                sampling_params: None,
                prompt_token_ids: vec![1; 16],
                enqueue: true,
                ..Default::default()
            })
            .err()
            .expect("over-capacity prompt must reject");
        assert!(err.contains("KV blocks") && err.contains("KV capacity"), "{err}");
        assert_eq!(engine.admission_rejections, 1);
        assert!(!engine.has_unfinished_requests());
        assert!(engine.scheduler.waiting.is_empty());
        // A request within capacity is still accepted.
        let ok = engine
            .add_request(AddRequest {
                request_id: "fits".to_string(),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(1)
                        .build()
                        .unwrap(),
                ),
                prompt_token_ids: vec![1, 2, 3, 4],
                enqueue: true,
                ..Default::default()
            })
            .unwrap();
        assert!(ok.is_some());
        engine.close();
    }

    #[test]
    fn kv_growth_failure_fails_only_scheduled_requests_and_engine_recovers() {
        let mut engine = test_engine();
        let _seq = add(&mut engine, "kv-fail", vec![1, 2, 3, 4]);
        let (_meta, mut scheduled) = engine.scheduler.schedule();
        assert_eq!(scheduled.scheduled_seqs.len(), 1);
        let outputs = engine.fail_scheduled_step_on_kv_error(&mut scheduled, "simulated VMM failure");
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].finished);
        assert_eq!(outputs[0].request_id, "kv-fail");
        assert_eq!(
            outputs[0].finish_reason.as_deref(),
            Some("insufficient_system_resource")
        );
        assert_eq!(engine.kv_grow_failures, 1);
        assert!(!engine.has_unfinished_requests());
        assert!(engine.scheduler.waiting.is_empty());
        assert!(engine.scheduler.running.is_empty());
        assert!(engine.scheduler.prefill_inflight.is_empty());
        {
            let bm = engine.block_manager.lock().unwrap();
            assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
        }
        // The engine remains healthy: the next request prefills normally.
        add(&mut engine, "after", vec![5, 6]);
        let outs = engine.step().unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].request_id, "after");
        engine.close();
    }

    #[test]
    fn prefix_cache_skips_oversized_entry_and_bounds_total_pins() {
        let mut engine = test_engine();
        engine.enable_hybrid_prefix_cache(8);
        {
            let cache = engine.hybrid_prefix_cache.as_mut().unwrap();
            cache.max_entry_blocks = 2;
            cache.max_total_pinned_blocks = 2;
        }
        // 16 tokens / block_size 4 = 4 blocks > max_entry_blocks -> not cached.
        add(&mut engine, "big", (10..26).collect());
        for _ in 0..16 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        {
            let stats = engine.hybrid_prefix_cache_stats().unwrap();
            assert_eq!(stats.entries, 0, "{stats:?}");
            assert_eq!(stats.pinned_blocks, 0, "{stats:?}");
            let bm = engine.block_manager.lock().unwrap();
            assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
        }

        // Raise the per-entry cap and verify the total pinned budget is enforced.
        {
            let cache = engine.hybrid_prefix_cache.as_mut().unwrap();
            cache.max_entry_blocks = 16;
            cache.max_total_pinned_blocks = 3;
        }
        for (id, base) in [("p1", 100i32), ("p2", 200i32)] {
            add(&mut engine, id, (base..base + 8).collect());
            for _ in 0..16 {
                let _ = engine.step().unwrap();
                if !engine.has_unfinished_requests() {
                    break;
                }
            }
            let stats = engine.hybrid_prefix_cache_stats().unwrap();
            assert!(
                stats.pinned_blocks <= 3,
                "total pinned blocks must respect budget: {stats:?}"
            );
        }
        assert!(engine.evict_idle_prefix_caches() >= 1);
        let stats = engine.hybrid_prefix_cache_stats().unwrap();
        assert_eq!(stats.entries, 0);
        assert_eq!(stats.pinned_blocks, 0);
        assert!(engine.hybrid_prefix_cache.as_ref().unwrap().pinned_block_refs.is_empty());
        {
            let bm = engine.block_manager.lock().unwrap();
            assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
        }
        engine.close();
    }

    #[test]
    fn prefix_cache_counts_unique_blocks_and_preserves_turn_boundary_above_half_budget() {
        // Reproduces the W4 420K defect at unit-test scale: a single turn whose
        // length exceeds max_entry_blocks / 2 captures turn_boundary, post_prefill,
        // and post_turn sharing almost all physical KV blocks. Counting unique
        // physical block IDs keeps turn_boundary alive so a tail-mismatched
        // follow-up turn still hits instead of dropping to 0%.
        let _g = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY", "1");
        let im_start_id = 250;
        let mut engine = test_engine();
        engine.scheduler.chunked_prefill = true;
        engine.scheduler.max_num_batched_tokens = 128;
        engine.im_start_token_id = Some(im_start_id);
        engine.enable_hybrid_prefix_cache(16);
        {
            // Prompt = 40 tokens (10 blocks at block_size=4); max_total_pinned_blocks = 12.
            // Naive sum across turn_boundary (10) + post_prefill (10) + post_turn (11)
            // would be 31 > 12, falsely evicting turn_boundary and post_prefill.
            // Unique physical blocks are <= 12, so turn_boundary must survive and hit.
            let cache = engine.hybrid_prefix_cache.as_mut().unwrap();
            cache.max_entry_blocks = 12;
            cache.max_total_pinned_blocks = 12;
        }
        let mut shared_prefix: Vec<i32> = (10..47).collect(); // 37 tokens (non-block-aligned)
        let mut turn1 = shared_prefix.clone();
        turn1.push(im_start_id); // index 37 -> turn_boundary
        turn1.push(251);
        turn1.push(252); // total 40 tokens (10 blocks)
        add(&mut engine, "w4-t1", turn1.clone());
        for _ in 0..32 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            assert!(
                cache.entries.iter().any(|e| e.tokens == turn1[..37]),
                "turn_boundary must not be evicted by shared post_prefill/post_turn entries: lens={:?}",
                cache.entries.iter().map(|e| e.tokens.len()).collect::<Vec<_>>()
            );
            assert!(
                cache.stats.pinned_blocks <= 12,
                "unique pinned blocks must stay within budget: {:?}",
                cache.stats
            );
            // Sanity: naive sum genuinely exceeds the budget in this test.
            let naive_sum: usize = cache.entries.iter().map(|e| e.pinned_blocks.len()).sum();
            assert!(
                naive_sum > 12,
                "test precondition failed: naive_sum={naive_sum} must exceed budget=12"
            );
        }

        // Turn 2 shares [..37] and diverges right at the tail (just like W4 step 1 -> step 2).
        shared_prefix.extend_from_slice(&[im_start_id, 200, 201, 202, 203]);
        add(&mut engine, "w4-t2", shared_prefix);
        for _ in 0..32 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        assert_eq!(engine.take_request_cached_tokens("w4-t2"), 37);

        assert!(engine.evict_idle_prefix_caches() >= 1);
        let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
        assert_eq!(cache.stats.entries, 0);
        assert_eq!(cache.stats.pinned_blocks, 0);
        assert!(cache.pinned_block_refs.is_empty());
        {
            let bm = engine.block_manager.lock().unwrap();
            assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
        }
        engine.close();
    }

    #[test]
    fn prefix_cache_widened_turn_boundary_hits_beyond_24_token_tail() {
        let _g = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CHECKPOINT_SKIP_NONBOUNDARY", "1");
        let im_start_id = 250;
        let mut engine = test_engine();
        engine.scheduler.chunked_prefill = true;
        engine.scheduler.max_num_batched_tokens = 128;
        engine.im_start_token_id = Some(im_start_id);
        engine.enable_hybrid_prefix_cache(16);

        // Build a 60-token prompt where `<|im_start|>` is at index 24 (36 tokens from the end,
        // beyond the old 24-token tail window).
        let mut shared: Vec<i32> = (10..34).collect(); // 24 tokens
        let mut turn1 = shared.clone();
        turn1.push(im_start_id); // index 24
        turn1.extend(100..135); // 35 trailing tokens -> total 60 tokens
        add(&mut engine, "wide-t1", turn1.clone());
        for _ in 0..40 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        assert!(
            engine
                .hybrid_prefix_cache
                .as_ref()
                .unwrap()
                .entries
                .iter()
                .any(|e| e.tokens == turn1[..24]),
            "expected widened turn_boundary at 24"
        );

        // Turn 2 shares [..24] and diverges right after `<|im_start|>`.
        shared.push(im_start_id);
        shared.extend(200..210);
        add(&mut engine, "wide-t2", shared);
        for _ in 0..40 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        assert_eq!(engine.take_request_cached_tokens("wide-t2"), 24);
        engine.close();
    }

    #[test]
    fn twenty_eight_concurrent_chunked_sessions_progress_and_release_all_kv() {
        let mut engine = test_engine();
        engine.max_queued_requests = 32;
        engine.scheduler.chunked_prefill = true;
        engine.scheduler.max_num_batched_tokens = 8; // force 2 chunks per 16-token prompt
        engine.scheduler.mixed_prefill_decode = true;
        engine.scheduler.reserve_decode_in_prefill = true;
        engine.scheduler.decode_interleave_chunk_tokens = 0;
        engine.scheduler.set_agentic_config(AgenticSchedulerConfig {
            policy: crate::engine::scheduler::WaitingQueuePolicy::Fifo,
            max_wait_age: 8,
            decode_priority_interleave_steps: 0,
        });
        let mut finished = std::collections::HashMap::new();
        for i in 0..28 {
            let rid = format!("s{i}");
            let base = 10 + (i as i32 % 100);
            let seq = engine
                .add_request(AddRequest {
                    request_id: rid.clone(),
                    sampling_params: Some(
                        SamplingParams::builder()
                            .temperature(0.0)
                            .max_tokens(2)
                            .ignore_eos(true)
                            .build()
                            .unwrap(),
                    ),
                    prompt_token_ids: (base..base + 16).collect(),
                    enqueue: true,
                    ..Default::default()
                })
                .unwrap();
            assert!(seq.is_some(), "{rid} accepted");
        }
        assert_eq!(engine.scheduler.waiting.len(), 28);
        for _ in 0..1000 {
            let outs = engine.step().unwrap();
            for o in outs {
                if o.finished {
                    *finished.entry(o.request_id).or_insert(0) += 1;
                }
            }
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        assert!(!engine.has_unfinished_requests(), "all sessions must finish");
        assert_eq!(finished.len(), 28, "all 28 sessions reported finished");
        assert_eq!(engine.scheduler.waiting.len(), 0);
        assert_eq!(engine.scheduler.running.len(), 0);
        assert!(engine.scheduler.prefill_inflight.is_empty());
        let bm = engine.block_manager.lock().unwrap();
        assert_eq!(bm.get_num_free_blocks(), bm.num_blocks - 1);
        drop(bm);
        engine.close();
    }

    #[test]
    fn hybrid_prefix_cache_uses_gpu_pool_b_slots_and_recycles_on_eviction() {
        let _g = EnvVarGuard::set("DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS", "2");
        let mut engine = test_engine();
        engine.scheduler.chunked_prefill = true;
        engine.scheduler.max_num_batched_tokens = 128;
        // Initialize the Pool B snapshot pool directly on the test cache engine.
        engine
            .driver_worker
            .cache_engine
            .as_mut()
            .unwrap()
            .init_pool_b_snapshot_pool(2, None)
            .unwrap();
        assert_eq!(engine.driver_worker.pool_b_snapshot_pool_capacity(), 2);
        engine.enable_hybrid_prefix_cache(2);

        let prompt1: Vec<i32> = (10..34).collect();
        add(&mut engine, "gpu-snap-1", prompt1.clone());
        for _ in 0..32 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        {
            let cache = engine.hybrid_prefix_cache.as_ref().unwrap();
            assert!(!cache.entries.is_empty());
            assert!(
                cache.entries.iter().any(|e| e.pool_b_state.gpu_slot().is_some()),
                "expected at least one prefix cache entry backed by a GPU Pool B snapshot slot"
            );
        }

        // Second request sharing the full prefix should hit and restore from the GPU slot.
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&[90, 91, 92, 93]);
        add(&mut engine, "gpu-snap-2", prompt2);
        for _ in 0..32 {
            let _ = engine.step().unwrap();
            if !engine.has_unfinished_requests() {
                break;
            }
        }
        assert!(engine.take_request_cached_tokens("gpu-snap-2") >= prompt1.len());

        // Evicting idle caches must release every GPU Pool B snapshot slot back to the pool.
        assert!(engine.evict_idle_prefix_caches() >= 1);
        let s1 = engine.driver_worker.allocate_pool_b_snapshot_slot();
        let s2 = engine.driver_worker.allocate_pool_b_snapshot_slot();
        assert!(s1.is_some() && s2.is_some(), "all 2 GPU snapshot slots must be freed on eviction");
        engine.close();
    }
}


