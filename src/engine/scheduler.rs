//! Ported from C++: csrc/engine/scheduler.hpp
//!
//! `Scheduler` is the CPU port of the DraghaEngine scheduling core. The original
//! `std::shared_ptr<Sequence>` becomes [`SequencePtr`] (`Rc<RefCell<Sequence>>`);
//! single-threaded CPU. `block_manager`/`state_manager` are
//! `Arc<Mutex<BlockManager>>`; [`BlockManagerMutexAcquire`] is used to construct
//! the lock token; locks are taken per call on the `Arc`s.
//!
//! Deliberate differences from C++:
//! - FIXME(gpu): no `c10d::ProcessGroup`. [`Scheduler::_dp_allreduce`] is a no-op returning
//!   the value: `dp_size==1`, `dp_rank==0`, `use_cpu_dp_group==false`.
//!   "dp_size=1 returns value". C++ runs `allreduce` even for `dp_size==1`;
//!   reduced result equals local value.
//! - No `py::object`; config is [`SchedulerConfig`]; `sampling_params` is
//!   `crate::sampling_params::SamplingParams`; matcher `Option<Arc<XGrammarMatcher>>`.
//! - `process_outputs` slices instead of `torch::Tensor`:
//!   `accepted_token_ids: &[i32]` flat `[total_q]`, `output_token_ids: &[i32]`,
//!   `so_status: Option<&[i32]>`. `accepted` flat layout as C++. Returns owned
//!   `(first_token_latencies, pushed_tokens_before_finish)`; no `py::array`
//!   borrowed-static.
//! - `process_mtp_info` slices: `next_n_token_ids: &[i32]` `[bs*nextn]`
//!   row-major, `next_n_token_confidence_rates: Option<&[f32]>`, `nextn`.
//! - `SchedulerOutputs` owns `clone_states`/`clone_blocks`/`zero_states`
//!   (`Vec<i32>`, C++ `std::vector<int>`); cloned in `_make_outputs`.
//!   `clone_states` `(old,new)` state pairs, `clone_blocks` `(src,dst)` block
//!   pairs (`dst==0` no copy). `zero_states` always empty.
//! - `clone_and_zero_states_and_blocks`: C++ `cuda_copy_async`+`zero_()` on GPU
//!   tensors. **GPU documented**: CPU `copy_within`+`fill(0)` on `&mut [u8]`.
//!   Returns `(to_release, to_release2)`; no `py::array` borrowed-static.
//! - `fork_seq` no `py::object`. `blocks: Option<Vec<usize>>`.
//! - `Scheduler::new` no `dp_group`. `FlopsEstimator` by value.
//! - `nextn = max(0, get_nextn_from_env())`, env `DRAGHAENGINE_USE_NEXTN_DECODE`,
//!   C `atoi`, default `5`.
//! - `MM_TOKEN_IMAGE = vocab_size + ImageTokenOffset::Image`,
//!   `MM_TOKEN_IMAGE_PAD = vocab_size + ImageTokenOffset::ImagePad`.
//! - `cp_align = if cp_size>1 { cp_size*2 } else { 1 }`.
//! - `GPU_CACHE_PREFILL_WATERMARK = 0.9`.
//! - `EngineType::Completion` (C++ `COMPLETION`) requires `stop_preempted_request`.
//!
//! # High-concurrency long-context sizing & admission (perf / 28 x 1M)
//!
//! Defaults and capacity behaviour (all additive, explicit env wins):
//! - `EngineArgs::max_num_seqs` stays 256 for parity. Each sequence slot
//!   reserves ~61.6 MB of recurrent/indexer state in BF16 on Qwen4-35B, so
//!   ~15.8 GiB is reserved at 256 seqs. For a 96 GiB card serving ~28
//!   sessions use `--max-num-seqs 32` (or 64 for headroom) and
//!   `--max-num-batched-tokens 8192` (or 16384) with `--chunked-prefill`.
//! - `EngineArgs` default `max_num_batched_tokens` is
//!   `max(max_model_len, 4096)`; it is the per-step prefill token budget and
//!   should be bounded explicitly (8K-16K) for long context to keep prefill
//!   activation peaks and decode interleaving fair.
//! - KV capacity is the hard physical block budget: under elastic growth the
//!   engine caps the block manager at `min(logical_blocks, budget_blocks)`;
//!   non-elastic uses the profiled block count. FP4 KV + INT8 index is
//!   6,120 B/token = 5.98 GiB per 1M tokens. With ~40 GiB weights and 96 GiB
//!   total, 0.9 utilization leaves roughly 40-46 GiB for KV (about 5-7
//!   full-1M sessions), so 28 concurrent 1M sessions necessarily queue and
//!   rely on completion/free or peer offload; shorter contexts fit many more.
//! - A request is admitted to the scheduler only when its full prompt block
//!   table fits (`_can_allocate_with_state`); otherwise it waits in the
//!   bounded queue. `DRAGHAENGINE_MAX_QUEUED_REQUESTS` (default
//!   `max(1024, 4*max_num_seqs)`, 0 = unlimited) and
//!   `DRAGHAENGINE_MAX_QUEUED_TOKENS` (default 64M tokens, enough for 28 x 1M
//!   queued prompts, 0 = unlimited) reject excess submissions at
//!   `add_request` with a clean error. Requests whose prompt alone exceeds
//!   `kv_capacity_blocks` are rejected immediately.
//! - `DRAGHAENGINE_QUEUE_TIMEOUT_MS` (default 0 = off) fails queued requests
//!   that never received a prefill chunk with finish reason `queue_timeout`;
//!   requests that started chunked prefill are never queue-timed-out.
//! - Fairness: incomplete chunked prefills rotate to the back of the waiting
//!   queue (round-robin chunks), mixed prefill+decode reserves one token per
//!   active decoder out of the step budget (`DRAGHAENGINE_PREFILL_DECODE_RESERVE`,
//!   default on), and an unallocatable queue head is bypassed by already
//!   admitted continuations / smaller fitting prompts so it cannot
//!   head-of-line block progress. The fast path (single waiting request or
//!   head allocatable) takes no extra lock and preserves FIFO/LPM order.
//! - Recompute preemption is capped per request
//!   (`DRAGHAENGINE_MAX_PREEMPTIONS_PER_REQUEST`, default 4, 0 = unlimited); past
//!   the cap the request fails cleanly with `insufficient_system_resource`
//!   instead of thrashing. Engine-level elastic KV grow failures fail only
//!   the affected scheduled requests cleanly and leave the engine usable.
//! - Idle reclaim evicts idle prefix-cache pins before shrinking elastic KV;
//!   the hybrid prefix cache also caps a single entry and total pinned blocks
//!   to 1/8 of KV token capacity (256K-token floor;
//!   `DRAGHAENGINE_PREFIX_CACHE_MAX_BLOCKS` overrides).

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::engine::block_manager::{
    hash_token_block, AllocStatus, BlockManager, BlockManagerMutexAcquire, KvSegmentCache,
};
use crate::engine::engine_type::EngineType;
use crate::engine::flops_estimator::{FlopsEstimator, FlopsMetadata};
use crate::engine::mtp_varlen::MTPVarlen;
#[cfg(test)]
use crate::engine::sequence::SequenceRequest;
use crate::engine::sequence::{
    KvCacheState, MtpState, Sequence, SequenceData, SequenceInput, SequenceMetadata,
    SequenceScheduleState, SequenceStatus, StructuredOutputState,
};
use crate::engine::sequence::MMTokenOffset as ImageTokenOffset;
use crate::sampling_params::SamplingParams;
use crate::structure_output::XGrammarMatcher;

/// `std::shared_ptr<Sequence>` -> `Rc<RefCell<Sequence>>`.
pub type SequencePtr = Rc<RefCell<Sequence>>;

/// `get_timestamp_ms()`: wall-clock ms since Unix epoch.
pub fn get_timestamp_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

/// `SchedulerOutputs`.
#[derive(Clone)]
pub struct SchedulerOutputs {
    pub scheduled_seqs: Vec<SequencePtr>,
    pub prompt_run: bool,
    pub num_batched_tokens: i32,
    pub finished_seqs: Vec<SequencePtr>,
    pub ignored_seqs: Vec<SequencePtr>,
    /// optimistic estimation in async-scheduling varlen case
    pub seqlens_q: Vec<i32>,
    pub sum_seqlen_qxk: i64,
    pub max_seqlen_k: i32,
    pub min_seqlen_k: i32,
    pub attn_tflops: f64,
    /// Includes attention; immutable scheduling-time MFU estimate.
    pub total_tflops: f64,
    pub num_cached_tokens_gpu: i32,
    pub clone_states: Vec<i32>,
    pub clone_blocks: Vec<i32>,
    pub zero_states: Vec<i32>,
    pub prefill_inflight_step_id: i64,
}

impl SchedulerOutputs {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scheduled_seqs: Vec<SequencePtr>,
        prompt_run: bool,
        num_batched_tokens: i32,
        finished_seqs: Vec<SequencePtr>,
        ignored_seqs: Vec<SequencePtr>,
        seqlens_q: Vec<i32>,
        num_cached_tokens_gpu: i32,
        clone_states: Vec<i32>,
        clone_blocks: Vec<i32>,
        zero_states: Vec<i32>,
    ) -> SchedulerOutputs {
        SchedulerOutputs {
            scheduled_seqs,
            prompt_run,
            num_batched_tokens,
            finished_seqs,
            ignored_seqs,
            seqlens_q,
            sum_seqlen_qxk: 0,
            max_seqlen_k: 0,
            min_seqlen_k: 0,
            attn_tflops: 0.0,
            total_tflops: 0.0,
            num_cached_tokens_gpu,
            clone_states,
            clone_blocks,
            zero_states,
            prefill_inflight_step_id: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.scheduled_seqs.is_empty()
    }

    pub fn has_clone_or_zero(&self) -> bool {
        !self.clone_states.is_empty()
            || !self.clone_blocks.is_empty()
            || !self.zero_states.is_empty()
    }

    pub fn num_scheduled_seqs(&self) -> usize {
        self.scheduled_seqs.len()
    }

    pub fn num_finished_seqs(&self) -> usize {
        self.finished_seqs.len()
    }
}

/// `scheduler_config`. C++ reads attributes off a `py::object`.
#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub max_model_len: i32,
    pub runtime_max_model_len: i32,
    pub max_num_batched_tokens: i32,
    pub max_num_seqs: i32,
    pub stop_preempted_request: bool,
    pub chunked_prefill: bool,
    pub engine_type: EngineType,
    pub prefill_attempt_interval: i32,
    pub prefill_any_attempt_interval: i32,
    pub mtp_dp_sync_algorithm: String,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig {
            max_model_len: 0,
            runtime_max_model_len: 0,
            max_num_batched_tokens: 0,
            max_num_seqs: 0,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        }
    }
}

/// `c10d::ReduceOp`. No process group; kept for faithful `_dp_allreduce` shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpReduceOp {
    Sum,
    Min,
    Max,
}

impl DpReduceOp {
    /// Apply the op to two peer values (used by the CPU fallback and by tests).
    pub fn combine_i64(self, a: i64, b: i64) -> i64 {
        match self {
            Self::Sum => a + b,
            Self::Min => a.min(b),
            Self::Max => a.max(b),
        }
    }
}

/// Backend used by `_dp_allreduce` when `dp_size > 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCommBackend {
    /// Local-only reduction: peers are assumed to hold the same value.
    Local,
    /// `CommBackend::all_reduce` through the NCCL/Gloo process group.
    Comm,
}

impl DpCommBackend {
    pub fn select(dp_size: usize, comm_available: bool) -> Self {
        if dp_size > 1 && comm_available {
            Self::Comm
        } else {
            Self::Local
        }
    }
}

/// Optional ServeCast latency gate, evaluated only at the existing prefill
/// admission point and always under the hard cache-usage watermark.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictedAdmissionPolicy {
    /// Target-calibrated predictor. Transfer-only predictors are never
    /// installed by the ServeCast runtime activation path.
    pub predictor: crate::engine::servecast::ServeCast,
    /// Maximum acceptable predicted pure-decode iteration time.
    pub max_decode_seconds: f64,
    /// Ensure the required >=25% KV headroom at activation. Existing runtime
    /// occupancy is at most the legacy 90% watermark, hence <=75% is required.
    max_occupancy: f32,
}

impl PredictedAdmissionPolicy {
    pub fn new(
        predictor: crate::engine::servecast::ServeCast,
        max_decode_seconds: f64,
        cache_occupancy: f32,
    ) -> Result<Self, String> {
        let max_occupancy = Scheduler::GPU_CACHE_PREFILL_WATERMARK - 0.15;
        if !max_decode_seconds.is_finite() || max_decode_seconds <= 0.0 {
            return Err("ServeCast admission TPOT must be finite and positive".into());
        }
        if predictor.source != crate::engine::servecast::CoefficientSource::Target
            || !predictor
                .fit_mape
                .is_some_and(|mape| mape.is_finite() && mape >= 0.0 && mape < 0.15)
        {
            return Err(
                "ServeCast admission requires target calibration with held-out MAPE < 15%".into(),
            );
        }
        if !cache_occupancy.is_finite() || cache_occupancy < 0.0 || cache_occupancy > max_occupancy
        {
            return Err(format!(
                "ServeCast admission requires KV occupancy <= {max_occupancy:.2} at activation (>=25% headroom)"
            ));
        }
        Ok(Self {
            predictor,
            max_decode_seconds,
            max_occupancy,
        })
    }

    fn allows(&self, cache_occupancy: f32, running: &[SequencePtr]) -> bool {
        use crate::engine::servecast::{predict_decode_step, DecodeRequest};
        if !self.max_decode_seconds.is_finite()
            || self.max_decode_seconds <= 0.0
            || !cache_occupancy.is_finite()
            || cache_occupancy > Scheduler::GPU_CACHE_PREFILL_WATERMARK
            || running.len() > 4096
            || self.predictor.source != crate::engine::servecast::CoefficientSource::Target
            || !self
                .predictor
                .fit_mape
                .is_some_and(|mape| mape.is_finite() && mape >= 0.0 && mape < 0.15)
        {
            return false;
        }
        let mut contexts = std::collections::BTreeMap::<u64, u64>::new();
        for seq in running {
            let context = seq.borrow().get_len().max(1) as u64;
            *contexts.entry(context).or_default() += 1;
        }
        let mean_context = if contexts.is_empty() {
            1
        } else {
            let total: u128 = contexts
                .iter()
                .map(|(&ctx, &count)| u128::from(ctx) * u128::from(count))
                .sum();
            (total / contexts.values().sum::<u64>() as u128).max(1) as u64
        };
        let mut requests: Vec<DecodeRequest> = contexts
            .into_iter()
            .map(|(context_tokens, count)| DecodeRequest {
                context_tokens,
                count,
            })
            .collect();
        requests.push(DecodeRequest {
            context_tokens: mean_context,
            count: 1,
        });
        predict_decode_step(
            &self.predictor.model,
            &self.predictor.hardware,
            &self.predictor.timing,
            &requests,
        )
        .is_ok_and(|prediction| prediction.duration_seconds <= self.max_decode_seconds)
    }
}

/// Waiting-queue ordering policy for [`Scheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitingQueuePolicy {
    /// Legacy strict FIFO ordering.
    Fifo,
    /// Longest-Prefix-Match (LPM) cache-aware grouping with anti-starvation aging.
    LongestPrefixMatch,
}

impl Default for WaitingQueuePolicy {
    fn default() -> Self {
        Self::Fifo
    }
}

/// Environment variables for opt-in agentic scheduler policies.
pub const ENV_AGENTIC_PREFIX_SCHED: &str = "DRAGHAENGINE_AGENTIC_PREFIX_SCHED";
pub const ENV_AGENTIC_MAX_WAIT_AGE: &str = "DRAGHAENGINE_AGENTIC_MAX_WAIT_AGE";
pub const ENV_AGENTIC_DECODE_GUARD: &str = "DRAGHAENGINE_AGENTIC_DECODE_GUARD";

/// Opt-in agentic scheduling policy (LPM prefix grouping + anti-starvation +
/// chunked-prefill decode-priority interleaving guard).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgenticSchedulerConfig {
    pub policy: WaitingQueuePolicy,
    /// Aging threshold (`wait_steps >= max_wait_age`) triggering starvation boost.
    pub max_wait_age: u64,
    /// Minimum decode steps interleaved after a chunked prefill step whenever
    /// active decode sequences are running (`0` disables guard).
    pub decode_priority_interleave_steps: u32,
}

impl Default for AgenticSchedulerConfig {
    fn default() -> Self {
        Self {
            policy: WaitingQueuePolicy::Fifo,
            max_wait_age: 8,
            decode_priority_interleave_steps: 0,
        }
    }
}

impl AgenticSchedulerConfig {
    pub fn from_env() -> Self {
        Self::from_env_for_chunked_prefill(false)
    }

    pub fn from_env_for_chunked_prefill(chunked_prefill: bool) -> Self {
        let parse_flag = |key: &str| -> bool {
            std::env::var(key)
                .ok()
                .map(|v| {
                    matches!(
                        v.trim(),
                        "1" | "true" | "TRUE" | "True" | "yes" | "YES" | "on" | "ON"
                    )
                })
                .unwrap_or(false)
        };
        let policy = if parse_flag(ENV_AGENTIC_PREFIX_SCHED) {
            WaitingQueuePolicy::LongestPrefixMatch
        } else {
            WaitingQueuePolicy::Fifo
        };
        let max_wait_age = std::env::var(ENV_AGENTIC_MAX_WAIT_AGE)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(8)
            .max(1);
        let decode_priority_interleave_steps = std::env::var(ENV_AGENTIC_DECODE_GUARD)
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or_else(|| {
                if chunked_prefill || std::env::var_os("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS").is_some()
                {
                    crate::environ::Envs::dragha_engine_decode_interleave_steps()
                        .min(u32::MAX as usize) as u32
                } else {
                    0
                }
            });
        Self {
            policy,
            max_wait_age,
            decode_priority_interleave_steps,
        }
    }
}

/// Telemetry counters for agentic scheduling optimizations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AgenticSchedulerStats {
    pub lpm_reorders: u64,
    pub aging_boosts: u64,
    pub decode_guard_deferrals: u64,
    pub total_cached_prefix_blocks_matched: u64,
}

/// `Scheduler`.
/// Whether chunked prefill steps also carry one decode token per running
/// sequence (mixed batching). Controlled by `DRAGHAENGINE_MIXED_PREFILL_DECODE`
/// (default `1` / enabled after passing G4 exact-match & real agentic gates;
/// set `0`/`false` to disable).
fn mixed_prefill_decode_enabled() -> bool {
    crate::environ::Envs::dragha_engine_mixed_prefill_decode()
}

/// Parse a non-negative integer environment knob. Invalid/empty values fall
/// back to `default` (the profile snapshot is owned by `environ.rs`; these
/// admission knobs are read directly at scheduler/engine construction, so an
/// explicit process env var always wins and an unset var keeps `default`).
fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// Parse a boolean environment knob (`1/true/yes/on` = true).
fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => default,
    }
}

pub struct Scheduler {
    pub waiting: VecDeque<SequencePtr>,
    pub prompted: VecDeque<(SequencePtr, bool)>,
    pub running: Vec<SequencePtr>,
    pub prefill_inflight: Vec<SequencePtr>,
    pub prefill_inflight_step_id: i64,

    /// per-step; cleared+filled by `_schedule`. `SchedulerOutputs` clones.
    pub clone_states: Vec<i32>,
    pub clone_blocks: Vec<i32>,
    pub zero_states: Vec<i32>,
    pub free_mtp_info_slots: Vec<usize>,

    pub decode_step: u32,

    pub max_model_len: i32,
    pub runtime_max_model_len: i32,
    pub max_num_batched_tokens: i32,
    pub max_num_seqs: i32,
    pub max_num_prompts: i32,
    pub prompt_limit: i32,
    pub eos_token_id: i32,
    pub stop_preempted_request: bool,
    pub chunked_prefill: bool,
    /// No process group. `dp_size==1`.
    pub use_cpu_dp_group: bool,
    pub dp_size: i32,
    pub dp_rank: i32,
    pub engine_type: EngineType,
    pub last_step_num_batched_tokens: i32,
    pub last_step_cached_tokens: i32,
    /// Cumulative prompt tokens processed by prefill steps (`prompt_run` steps'
    /// `num_batched_tokens` summed). Lets observers derive live prefill tok/s.
    pub total_prefill_tokens: i64,
    pub tokens_chunked_prefill_remaining: i32,
    pub nextn: i32,

    pub flops_estimator: FlopsEstimator,

    /// Optional prediction-only serving policy. Occupancy remains the hard
    /// admission limit; this prediction only adds a latency gate.
    pub predicted_admission: Option<PredictedAdmissionPolicy>,

    pub num_preempted: i64,
    pub num_aborted: i64,
    pub schedule_counter: i64,

    pub block_size: i32,
    pub block_manager: Arc<Mutex<BlockManager>>,
    pub state_manager: Option<Arc<Mutex<BlockManager>>>,

    pub truncate_len: i32,
    pub prefill_max_sum_seqlen_k: i32,
    pub lookahead_tokens: i32,
    pub log_stats: bool,

    /// engram lookup table; empty => passthrough `map_engram`.
    pub engram_lookup_table: Vec<i32>,

    /// seqlen_q aligned to `cp_size*2`; `1` if `cp_size<=1`.
    pub cp_align: i32,

    /// `vocab_size + ImageTokenOffset::Image`.
    pub mm_token_image: i32,
    /// `vocab_size + ImageTokenOffset::ImagePad`.
    pub mm_token_image_pad: i32,

    pub mtp_varlen: MTPVarlen,

    /// NORMAL engine ALL voting point interval.
    pub prefill_attempt_interval: i32,
    /// NORMAL engine ANY voting point interval.
    pub prefill_any_attempt_interval: i32,
    pub nextn_pad_token_id: i32,

    /// Opt-in agentic scheduling policy (LPM + anti-starvation + decode guard).
    pub agentic_config: AgenticSchedulerConfig,
    pub agentic_stats: AgenticSchedulerStats,
    wait_enqueue_seq: u64,
    wait_arrival_order: HashMap<String, u64>,
    wait_ages: HashMap<String, u64>,
    last_step_was_chunked_prefill: bool,
    decode_steps_since_chunked_prefill: u32,
    /// Per-step prefill token cap while active decode sequences are running
    /// (`0` keeps full `max_num_batched_tokens`; only applies when `chunked_prefill` is enabled).
    pub decode_interleave_chunk_tokens: i32,
    /// Mixed prefill+decode batching: append one decode token per running
    /// sequence to chunked prefill steps (see `_schedule_prefill`).
    /// Set from `DRAGHAENGINE_MIXED_PREFILL_DECODE` at construction.
    pub mixed_prefill_decode: bool,
    /// Reserve one token of the per-step batch budget per active decoder when
    /// mixed prefill+decode is on, so a full-budget chunked prefill never
    /// starves active decode streams. Controlled by
    /// `DRAGHAENGINE_PREFILL_DECODE_RESERVE` (default `true`; set `0` to restore
    /// the old full-budget prefill behaviour).
    pub reserve_decode_in_prefill: bool,
    /// Maximum number of recompute preemptions per request before it fails
    /// cleanly with `insufficient_system_resource` instead of thrashing
    /// (`DRAGHAENGINE_MAX_PREEMPTIONS_PER_REQUEST`, default 4; `0` = unlimited).
    pub max_preemptions_per_request: u32,
    /// Maximum time a request may sit queued without ever receiving a prefill
    /// chunk before it is failed cleanly with finish reason `queue_timeout`
    /// (`DRAGHAENGINE_QUEUE_TIMEOUT_MS`, default 0 = disabled).
    pub queue_timeout_ms: u64,
    preemption_counts: HashMap<String, u32>,
    wait_enqueued_ms: HashMap<String, u64>,
}

impl Scheduler {
    pub const GPU_CACHE_PREFILL_WATERMARK: f32 = 0.9;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        block_size: i32,
        block_manager: Arc<Mutex<BlockManager>>,
        state_manager: Option<Arc<Mutex<BlockManager>>>,
        eos_token_id: i32,
        scheduler_config: SchedulerConfig,
        truncate_len: i32,
        lookahead_tokens: i32,
        prefill_max_sum_seqlen_k: i32,
        flops_estimator: FlopsEstimator,
        engram_lookup_table: Vec<i32>,
        cp_size: i32,
        vocab_size: i32,
        log_stats: bool,
    ) -> Scheduler {
        let cfg = scheduler_config;
        let max_model_len = cfg.max_model_len;
        let runtime_max_model_len = cfg.runtime_max_model_len;
        let max_num_batched_tokens = cfg.max_num_batched_tokens;
        let max_num_seqs = cfg.max_num_seqs;
        let stop_preempted_request = cfg.stop_preempted_request;
        let chunked_prefill = cfg.chunked_prefill;
        let engine_type = cfg.engine_type;
        let prefill_attempt_interval = cfg.prefill_attempt_interval;
        let prefill_any_attempt_interval = cfg.prefill_any_attempt_interval;

        // COMPLETION engine has no prefill channel; cannot recompute preempted
        // requests. Block config at startup.
        assert!(
            engine_type != EngineType::Completion || stop_preempted_request,
            "COMPLETION engine cannot recompute preempted requests (no prefill channel); \
             it must be deployed with stop_preempted_request=true (--stop-preempted-request)"
        );
        assert!(
            prefill_attempt_interval >= 1,
            "prefill_attempt_interval >= 1"
        );
        assert!(
            prefill_any_attempt_interval >= 1,
            "prefill_any_attempt_interval >= 1"
        );

        let mut mtp_dp_sync_algorithm = if cfg.mtp_dp_sync_algorithm.is_empty() {
            "auto".to_string()
        } else {
            cfg.mtp_dp_sync_algorithm
        };
        if mtp_dp_sync_algorithm == "auto" {
            mtp_dp_sync_algorithm = "disable".to_string();
        }
        assert!(
            matches!(
                mtp_dp_sync_algorithm.as_str(),
                "disable" | "simple" | "complex"
            ),
            "unsupported MTP DP sync algorithm: {mtp_dp_sync_algorithm}"
        );
        let mut mtp_varlen = MTPVarlen::new();
        mtp_varlen.set_dp_sync_algorithm(mtp_dp_sync_algorithm);

        let dp_size = 1;
        let dp_rank = 0;
        let use_cpu_dp_group = false;

        let prompt_limit = if chunked_prefill {
            max_model_len
        } else {
            max_model_len.min(max_num_batched_tokens)
        };
        let max_num_prompts = max_num_seqs;

        assert!(
            max_num_batched_tokens >= block_size,
            "max_num_batched_tokens >= block_size"
        );

        let nextn = get_nextn_from_env().max(0);

        assert!(
            prefill_max_sum_seqlen_k >= prompt_limit,
            "prefill_max_sum_seqlen_k={} too small, prompt_limit={}",
            prefill_max_sum_seqlen_k,
            prompt_limit
        );

        let cp_align = if cp_size > 1 { cp_size * 2 } else { 1 };

        let mut free_mtp_info_slots = Vec::with_capacity(max_num_seqs.max(0) as usize);
        // Slot 0 reserved for padding; real requests use [1, max_num_seqs].
        for slot in (1..=max_num_seqs.max(0) as usize).rev() {
            free_mtp_info_slots.push(slot);
        }

        // `FlopsMetadata` is part of the public dependency surface.
        let _ = FlopsMetadata::default();

        Scheduler {
            waiting: VecDeque::new(),
            prompted: VecDeque::new(),
            running: Vec::with_capacity(max_num_seqs.max(0) as usize),
            prefill_inflight: Vec::new(),
            prefill_inflight_step_id: 0,
            clone_states: Vec::new(),
            clone_blocks: Vec::new(),
            zero_states: Vec::new(),
            free_mtp_info_slots,
            decode_step: 0,
            max_model_len,
            runtime_max_model_len,
            max_num_batched_tokens,
            max_num_seqs,
            max_num_prompts,
            prompt_limit,
            eos_token_id,
            stop_preempted_request,
            chunked_prefill,
            use_cpu_dp_group,
            dp_size,
            dp_rank,
            engine_type,
            last_step_num_batched_tokens: 0,
            last_step_cached_tokens: 0,
            total_prefill_tokens: 0,
            tokens_chunked_prefill_remaining: 0,
            nextn,
            flops_estimator,
            predicted_admission: None,
            num_preempted: 0,
            num_aborted: 0,
            schedule_counter: 0,
            block_size,
            block_manager,
            state_manager,
            truncate_len,
            prefill_max_sum_seqlen_k,
            lookahead_tokens,
            log_stats,
            engram_lookup_table,
            cp_align,
            mm_token_image: ImageTokenOffset::Image.token_id(vocab_size),
            mm_token_image_pad: ImageTokenOffset::ImagePad.token_id(vocab_size),
            mtp_varlen,
            prefill_attempt_interval,
            prefill_any_attempt_interval,
            nextn_pad_token_id: vocab_size - 1,
            agentic_config: AgenticSchedulerConfig::from_env_for_chunked_prefill(chunked_prefill),
            agentic_stats: AgenticSchedulerStats::default(),
            wait_enqueue_seq: 0,
            wait_arrival_order: HashMap::new(),
            wait_ages: HashMap::new(),
            last_step_was_chunked_prefill: false,
            decode_steps_since_chunked_prefill: 0,
            decode_interleave_chunk_tokens: crate::environ::Envs::dragha_engine_decode_interleave_chunk_tokens()
                .min(i32::MAX as usize) as i32,
            mixed_prefill_decode: mixed_prefill_decode_enabled(),
            reserve_decode_in_prefill: env_bool("DRAGHAENGINE_PREFILL_DECODE_RESERVE", true),
            max_preemptions_per_request: env_u64("DRAGHAENGINE_MAX_PREEMPTIONS_PER_REQUEST", 4)
                .min(u32::MAX as u64) as u32,
            queue_timeout_ms: env_u64("DRAGHAENGINE_QUEUE_TIMEOUT_MS", 0),
            preemption_counts: HashMap::new(),
            wait_enqueued_ms: HashMap::new(),
        }
    }

    /// Override the queue timeout (ms, 0 disables). Useful for tests and
    /// embedders that do not want to set process environment variables.
    pub fn set_queue_timeout_ms(&mut self, timeout_ms: u64) {
        self.queue_timeout_ms = timeout_ms;
    }

    /// Drop per-request bookkeeping (queue age / preemption counters) when a
    /// request is finalized, aborted, or failed by engine-level admission.
    pub fn forget_request_metadata(&mut self, request_id: &str) {
        self.wait_enqueued_ms.remove(request_id);
        self.preemption_counts.remove(request_id);
        self.wait_ages.remove(request_id);
        self.wait_arrival_order.remove(request_id);
    }

    /// Configure agentic LPM queue ordering, anti-starvation aging, and
    /// chunked-prefill decode-priority interleaving guard.
    pub fn set_agentic_config(&mut self, mut config: AgenticSchedulerConfig) {
        config.max_wait_age = config.max_wait_age.max(1);
        self.agentic_config = config;
    }

    pub fn agentic_stats(&self) -> AgenticSchedulerStats {
        self.agentic_stats
    }

    // ---------- queue management ----------

    pub fn add_sequence(&mut self, seq: SequencePtr) {
        seq.borrow_mut().request.arrival_time = get_timestamp_ms();
        let rid = seq.borrow().request.request_id.clone();
        self.wait_enqueue_seq = self.wait_enqueue_seq.saturating_add(1);
        self.wait_arrival_order.insert(rid.clone(), self.wait_enqueue_seq);
        self.wait_ages.insert(rid.clone(), 0);
        self.wait_enqueued_ms
            .insert(rid, get_timestamp_ms().max(0.0) as u64);
        if self.engine_type == EngineType::Normal {
            let cap = self._block_table_capacity(&seq.borrow());
            let mut s = seq.borrow_mut();
            s.reserve_output_tokens();
            s.cache.block_table.reserve(cap);
        }
        self.waiting.push_back(seq);
    }

    /// Mark queued requests that never received a prefill chunk and have
    /// waited longer than `queue_timeout_ms` as `FinishedQueueTimeout`. They
    /// are removed from `waiting` by `_schedule_prefill` and surfaced as
    /// normal finished outputs (`finish_reason = "queue_timeout"`), so an
    /// overloaded queue cannot hang clients or leak queued entries forever.
    fn expire_queue_timeouts(&mut self) {
        if self.queue_timeout_ms == 0 || self.waiting.is_empty() {
            return;
        }
        let now = get_timestamp_ms().max(0.0) as u64;
        let timeout = self.queue_timeout_ms;
        let mut expired = Vec::new();
        for seq in &self.waiting {
            let s = seq.borrow();
            if s.schedule.status == SequenceStatus::Waiting
                && s.schedule.schedulable
                && s.cache.block_table.is_empty()
                && s.cache.num_tokens == 0
                && s.schedule.total_inflight_tokens == 0
            {
                if let Some(&enqueued) = self.wait_enqueued_ms.get(&s.request.request_id) {
                    if now.saturating_sub(enqueued) >= timeout {
                        expired.push(s.request.request_id.clone());
                    }
                }
            }
        }
        if expired.is_empty() {
            return;
        }
        for seq in &self.waiting {
            let rid = seq.borrow().request.request_id.clone();
            if expired.iter().any(|id| id == &rid) {
                let mut s = seq.borrow_mut();
                if s.schedule.status == SequenceStatus::Waiting {
                    s.schedule.status = SequenceStatus::FinishedQueueTimeout;
                }
                drop(s);
                self.wait_enqueued_ms.remove(&rid);
                self.wait_arrival_order.remove(&rid);
                self.wait_ages.remove(&rid);
            }
        }
    }

    pub fn abort_sequence(&mut self, request_ids: &[String]) -> Vec<SequencePtr> {
        for seq in &self.prefill_inflight {
            let rid = &seq.borrow().request.request_id;
            assert!(
                !request_ids.contains(rid),
                "Flush in-flight prefill before aborting request {rid}"
            );
        }
        let mut abort_seqs = Vec::new();
        // seqs with schedulable=false can linger in `waiting`; forked seqs sit in `prompted`.
        for request_id in request_ids {
            let iter = self
                .running
                .iter()
                .chain(self.waiting.iter())
                .chain(self.prompted.iter().map(|(s, _)| s));
            let mut matches: Vec<SequencePtr> = Vec::new();
            for seq in iter {
                if seq.borrow().request.request_id == *request_id && !seq.borrow().is_finished() {
                    matches.push(seq.clone());
                }
            }
            for seq in matches {
                // NOTE: not aborted in PE; no stored aborted ids to release in scheduler.
                seq.borrow_mut().schedule.status = SequenceStatus::FinishedAborted;
                self.num_aborted += 1;
                abort_seqs.push(seq);
            }
            self.wait_enqueued_ms.remove(request_id);
            self.preemption_counts.remove(request_id);
        }
        abort_seqs
    }

    pub fn has_unfinished_seqs(&self) -> bool {
        self.get_num_unfinished_seqs() > 0
    }

    pub fn get_num_unfinished_seqs(&self) -> usize {
        self.waiting.len()
            + self.running.len()
            + self.prompted.len()
            + self.prefill_inflight.len()
    }

    // ---------- distributed ----------

    /// No process group. `dp_size==1 returns value`. C++ issues `allreduce` even
    /// for `dp_size==1`; reduced result equals local value. `op` unused.
    pub fn _dp_allreduce<T>(&self, value: T, _op: DpReduceOp) -> T {
        let _ = self.dp_size;
        let _ = self.dp_rank;
        let _ = self.use_cpu_dp_group;
        value
    }

    // ---------- engram ----------

    /// Map token to compressed tokenizer space. Empty lookup => passthrough.
    /// No bounds check; caller ensures `token_id` in range.
    pub fn map_engram(&self, token_id: i32) -> i32 {
        if self.engram_lookup_table.is_empty() {
            token_id
        } else {
            self.engram_lookup_table[token_id as usize]
        }
    }

    // ---------- block-table capacity ----------

    /// Reserved capacity: blocks for prompt + all generated tokens (+1 margin).
    pub fn _block_table_capacity(&self, seq: &Sequence) -> usize {
        let max_tokens = seq.generation.stopping.max_tokens.max(0) as usize;
        let block_size = self.block_size.max(1) as usize;
        (seq.get_len() + max_tokens + block_size - 1) / block_size + 1
    }

    // ---------- allocation ----------

    /// Joint block+state allocation check: if state can't allocate, block
    /// manager also `LATER`.
    pub fn _can_allocate_with_state(&self, num_blocks: usize) -> AllocStatus {
        let mut status = self
            .block_manager
            .lock()
            .unwrap()
            .can_allocate_nolock(num_blocks);
        if status == AllocStatus::Ok
            && self.state_manager.as_ref().map_or(false, |sm| {
                sm.lock().unwrap().can_allocate_nolock(1) == AllocStatus::Later
            })
        {
            status = AllocStatus::Later;
        }
        status
    }

    /// Clone state for forked seq: allocate new state, record `(old,new)` in
    /// `clone_states`, swap seq state.
    pub fn _clone_state(&mut self, seq: &mut Sequence) {
        let state_manager = match &self.state_manager {
            None => return,
            Some(sm) => sm.clone(),
        };
        let new_state = state_manager.lock().unwrap().allocate_single_nolock();
        self.clone_states.push(seq.cache.state_id as i32);
        self.clone_states.push(new_state as i32);
        seq.cache.state_id = new_state as i64;
    }

    // ---------- multimodal chunk adjustment ----------

    /// Is `k_len` inside `MM_TOKEN_IMAGE + MM_TOKEN_IMAGE_PAD*N`? True iff
    /// `token_ids[k_len]==IMAGE_PAD` and scanning back hits `IMAGE` (only `PAD`
    /// between). At image start `==MM_TOKEN_IMAGE` => false.
    pub fn _is_inside_image_pad_region(&self, k_len: usize, token_ids: &[i32]) -> bool {
        if token_ids[k_len] != self.mm_token_image_pad {
            return false;
        }
        let mut i = k_len as isize - 1;
        while i >= 0 {
            let t = token_ids[i as usize];
            if t == self.mm_token_image {
                return true;
            }
            if t != self.mm_token_image_pad {
                return false;
            }
            i -= 1;
        }
        false
    }

    /// Adjust chunk size so multimodal isn't cut mid-image. `make_larger`
    /// expands forward; else shrinks backward (whole image to next chunk).
    /// `k_len >= len` => no adjust.
    pub fn _adjust_chunk_size(
        &self,
        q_len: usize,
        old_k_len: usize,
        token_ids: &[i32],
        make_larger: bool,
    ) -> usize {
        let mut k_len = q_len + old_k_len;
        if k_len >= token_ids.len() {
            return q_len;
        }
        if self._is_inside_image_pad_region(k_len, token_ids) {
            if make_larger {
                while k_len < token_ids.len() && token_ids[k_len] == self.mm_token_image_pad {
                    k_len += 1;
                }
            } else {
                while k_len > old_k_len && token_ids[k_len - 1] == self.mm_token_image_pad {
                    k_len -= 1;
                }
                if k_len > old_k_len && token_ids[k_len - 1] == self.mm_token_image {
                    k_len -= 1;
                }
            }
            return k_len - old_k_len;
        }
        q_len
    }

    // ---------- outputs ----------

    /// `_make_outputs`. C++ borrows clone storage; cloned here.
    fn _make_outputs(
        &mut self,
        scheduled: Vec<SequencePtr>,
        prompt_run: bool,
        num_batched_tokens: i32,
        finished_seqs: Vec<SequencePtr>,
        ignored_seqs: Vec<SequencePtr>,
        seqlens_q: Vec<i32>,
        num_cached_tokens_gpu: i32,
    ) -> SchedulerOutputs {
        SchedulerOutputs::new(
            scheduled,
            prompt_run,
            num_batched_tokens,
            finished_seqs,
            ignored_seqs,
            seqlens_q,
            num_cached_tokens_gpu,
            self.clone_states.clone(),
            self.clone_blocks.clone(),
            self.zero_states.clone(),
        )
    }

    /// NORMAL step-type voting: this rank has truly schedulable prefill work.
    /// Read-only; `schedulable` monotonic: head not schedulable => rest not.
    /// Enable the optional predicted-latency admission gate. Passing `None`
    /// restores the legacy occupancy-only policy.
    pub fn set_predicted_admission_policy(&mut self, policy: Option<PredictedAdmissionPolicy>) {
        self.predicted_admission = policy;
    }

    /// Atomically opt in to prediction-only admission; failed configuration
    /// leaves the previous policy and measured curve untouched.
    pub fn configure_servecast_admission(
        &mut self,
        predictor: crate::engine::servecast::ServeCast,
        max_decode_seconds: f64,
    ) -> Result<(), String> {
        let policy = PredictedAdmissionPolicy::new(
            predictor,
            max_decode_seconds,
            self.get_gpu_cache_usage(0),
        )?;
        self.predicted_admission = Some(policy);
        Ok(())
    }

    pub fn _has_prefill_waiting(&self) -> bool {
        if self.agentic_config.policy == WaitingQueuePolicy::LongestPrefixMatch {
            self.waiting.iter().any(|s| s.borrow().schedule.schedulable)
        } else {
            self.waiting
                .front()
                .map_or(false, |s| s.borrow().schedule.schedulable)
        }
    }

    fn decode_priority_guard_active(&self) -> bool {
        self.agentic_config.decode_priority_interleave_steps > 0
            && !self.running.is_empty()
            && self.last_step_was_chunked_prefill
            && self.decode_steps_since_chunked_prefill
                < self.agentic_config.decode_priority_interleave_steps
    }

    /// Reorder `self.waiting` by Longest-Prefix-Match against `block_manager`,
    /// sibling prefix-group clustering, and anti-starvation aging.
    fn reprioritize_waiting_lpm(&mut self) {
        if self.agentic_config.policy != WaitingQueuePolicy::LongestPrefixMatch
            || self.waiting.len() <= 1
        {
            return;
        }
        let bs = self.block_size.max(1) as usize;
        let max_wait_age = self.agentic_config.max_wait_age.max(1);

        struct CandidateMeta {
            idx: usize,
            tier: u8,
            wait_age: u64,
            cached_blocks: usize,
            root_hash: u64,
            arrival_seq: u64,
        }

        let mut metas = Vec::with_capacity(self.waiting.len());
        let mut root_counts: HashMap<u64, usize> = HashMap::new();
        {
            let bm = self.block_manager.lock().unwrap();
            for (idx, seq_ptr) in self.waiting.iter().enumerate() {
                let seq = seq_ptr.borrow();
                let rid = &seq.request.request_id;
                let arrival_seq = self
                    .wait_arrival_order
                    .get(rid)
                    .copied()
                    .unwrap_or(idx as u64);
                let wait_age = self.wait_ages.get(rid).copied().unwrap_or(0);

                if seq.is_finished() {
                    metas.push(CandidateMeta {
                        idx,
                        tier: 0,
                        wait_age,
                        cached_blocks: 0,
                        root_hash: 0,
                        arrival_seq,
                    });
                    continue;
                }
                if !seq.schedule.schedulable {
                    metas.push(CandidateMeta {
                        idx,
                        tier: 4,
                        wait_age,
                        cached_blocks: 0,
                        root_hash: 0,
                        arrival_seq,
                    });
                    continue;
                }
                if seq.cache.num_tokens > 0 || seq.schedule.total_inflight_tokens > 0 {
                    metas.push(CandidateMeta {
                        idx,
                        tier: 1,
                        wait_age,
                        cached_blocks: usize::MAX,
                        root_hash: 0,
                        arrival_seq,
                    });
                    continue;
                }

                let tokens = seq.get_token_ids();
                let cached_blocks = bm.longest_cached_prefix_blocks(tokens, bs);
                let root_hash = if tokens.len() >= bs {
                    hash_token_block(&tokens[..bs], KvSegmentCache::PREFIX_ROLE_TAG)
                } else {
                    0
                };
                if root_hash != 0 && wait_age < max_wait_age {
                    *root_counts.entry(root_hash).or_insert(0) += 1;
                }

                let tier = if wait_age >= max_wait_age { 2 } else { 3 };
                metas.push(CandidateMeta {
                    idx,
                    tier,
                    wait_age,
                    cached_blocks,
                    root_hash,
                    arrival_seq,
                });
            }
        }

        let mut boosted = 0u64;
        let mut matched_blocks_total = 0u64;
        for m in &metas {
            if m.tier == 2 {
                boosted += 1;
            }
            if m.tier == 3 && m.cached_blocks > 0 {
                matched_blocks_total += m.cached_blocks as u64;
            }
        }

        metas.sort_by_key(|m| {
            let group_sz = if m.tier == 3 && m.root_hash != 0 {
                root_counts.get(&m.root_hash).copied().unwrap_or(1)
            } else {
                0
            };
            (
                m.tier,
                // Starved requests ordered oldest first; non-starved by longest cached prefix.
                if m.tier == 2 {
                    Reverse(m.wait_age)
                } else {
                    Reverse(m.cached_blocks as u64)
                },
                Reverse(group_sz),
                m.root_hash,
                m.arrival_seq,
            )
        });

        let reordered = metas.iter().enumerate().any(|(new_pos, m)| new_pos != m.idx);
        if reordered {
            let old: Vec<SequencePtr> = self.waiting.drain(..).collect();
            for m in metas {
                self.waiting.push_back(old[m.idx].clone());
            }
            self.agentic_stats.lpm_reorders += 1;
        }
        self.agentic_stats.aging_boosts += boosted;
        self.agentic_stats.total_cached_prefix_blocks_matched += matched_blocks_total;
    }

    // ---------- scheduling ----------

    /// `_schedule`. Holds `BlockManagerMutexAcquire`. Clears clone/zero storage.
    pub fn _schedule(&mut self) -> SchedulerOutputs {
        let acquire =
            BlockManagerMutexAcquire::new(self.block_manager.clone(), self.state_manager.clone());

        self.clone_states.clear();
        self.zero_states.clear();
        self.clone_blocks.clear();

        self.tokens_chunked_prefill_remaining = 0;

        match self.engine_type {
            EngineType::Prompt => self
                ._schedule_prefill(&acquire)
                .expect("PROMPT engine always returns outputs"),
            EngineType::Completion => self._schedule_decode(&acquire),
            EngineType::Normal => {
                // NORMAL: whole group same step type. dp uniform; voted.
                // ALL point every `prefill_attempt_interval` decode steps;
                // ANY point every `prefill_any_attempt_interval`. Both=>ANY.
                // prompt step resets decode_step=0.
                let is_any_point = self.decode_step != 0
                    && self.decode_step % self.prefill_any_attempt_interval as u32 == 0;
                let is_all_point = self.decode_step % self.prefill_attempt_interval as u32 == 0;
                if !is_any_point && !is_all_point {
                    return self._schedule_decode(&acquire);
                }
                let cache_usage = self.get_gpu_cache_usage(0);
                let decode_guard_defer = self.decode_priority_guard_active();
                if decode_guard_defer {
                    self.agentic_stats.decode_guard_deferrals += 1;
                }
                // Continuation chunks already hold their full block allocation
                // (taken upfront at chunk 1), so they need no new blocks and
                // must not be refused by the watermark: usage stays past it
                // until the sequence finishes, which would deadlock any prompt
                // whose allocation alone exceeds the watermark (~944K tokens
                // at 1M capacity). The watermark guards new admissions only.
                let continuation_waiting = self.waiting.iter().any(|s| {
                    let b = s.borrow();
                    b.schedule.chunked_rest_len > 0 && !b.cache.block_table.is_empty()
                });
                let want = !decode_guard_defer
                    && (cache_usage <= Self::GPU_CACHE_PREFILL_WATERMARK || continuation_waiting)
                    && self._has_prefill_waiting()
                    && self.predicted_admission.as_ref().map_or(true, |policy| {
                        policy.allows(cache_usage, &self.running) || continuation_waiting
                    });
                let do_prefill = if is_any_point {
                    self._dp_allreduce(if want { 0 } else { 1 }, DpReduceOp::Min) == 0
                } else {
                    self._dp_allreduce(if want { 1 } else { 0 }, DpReduceOp::Min) == 1
                };
                if !do_prefill {
                    return self._schedule_decode(&acquire);
                }
                let outputs = if want {
                    self._schedule_prefill(&acquire)
                } else {
                    None
                };

                // Second vote: confirm some rank actually scheduled prefill.
                // dp_size==1: any_scheduled == outputs.is_some().
                let any_scheduled =
                    self._dp_allreduce(if outputs.is_some() { 0 } else { 1 }, DpReduceOp::Min) == 0;
                if !any_scheduled {
                    return self._schedule_decode(&acquire);
                }
                if let Some(o) = outputs {
                    return o;
                }
                // Group has a rank doing prompt; ride empty prompt step.
                self._make_outputs(vec![], true, 0, vec![], vec![], vec![], 0)
            }
        }
    }

    /// prefill/prompt scheduling. NORMAL + nothing scheduled (scheduled &
    /// ignored empty) => `None`; other engines always `Some`. Holds `BlockManagerMutexAcquire`.
    pub fn _schedule_prefill(
        &mut self,
        acquire: &BlockManagerMutexAcquire,
    ) -> Option<SchedulerOutputs> {
        self.expire_queue_timeouts();
        self.reprioritize_waiting_lpm();
        let mut ignored_seqs: Vec<SequencePtr> = Vec::new();
        let mut scheduled: Vec<SequencePtr> = Vec::new();
        let mut seqlens_q: Vec<i32> = Vec::new();
        let mut num_curr_seqs = if self.engine_type == EngineType::Prompt {
            0
        } else {
            self.running.len() as i32
        };
        let mut scheduled_chunked_seqs: i32 = 0;
        let mut num_batched_tokens: i32 = 0;

        let mut prefill_sum_seqlen_k_remain = self.prefill_max_sum_seqlen_k;

        while !self.waiting.is_empty() {
            // Head-of-line pressure bypass: if the queue head is a schedulable
            // prompt that cannot allocate its full block table right now
            // (AllocStatus::Later), do not freeze the whole queue behind it.
            // Prefer the first already-admitted chunked continuation (its
            // blocks are reserved) or the first smaller prompt that fits.
            // The fast path (head allocatable) keeps strict FIFO/LPM order and
            // touches only the head entry.
            let mut selected_idx = 0usize;
            let mut precomputed_alloc: Option<AllocStatus> = None;
            if self.waiting.len() > 1 {
                let head = self.waiting.front().unwrap().borrow();
                let head_needs_alloc = head.schedule.status == SequenceStatus::Waiting
                    && head.schedule.schedulable
                    && (head.cache.block_table.is_empty()
                        || head.schedule.branch_id.starts_with('_'))
                    && head.get_len() as i32 <= self.prompt_limit;
                let head_alloc_status = if head_needs_alloc {
                    let need = if head.schedule.branch_id.starts_with('_') {
                        let bs = head.cache.block_size.max(1);
                        let reserve = head.cache.num_tokens / bs;
                        head.get_num_blocks().saturating_sub(reserve)
                    } else {
                        head.get_num_blocks()
                    };
                    Some(self._can_allocate_with_state(need))
                } else {
                    None
                };
                let head_blocked = head_alloc_status == Some(AllocStatus::Later);
                if head_blocked {
                    for (idx, seq_ptr) in self.waiting.iter().enumerate().skip(1) {
                        let s = seq_ptr.borrow();
                        if s.schedule.status != SequenceStatus::Waiting
                            || !s.schedule.schedulable
                        {
                            continue;
                        }
                        if !s.cache.block_table.is_empty()
                            && s.schedule.chunked_rest_len > 0
                        {
                            selected_idx = idx;
                            break;
                        }
                        if s.cache.block_table.is_empty()
                            && !s.schedule.branch_id.starts_with('_')
                            && s.get_len() as i32 <= self.prompt_limit
                            && self._can_allocate_with_state(s.get_num_blocks())
                                == AllocStatus::Ok
                        {
                            selected_idx = idx;
                            break;
                        }
                    }
                } else if !head.schedule.branch_id.starts_with('_') {
                    precomputed_alloc = head_alloc_status;
                }
            }
            let seq_ptr = self.waiting[selected_idx].clone();

            // pre-killed / timed-out seqs don't run prefill; ignored with finish_reason.
            let status = seq_ptr.borrow().schedule.status;
            if status == SequenceStatus::FinishedAborted
                || status == SequenceStatus::FinishedVeFailed
                || status == SequenceStatus::FinishedSoFailed
                || status == SequenceStatus::FinishedQueueTimeout
            {
                ignored_seqs.push(seq_ptr.clone());
                self.waiting.remove(selected_idx);
                continue;
            }
            if !seq_ptr.borrow().schedule.schedulable {
                break;
            }

            let total_inflight_tokens = seq_ptr.borrow().schedule.total_inflight_tokens as i32;
            let num_prompt_tokens = seq_ptr.borrow().get_len() as i32
                - seq_ptr.borrow().cache.num_tokens as i32
                - total_inflight_tokens;
            let mut prefix_caching_hit = false;

            if seq_ptr.borrow().cache.block_table.is_empty() {
                prefix_caching_hit = true;
                let seqlen = seq_ptr.borrow().get_len() as i32;
                if seqlen > self.prompt_limit {
                    eprintln!(
                        "Input prompt ({} tokens, request_id {}) is too long and exceeds limit of {}",
                        seqlen,
                        seq_ptr.borrow().request.request_id,
                        self.prompt_limit
                    );
                    seq_ptr.borrow_mut().schedule.status = SequenceStatus::FinishedIgnored;
                    ignored_seqs.push(seq_ptr.clone());
                    self.waiting.remove(selected_idx);
                    continue;
                }
                let can_allocate = precomputed_alloc
                    .unwrap_or_else(|| self._can_allocate_with_state(seq_ptr.borrow().get_num_blocks()));
                if can_allocate == AllocStatus::Later {
                    break;
                } else if can_allocate == AllocStatus::Never {
                    eprintln!("Input prompt ({} tokens) is too long and exceeds the capacity of block_manager", num_prompt_tokens);
                    seq_ptr.borrow_mut().schedule.status = SequenceStatus::FinishedIgnored;
                    ignored_seqs.push(seq_ptr.clone());
                    self.waiting.remove(selected_idx);
                    continue;
                }
            } else if seq_ptr.borrow().schedule.branch_id.starts_with('_') {
                prefix_caching_hit = true;

                let seqlen = seq_ptr.borrow().get_len() as i32;
                if seqlen > self.prompt_limit {
                    let mut seq = seq_ptr.borrow_mut();
                    eprintln!(
                        "Forked prompt ({} tokens, branch {}, request_id {}) is too long and exceeds limit of {}",
                        seqlen,
                        seq.schedule.branch_id,
                        seq.request.request_id,
                        self.prompt_limit
                    );
                    let branch = seq.schedule.branch_id.clone();
                    seq.schedule.branch_id = branch[1..].to_string();
                    seq.schedule.status = SequenceStatus::FinishedIgnored;
                    self.free_seq_nolock(&mut seq); // release fork-pinned parent block/state
                    drop(seq);
                    ignored_seqs.push(seq_ptr.clone());
                    self.waiting.remove(selected_idx);
                    continue;
                }

                let num_reserve_blocks;
                let to_allocate_blocks;
                let num_tokens;
                let block_size;
                let old_block_table_len;
                {
                    let seq = seq_ptr.borrow();
                    block_size = seq.cache.block_size.max(1);
                    num_reserve_blocks = seq.cache.num_tokens / block_size;
                    assert!(
                        num_reserve_blocks <= seq.cache.block_table.len(),
                        "num_reserve_blocks <= block_table.size()"
                    );
                    to_allocate_blocks = seq.get_num_blocks().saturating_sub(num_reserve_blocks);
                    num_tokens = seq.cache.num_tokens;
                    old_block_table_len = seq.cache.block_table.len();
                }

                let can_allocate = self._can_allocate_with_state(to_allocate_blocks);
                assert!(can_allocate != AllocStatus::Never, "can_allocate != NEVER");
                if can_allocate == AllocStatus::Later {
                    break;
                }

                let mut seq = seq_ptr.borrow_mut();
                let branch = seq.schedule.branch_id.clone();
                seq.schedule.branch_id = branch[1..].to_string();

                self._clone_state(&mut seq);
                let new_blocks = self
                    .block_manager
                    .lock()
                    .unwrap()
                    .allocate_nolock(to_allocate_blocks);
                let tail = num_tokens % block_size != 0;
                if tail {
                    // has tail, needs copy
                    self.clone_blocks
                        .push(seq.cache.block_table[num_reserve_blocks] as i32);
                    self.clone_blocks
                        .push(new_blocks.first().copied().unwrap_or(0) as i32);
                }
                let start = num_reserve_blocks + if tail { 1 } else { 0 };
                for i in start..old_block_table_len {
                    self.clone_blocks.push(seq.cache.block_table[i] as i32);
                    self.clone_blocks.push(0);
                }
                seq.cache.block_table.truncate(num_reserve_blocks);
                seq.cache.block_table.extend(new_blocks);
                drop(seq);
            }

            if num_curr_seqs + scheduled_chunked_seqs + 1 > self.max_num_prompts {
                break;
            }

            let seq_len = seq_ptr.borrow().get_len() as i32;
            if prefill_sum_seqlen_k_remain < seq_len {
                eprintln!(
                    "prefill_sum_seqlen_k will exceed limit ({})",
                    self.prefill_max_sum_seqlen_k
                );
                break;
            } else {
                prefill_sum_seqlen_k_remain -= seq_len;
            }

            if !prefix_caching_hit {
                let seq = seq_ptr.borrow();
                // cache block size assumed > nextn num.
                let effective_cached_tokens = seq.cache.num_tokens as i32 + total_inflight_tokens;
                assert!(
                    effective_cached_tokens == 0 || effective_cached_tokens >= self.lookahead_tokens,
                    "Insufficient cached tokens for lookahead: effective_cached_tokens={} lookahead={}",
                    effective_cached_tokens,
                    self.lookahead_tokens
                );
            }

            let seq_workload = num_prompt_tokens; // initial workload; used to detect chunked
            let mut new_workload = seq_workload; // after constraints
            let mut seqlen_q = seq_workload;

            assert!(
                seq_workload >= self.lookahead_tokens,
                "Expected seq_workload>=lookahead_tokens, seq_workload={}",
                seq_workload
            );

            // truncate only if this prompt would exceed base length; consider cp pad.
            // When active decode sequences are running under chunked prefill, cap
            // per-step prefill token budget so peer decode streams do not stall.
            let cp_align = self.cp_align.max(1);
            // Reserve one token in the step budget for every active decoder
            // when mixed prefill+decode is on. Without this, a chunked prefill
            // sized to the full max_num_batched_tokens leaves zero room for
            // the piggybacked decode rows and active sessions starve until
            // the whole prompt finishes (at 1M this is tens of seconds per
            // prompt). The optional decode_interleave_chunk_tokens cap still
            // bounds the prefill portion; the reserve only applies to the
            // shared step budget, never reducing the cap itself.
            let decode_reserve = if self.reserve_decode_in_prefill
                && self.mixed_prefill_decode
                && self.chunked_prefill
                && self.engine_type == EngineType::Normal
                && !self.running.is_empty()
            {
                self.running.len() as i32
            } else {
                0
            };
            let min_prefill_budget = self.block_size.max(self.lookahead_tokens.max(1)).max(cp_align);
            let base_budget = if decode_reserve > 0 {
                let budget = self.max_num_batched_tokens.saturating_sub(decode_reserve);
                if budget >= min_prefill_budget {
                    budget
                } else {
                    self.max_num_batched_tokens
                }
            } else {
                self.max_num_batched_tokens
            };
            let max_num_batched_tokens = if self.chunked_prefill
                && !self.running.is_empty()
                && self.decode_interleave_chunk_tokens > 0
                && self.decode_interleave_chunk_tokens < self.max_num_batched_tokens
            {
                self.decode_interleave_chunk_tokens
                    .max(self.lookahead_tokens.max(1))
                    .max(cp_align)
                    .min(base_budget)
            } else {
                base_budget
            };
            if seq_workload > (max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align {
                new_workload = seq_workload
                    .min((max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align);
                seqlen_q = new_workload;
                assert!(
                    seqlen_q < seq_workload,
                    "is_chunked must be true: seqlen_q={} seq_workload={}",
                    seqlen_q,
                    seq_workload
                );
            }

            let (start_offset, checkpoint) = {
                let mut seq = seq_ptr.borrow_mut();
                let start_offset = seq.cache.num_tokens + total_inflight_tokens as usize;
                while let Some(&front) = seq.schedule.chunk_checkpoints.front() {
                    if front <= start_offset {
                        seq.schedule.chunk_checkpoints.pop_front();
                    } else {
                        break;
                    }
                }
                let checkpoint = seq.schedule.chunk_checkpoints.front().copied().unwrap_or(0);
                (start_offset, checkpoint)
            };

            // Avoid splitting a checkpoint-bounded prompt into a tiny orphan
            // sliver right before its prefix-cache checkpoint when the current
            // batch already has work scheduled (e.g., 947 + 88 + 35 -> 3 passes
            // instead of 2). Defer it to the next step so it hits its checkpoint
            // cleanly in one pass.
            let raw_remaining =
                (max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align;
            if !scheduled.is_empty()
                && checkpoint > start_offset
                && checkpoint < start_offset + seq_workload as usize
            {
                let ckpt_len = (checkpoint - start_offset) as i32;
                if ckpt_len > raw_remaining
                    && ckpt_len <= max_num_batched_tokens
                    && (ckpt_len - raw_remaining) < 256
                {
                    break;
                }
            }

            let mut hit_checkpoint = false;
            if (start_offset as i32 + seqlen_q >= checkpoint as i32)
                && (checkpoint as i32 > start_offset as i32)
            {
                let ckpt_len = checkpoint as i32 - start_offset as i32;
                if ckpt_len >= self.lookahead_tokens.max(1) {
                    seqlen_q = ckpt_len;
                    hit_checkpoint = seqlen_q < seq_workload;
                }
                seq_ptr.borrow_mut().schedule.chunk_checkpoints.pop_front();
            }

            // multimodal chunk position adjustment
            let token_ids = seq_ptr.borrow().get_token_ids().clone();
            let new_seqlen_q = self._adjust_chunk_size(
                seqlen_q as usize,
                start_offset,
                &token_ids,
                scheduled.is_empty(),
            );
            if num_batched_tokens
                + (new_seqlen_q as i32 + cp_align - 1) / cp_align * cp_align
                > max_num_batched_tokens
            {
                seqlen_q =
                    self._adjust_chunk_size(seqlen_q as usize, start_offset, &token_ids, false)
                        as i32;
            } else {
                seqlen_q = new_seqlen_q as i32;
            }

            if seqlen_q == 0 {
                assert!(
                    !scheduled.is_empty(),
                    "queueing but cannot schedule (post_adjust) len={} cached={} seq_workload={} new_workload={} num_batched_tokens={} max={} cp_align={} branch={}",
                    seq_ptr.borrow().get_len(),
                    start_offset,
                    seq_workload,
                    new_workload,
                    num_batched_tokens,
                    max_num_batched_tokens,
                    cp_align,
                    seq_ptr.borrow().schedule.branch_id
                );
                break;
            }

            let is_chunked = seqlen_q < seq_workload;
            if is_chunked && !self.chunked_prefill {
                break;
            }
            // hard constraints above; only verify min seqlen_q; else don't schedule.
            if seqlen_q < self.lookahead_tokens.max(1) {
                break;
            }

            // commit side effects
            num_batched_tokens += (seqlen_q + cp_align - 1) / cp_align * cp_align;

            assert!(
                seq_ptr.borrow().schedule.status == SequenceStatus::Waiting,
                "status {:?}",
                seq_ptr.borrow().schedule.status
            );
            if seq_ptr.borrow().cache.block_table.is_empty() {
                let mut s = seq_ptr.borrow_mut();
                acquire.allocate_seq(&mut s);
            }

            if !is_chunked {
                num_curr_seqs += 1;
                seq_ptr.borrow_mut().schedule.status = SequenceStatus::Running;
                let mut s = seq_ptr.borrow_mut();
                self.allocate_mtp_info_slot(&mut s);
            } else {
                scheduled_chunked_seqs += 1;
            }

            scheduled.push(seq_ptr.clone());
            assert!(
                seqlen_q + seq_ptr.borrow().cache.num_tokens as i32 + total_inflight_tokens
                    <= seq_ptr.borrow().get_len() as i32,
                "Prefill exceeds input length: seqlen_q={} num_tokens={} total_inflight_tokens={} len={}",
                seqlen_q,
                seq_ptr.borrow().cache.num_tokens,
                total_inflight_tokens,
                seq_ptr.borrow().get_len()
            );
            seqlens_q.push(seqlen_q);

            if is_chunked {
                let mut seq = seq_ptr.borrow_mut();
                let current_prefill_len =
                    seqlen_q + seq.cache.num_tokens as i32 + total_inflight_tokens;
                let total = seq.get_len() as i32;
                seq.schedule.chunked_rest_len = (total - current_prefill_len).max(0) as usize;
                self.tokens_chunked_prefill_remaining += total;
            } else {
                seq_ptr.borrow_mut().schedule.chunked_rest_len = 0;
            }

            self.waiting.remove(selected_idx);
            let rid = seq_ptr.borrow().request.request_id.clone();
            // Any scheduled chunk counts as progress: the request is no longer
            // subject to queue timeout, only to normal generation/preemption.
            self.wait_enqueued_ms.remove(&rid);
            if !is_chunked {
                self.wait_ages.remove(&rid);
                self.wait_arrival_order.remove(&rid);
            }

            // Only break out of the prefill batching loop on a chunked sequence
            // when the step's token budget is exhausted (or chunking was caused
            // by budget saturation rather than an early prefix-cache checkpoint).
            // Otherwise, continue packing waiting sequences into the same
            // forward pass so concurrent chat/prefix-cache requests do not
            // serialize 1-by-1 at turn/periodic checkpoints.
            let remaining_budget =
                (max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align;
            if is_chunked
                && self.engine_type == EngineType::Normal
                && (!hit_checkpoint || remaining_budget < self.lookahead_tokens.max(1))
            {
                break;
            }
        }

        if self.agentic_config.policy == WaitingQueuePolicy::LongestPrefixMatch {
            for waiting_seq in &self.waiting {
                let s = waiting_seq.borrow();
                if s.schedule.schedulable
                    && !s.is_finished()
                    && s.cache.num_tokens == 0
                    && s.schedule.total_inflight_tokens == 0
                {
                    let age = self
                        .wait_ages
                        .entry(s.request.request_id.clone())
                        .or_insert(0);
                    *age = age.saturating_add(1);
                }
            }
        }

        let any_chunked = scheduled
            .iter()
            .any(|s| s.borrow().schedule.chunked_rest_len > 0);
        let more_waiting = !self.waiting.is_empty();
        if any_chunked || (!scheduled.is_empty() && (!self.running.is_empty() || more_waiting)) {
            self.last_step_was_chunked_prefill = true;
            self.decode_steps_since_chunked_prefill = 0;
        } else if !scheduled.is_empty() {
            self.last_step_was_chunked_prefill = false;
        }

        // Mixed prefill+decode batching (opt-in): append one decode token
        // per running sequence to this prefill chunk step so active decoders
        // keep progressing inside chunk forwards instead of only in
        // interleaved decode-only steps. Only running seqs whose block table
        // already covers their current length are included (no allocation
        // here), within the token budget, and never when a scheduled prompt
        // sequence needs prompt logprobs.
        if self.mixed_prefill_decode
            && self.engine_type == EngineType::Normal
            && self.chunked_prefill
            && !scheduled.is_empty()
            && !self.running.is_empty()
        {
            let prompt_logprobs_needed = scheduled
                .iter()
                .any(|s| s.borrow().generation.params.prompt_logprobs);
            if !prompt_logprobs_needed {
                let running_now: Vec<SequencePtr> = self.running.clone();
                for seq_ptr in running_now {
                    if num_batched_tokens + 1 > self.max_num_batched_tokens {
                        break;
                    }
                    let eligible = {
                        let seq = seq_ptr.borrow();
                        let next_pos =
                            (seq.cache.num_tokens + seq.schedule.total_inflight_tokens + 1) as i32;
                        seq.schedule.status == SequenceStatus::Running
                            && !seq.is_finished()
                            && next_pos <= self.runtime_max_model_len
                    };
                    if !eligible {
                        continue;
                    }
                    // `_append_slot` may need one fresh block at a boundary;
                    // include the sequence only if one is free (mirrors the
                    // decode path's allocation pre-check, without preemption).
                    let needs_block = {
                        let seq = seq_ptr.borrow();
                        seq.cache.block_table.len() < seq.get_num_blocks()
                    };
                    if needs_block
                        && !self
                            .block_manager
                            .lock()
                            .unwrap()
                            .can_allocate_single_nolock()
                    {
                        continue;
                    }
                    self._append_slot(&seq_ptr);
                    scheduled.push(seq_ptr);
                    seqlens_q.push(1);
                    num_batched_tokens += 1;
                }
            }
        }

        if self.engine_type != EngineType::Normal
            || !scheduled.is_empty()
            || !ignored_seqs.is_empty()
        {
            return Some(self._make_outputs(
                scheduled,
                true,
                num_batched_tokens,
                vec![],
                ignored_seqs,
                seqlens_q,
                0,
            ));
        }

        // NORMAL + nothing scheduled; `_schedule` decides decode.
        None
    }

    /// decode/completion scheduling. Move `prompted` into `running`, then LCFS
    /// pick; preempt shortest-output seq when blocks insufficient. Holds `BlockManagerMutexAcquire`.
    pub fn _schedule_decode(&mut self, acquire: &BlockManagerMutexAcquire) -> SchedulerOutputs {
        let _ = acquire; // lock proof; uses *_nolock internally

        let mut finished_seqs = self.free_finished_seqs();

        // finished seqs in `waiting` only scheduler can pop; decode fallback;
        // scan whole queue (abort can hit middle).
        let mut ignored_seqs: Vec<SequencePtr> = Vec::new();
        let mut i = 0;
        while i < self.waiting.len() {
            if self.waiting[i].borrow().is_finished() {
                ignored_seqs.push(self.waiting.remove(i).unwrap());
            } else {
                i += 1;
            }
        }

        let max_seqs = self.max_num_seqs.max(0) as usize;

        // `prompted` head -> `running` (or `finished`); forked seqs clone
        // state + last (possibly half-written) block.
        while !self.prompted.is_empty() && self.running.len() < max_seqs {
            let (seq_ptr, forked) = self.prompted.front().unwrap().clone();

            if seq_ptr.borrow().schedule.status == SequenceStatus::FinishedAborted {
                // aborted before CE
                finished_seqs.push(seq_ptr.clone());
                self.prompted.pop_front();
                continue;
            }

            if forked {
                let state_can = self
                    .state_manager
                    .as_ref()
                    .map_or(true, |sm| sm.lock().unwrap().can_allocate_single_nolock());
                let block_can = self
                    .block_manager
                    .lock()
                    .unwrap()
                    .can_allocate_single_nolock();
                if !state_can || !block_can {
                    break;
                }
                let mut seq = seq_ptr.borrow_mut();
                self._clone_state(&mut seq);
                let new_block = self.block_manager.lock().unwrap().allocate_single_nolock();
                let block_size = seq.cache.block_size.max(1);
                let num_blocks = (seq.cache.num_tokens + block_size - 1) / block_size;
                assert!(
                    num_blocks <= seq.cache.block_table.len(),
                    "num_blocks <= block_table.size()"
                );
                assert!(num_blocks >= 1, "num_blocks >= 1");
                self.clone_blocks
                    .push(seq.cache.block_table[num_blocks - 1] as i32);
                self.clone_blocks.push(new_block as i32);
                let old_len = seq.cache.block_table.len();
                for j in num_blocks..old_len {
                    self.clone_blocks.push(seq.cache.block_table[j] as i32);
                    self.clone_blocks.push(0);
                }
                seq.cache.block_table[num_blocks - 1] = new_block;
                seq.cache.block_table.truncate(num_blocks);
                drop(seq);
            }

            // admit
            if seq_ptr.borrow().schedule.status == SequenceStatus::Waiting {
                seq_ptr.borrow_mut().schedule.status = SequenceStatus::Running;
                let mut s = seq_ptr.borrow_mut();
                self.allocate_mtp_info_slot(&mut s);
                self.running.push(seq_ptr.clone());
            } else {
                assert!(
                    seq_ptr.borrow().is_finished(),
                    "prompted seq status {:?}, should not happen",
                    seq_ptr.borrow().schedule.status
                );
                finished_seqs.push(seq_ptr.clone());
            }
            self.prompted.pop_front();
        }

        // LCFS: running sorted output_len desc; pick from tail.
        self.running.sort_by(|a, b| {
            b.borrow()
                .get_output_len()
                .cmp(&a.borrow().get_output_len())
        });
        let mut scheduled: Vec<SequencePtr> = Vec::with_capacity(max_seqs);
        let mut l = 0usize;
        let mut r = self.running.len();
        while l < r && scheduled.len() < max_seqs {
            let seq_ptr = self.running[r - 1].clone();
            while !self
                .block_manager
                .lock()
                .unwrap()
                .can_allocate_single_nolock()
                && r - l > 1
            {
                let victim = self.running[l].clone();
                self._preempt(&victim, &mut ignored_seqs);
                l += 1;
            }
            if self
                .block_manager
                .lock()
                .unwrap()
                .can_allocate_single_nolock()
            {
                self._append_slot(&seq_ptr);
                scheduled.push(seq_ptr);
            } else {
                self._preempt(&seq_ptr, &mut ignored_seqs);
            }
            r -= 1;
        }
        assert!(
            l == r,
            "decode running queue not drained, scheduled={}, remaining={}",
            scheduled.len(),
            r - l
        );
        self.running.clear();

        scheduled.sort_by(|a, b| b.borrow().get_len().cmp(&a.borrow().get_len()));

        let scheduled_seqs_snapshot: Vec<Sequence> =
            scheduled.iter().map(|s| s.borrow().clone()).collect();
        let mut seqlens_q: Vec<i32> = Vec::new();
        let prev_step_is_decode = self.engine_type == EngineType::Completion || self.decode_step > 0;
        let dp_size = self.dp_size;
        self.mtp_varlen.schedule_with_dp(
            &scheduled_seqs_snapshot,
            prev_step_is_decode,
            &mut seqlens_q,
            |values, _op| {
                let _ = dp_size;
                let _ = values;
            },
            |values| {
                let _ = dp_size;
                values
            },
        );

        let num_batched_tokens = seqlens_q.iter().sum();
        self._make_outputs(
            scheduled,
            false,
            num_batched_tokens,
            finished_seqs,
            ignored_seqs,
            seqlens_q,
            0,
        )
    }

    /// Update time model from measured decode step (forward/sampler).
    /// Replace the measured MTP decode curve with a ServeCast prediction when
    /// fit quality is below the selected threshold.
    pub fn set_servecast_decode_curve(&mut self, curve: Vec<(i32, f32)>, fit_mape: f64) -> bool {
        self.mtp_varlen.set_predicted_curve(curve, fit_mape)
    }

    /// Restore the last measured MTP decode curve after prediction drift.
    pub fn revert_servecast_decode_curve(&mut self) {
        self.mtp_varlen.revert_to_measured();
    }

    /// Build a bounded ServeCast batch snapshot from the current scheduler
    /// queues, separating active decode sequences from waiting prefill chunks.
    pub fn servecast_batch_snapshot(&self) -> crate::engine::servecast::BatchComposition {
        use crate::engine::servecast::{BatchComposition, DecodeRequest, PrefillChunk};
        const MAX_REQUESTS: usize = 4096;
        if !self.running.is_empty() && (self.decode_step > 0 || self.waiting.is_empty()) {
            let decode_requests = self
                .running
                .iter()
                .take(MAX_REQUESTS)
                .map(|seq| {
                    let seq = seq.borrow();
                    let context_tokens = if seq.cache.num_tokens > 0 {
                        seq.cache.num_tokens as u64
                    } else {
                        seq.get_len().max(1) as u64
                    };
                    DecodeRequest {
                        context_tokens,
                        count: 1,
                    }
                })
                .collect();
            BatchComposition {
                prefill_chunks: Vec::new(),
                decode_requests,
                mixed_batch: None,
            }
        } else {
            let limit = (self.max_num_seqs.max(0) as usize).min(MAX_REQUESTS);
            let prefill_chunks = self
                .waiting
                .iter()
                .filter(|seq| seq.borrow().schedule.schedulable)
                .take(limit)
                .map(|seq| {
                    let seq = seq.borrow();
                    let total = seq.get_len() as u64;
                    let cached = (seq.cache.num_tokens as u64).min(total);
                    PrefillChunk {
                        cached_tokens: cached,
                        chunk_tokens: total.saturating_sub(cached).max(1),
                    }
                })
                .collect();
            BatchComposition {
                prefill_chunks,
                decode_requests: Vec::new(),
                mixed_batch: None,
            }
        }
    }

    pub fn update_mtp_runtime(
        &mut self,
        num_seqs: i32,
        graph_size: i32,
        forward_ms: f64,
        sampler_ms: f64,
    ) {
        self.mtp_varlen
            .update_runtime(num_seqs, graph_size, forward_ms, sampler_ms);
    }

    /// `schedule`. Returns `(seq_metadata_list, scheduler_outputs)`.
    pub fn schedule(&mut self) -> (Vec<SequenceMetadata>, SchedulerOutputs) {
        let mut scheduler_outputs = self._schedule();

        assert!(
            scheduler_outputs.num_batched_tokens <= self.max_num_batched_tokens,
            "num_batched_tokens exceeds max_num_batched_tokens, max={} got={}",
            self.max_num_batched_tokens,
            scheduler_outputs.num_batched_tokens
        );

        self.schedule_counter += 1;
        let prompt_run = scheduler_outputs.prompt_run;
        let seqlens_q = scheduler_outputs.seqlens_q.clone();
        let scheduled_seqs = scheduler_outputs.scheduled_seqs.clone();

        if prompt_run {
            self.decode_step = 0;
        } else {
            self.running = scheduler_outputs.scheduled_seqs.clone();
            self.decode_step += 1;
            if self.last_step_was_chunked_prefill && !self.running.is_empty() {
                self.decode_steps_since_chunked_prefill =
                    self.decode_steps_since_chunked_prefill.saturating_add(1);
                if self.decode_steps_since_chunked_prefill
                    >= self.agentic_config.decode_priority_interleave_steps
                    && self.tokens_chunked_prefill_remaining == 0
                    && !self
                        .waiting
                        .iter()
                        .any(|s| s.borrow().schedule.chunked_rest_len > 0)
                {
                    self.last_step_was_chunked_prefill = false;
                }
            }
            if self.nextn > 0 {
                assert!(
                    self.get_num_used_mtp_info_slots() == self.running.len() as i64,
                    "MTP info slots used={} must match running={}",
                    self.get_num_used_mtp_info_slots(),
                    self.running.len()
                );
            }
        }

        let mut seq_metadata_list = Vec::with_capacity(scheduled_seqs.len());
        let max_seqlen_q = (self.nextn + 1).max(0) as usize;
        let mut attn_flops: i64 = 0;
        let mut total_flops: i64 = 0;

        for (i, p_seq) in scheduled_seqs.iter().enumerate() {
            let mut seq = p_seq.borrow_mut();
            seq.mtp.schedule_cnt += 1;
            let golden_token = seq
                .mtp
                .next_golden_tokens(seq.get_output_len(), self.nextn.max(0) as usize);
            let seqlen_q = seqlens_q[i] as usize;
            let seqlen_k =
                (seq.cache.num_tokens + seq.schedule.total_inflight_tokens + seqlen_q) as i32;
            // open upper bound on this step's positions; prefill ends at seqlen_k;
            // decode seqlen_q padded to max_seqlen_q on GPU + DFlash nextn.
            let position_end = if prompt_run {
                seqlen_k
            } else {
                seqlen_k - seqlen_q as i32 + max_seqlen_q as i32 + self.nextn
            };
            assert!(
                position_end <= self.runtime_max_model_len,
                "position_end={} exceeds runtime_max_model_len={}: request_id={} branch={} len={} num_tokens={} inflight={} seqlen_q={} prompt_run={}",
                position_end,
                self.runtime_max_model_len,
                seq.request.request_id,
                seq.schedule.branch_id,
                seq.get_len(),
                seq.cache.num_tokens,
                seq.schedule.total_inflight_tokens,
                seqlen_q,
                prompt_run
            );

            let is_prompt = prompt_run && seq.get_output_len() == 0;
            let seq_data = seq.input.tokens.clone();
            let seq_len_for_chunk = seq_data.get_len() as i32;
            let is_last_prompt_chunk = is_prompt && seqlen_k >= seq_len_for_chunk;

            let mut last_output_token = seq.mtp.last_output_token;
            if is_prompt && !is_last_prompt_chunk {
                last_output_token = -1; // non-final prefill chunk; sampler skips SO update
            }

            let mtp_info_read_slot = seq.mtp.take_draft_info_slot();
            let metadata = SequenceMetadata {
                request_id: seq.request.request_id.clone(),
                seq_id: seq.request.seq_id,
                is_placeholder: false,
                seq_data,
                compressed_seq_data: SequenceData::default(),
                prompt_tokens: if is_prompt {
                    Some(seq.get_token_ids().clone())
                } else {
                    None
                },
                block_table: seq.cache.block_table.clone(),
                multi_modal_data: seq.input.multi_modal_data.clone(),
                sampling_params: seq.generation.params.clone(),
                sampling: seq.generation.sampling,
                is_prompt,
                seqlen_q,
                seqlen_k: seqlen_k as usize,
                golden_token,
                swa_valid_start: 0,
                state_id: seq.cache.state_id,
                last_output_token,
                mtp_info_read_slot,
                mtp_info_write_slot: seq.mtp.info_slot,
                mtp_accepted_tokens: seq.mtp.accepted_tokens.clone(),
                mtp_draft_tokens: seq.mtp.draft_tokens.clone(),
                so_status: seq.structured_output.status,
                so_matcher: seq.structured_output.matcher.clone(),
                prompt_logprobs: seq.generation.prompt_logprobs.clone(),
            };

            scheduler_outputs.sum_seqlen_qxk += seqlen_q as i64 * seqlen_k as i64;
            scheduler_outputs.max_seqlen_k = scheduler_outputs.max_seqlen_k.max(seqlen_k);

            if self.log_stats {
                let full_len = seq.input.tokens.get_len() as i64;
                let (attn, total) = self.flops_estimator.calc_flops(
                    seqlen_q as i64,
                    seqlen_k as i64,
                    is_prompt,
                    full_len,
                    0,
                );
                attn_flops += attn;
                total_flops += total;
            }

            if scheduler_outputs.min_seqlen_k == 0 || scheduler_outputs.min_seqlen_k > seqlen_k {
                scheduler_outputs.min_seqlen_k = seqlen_k;
            }

            seq_metadata_list.push(metadata);
            seq.schedule
                .start_inflight_step(if prompt_run { seqlen_q } else { max_seqlen_q });
        }

        scheduler_outputs.attn_tflops = attn_flops as f64 / 1e12;
        scheduler_outputs.total_tflops = total_flops as f64 / 1e12;
        self.last_step_num_batched_tokens = scheduler_outputs.num_batched_tokens;
        self.last_step_cached_tokens = scheduler_outputs.num_cached_tokens_gpu;
        if prompt_run && scheduler_outputs.num_batched_tokens > 0 {
            self.total_prefill_tokens += scheduler_outputs.num_batched_tokens as i64;
        }

        if self.engine_type != EngineType::Completion
            && scheduler_outputs.prompt_run
            && !scheduler_outputs.is_empty()
        {
            scheduler_outputs.prefill_inflight_step_id = self.schedule_counter;
            self.prefill_inflight_step_id = self.schedule_counter;
            self.prefill_inflight = scheduler_outputs.scheduled_seqs.clone();
        }

        (seq_metadata_list, scheduler_outputs)
    }

    // ---------- freeing ----------

    pub fn free_seq_nolock(&mut self, seq: &mut Sequence) {
        self.release_mtp_info_slot(seq);
        if seq.cache.state_id != -1 {
            if let Some(state_manager) = &self.state_manager {
                state_manager
                    .lock()
                    .unwrap()
                    .free_blocks_nolock(&[seq.cache.state_id as usize]);
            }
            seq.cache.state_id = -1;
        }
        self.block_manager
            .lock()
            .unwrap()
            .free_blocks_nolock(&seq.cache.block_table);
        seq.cache.block_table.clear();
    }

    pub fn free_seq(&mut self, seq: &mut Sequence) {
        let acquire =
            BlockManagerMutexAcquire::new(self.block_manager.clone(), self.state_manager.clone());
        let _ = &acquire;
        self.free_seq_nolock(seq);
    }

    /// `free_finished_seqs`: remove finished from `running`, release MTP slots.
    pub fn free_finished_seqs(&mut self) -> Vec<SequencePtr> {
        let mut result = Vec::new();
        let mut kept = Vec::new();
        let old = std::mem::take(&mut self.running);
        for seq in old {
            if seq.borrow().is_finished() {
                self.release_mtp_info_slot(&mut seq.borrow_mut());
                result.push(seq);
            } else {
                kept.push(seq);
            }
        }
        self.running = kept;
        result
    }

    /// only called in `_schedule`.
    pub fn _preempt(&mut self, seq: &SequencePtr, ignored_seqs: &mut Vec<SequencePtr>) {
        assert!(
            seq.borrow().schedule.status == SequenceStatus::Running,
            "status {:?}",
            seq.borrow().schedule.status
        );
        // COMPLETION + !stop_preempted_request blocked in constructor.
        // SO requests can't recompute preemption; stop directly.
        let so_blocks_recompute = seq.borrow().structured_output.status != 0;
        let rid = seq.borrow().request.request_id.clone();
        let preemption_count = {
            let count = self.preemption_counts.entry(rid.clone()).or_insert(0);
            *count = count.saturating_add(1);
            *count
        };
        let over_preemption_limit = self.max_preemptions_per_request > 0
            && preemption_count > self.max_preemptions_per_request;
        if self.stop_preempted_request || so_blocks_recompute || over_preemption_limit {
            if over_preemption_limit && !self.stop_preempted_request && !so_blocks_recompute {
                eprintln!(
                    "Request {rid} is preempted {preemption_count} times (limit {}); failing cleanly with insufficient_system_resource.",
                    self.max_preemptions_per_request
                );
            } else if so_blocks_recompute && !self.stop_preempted_request {
                eprintln!(
                    "Request {rid} is preempted and stops: structured output (so_status {}) can not be recomputed.",
                    seq.borrow().structured_output.status
                );
            } else {
                eprintln!("Request {rid} is preempted and stops.");
            }
            seq.borrow_mut().schedule.status = SequenceStatus::FinishedPreempted;
            let mut s = seq.borrow_mut();
            self.free_seq_nolock(&mut s);
            ignored_seqs.push(seq.clone());
            self.preemption_counts.remove(&rid);
            self.wait_enqueued_ms.remove(&rid);
        } else {
            eprintln!(
                "Request {rid} is preempted ({preemption_count}/{}) and will be recomputed.",
                self.max_preemptions_per_request
            );
            // reset rolling state; see Sequence::reset_for_recompute.
            seq.borrow_mut().reset_for_recompute();
            self.waiting.push_front(seq.clone());
            seq.borrow_mut().schedule.status = SequenceStatus::Waiting;
            let mut s = seq.borrow_mut();
            self.free_seq_nolock(&mut s);
        }
        self.num_preempted += 1;
    }

    // ---------- MTP info slots ----------

    pub fn allocate_mtp_info_slot(&mut self, seq: &mut Sequence) {
        if self.nextn == 0 || self.engine_type == EngineType::Prompt || seq.mtp.info_slot != 0 {
            return;
        }
        assert!(
            !self.free_mtp_info_slots.is_empty(),
            "No free MTP info slot for request {}",
            seq.request.request_id
        );
        seq.mtp.info_slot = self.free_mtp_info_slots.pop().unwrap();
        seq.mtp.has_draft_info = false;
    }

    pub fn release_mtp_info_slot(&mut self, seq: &mut Sequence) {
        if seq.mtp.info_slot == 0 {
            return;
        }
        assert!(seq.mtp.info_slot > 0, "info_slot > 0");
        assert!(
            seq.mtp.info_slot <= self.max_num_seqs.max(0) as usize,
            "info_slot <= max_num_seqs"
        );
        self.free_mtp_info_slots.push(seq.mtp.info_slot);
        seq.mtp.clear_info_slot();
    }

    pub fn get_num_used_mtp_info_slots(&self) -> i64 {
        self.max_num_seqs as i64 - self.free_mtp_info_slots.len() as i64
    }

    // ---------- slot append ----------

    /// only called in `_schedule`. Ensure `block_table` has exactly `get_num_blocks`.
    pub fn _append_slot(&mut self, seq_ptr: &SequencePtr) {
        let mut seq = seq_ptr.borrow_mut();
        let num_blocks = seq.get_num_blocks();
        let cur = seq.cache.block_table.len();
        if cur < num_blocks {
            let last_block = seq.cache.block_table.last().copied().unwrap_or(0);
            seq.cache.block_table.push(
                self.block_manager
                    .lock()
                    .unwrap()
                    .allocate_next_nolock(last_block),
            );
        } else if cur > num_blocks {
            let redundant: Vec<usize> = seq.cache.block_table[num_blocks..].to_vec();
            self.block_manager
                .lock()
                .unwrap()
                .free_blocks_nolock(&redundant);
            seq.cache.block_table.truncate(num_blocks);
        }
        assert!(
            seq.cache.block_table.len() == num_blocks,
            "len(block_table)={}, should be {}. seq_len={}",
            seq.cache.block_table.len(),
            num_blocks,
            seq.get_len()
        );
    }

    // ---------- stats ----------

    pub fn get_gpu_cache_usage(&self, num_gpu_blocks_to_use: i32) -> f32 {
        let bm = self.block_manager.lock().unwrap();
        let total_num_gpu_blocks = bm.num_blocks as i32;
        let num_free_gpu_blocks = bm.get_num_free_blocks() as i32;
        let num_used_gpu_blocks =
            total_num_gpu_blocks - num_free_gpu_blocks + num_gpu_blocks_to_use;
        1.0 * num_used_gpu_blocks as f32 / total_num_gpu_blocks as f32
    }

    pub fn get_sum_prompt_len_waiting(&self) -> (usize, i32) {
        let mut sum = 0i32;
        for seq in &self.waiting {
            sum += seq.borrow().get_prompt_len() as i32;
        }
        (self.waiting.len() + self.prompted.len(), sum)
    }

    pub fn get_num_preempted_seqs(&self) -> i64 {
        self.num_preempted
    }

    pub fn get_num_aborted_seqs(&self) -> i64 {
        self.num_aborted
    }

    // ---------- process_outputs ----------

    /// `process_outputs`. `accepted_token_ids: &[i32]` flat `[total_q]`; per req
    /// `seqlens_q[i]` slots, first `seqlens_q[i]-1` draft (-1 not accepted),
    /// last main unused. MTP=0/prefill => empty. `output_token_ids`: determined
    /// accepted but not yet forwarded. Returns
    /// `(first_token_latencies, pushed_tokens_before_finish)`.
    pub fn process_outputs(
        &mut self,
        scheduler_outputs: &mut SchedulerOutputs,
        accepted_token_ids: &[i32],
        output_token_ids: &[i32],
        so_status: Option<&[i32]>,
    ) -> (Vec<f64>, Vec<i32>) {
        if scheduler_outputs.prefill_inflight_step_id != 0
            && self.prefill_inflight_step_id == scheduler_outputs.prefill_inflight_step_id
        {
            self.prefill_inflight.clear();
            self.prefill_inflight_step_id = 0;
        }
        let prologue_done = false;
        let ts = get_timestamp_ms();
        let so_status_bool = so_status.is_some();

        let mut first_token_latencies: Vec<f64> = Vec::new();
        let mut pushed_tokens_before_finish: Vec<i32> = Vec::new();

        let has_accepted_tokens = !accepted_token_ids.is_empty();
        let mut flat_offset = 0usize;
        let num_output_tokens = output_token_ids.len();

        for i in 0..num_output_tokens {
            let seq_ptr = scheduler_outputs.scheduled_seqs[i].clone();
            let mut seq = seq_ptr.borrow_mut();

            seq.schedule.finish_inflight_step();

            // seq already aborted
            if seq.is_finished() {
                self.release_mtp_info_slot(&mut seq);
                pushed_tokens_before_finish.push(0);
                if scheduler_outputs.prompt_run
                    && !prologue_done
                    && !self
                        .running
                        .iter()
                        .any(|r| std::rc::Rc::ptr_eq(r, &seq_ptr))
                {
                    self.running.push(seq_ptr.clone());
                }
                if has_accepted_tokens {
                    flat_offset += scheduler_outputs.seqlens_q[i] as usize;
                }
                continue;
            }

            // Recomputed requests have no blocks; discard the preempted step without requeueing.
            if seq.schedule.status == SequenceStatus::Waiting && seq.cache.block_table.is_empty() {
                pushed_tokens_before_finish.push(0);
                if has_accepted_tokens {
                    flat_offset += scheduler_outputs.seqlens_q[i] as usize;
                }
                continue;
            }

            seq.cache
                .advance_optimistically(scheduler_outputs.seqlens_q[i] as usize);
            if so_status_bool {
                seq.structured_output.status = so_status.unwrap()[i];
            }

            // invariant after optimistic advance; in-flight preempted skipped.
            assert!(
                seq.cache.num_tokens
                    <= seq.input.tokens.get_len()
                        + seq
                            .get_nextn_len()
                            .max(scheduler_outputs.seqlens_q[i].saturating_sub(1) as usize),
                "num_tokens={} <= len+spec_len={}",
                seq.cache.num_tokens,
                seq.input.tokens.get_len()
                    + seq
                        .get_nextn_len()
                        .max(scheduler_outputs.seqlens_q[i].saturating_sub(1) as usize)
            );
            let prefill_finish_or_is_decode = seq.cache.num_tokens >= seq.input.tokens.get_len();
            assert!(
                scheduler_outputs.prompt_run || prefill_finish_or_is_decode,
                "decode advance must be >= len, got {} < {}",
                seq.cache.num_tokens,
                seq.input.tokens.get_len()
            );

            if prefill_finish_or_is_decode {
                if self.engine_type == EngineType::Normal {
                    // prefill_engine won't change status; transferred to complete_engine.
                    assert!(
                        seq.schedule.status == SequenceStatus::Running,
                        "seq.schedule.status should be RUNNING; got {:?}",
                        seq.schedule.status
                    );
                }
                if scheduler_outputs.prompt_run
                    && !prologue_done
                    && !self
                        .running
                        .iter()
                        .any(|r| std::rc::Rc::ptr_eq(r, &seq_ptr))
                {
                    self.running.push(seq_ptr.clone());
                }

                // verified draft tokens this step (flat layout).
                let mut accepted_token_ids_vec: Vec<i32> = Vec::new();
                if has_accepted_tokens {
                    let num_draft_i = scheduler_outputs.seqlens_q[i] - 1;
                    for j in 0..num_draft_i.max(0) {
                        let token_id = accepted_token_ids[flat_offset + j as usize];
                        if token_id != -1 {
                            accepted_token_ids_vec.push(token_id);
                        } else {
                            break;
                        }
                    }
                }
                seq.mtp.accepted_tokens = accepted_token_ids_vec.clone();

                let mut token_ids = accepted_token_ids_vec;
                seq.mtp.last_output_token = output_token_ids[i];
                token_ids.push(seq.mtp.last_output_token);

                let mut token_cnt = 0i32;
                // check death via ledger structured_output.status; sampler
                // returns None for no active SO; only ledger==-1 blocks.
                if seq.structured_output.status == -1 {
                    seq.schedule.status = SequenceStatus::FinishedSoFailed;
                    seq.append_token_id(0);
                    token_cnt += 1;
                } else {
                    for token_id in token_ids {
                        seq.append_token_id(token_id);
                        token_cnt += 1;
                        self._check_stop(&mut seq);
                        if seq.is_finished() {
                            break;
                        }
                    }
                }
                if seq.is_finished() {
                    self.release_mtp_info_slot(&mut seq);
                    self.wait_enqueued_ms.remove(&seq.request.request_id);
                    self.preemption_counts.remove(&seq.request.request_id);
                }
                pushed_tokens_before_finish.push(token_cnt);

                if !scheduler_outputs.prompt_run {
                    // reset cache.num_tokens to actual accepted count.
                    seq.cache.commit_processed_tokens(token_cnt as usize);
                }
                assert!(
                    seq.cache.num_tokens <= seq.input.tokens.get_len(),
                    "num_tokens <= len"
                );

                // first token latency; always prompt run emits first token.
                if seq.get_output_len() == 1 {
                    first_token_latencies.push(ts - seq.request.arrival_time);
                }
            } else {
                // incl chunked prefill unfinished; prompt logprobs in bincountmanager.
                pushed_tokens_before_finish.push(0);
                // only prompt-step chunked-prefill unfinished rerun reaches here.
                if !prologue_done {
                    assert!(
                        seq.schedule.status == SequenceStatus::Waiting,
                        "Incomplete prefill must be waiting, num_tokens={} len={}",
                        seq.cache.num_tokens,
                        seq.input.tokens.get_len(),
                    );
                    drop(seq);
                    // Fair round-robin: an incomplete chunked prefill goes to
                    // the back of the waiting queue so peer prompts receive
                    // prefill chunks in turn instead of one 1M prompt
                    // monopolising the engine until its final chunk.
                    self.waiting.push_back(seq_ptr.clone());
                } else {
                    drop(seq);
                }
            }

            if has_accepted_tokens {
                flat_offset += scheduler_outputs.seqlens_q[i] as usize;
            }
        }

        // Virtual sequences; no split seq, split microbatch still used.
        assert!(
            num_output_tokens == scheduler_outputs.scheduled_seqs.len(),
            "no seqlen_q=0 reqs and no split seqs, num_output_tokens={} scheduled={}",
            num_output_tokens,
            scheduler_outputs.scheduled_seqs.len()
        );

        (first_token_latencies, pushed_tokens_before_finish)
    }

    // ---------- stop ----------

    pub fn _check_stop(&self, seq: &mut Sequence) {
        let token_id = seq.get_last_token_id();

        if !seq.generation.stopping.ignore_eos
            && (seq.get_output_len() as i32) >= seq.generation.stopping.min_tokens
            && token_id == self.eos_token_id
        {
            seq.schedule.status = SequenceStatus::FinishedStopped;
            return;
        }

        if seq.input.tokens.get_len() as i32 >= self.max_model_len {
            seq.schedule.status = SequenceStatus::FinishedLengthCapped;
            return;
        }

        if seq.get_output_len() as i32 >= seq.generation.stopping.max_tokens {
            seq.schedule.status = SequenceStatus::FinishedLengthCapped;
            return;
        }
    }

    pub fn set_schedulable(&mut self, request_id: &str) {
        for seq in &self.waiting {
            if seq.borrow().request.request_id == request_id {
                seq.borrow_mut().schedule.schedulable = true;
            }
        }
    }

    // ---------- fork ----------

    #[allow(clippy::too_many_arguments)]
    pub fn fork_seq(
        &mut self,
        seq: &SequencePtr,
        blocks: Option<Vec<usize>>,
        target_branch_id: String,
        sampling_params: SamplingParams,
        so_matcher: Option<Arc<Mutex<XGrammarMatcher>>>,
        sp_token: i32,
        replace_last_token_id: i32,
        seq_id: i64,
        arrival_time: f64,
    ) -> SequencePtr {
        assert!(
            seq.borrow().cache.num_tokens > 0,
            "Cannot fork a sequence without a computed prefix"
        );
        assert!(
            !sampling_params.prompt_logprobs,
            "Forking a cached prefix does not support prompt logprobs"
        );

        let prompt_incomplete =
            seq.borrow().cache.num_tokens < seq.borrow().get_len().saturating_sub(1);
        let mut tokens = seq.borrow().get_token_ids().clone();
        if replace_last_token_id >= 0 {
            if let Some(last) = tokens.last_mut() {
                *last = replace_last_token_id;
            }
        }

        let (
            mut request,
            multi_modal_data,
            hit_tokens,
            parent_block_table,
            parent_state_id,
            seq_cache_num_tokens,
        ) = {
            let s = seq.borrow();
            (
                s.request.clone(),
                s.input.multi_modal_data.clone(),
                s.cache.hit_tokens,
                s.cache.block_table.clone(),
                s.cache.state_id,
                s.cache.num_tokens,
            )
        };

        request.seq_id = seq_id;
        request.arrival_time = arrival_time;

        let mut cache = KvCacheState {
            block_size: self.block_size.max(0) as usize,
            hit_tokens,
            ..Default::default()
        };
        cache.block_table = match blocks {
            None => parent_block_table,
            Some(b) => b,
        };
        assert!(
            !cache.block_table.is_empty(),
            "Cannot fork a sequence without allocated KV blocks"
        );

        let mtp = if !prompt_incomplete {
            MtpState {
                golden_tokens: Some(vec![sp_token as i64]),
                ..Default::default()
            }
        } else {
            MtpState::default()
        };

        let structured_output = StructuredOutputState {
            status: if so_matcher.is_none() || prompt_incomplete {
                0
            } else {
                1
            },
            matcher: so_matcher
                .as_ref()
                .map(|m| Arc::new(Mutex::new(m.lock().unwrap().copy_without_status()))),
        };

        let schedule = SequenceScheduleState {
            schedulable: true,
            branch_id: target_branch_id,
            ..Default::default()
        };

        let input = SequenceInput {
            tokens: SequenceData::new(tokens),
            multi_modal_data,
            ..Default::default()
        };

        let forked = Sequence::new(
            request,
            input,
            sampling_params,
            cache,
            mtp,
            structured_output,
            schedule,
        );
        let fork_ptr: SequencePtr = Rc::new(RefCell::new(forked));

        {
            let mut f = fork_ptr.borrow_mut();
            let len_minus_1 = f.get_len().saturating_sub(1);
            f.cache
                .set_num_tokens(seq_cache_num_tokens.min(len_minus_1));
            if f.get_len() as i32 > self.max_model_len {
                f.schedule.status = SequenceStatus::FinishedLengthCapped;
            }
            let cap = self._block_table_capacity(&f);
            f.cache.block_table.reserve(cap);
            f.reserve_output_tokens();
        }

        let block_table = fork_ptr.borrow().cache.block_table.clone();
        self.block_manager
            .lock()
            .unwrap()
            .pin_blocks_nolock(&block_table);

        if self.state_manager.is_some() {
            fork_ptr.borrow_mut().cache.state_id = parent_state_id;
            if parent_state_id != -1 {
                self.state_manager
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .pin_block(parent_state_id as usize);
            }
        }

        if prompt_incomplete {
            self.waiting.push_front(fork_ptr.clone());
        } else {
            self.prompted.push_back((fork_ptr.clone(), true));
        }

        fork_ptr
    }
}

/// `get_nextn_from_env`. `DRAGHAENGINE_USE_NEXTN_DECODE`, C `atoi`, default `5`.
pub fn get_nextn_from_env() -> i32 {
    match std::env::var("DRAGHAENGINE_USE_NEXTN_DECODE") {
        Ok(s) => atoi(&s),
        Err(_) => 5,
    }
}

/// C `atoi`: skip leading whitespace, optional sign, digits, stop at first
/// non-digit; `0` if no digits.
fn atoi(s: &str) -> i32 {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i] as char).is_whitespace() {
        i += 1;
    }
    let mut sign = 1i64;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        if bytes[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let mut value: i64 = 0;
    let mut any = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        any = true;
        value = value
            .saturating_mul(10)
            .saturating_add((bytes[i] - b'0') as i64);
        i += 1;
    }
    if !any {
        return 0;
    }
    (sign * value).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// `process_mtp_info` (`process_MTPInfo`). `next_n_token_ids: &[i32]`
/// `[bs*nextn]` row-major; `next_n_token_confidence_rates: Option<&[f32]>`
/// `[bs*nextn]`, cumulative-product accept rates. `nextn` = second dim.
pub fn process_mtp_info(
    scheduler_outputs: &mut SchedulerOutputs,
    use_nextn: bool,
    next_n_token_ids: &[i32],
    nextn: i32,
    next_n_token_confidence_rates: Option<&[f32]>,
) {
    let nextn = nextn.max(0) as usize;
    let has_confidence = next_n_token_confidence_rates.is_some();
    if has_confidence {
        let conf = next_n_token_confidence_rates.unwrap();
        assert_eq!(
            nextn * scheduler_outputs.scheduled_seqs.len(),
            conf.len(),
            "confidence [bs,nextn] shape"
        );
    }

    for i in 0..scheduler_outputs.scheduled_seqs.len() {
        let seq_ptr = scheduler_outputs.scheduled_seqs[i].clone();
        let mut seq = seq_ptr.borrow_mut();

        // ZOS async: in-flight preempted+recomputed; MTP reset; voided.
        if seq.schedule.status == SequenceStatus::Waiting && seq.cache.block_table.is_empty() {
            continue;
        }
        seq.mtp.process_cnt += 1;

        // seq already aborted
        if seq.is_finished() {
            continue;
        }

        let prefill_finish_or_is_decode = (seq.cache.num_tokens
            + scheduler_outputs.seqlens_q[i] as usize
            == seq.input.tokens.get_len() + seq.get_nextn_len())
            || (seq.get_nextn_len() > 0);
        // only skip chunked prefill. seqlen_q can be <1+nextn.
        if prefill_finish_or_is_decode {
            // chunked prefill produces no real nextn info.
            let mtp = &mut seq.mtp;
            mtp.draft_tokens.clear();
            for j in 0..nextn {
                let idx = i * nextn + j;
                mtp.draft_tokens.push(if idx < next_n_token_ids.len() {
                    next_n_token_ids[idx]
                } else {
                    0
                });
            }
            mtp.prev_accept_rates = std::mem::take(&mut mtp.accept_rates);
            mtp.prev_confidence_raw = std::mem::take(&mut mtp.confidence_raw);
            if has_confidence {
                let conf = next_n_token_confidence_rates.unwrap();
                let mut accept_rate = 1.0f32;
                // per-token independent confidence; cumulative product.
                for j in 0..nextn {
                    let idx = i * nextn + j;
                    let c = if idx < conf.len() { conf[idx] } else { 0.0 };
                    accept_rate *= c;
                    mtp.accept_rates.push(accept_rate);
                    mtp.confidence_raw.push(c);
                }
            }
            if use_nextn && nextn > 0 {
                assert!(mtp.info_slot != 0, "info_slot != 0");
                if !scheduler_outputs.prompt_run {
                    assert!(
                        !mtp.has_draft_info,
                        "Previous draft info was not consumed before publishing new draft info"
                    );
                    mtp.has_draft_info = true;
                }
            }
        }
    }
}

/// `clone_and_zero_states_and_blocks`. C++ `cuda_copy_async`+`zero_()` on GPU
/// tensors. **GPU documented**: CPU `copy_within`+`fill(0)` on `&mut [u8]`.
/// `clone_states` `[n,2]` `(src,dst)`, `clone_blocks` `[n,2]` `(src,dst)`
/// (`dst==0` no copy), `zero_states` `[n]`. Returns `(to_release, to_release2)`.
pub fn clone_and_zero_states_and_blocks(
    states: &mut [u8],
    blocks: &mut [u8],
    clone_states: &[i32],
    clone_blocks: &[i32],
    zero_states: &[i32],
    state_size: usize,
    block_size: usize,
) -> (Vec<i32>, Vec<i32>) {
    let mut to_release = Vec::new();
    let mut to_release2 = Vec::new();

    if !clone_states.is_empty() {
        assert!(clone_states.len() % 2 == 0, "clone_states must be [n,2]");
        for pair in clone_states.chunks_exact(2) {
            let src = pair[0] as usize;
            let dst = pair[1] as usize;
            // GPU: cuda_copy_async(dst,src,state_size); CPU copy_within.
            if state_size > 0
                && (dst + 1) * state_size <= states.len()
                && (src + 1) * state_size <= states.len()
            {
                states.copy_within(
                    src * state_size..src * state_size + state_size,
                    dst * state_size,
                );
            }
            to_release.push(pair[0]);
        }
    }

    if !clone_blocks.is_empty() {
        assert!(clone_blocks.len() % 2 == 0, "clone_blocks must be [n,2]");
        for pair in clone_blocks.chunks_exact(2) {
            let src = pair[0] as usize;
            let dst = pair[1] as usize;
            // GPU: cuda_copy_async(dst,src,block_size); CPU copy_within. dst==0 no copy.
            if dst != 0
                && block_size > 0
                && (dst + 1) * block_size <= blocks.len()
                && (src + 1) * block_size <= blocks.len()
            {
                blocks.copy_within(
                    src * block_size..src * block_size + block_size,
                    dst * block_size,
                );
            }
            to_release2.push(pair[0]);
        }
    }

    if !zero_states.is_empty() {
        for &id in zero_states {
            let id = id as usize;
            // GPU: states[id].zero_(); CPU fill(0).
            if state_size > 0 && (id + 1) * state_size <= states.len() {
                states[id * state_size..id * state_size + state_size].fill(0);
            }
        }
    }

    (to_release, to_release2)
}

/// `get_finished_seqs_info`. `(num_finished, sum_output_len, sum_prompt_len, payload_len_X)`.
pub fn get_finished_seqs_info(scheduler_outputs: &SchedulerOutputs) -> (i32, i32, i32, i64) {
    let mut num_finished = 0i32;
    let mut sum_output_len = 0i32;
    let mut sum_prompt_len = 0i32;
    let mut payload_len_x: i64 = 0;
    for seq_ptr in &scheduler_outputs.finished_seqs {
        let seq = seq_ptr.borrow();
        num_finished += 1;
        let output_len = seq.get_output_len() as i32;
        let prompt_len = seq.get_prompt_len() as i32;
        sum_output_len += output_len;
        sum_prompt_len += prompt_len;
        payload_len_x += output_len as i64 * (output_len as i64 / 2 + prompt_len as i64);
    }
    (num_finished, sum_output_len, sum_prompt_len, payload_len_x)
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_params::SamplingParams;

    #[test]
    fn dp_reduce_op_combines_peers() {
        assert_eq!(DpReduceOp::Sum.combine_i64(2, 3), 5);
        assert_eq!(DpReduceOp::Min.combine_i64(2, 3), 2);
        assert_eq!(DpReduceOp::Max.combine_i64(2, 3), 3);
    }

    #[test]
    fn dp_comm_backend_needs_multiple_ranks_and_comm() {
        assert_eq!(DpCommBackend::select(1, true), DpCommBackend::Local);
        assert_eq!(DpCommBackend::select(4, false), DpCommBackend::Local);
        assert_eq!(DpCommBackend::select(4, true), DpCommBackend::Comm);
    }

    fn make_scheduler(
        block_size: i32,
        num_blocks: usize,
        max_num_seqs: i32,
        max_num_batched_tokens: i32,
    ) -> Scheduler {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        crate::environ::Envs::refresh_cache();
        let block_manager = Arc::new(Mutex::new(BlockManager::new(num_blocks)));
        let cfg = SchedulerConfig {
            max_model_len: 128,
            runtime_max_model_len: 128,
            max_num_batched_tokens,
            max_num_seqs,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        Scheduler::new(
            block_size,
            block_manager,
            None,
            0, // eos_token_id
            cfg,
            0,       // truncate_len
            0,       // lookahead_tokens
            1 << 30, // prefill_max_sum_seqlen_k
            FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
            vec![], // engram_lookup_table
            1,      // cp_size
            32,     // vocab_size
            false,  // log_stats
        )
    }

    fn make_seq(request_id: &str, prompt: Vec<i32>, max_tokens: i32) -> SequencePtr {
        let params = SamplingParams::builder()
            .max_tokens(max_tokens)
            .build()
            .unwrap();
        let cache = KvCacheState {
            block_size: 4,
            ..Default::default()
        };
        let seq = Sequence::new(
            SequenceRequest {
                seq_id: 1,
                request_id: request_id.to_string(),
                user_id: String::new(),
                arrival_time: 0.0,
            },
            SequenceInput {
                tokens: SequenceData::new(prompt),
                ..Default::default()
            },
            params,
            cache,
            MtpState::default(),
            StructuredOutputState::default(),
            SequenceScheduleState::default(),
        );
        Rc::new(RefCell::new(seq))
    }

    // ---- prefill ----

    #[test]
    fn prefill_schedules_waiting_seq() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        seq.borrow_mut().cache.block_size = 4;
        sched.add_sequence(seq.clone());
        sched.set_schedulable("r1");

        let (metadata, outputs) = sched.schedule();
        assert!(outputs.prompt_run, "first step should be prefill");
        assert_eq!(outputs.scheduled_seqs.len(), 1);
        assert_eq!(outputs.seqlens_q, vec![4]);
        assert_eq!(outputs.num_batched_tokens, 4);
        assert_eq!(metadata.len(), 1);
        assert!(metadata[0].is_prompt);
        assert_eq!(metadata[0].seqlen_q, 4);
        assert_eq!(metadata[0].seqlen_k, 4);
        assert!(metadata[0].is_last_prompt_chunk());
        assert_eq!(seq.borrow().schedule.status, SequenceStatus::Running);
        assert!(
            !seq.borrow().cache.block_table.is_empty(),
            "prefill allocates KV blocks"
        );
    }

    #[test]
    fn prefill_not_schedulable_stays_waiting() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        seq.borrow_mut().cache.block_size = 4;
        sched.add_sequence(seq.clone());
        // not set_schedulable

        let (_m, outputs) = sched.schedule();
        assert!(outputs.scheduled_seqs.is_empty());
        assert!(sched
            .waiting
            .iter()
            .any(|s| s.borrow().request.request_id == "r1"));
    }

    // ---- decode ----

    #[test]
    fn decode_after_prefill() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        seq.borrow_mut().cache.block_size = 4;
        sched.add_sequence(seq.clone());
        sched.set_schedulable("r1");

        let (_m, mut outputs) = sched.schedule();
        assert!(outputs.prompt_run);
        let (_lat, pushed) = sched.process_outputs(&mut outputs, &[], &[9], None);
        assert_eq!(pushed, vec![1]);
        assert_eq!(sched.running.len(), 1);

        let (_m2, outputs2) = sched.schedule();
        assert!(!outputs2.prompt_run, "second step should be decode");
        assert_eq!(outputs2.scheduled_seqs.len(), 1);
        assert!(outputs2.seqlens_q.iter().all(|&q| q >= 1));
    }

    // ---- preemption ----

    #[test]
    fn preempt_recompute_returns_to_waiting() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        seq.borrow_mut().cache.block_size = 4;
        seq.borrow_mut().schedule.status = SequenceStatus::Running;
        // allocate one block to free later
        sched.block_manager.lock().unwrap().allocate_nolock(1);
        seq.borrow_mut().cache.block_table = vec![1];

        sched.stop_preempted_request = false;
        let mut ignored = Vec::new();
        sched._preempt(&seq, &mut ignored);
        assert!(ignored.is_empty(), "recompute preemption does not ignore");
        assert_eq!(sched.get_num_preempted_seqs(), 1);
        assert_eq!(seq.borrow().schedule.status, SequenceStatus::Waiting);
        assert!(sched
            .waiting
            .front()
            .map_or(false, |s| s.borrow().request.request_id == "r1"));
        assert!(
            seq.borrow().cache.block_table.is_empty(),
            "blocks freed on preempt"
        );
    }

    #[test]
    fn preempt_stop_when_stop_preempted_request() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        sched.stop_preempted_request = true;
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        seq.borrow_mut().cache.block_size = 4;
        seq.borrow_mut().schedule.status = SequenceStatus::Running;

        let mut ignored = Vec::new();
        sched._preempt(&seq, &mut ignored);
        assert_eq!(ignored.len(), 1);
        assert_eq!(sched.get_num_preempted_seqs(), 1);
        assert_eq!(
            seq.borrow().schedule.status,
            SequenceStatus::FinishedPreempted
        );
    }

    // ---- stop ----

    #[test]
    fn check_stop_eos_and_length() {
        let sched = make_scheduler(4, 64, 16, 64);
        // eos
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        {
            let mut s = seq.borrow_mut();
            s.append_token_id(0); // eos_token_id == 0
            sched._check_stop(&mut s);
            assert_eq!(s.schedule.status, SequenceStatus::FinishedStopped);
        }
        // max_tokens length cap
        let seq2 = make_seq("r2", vec![1, 2, 3, 4], 1);
        {
            let mut s = seq2.borrow_mut();
            s.append_token_id(5); // output_len==1==max_tokens, not eos
            sched._check_stop(&mut s);
            assert_eq!(s.schedule.status, SequenceStatus::FinishedLengthCapped);
        }
    }

    #[test]
    fn check_stop_ignore_eos() {
        let sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        let mut s = seq.borrow_mut();
        s.generation.stopping.ignore_eos = true;
        s.append_token_id(0);
        sched._check_stop(&mut s);
        assert_ne!(s.schedule.status, SequenceStatus::FinishedStopped);
    }

    // ---- abort ----

    #[test]
    fn abort_sequence_marks_finished_aborted() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        seq.borrow_mut().cache.block_size = 4;
        sched.add_sequence(seq.clone());
        let aborted = sched.abort_sequence(&["r1".to_string()]);
        assert_eq!(aborted.len(), 1);
        assert_eq!(sched.get_num_aborted_seqs(), 1);
        assert_eq!(
            seq.borrow().schedule.status,
            SequenceStatus::FinishedAborted
        );
    }

    #[test]
    fn abort_sequence_scans_prompted_queue() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r_prompted", vec![1, 2, 3, 4], 16);
        sched.prompted.push_back((seq.clone(), true));
        let aborted = sched.abort_sequence(&["r_prompted".to_string()]);
        assert_eq!(aborted.len(), 1);
        assert_eq!(
            seq.borrow().schedule.status,
            SequenceStatus::FinishedAborted
        );
    }

    #[test]
    fn check_stop_caps_at_exact_max_model_len() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        sched.max_model_len = 10;
        let seq = make_seq("r_cap", vec![1; 10], 16);
        let mut s = seq.borrow_mut();
        sched._check_stop(&mut s);
        assert_eq!(s.schedule.status, SequenceStatus::FinishedLengthCapped);
    }

    // ---- mtp slots ----

    #[test]
    fn mtp_info_slot_lifecycle() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        sched.nextn = 1;
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        let used_before = sched.get_num_used_mtp_info_slots();
        sched.allocate_mtp_info_slot(&mut seq.borrow_mut());
        assert_eq!(sched.get_num_used_mtp_info_slots(), used_before + 1);
        assert!(seq.borrow().mtp.info_slot != 0);
        sched.release_mtp_info_slot(&mut seq.borrow_mut());
        assert_eq!(sched.get_num_used_mtp_info_slots(), used_before);
        assert_eq!(seq.borrow().mtp.info_slot, 0);
    }

    // ---- image pad region ----

    #[test]
    fn inside_image_pad_region() {
        let sched = make_scheduler(4, 64, 16, 64);
        let img = sched.mm_token_image;
        let pad = sched.mm_token_image_pad;
        let tokens = vec![1, img, pad, pad, pad, 2];
        assert!(!sched._is_inside_image_pad_region(1, &tokens)); // at IMAGE boundary
        assert!(sched._is_inside_image_pad_region(2, &tokens));
        assert!(sched._is_inside_image_pad_region(3, &tokens));
        assert!(!sched._is_inside_image_pad_region(0, &tokens));
        assert!(!sched._is_inside_image_pad_region(5, &tokens));
    }

    #[test]
    fn servecast_admission_enforces_headroom_quality_and_tpot_gate() {
        use crate::engine::servecast::{
            HardwareParams, ModelParams, ServeCast, TimingCoefficients,
        };
        let model = ModelParams {
            hidden_size: 16,
            num_layers: 2,
            num_query_heads: 4,
            num_kv_heads: 2,
            vocab_size: 32,
            ffn_intermediate_size: 32,
            weight_bytes_per_parameter: 2.0,
            kv_cache_bytes_per_element: 2.0,
            moe: None,
        };
        let hardware = HardwareParams {
            memory_bandwidth_bytes_per_sec: 1e12,
            peak_flops_per_sec: 1e12,
            reference_clock_hz: 1e9,
            core_clock_hz: 1e9,
            graph_batch_sizes: vec![1, 2, 4],
        };
        let timing = TimingCoefficients {
            eta_c: 0.75,
            c0_cycles: 1e4,
            cd_cycles_per_decode: 1e4,
        };
        let bad_mape = ServeCast::new(model.clone(), hardware.clone(), timing, Some(0.15)).unwrap();
        assert!(PredictedAdmissionPolicy::new(bad_mape, 1.0, 0.0).is_err());

        let mut transferred =
            ServeCast::new(model.clone(), hardware.clone(), timing, Some(0.05)).unwrap();
        transferred = transferred.transfer_to(model.clone()).unwrap();
        assert!(PredictedAdmissionPolicy::new(transferred, 1.0, 0.0).is_err());

        let good = ServeCast::new(model, hardware, timing, Some(0.05)).unwrap();
        // >75% occupancy (less than 25% headroom) rejected at activation,
        // while ongoing allows() follows the 90% prefill watermark.
        assert!(PredictedAdmissionPolicy::new(good.clone(), 1.0, 0.76).is_err());
        let policy = PredictedAdmissionPolicy::new(good.clone(), 1.0, 0.75).unwrap();
        assert!(policy.allows(0.75, &[]));
        assert!(policy.allows(0.76, &[]));
        assert!(policy.allows(Scheduler::GPU_CACHE_PREFILL_WATERMARK, &[]));
        assert!(!policy.allows(Scheduler::GPU_CACHE_PREFILL_WATERMARK + 0.01, &[]));

        // Tight TPOT gate blocks prefill when predicted decode duration exceeds bound.
        let mut sched = make_scheduler(4, 16, 16, 64);
        sched.configure_servecast_admission(good, 1e-9).unwrap();
        let seq = make_seq("r1", vec![1, 2, 3, 4], 4);
        seq.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(seq);
        let (_, outputs) = sched.schedule();
        // Predicted admission blocked prefill, so scheduler ran empty decode step.
        assert!(!outputs.prompt_run);
        assert!(outputs.scheduled_seqs.is_empty());
        assert_eq!(sched.waiting.len(), 1);
    }

    #[test]
    fn servecast_batch_snapshot_distinguishes_prefill_and_decode() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 4);
        seq.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(seq);
        let prefill_snap = sched.servecast_batch_snapshot();
        assert_eq!(prefill_snap.prefill_chunks.len(), 1);
        assert!(prefill_snap.decode_requests.is_empty());

        let (meta, mut out) = sched.schedule();
        assert!(out.prompt_run);
        sched.process_outputs(&mut out, &[], &[9], None);
        assert_eq!(meta.len(), 1);
        let decode_snap = sched.servecast_batch_snapshot();
        assert!(decode_snap.prefill_chunks.is_empty());
        assert_eq!(decode_snap.decode_requests.len(), 1);
        assert_eq!(decode_snap.decode_requests[0].context_tokens, 4);
    }

    #[test]
    fn scheduler_config_defaults_and_mtp_dp_sync_validation() {
        let cfg = SchedulerConfig::default();
        assert!(cfg.stop_preempted_request);
        assert_eq!(cfg.mtp_dp_sync_algorithm, "auto");

        let sched = make_scheduler(4, 64, 16, 64);
        assert_eq!(sched.mtp_varlen.dp_sync_algorithm(), "disable");
        assert_eq!(sched.nextn_pad_token_id, 31);
    }

    #[test]
    #[should_panic(expected = "unsupported MTP DP sync algorithm")]
    fn scheduler_rejects_invalid_mtp_dp_sync_algorithm() {
        let block_manager = Arc::new(Mutex::new(BlockManager::new(16)));
        let cfg = SchedulerConfig {
            max_model_len: 128,
            runtime_max_model_len: 128,
            max_num_batched_tokens: 64,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: false,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "invalid".to_string(),
        };
        let _ = Scheduler::new(
            4,
            block_manager,
            None,
            0,
            cfg,
            0,
            0,
            1 << 20,
            FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
            vec![],
            1,
            32,
            false,
        );
    }

    #[test]
    fn inflight_prefill_tracking_and_abort_guard() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        sched.nextn = 2;
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        sched.add_sequence(seq.clone());
        sched.set_schedulable("r1");

        // Step 1 schedules prefill -> tracked in prefill_inflight.
        let (_meta1, mut out1) = sched.schedule();
        assert!(out1.prompt_run);
        assert_ne!(out1.prefill_inflight_step_id, 0);
        assert_eq!(sched.prefill_inflight.len(), 1);
        assert_eq!(sched.get_num_unfinished_seqs(), 1);

        // Prefill completes via process_outputs (no _schedule_zos_prologue overlap).
        sched.process_outputs(&mut out1, &[], &[9], None);
        assert!(sched.prefill_inflight.is_empty());
        assert_eq!(sched.prefill_inflight_step_id, 0);
        assert_eq!(sched.running.len(), 1);
    }

    #[test]
    fn watermark_does_not_deadlock_chunked_continuation() {
        // Regression: a prompt whose upfront full allocation pushes cache
        // usage past GPU_CACHE_PREFILL_WATERMARK (10/11 blocks here) used to
        // freeze after chunk 1: the continuation chunk was refused by the
        // watermark forever because its already-allocated blocks are only
        // freed when the sequence finishes.
        let mut sched = make_scheduler(4, 11, 16, 32);
        sched.chunked_prefill = true;
        sched.prompt_limit = 128;
        let seq = make_seq("r1", vec![1; 40], 16);
        seq.borrow_mut().cache.block_size = 4;
        sched.add_sequence(seq.clone());
        sched.set_schedulable("r1");

        let (_meta1, mut out1) = sched.schedule();
        assert!(out1.prompt_run);
        assert_eq!(out1.seqlens_q, vec![32]);
        sched.process_outputs(&mut out1, &[], &[9], None);

        assert!(sched.get_gpu_cache_usage(0) > Scheduler::GPU_CACHE_PREFILL_WATERMARK);
        assert!(seq.borrow().schedule.chunked_rest_len > 0);

        // ServeCast admission (tight TPOT bound) must not re-block the
        // continuation either: it already holds its blocks.
        {
            use crate::engine::servecast::{
                HardwareParams, ModelParams, ServeCast, TimingCoefficients,
            };
            let model = ModelParams {
                hidden_size: 16,
                num_layers: 2,
                num_query_heads: 4,
                num_kv_heads: 2,
                vocab_size: 32,
                ffn_intermediate_size: 32,
                weight_bytes_per_parameter: 2.0,
                kv_cache_bytes_per_element: 2.0,
                moe: None,
            };
            let hardware = HardwareParams {
                memory_bandwidth_bytes_per_sec: 1e12,
                peak_flops_per_sec: 1e12,
                reference_clock_hz: 1e9,
                core_clock_hz: 1e9,
                graph_batch_sizes: vec![1, 2, 4],
            };
            let timing = TimingCoefficients {
                eta_c: 0.75,
                c0_cycles: 1e4,
                cd_cycles_per_decode: 1e4,
            };
            let good = ServeCast::new(model, hardware, timing, Some(0.05)).unwrap();
            // Install directly: configure_servecast_admission's activation
            // occupancy check (<=0.75) cannot pass mid-sequence at 0.909.
            let policy = PredictedAdmissionPolicy::new(good, 1.0, 0.75).unwrap();
            sched.set_predicted_admission_policy(Some(policy));
        }

        let (_meta2, out2) = sched.schedule();
        assert!(
            out2.prompt_run,
            "continuation chunk must be admitted past the watermark"
        );
        assert_eq!(out2.scheduled_seqs.len(), 1);
    }

    #[test]
    #[should_panic(expected = "Flush in-flight prefill before aborting request")]
    fn abort_sequence_panics_when_prefill_is_inflight() {
        let mut sched = make_scheduler(4, 64, 16, 64);
        let seq = make_seq("r1", vec![1, 2, 3, 4], 16);
        sched.add_sequence(seq);
        sched.set_schedulable("r1");
        let _ = sched.schedule();
        sched.abort_sequence(&["r1".to_string()]);
    }

    #[test]
    fn lpm_scheduling_groups_cached_prefix_and_prevents_starvation() {
        let mut sched = make_scheduler(4, 64, 1, 64);
        sched.set_agentic_config(AgenticSchedulerConfig {
            policy: WaitingQueuePolicy::LongestPrefixMatch,
            max_wait_age: 2,
            decode_priority_interleave_steps: 0,
        });

        // Register 2-block prefix [1..=8] in BlockManager.
        let prefix_tokens: Vec<i32> = (1..=8).collect();
        let hashes = crate::engine::block_manager::compute_prefix_hashes(&prefix_tokens, 4);
        {
            let mut bm = sched.block_manager.lock().unwrap();
            bm.register_prefix_hash(hashes[0], 1);
            bm.register_prefix_hash(hashes[1], 2);
        }

        let cold_0 = make_seq("cold_0", vec![90, 91, 92, 93], 4);
        let agent_1 = make_seq("agent_1", vec![1, 2, 3, 4, 50, 51, 52, 53], 4);
        let cold_1 = make_seq("cold_1", vec![80, 81, 82, 83], 4);
        let agent_2 = make_seq("agent_2", vec![1, 2, 3, 4, 5, 6, 7, 8, 60, 61, 62, 63], 4);

        for s in [&cold_0, &agent_1, &cold_1, &agent_2] {
            s.borrow_mut().schedule.schedulable = true;
            sched.add_sequence(s.clone());
        }

        // Step 1 (max_num_seqs=1): agent_2 has 2 cached blocks -> scheduled first!
        let (_m1, mut o1) = sched.schedule();
        assert_eq!(o1.scheduled_seqs.len(), 1);
        assert_eq!(o1.scheduled_seqs[0].borrow().request.request_id, "agent_2");
        sched.process_outputs(&mut o1, &[], &[0], None); // eos_token_id=0 finishes it
        sched.running.retain(|s| !s.borrow().is_finished());

        // Step 2: agent_1 has 1 cached block -> grouped right after agent_2!
        let (_m2, mut o2) = sched.schedule();
        assert_eq!(o2.scheduled_seqs[0].borrow().request.request_id, "agent_1");
        sched.process_outputs(&mut o2, &[], &[0], None);
        sched.running.retain(|s| !s.borrow().is_finished());

        // Now cold_0 and cold_1 both aged 2 steps (>= max_wait_age=2).
        // Even if a fresh 2-block-hit agent_3 arrives now, cold_0 gets aging boost!
        let agent_3 = make_seq("agent_3", vec![1, 2, 3, 4, 5, 6, 7, 8, 70, 71, 72, 73], 4);
        agent_3.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(agent_3);

        let (_m3, o3) = sched.schedule();
        assert_eq!(o3.scheduled_seqs[0].borrow().request.request_id, "cold_0");
        let stats = sched.agentic_stats();
        assert!(stats.lpm_reorders >= 1);
        assert!(stats.aging_boosts >= 1);
        assert!(stats.total_cached_prefix_blocks_matched >= 3);
    }

    #[test]
    fn chunked_prefill_decode_priority_guard_interleaves_active_decode() {
        let block_manager = Arc::new(Mutex::new(BlockManager::new(32)));
        let cfg = SchedulerConfig {
            max_model_len: 128,
            runtime_max_model_len: 128,
            max_num_batched_tokens: 4,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut sched = Scheduler::new(
            4,
            block_manager,
            None,
            0,
            cfg,
            0,
            0,
            1 << 20,
            FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
            vec![],
            1,
            32,
            false,
        );
        sched.set_agentic_config(AgenticSchedulerConfig {
            policy: WaitingQueuePolicy::Fifo,
            max_wait_age: 8,
            decode_priority_interleave_steps: 2,
        });

        // Admit and prefill an active decoding sequence.
        let decode_seq = make_seq("dec", vec![1, 2, 3, 4], 16);
        decode_seq.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(decode_seq.clone());
        let (_m0, mut o0) = sched.schedule();
        assert!(o0.prompt_run);
        sched.process_outputs(&mut o0, &[], &[9], None);
        assert_eq!(sched.running.len(), 1);

        // Enqueue a 12-token tool output requiring 3 prefill chunks (budget=4).
        let big_prefill = make_seq("tool_prefill", (10..22).collect(), 4);
        big_prefill.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(big_prefill.clone());

        // Step 1: prefill chunk 1 (tokens 0..4)
        let (_m1, mut o1) = sched.schedule();
        assert!(o1.prompt_run);
        assert_eq!(o1.seqlens_q, vec![4]);
        sched.process_outputs(&mut o1, &[], &[-1], None);

        // Steps 2 & 3: decode-priority guard MUST interleave 2 decode steps for `dec`!
        let (_m2, mut o2) = sched.schedule();
        assert!(!o2.prompt_run, "step 2 must prioritize active decode");
        assert_eq!(o2.scheduled_seqs[0].borrow().request.request_id, "dec");
        sched.process_outputs(&mut o2, &[], &[10], None);

        let (_m3, mut o3) = sched.schedule();
        assert!(!o3.prompt_run, "step 3 must prioritize active decode");
        assert_eq!(o3.scheduled_seqs[0].borrow().request.request_id, "dec");
        sched.process_outputs(&mut o3, &[], &[11], None);

        // Step 4: after 2 interleaved decode steps, prefill chunk 2 runs.
        let (_m4, mut o4) = sched.schedule();
        assert!(o4.prompt_run, "step 4 resumes chunked prefill");
        assert_eq!(o4.scheduled_seqs[0].borrow().request.request_id, "tool_prefill");
        sched.process_outputs(&mut o4, &[], &[-1], None);

        assert!(sched.agentic_stats().decode_guard_deferrals >= 2);
    }

    #[test]
    fn decode_priority_interleave_paces_full_and_chunked_prefills_with_chunk_cap() {
        let _env_lock = crate::environ::environment_test_lock();
        let prev_steps = std::env::var_os("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS");
        let prev_chunk = std::env::var_os("DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS");
        let prev_guard = std::env::var_os(ENV_AGENTIC_DECODE_GUARD);
        std::env::remove_var("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS");
        std::env::remove_var("DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS");
        std::env::remove_var(ENV_AGENTIC_DECODE_GUARD);
        crate::environ::Envs::refresh_cache();

        let block_manager = Arc::new(Mutex::new(BlockManager::new(64)));
        let cfg = SchedulerConfig {
            max_model_len: 128,
            runtime_max_model_len: 128,
            max_num_batched_tokens: 32,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut sched = Scheduler::new(
            4,
            block_manager,
            None,
            0,
            cfg,
            0,
            0,
            1 << 20,
            FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
            vec![],
            1,
            32,
            false,
        );

        // Restore env immediately after Scheduler::new reads defaults.
        if let Some(v) = prev_steps {
            std::env::set_var("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS", v);
        }
        if let Some(v) = prev_chunk {
            std::env::set_var("DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS", v);
        }
        if let Some(v) = prev_guard {
            std::env::set_var(ENV_AGENTIC_DECODE_GUARD, v);
        }
        crate::environ::Envs::refresh_cache();

        // Defaults when chunked_prefill=true: interleave_steps=8, chunk_cap=4096.
        assert_eq!(sched.agentic_config.decode_priority_interleave_steps, 8);
        assert_eq!(sched.decode_interleave_chunk_tokens, 4096);

        // Configure tight pacing for deterministic test assertions.
        sched.set_agentic_config(AgenticSchedulerConfig {
            policy: WaitingQueuePolicy::Fifo,
            max_wait_age: 8,
            decode_priority_interleave_steps: 2,
        });
        sched.decode_interleave_chunk_tokens = 8;
        sched.mixed_prefill_decode = false;

        // With running empty, a 20-token cold prefill gets the full max_num_batched_tokens (32),
        // NOT capped to decode_interleave_chunk_tokens (8).
        let slot0 = make_seq("slot_0", (0..20).collect(), 16);
        slot0.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(slot0.clone());
        let (_m0, mut o0) = sched.schedule();
        assert!(o0.prompt_run);
        assert_eq!(o0.seqlens_q, vec![20]);
        sched.process_outputs(&mut o0, &[], &[9], None);
        assert_eq!(sched.running.len(), 1);

        // Now slot_0 is actively decoding. Enqueue slot_1 (8 tokens = full prefill under cap 8)
        // and slot_2 (20 tokens = chunked prefill under cap 8).
        let slot1 = make_seq("slot_1", (20..28).collect(), 16);
        slot1.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(slot1.clone());
        let slot2 = make_seq("slot_2", (30..50).collect(), 16);
        slot2.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(slot2.clone());

        // Step 1: slot_1 completes a FULL (non-chunked) 8-token prefill while slot_0 is running
        // and slot_2 is still waiting (budget capped at 8 so slot_2 does not pack into step 1).
        let (_m1, mut o1) = sched.schedule();
        assert!(o1.prompt_run);
        assert_eq!(o1.scheduled_seqs.len(), 1);
        assert_eq!(o1.scheduled_seqs[0].borrow().request.request_id, "slot_1");
        assert_eq!(o1.seqlens_q, vec![8]);
        sched.process_outputs(&mut o1, &[], &[10], None);
        assert_eq!(sched.running.len(), 2);

        // Steps 2 & 3: even though step 1 was a FULL (non-chunked) prefill, the decode-priority
        // guard must interleave 2 decode steps for [slot_0, slot_1] before starting slot_2!
        for step_idx in [2usize, 3] {
            let (_md, mut od) = sched.schedule();
            assert!(
                !od.prompt_run,
                "step {step_idx} must interleave decode after full prefill with waiting peers"
            );
            assert_eq!(od.scheduled_seqs.len(), 2);
            sched.process_outputs(&mut od, &[], &[11, 12], None);
        }

        // Step 4: slot_2 runs chunk 1, capped to decode_interleave_chunk_tokens=8 (< max=32)!
        let (_m4, mut o4) = sched.schedule();
        assert!(o4.prompt_run);
        assert_eq!(o4.scheduled_seqs[0].borrow().request.request_id, "slot_2");
        assert_eq!(
            o4.seqlens_q,
            vec![8],
            "prefill chunk while running is non-empty must be capped to decode_interleave_chunk_tokens"
        );
        sched.process_outputs(&mut o4, &[], &[-1], None);

        // Steps 5 & 6: 2 more interleaved decode steps before chunk 2 of slot_2.
        for step_idx in [5usize, 6] {
            let (_md, mut od) = sched.schedule();
            assert!(!od.prompt_run, "step {step_idx} must interleave decode after chunk 1");
            sched.process_outputs(&mut od, &[], &[13, 14], None);
        }

        // Step 7: chunk 2 of slot_2 (another 8 tokens).
        let (_m7, mut o7) = sched.schedule();
        assert!(o7.prompt_run);
        assert_eq!(o7.scheduled_seqs[0].borrow().request.request_id, "slot_2");
        assert_eq!(o7.seqlens_q, vec![8]);
        sched.process_outputs(&mut o7, &[], &[-1], None);
    }
    #[test]
    fn mixed_prefill_decode_appends_running_decode_token() {
        let _env_lock = crate::environ::environment_test_lock();
        let block_manager = Arc::new(Mutex::new(BlockManager::new(64)));
        let cfg = SchedulerConfig {
            max_model_len: 128,
            runtime_max_model_len: 128,
            max_num_batched_tokens: 32,
            max_num_seqs: 4,
            stop_preempted_request: true,
            chunked_prefill: true,
            engine_type: EngineType::Normal,
            prefill_attempt_interval: 1,
            prefill_any_attempt_interval: 1,
            mtp_dp_sync_algorithm: "auto".to_string(),
        };
        let mut sched = Scheduler::new(
            4,
            block_manager,
            None,
            0,
            cfg,
            0,
            0,
            1 << 20,
            FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
            vec![],
            1,
            32,
            false,
        );
        sched.mixed_prefill_decode = true;
        sched.decode_interleave_chunk_tokens = 8;
        sched.set_agentic_config(AgenticSchedulerConfig {
            policy: WaitingQueuePolicy::Fifo,
            max_wait_age: 8,
            decode_priority_interleave_steps: 0,
        });

        // First sequence completes prefill and enters running decode.
        let dec = make_seq("dec", (0..20).collect(), 16);
        dec.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(dec.clone());
        let (_m0, mut o0) = sched.schedule();
        assert!(o0.prompt_run);
        sched.process_outputs(&mut o0, &[], &[9], None);
        assert_eq!(sched.running.len(), 1);
        let out_before = dec.borrow().get_output_len();

        // A long waiting prompt chunks at the interleave cap (8) while the
        // running decode sequence joins the same step with one token.
        let wait = make_seq("wait", (30..50).collect(), 16);
        wait.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(wait.clone());
        let (metas, mut o1) = sched.schedule();
        assert!(o1.prompt_run);
        assert_eq!(o1.scheduled_seqs.len(), 2);
        assert_eq!(o1.scheduled_seqs[0].borrow().request.request_id, "wait");
        assert_eq!(o1.scheduled_seqs[1].borrow().request.request_id, "dec");
        assert_eq!(o1.seqlens_q, vec![8, 1]);
        assert_eq!(metas.len(), 2);
        assert_eq!(metas[1].seqlen_q, 1);
        sched.process_outputs(&mut o1, &[], &[-1, 10], None);

        // The decode sequence must not be duplicated in running, its sampled
        // token is appended, and the incomplete prompt returns to waiting.
        assert_eq!(sched.running.len(), 1);
        assert_eq!(sched.running[0].borrow().request.request_id, "dec");
        assert_eq!(dec.borrow().get_output_len(), out_before + 1);
    }

    // ---- concurrency / admission / fairness ----

    #[test]
    fn round_robin_chunked_prefill_gives_each_session_a_chunk_in_turn() {
        let mut sched = make_scheduler(4, 128, 8, 8);
        sched.chunked_prefill = true;
        sched.prompt_limit = 128;
        sched.mixed_prefill_decode = false;
        sched.set_agentic_config(AgenticSchedulerConfig {
            policy: WaitingQueuePolicy::Fifo,
            max_wait_age: 8,
            decode_priority_interleave_steps: 0,
        });
        for id in ["a", "b", "c"] {
            let seq = make_seq(id, (0..24).collect(), 2);
            seq.borrow_mut().schedule.schedulable = true;
            sched.add_sequence(seq);
        }
        let mut order = Vec::new();
        for _ in 0..9 {
            let (_metas, mut out) = sched.schedule();
            assert!(out.prompt_run);
            assert_eq!(out.scheduled_seqs.len(), 1);
            order.push(out.scheduled_seqs[0].borrow().request.request_id.clone());
            assert_eq!(out.seqlens_q, vec![8]);
            let n = out.scheduled_seqs.len();
            sched.process_outputs(&mut out, &[], &vec![7; n], None);
        }
        assert_eq!(order, vec!["a", "b", "c", "a", "b", "c", "a", "b", "c"]);
    }

    #[test]
    fn mixed_prefill_reserves_decode_budget_even_without_chunk_cap() {
        let mut sched = make_scheduler(4, 128, 8, 16);
        sched.chunked_prefill = true;
        sched.prompt_limit = 128;
        sched.mixed_prefill_decode = true;
        sched.reserve_decode_in_prefill = true;
        sched.decode_interleave_chunk_tokens = 0;
        sched.set_agentic_config(AgenticSchedulerConfig {
            policy: WaitingQueuePolicy::Fifo,
            max_wait_age: 8,
            decode_priority_interleave_steps: 0,
        });
        let dec = make_seq("dec", vec![1, 2, 3, 4], 16);
        dec.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(dec.clone());
        let (_m0, mut o0) = sched.schedule();
        assert!(o0.prompt_run);
        sched.process_outputs(&mut o0, &[], &[9], None);
        assert_eq!(sched.running.len(), 1);
        let before = dec.borrow().get_output_len();

        let big = make_seq("big", (10..74).collect(), 4);
        big.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(big.clone());
        let (_m1, mut o1) = sched.schedule();
        assert!(o1.prompt_run);
        assert_eq!(o1.scheduled_seqs.len(), 2);
        assert_eq!(o1.scheduled_seqs[0].borrow().request.request_id, "big");
        assert_eq!(o1.scheduled_seqs[1].borrow().request.request_id, "dec");
        // Budget 16 minus 1 reserved decode token => 15-token prefill chunk + 1 decode token.
        assert_eq!(o1.seqlens_q, vec![15, 1]);
        assert_eq!(o1.num_batched_tokens, 16);
        sched.process_outputs(&mut o1, &[], &[-1, 10], None);
        assert_eq!(dec.borrow().get_output_len(), before + 1);
        assert!(big.borrow().schedule.chunked_rest_len > 0);
    }

    #[test]
    fn unallocatable_head_does_not_block_chunked_continuation() {
        let mut sched = make_scheduler(4, 8, 8, 4); // 7 usable blocks
        sched.chunked_prefill = true;
        sched.prompt_limit = 128;
        sched.mixed_prefill_decode = false;
        let big1 = make_seq("big1", (0..24).collect(), 4); // 6 blocks
        let big2 = make_seq("big2", (30..54).collect(), 4); // 6 blocks
        for s in [&big1, &big2] {
            s.borrow_mut().schedule.schedulable = true;
        }
        sched.add_sequence(big1.clone());
        sched.add_sequence(big2.clone());

        let (_m1, mut o1) = sched.schedule();
        assert!(o1.prompt_run);
        assert_eq!(o1.scheduled_seqs[0].borrow().request.request_id, "big1");
        sched.process_outputs(&mut o1, &[], &[-1], None);
        assert_eq!(big1.borrow().schedule.chunked_rest_len, 20);
        // big2 is now at the head (needs 6 blocks, only 1 free) while big1's
        // continuation holds its blocks behind it. big1 must still progress.
        let (_m2, mut o2) = sched.schedule();
        assert!(o2.prompt_run);
        assert_eq!(o2.scheduled_seqs.len(), 1);
        assert_eq!(o2.scheduled_seqs[0].borrow().request.request_id, "big1");
        assert_eq!(o2.seqlens_q, vec![4]);
        sched.process_outputs(&mut o2, &[], &[-1], None);
        assert_eq!(big1.borrow().schedule.chunked_rest_len, 16);
        assert_eq!(big2.borrow().schedule.chunked_rest_len, 0);
    }

    #[test]
    fn queued_request_times_out_cleanly_but_continuation_does_not() {
        let mut sched = make_scheduler(4, 64, 8, 8);
        sched.chunked_prefill = true;
        sched.prompt_limit = 128;
        sched.mixed_prefill_decode = false;
        sched.set_queue_timeout_ms(100);
        let queued = make_seq("queued", vec![1, 2, 3, 4], 4);
        queued.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(queued.clone());
        sched
            .wait_enqueued_ms
            .insert("queued".to_string(), 0);
        let (_m, o) = sched.schedule();
        assert!(o.prompt_run);
        assert_eq!(o.ignored_seqs.len(), 1);
        assert_eq!(
            queued.borrow().schedule.status,
            SequenceStatus::FinishedQueueTimeout
        );
        assert_eq!(
            crate::engine::sequence::get_finished_reason(queued.borrow().schedule.status),
            "queue_timeout"
        );
        assert!(sched.waiting.is_empty());
        assert!(sched.wait_enqueued_ms.is_empty());

        // A request that has started chunked prefill is making progress and
        // must not be timed out as "queued" even if its timestamp is old.
        let cont = make_seq("cont", (10..34).collect(), 4);
        cont.borrow_mut().schedule.schedulable = true;
        sched.add_sequence(cont.clone());
        let (_m1, mut o1) = sched.schedule();
        assert!(o1.prompt_run);
        sched.process_outputs(&mut o1, &[], &[-1], None);
        sched.wait_enqueued_ms.insert("cont".to_string(), 0);
        let (_m2, o2) = sched.schedule();
        assert!(o2.prompt_run);
        assert!(o2.ignored_seqs.is_empty());
        assert_eq!(o2.scheduled_seqs.len(), 1);
        assert_eq!(o2.scheduled_seqs[0].borrow().request.request_id, "cont");
    }

    #[test]
    fn preemption_limit_fails_request_cleanly_instead_of_thrashing() {
        let mut sched = make_scheduler(4, 64, 8, 16);
        sched.stop_preempted_request = false;
        sched.max_preemptions_per_request = 1;
        let seq = make_seq("p", vec![1, 2, 3, 4], 16);
        seq.borrow_mut().schedule.status = SequenceStatus::Running;
        let mut ignored = Vec::new();
        sched._preempt(&seq, &mut ignored);
        assert!(ignored.is_empty());
        assert_eq!(seq.borrow().schedule.status, SequenceStatus::Waiting);
        // Simulate the scheduler re-admitting the recomputed request.
        sched.waiting.clear();
        seq.borrow_mut().schedule.status = SequenceStatus::Running;
        sched._preempt(&seq, &mut ignored);
        assert_eq!(ignored.len(), 1);
        assert_eq!(
            seq.borrow().schedule.status,
            SequenceStatus::FinishedPreempted
        );
        assert_eq!(
            crate::engine::sequence::get_finished_reason(seq.borrow().schedule.status),
            "insufficient_system_resource"
        );
        assert!(!sched.waiting.iter().any(|s| s.borrow().request.request_id == "p"));
        assert!(sched.preemption_counts.is_empty());
    }

    #[test]
    fn checkpoint_truncated_prefills_pack_into_single_step_within_budget() {
        let mut sched = make_scheduler(4, 256, 32, 32);
        sched.chunked_prefill = true;
        sched.prompt_limit = 128;
        sched.max_num_batched_tokens = 32;
        sched.mixed_prefill_decode = false;

        // Three waiting prompts of length 12 each with a prefix-cache checkpoint
        // at token 8. All three checkpoints (3 * 8 = 24 <= 32) must pack into a
        // single prefill forward pass instead of serializing 1-by-1.
        let mut seqs = Vec::new();
        for i in 0..3 {
            let s = make_seq(
                &format!("ckpt-{i}"),
                (0..12).map(|x| x + i * 100).collect(),
                4,
            );
            s.borrow_mut().schedule.schedulable = true;
            s.borrow_mut().schedule.chunk_checkpoints.push_back(8);
            sched.add_sequence(s.clone());
            seqs.push(s);
        }

        let (_m1, mut o1) = sched.schedule();
        assert!(o1.prompt_run);
        assert_eq!(
            o1.scheduled_seqs.len(),
            3,
            "all 3 checkpoint-truncated prompts should pack into one batch"
        );
        assert_eq!(o1.seqlens_q, vec![8, 8, 8]);
        assert_eq!(o1.num_batched_tokens, 24);

        sched.process_outputs(&mut o1, &[], &[-1, -1, -1], None);
        for s in &seqs {
            assert_eq!(s.borrow().cache.num_tokens, 8);
            assert_eq!(s.borrow().schedule.chunked_rest_len, 4);
            assert_eq!(s.borrow().schedule.status, SequenceStatus::Waiting);
        }

        // Next step finishes the 4-token suffix of all 3 prompts together.
        let (_m2, mut o2) = sched.schedule();
        assert!(o2.prompt_run);
        assert_eq!(o2.scheduled_seqs.len(), 3);
        assert_eq!(o2.seqlens_q, vec![4, 4, 4]);
        assert_eq!(o2.num_batched_tokens, 12);
        sched.process_outputs(&mut o2, &[], &[42, 43, 44], None);
        for s in &seqs {
            assert_eq!(s.borrow().schedule.status, SequenceStatus::Running);
            assert_eq!(s.borrow().get_output_len(), 1);
        }
    }
}

