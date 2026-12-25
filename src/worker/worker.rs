//! Ported from Python: `dragha_engine/worker/worker.py` plus the small parts of
//! `dragha_engine/worker/base.py` the CPU port needs (`_bind_numa`, gc hooks,
//! `profile_num_available_blocks`, `init_cache_engine`, `warm_up_model`).
//!
//! The Python worker is a `WorkerBase` subclass that runs the
//! forward → post-process → sample round on the GPU. This port keeps the same
//! phase boundaries but drives the phases explicitly from
//! `engine::llm_engine::LLMEngine` instead of through `EngineCallbacks`
//! closures: Rust cannot alias `&mut LLMEngine` and `&mut Worker` (both are
//! fields of the engine) inside one call, so the engine calls
//! [`Worker::execute_forward_and_sample`], post-processes the previous ZOS step,
//! then calls `pre_sampler_sync` and post-processes the current step. Output
//! ordering is identical to the Python `execute_model_step`.
//!
//! [`Worker::command_loop`] is the CPU stand-in for the worker process command
//! loop; it speaks a length-prefixed JSON protocol over `crate::shared_memory`.
//!
//! FIXME(gpu): `expose_all_gpus_to_cuda_driver`, NUMA binding,
//! `torch.inference_mode`, CUDA events, `forbid_cuda_sync`, NCCL collectives and
//! `torch.cuda.empty_cache()` are device features.

#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "cuda")]
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::distributed::parallel_state::{even_average_block_count, RankTopology};
use crate::engine::arg_utils::{CacheConfig, ModelConfig, ParallelConfig};
use crate::engine::engine_type::EngineType;
use crate::engine::scheduler::{SchedulerConfig, SchedulerOutputs};
use crate::engine::sequence::SequenceMetadata;
use crate::environ::Envs;
use crate::model_executor::model_output::SamplerOutput;
use crate::shared_memory::SharedMemory;
use crate::worker::cache_engine::{get_num_state_slots, CacheEngine, GPUCacheInterface};
use crate::worker::model_runner::ModelRunner;

/// Opaque CUDA event marker (`record` / `synchronize` are no-ops on CPU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaEvent {
    pub recorded: bool,
}

impl CudaEvent {
    pub fn new() -> Self {
        Self { recorded: false }
    }
    pub fn record(&mut self) {
        self.recorded = true;
    }
    pub fn synchronize(&self) {
        debug_assert!(self.recorded, "synchronize before record");
    }
}

/// Per-step worker execution state returned to [`crate::engine::llm_engine::LLMEngine`].
#[derive(Clone)]
pub struct WorkerStepState {
    pub seq_metadata_list: Vec<SequenceMetadata>,
    pub scheduler_outputs: Option<SchedulerOutputs>,
    pub sampler_output: SamplerOutput,
    pub is_prompt: bool,
    pub is_placeholder: bool,
    pub sample_end_evt: CudaEvent,
    pub forward_events: Option<(CudaEvent, CudaEvent)>,
    pub sample_events: Option<(CudaEvent, CudaEvent)>,
    pub forward_ms: Option<f64>,
    pub sample_ms: Option<f64>,
    pub graph_size: usize,
}

impl WorkerStepState {
    pub fn new(
        seq_metadata_list: Vec<SequenceMetadata>,
        scheduler_outputs: Option<SchedulerOutputs>,
        sampler_output: SamplerOutput,
        is_prompt: bool,
        is_placeholder: bool,
        graph_size: usize,
    ) -> Self {
        let mut sample_end_evt = CudaEvent::new();
        sample_end_evt.record();
        Self {
            seq_metadata_list,
            scheduler_outputs,
            sampler_output,
            is_prompt,
            is_placeholder,
            sample_end_evt,
            forward_events: None,
            sample_events: None,
            forward_ms: None,
            sample_ms: None,
            graph_size,
        }
    }
}

/// `_bind_numa`. FIXME(platform): no NUMA binding in the CPU port.
pub fn _bind_numa(_local_rank: usize) {}

/// `expose_all_gpus_to_cuda_driver`. FIXME(gpu): no CUDA driver.
pub fn expose_all_gpus_to_cuda_driver() {}

/// GPU launch hooks (warmup, graph capture, kernel compilation).
///
/// FIXME(gpu): the default CPU implementation performs no device work; a GPU
/// backend compiles TileLang kernels and captures CUDA graphs here.
pub trait GpuLaunchHooks {
    fn before_step(&mut self) {}
    fn after_step(&mut self) {}
    fn maybe_gc_collect(&mut self) {}
    fn warm_up(&mut self) {}
}

/// Default CPU hooks: no device to prepare.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuLaunchHooks;

impl GpuLaunchHooks for CpuLaunchHooks {}

/// Pure free-VRAM state reservation calculation.
///
/// Reserves `num_state_slots * state_bytes` (1x) by default, and doubles it
/// (`2 * num_state_slots * state_bytes`) only when PD disaggregation copy is
/// explicitly enabled.
pub fn compute_state_reserve_bytes(
    num_state_slots: usize,
    state_bytes: usize,
    pd_copy_enabled: bool,
) -> Result<usize, String> {
    let slots_bytes = num_state_slots.checked_mul(state_bytes).ok_or_else(|| {
        format!("state cache reservation overflows: {num_state_slots} slots x {state_bytes} B")
    })?;
    if pd_copy_enabled {
        slots_bytes.checked_mul(2).ok_or_else(|| {
            format!(
                "PD-copy state cache reservation overflows: 2 x {num_state_slots} slots x {state_bytes} B"
            )
        })
    } else {
        Ok(slots_bytes)
    }
}

/// Terms of the free-VRAM profile that sizes the device KV cache.
///
/// This mirrors `WorkerBase.profile_num_available_blocks` in Python:
///
/// ```text
/// budget     = total_gpu_memory * gpu_memory_utilization
/// peak_used  = total_gpu_memory - min(free memory observed around the profile run)
/// available  = budget - peak_used - state_reserve
/// num_blocks = available / block_bytes
/// ```
///
/// `state_reserve` is `1 * num_state_slots * state_bytes` unless PD copy is
/// explicitly enabled (in which case it doubles to `2 *`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceVramProfile {
    /// CUDA ordinal the profile ran on (`local_rank`).
    pub device_id: i32,
    /// Total device memory reported by `cuMemGetInfo`.
    pub total_bytes: usize,
    /// Free device memory measured before the profile forward.
    pub free_before_bytes: usize,
    /// Lowest free device memory observed before/during/after the profile forward.
    pub min_free_bytes: usize,
    /// `total_bytes * gpu_memory_utilization`.
    pub budget_bytes: usize,
    /// Memory already resident (weights, CUDA context, profile activations).
    pub peak_used_bytes: usize,
    /// State cache reservation (`1x` by default, `2x` with PD copy).
    pub state_reserve_bytes: usize,
    /// Bytes of one KV block (`CacheEngine::get_block_shape`).
    pub block_bytes: usize,
    /// Blocks that fit after the reservations.
    pub num_blocks: usize,
    /// Elastic-KV plan when `DRAGHAENGINE_KV_ELASTIC_GROWTH` engaged (`None` keeps
    /// the pre-allocation path identical).
    pub elastic: Option<ElasticKvPlan>,
    /// Whether the profile forward ran and the peak is a measured activation peak.
    pub profile_ran: bool,
    /// Why the profile forward was skipped or failed, when it did.
    pub profile_error: Option<String>,
}

impl DeviceVramProfile {
    /// Bytes the KV pages occupy once allocated (`num_blocks * block_bytes`).
    pub fn kv_bytes(&self) -> usize {
        self.num_blocks.saturating_mul(self.block_bytes)
    }

    /// Explicit error text for a profile that fits no complete block.
    pub fn no_blocks_error(&self) -> String {
        format!(
            "no KV blocks fit: device={} total={} MiB, budget={} MiB, peak used={} MiB, \
             state reserve={} MiB, one block={} B, min free={} MiB; \
             lower --max-model-len, raise --gpu-memory-utilization, or free device memory",
            self.device_id,
            self.total_bytes / (1 << 20),
            self.budget_bytes / (1 << 20),
            self.peak_used_bytes / (1 << 20),
            self.state_reserve_bytes / (1 << 20),
            self.block_bytes,
            self.min_free_bytes / (1 << 20),
        )
    }
}

/// Pure free-VRAM accounting shared by the worker and its tests.
///
/// `min_free_bytes` is the lowest free-memory reading observed around the
/// profile forward; pass `free_before_bytes` when the profile forward could not
/// run. The function returns a plan even when `num_blocks == 0` so callers can
/// log every term and then surface [`DeviceVramProfile::no_blocks_error`].
#[allow(clippy::too_many_arguments)]
pub fn plan_device_vram(
    device_id: i32,
    total_bytes: usize,
    free_before_bytes: usize,
    min_free_bytes: usize,
    gpu_memory_utilization: f64,
    block_bytes: usize,
    state_reserve_bytes: usize,
) -> Result<DeviceVramProfile, String> {
    if total_bytes == 0 {
        return Err(format!(
            "CUDA device {device_id} reports 0 bytes of total memory"
        ));
    }
    if block_bytes == 0 {
        return Err(
            "model has no paged KV cache (one block is 0 bytes); load_format=cuda needs a \
             compressed-attention config with a non-zero block shape"
                .to_string(),
        );
    }
    if !gpu_memory_utilization.is_finite() || gpu_memory_utilization <= 0.0 {
        return Err(format!(
            "gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization}"
        ));
    }
    let utilization = gpu_memory_utilization.min(1.0);
    // Free readings can move while the profile runs; never claim more free
    // memory than the pre-profile baseline or the device total.
    let free_before_bytes = free_before_bytes.min(total_bytes);
    let min_free_bytes = min_free_bytes.min(free_before_bytes);
    let budget_bytes = (total_bytes as f64 * utilization) as usize;
    let peak_used_bytes = total_bytes - min_free_bytes;
    let available_bytes = budget_bytes
        .saturating_sub(peak_used_bytes)
        .saturating_sub(state_reserve_bytes);
    let num_blocks = available_bytes / block_bytes;
    Ok(DeviceVramProfile {
        device_id,
        total_bytes,
        free_before_bytes,
        min_free_bytes,
        budget_bytes,
        peak_used_bytes,
        state_reserve_bytes,
        block_bytes,
        num_blocks,
        elastic: None,
        profile_ran: false,
        profile_error: None,
    })
}

/// Elastic-KV plan: logical capacity (scheduler admission) decoupled from the
/// initially committed physical bytes. `budget_blocks` is the baseline
/// preallocation count and acts as the grow watermark/ceiling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticKvPlan {
    /// `max(ceil(max_model_len / block_size) + 1, budget_blocks)` (block 0 reserved).
    pub logical_blocks: usize,
    /// One grow chunk, capped by budget and logical size.
    pub initial_blocks: usize,
    pub grow_chunk_blocks: usize,
    /// `grow_chunk_blocks * block_bytes` (>= requested chunk).
    pub grow_chunk_bytes: usize,
    pub budget_blocks: usize,
    pub block_bytes: usize,
    pub max_model_len_tokens: usize,
}

impl ElasticKvPlan {
    pub fn initial_bytes(&self) -> usize {
        self.initial_blocks.saturating_mul(self.block_bytes)
    }
    pub fn logical_bytes(&self) -> usize {
        self.logical_blocks.saturating_mul(self.block_bytes)
    }
}

/// Pure planner for `DRAGHAENGINE_KV_ELASTIC_GROWTH`. Errors (never panics) on
/// zero/overflowing inputs and on a zero physical budget.
pub fn plan_elastic_kv(
    baseline: &DeviceVramProfile,
    block_size_tokens: usize,
    max_model_len_tokens: usize,
    grow_chunk_mb: i64,
) -> Result<ElasticKvPlan, String> {
    if baseline.block_bytes == 0 {
        return Err("elastic KV: baseline block_bytes is 0".into());
    }
    if baseline.num_blocks == 0 {
        return Err(
            "elastic KV: VRAM budget fits 0 blocks; free device memory or raise \
             --gpu-memory-utilization (elastic growth still needs one committed chunk)"
                .into(),
        );
    }
    if block_size_tokens == 0 {
        return Err("elastic KV: block_size is 0 tokens".into());
    }
    if max_model_len_tokens == 0 {
        return Err("elastic KV: max_model_len is 0 tokens".into());
    }
    if !(1..=16_384).contains(&grow_chunk_mb) {
        return Err(format!(
            "elastic KV: grow chunk {grow_chunk_mb} MiB outside [1, 16384]"
        ));
    }
    let min_logical_blocks = max_model_len_tokens
        .div_ceil(block_size_tokens)
        .checked_add(1)
        .ok_or("elastic KV: logical block count overflows usize")?;
    // Allow logical capacity to cover at least the physical KV budget so
    // high-concurrency workloads (e.g. C=64 at 40K max_model_len on 96 GB GPUs)
    // do not starve at 1 * max_model_len blocks; still exceeds budget_blocks when
    // a single sequence's max_model_len exceeds physical VRAM.
    let logical_blocks = min_logical_blocks.max(baseline.num_blocks);
    let chunk_bytes = (grow_chunk_mb as usize)
        .checked_mul(1 << 20)
        .ok_or("elastic KV: grow chunk byte size overflows usize")?;
    let grow_chunk_blocks = (chunk_bytes / baseline.block_bytes).max(1);
    let grow_chunk_bytes = grow_chunk_blocks
        .checked_mul(baseline.block_bytes)
        .ok_or("elastic KV: grow chunk byte size overflows usize")?;
    let initial_blocks = baseline
        .num_blocks
        .min(grow_chunk_blocks)
        .min(logical_blocks);
    Ok(ElasticKvPlan {
        logical_blocks,
        initial_blocks,
        grow_chunk_blocks,
        grow_chunk_bytes,
        budget_blocks: baseline.num_blocks,
        block_bytes: baseline.block_bytes,
        max_model_len_tokens,
    })
}

/// Granularity-aware elastic KV planner: wraps [`plan_elastic_kv`] and caps
/// `budget_blocks` (and `initial_blocks`) so the exact physical VMM-mapped
/// bytes across all Pool A slices (each rounded to `granularity`) never exceed
/// the available KV budget. Without this, a small grow chunk on a 30-slice
/// Qwen4 SoA layout can over-commit by tens of MiB per grow.
pub fn plan_elastic_kv_with_layout(
    baseline: &DeviceVramProfile,
    block_size_tokens: usize,
    max_model_len_tokens: usize,
    grow_chunk_mb: i64,
    slices: &[(usize, usize)],
    granularity: usize,
) -> Result<ElasticKvPlan, String> {
    let mut plan = plan_elastic_kv(baseline, block_size_tokens, max_model_len_tokens, grow_chunk_mb)?;
    if granularity <= 1 || slices.is_empty() {
        return Ok(plan);
    }
    let available_bytes = baseline
        .budget_bytes
        .saturating_sub(baseline.peak_used_bytes)
        .saturating_sub(baseline.state_reserve_bytes);
    let phys_for = |blocks: usize| {
        crate::worker::cache_engine::elastic_physical_bytes(
            Some(slices),
            baseline.block_bytes,
            0,
            blocks,
            granularity,
        )
    };
    if phys_for(baseline.num_blocks)? > available_bytes {
        let (mut lo, mut hi) = (0usize, baseline.num_blocks);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if phys_for(mid)? <= available_bytes {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        if lo == 0 {
            let one = phys_for(1)?;
            return Err(format!(
                "elastic KV: granularity={granularity} B across {} Pool A slices requires \
                 {one} B physical per block, exceeding the {available_bytes} B KV budget; \
                 raise --gpu-memory-utilization or reduce VMM slice overhead",
                slices.len()
            ));
        }
        plan.budget_blocks = lo;
    }
    let min_logical_blocks = max_model_len_tokens
        .div_ceil(block_size_tokens)
        .checked_add(1)
        .ok_or("elastic KV: logical block count overflows usize")?;
    plan.logical_blocks = min_logical_blocks.max(plan.budget_blocks);
    plan.grow_chunk_blocks = plan.grow_chunk_blocks.min(plan.budget_blocks).max(1);
    plan.grow_chunk_bytes = plan
        .grow_chunk_blocks
        .checked_mul(plan.block_bytes)
        .ok_or("elastic KV: grow chunk byte size overflows usize")?;
    plan.initial_blocks = plan.initial_blocks.min(plan.budget_blocks).max(1);
    Ok(plan)
}

/// Blocks the scheduler may admit: logical capacity when elastic, else baseline.
pub fn effective_block_count(plan: &DeviceVramProfile) -> usize {
    plan.elastic
        .as_ref()
        .map_or(plan.num_blocks, |e| e.logical_blocks)
}

/// Polls `cuMemGetInfo` while the profile forward runs and keeps the minimum
/// free reading, i.e. the activation peak the allocator does not expose.
#[cfg(feature = "cuda")]
struct VramSampler {
    stop: Arc<AtomicBool>,
    min_free: Arc<AtomicUsize>,
    error: Arc<Mutex<Option<String>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "cuda")]
impl VramSampler {
    fn start(device_id: i32, initial_free: usize, interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let min_free = Arc::new(AtomicUsize::new(initial_free));
        let error = Arc::new(Mutex::new(None));
        let spawned = {
            let stop = Arc::clone(&stop);
            let min_free = Arc::clone(&min_free);
            let error = Arc::clone(&error);
            std::thread::Builder::new()
                .name("dragha_engine-vram-sampler".to_string())
                .spawn(move || {
                    let device = match crate::device::cuda::CudaDevice::new(device_id) {
                        Ok(device) => device,
                        Err(err) => {
                            if let Ok(mut slot) = error.lock() {
                                *slot = Some(format!(
                                    "VRAM sampler could not select device {device_id}: {err}"
                                ));
                            }
                            return;
                        }
                    };
                    while !stop.load(Ordering::Relaxed) {
                        match device.mem_info() {
                            Ok((free, _)) => {
                                min_free.fetch_min(free, Ordering::Relaxed);
                            }
                            Err(err) => {
                                if let Ok(mut slot) = error.lock() {
                                    *slot = Some(format!("VRAM sampler failed: {err}"));
                                }
                                return;
                            }
                        }
                        std::thread::sleep(interval);
                    }
                })
        };
        let handle = match spawned {
            Ok(handle) => Some(handle),
            Err(err) => {
                if let Ok(mut slot) = error.lock() {
                    *slot = Some(format!("VRAM sampler thread failed to start: {err}"));
                }
                None
            }
        };
        Self {
            stop,
            min_free,
            error,
            handle,
        }
    }

    /// Stop sampling and return `(min_free_bytes, sampler_error)`.
    fn finish(mut self) -> (usize, Option<String>) {
        self.stop_and_join();
        let min_free = self.min_free.load(Ordering::Relaxed);
        let error = self.error.lock().ok().and_then(|mut slot| slot.take());
        (min_free, error)
    }

    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for VramSampler {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// `Worker`.
pub struct Worker {
    pub engine_type: EngineType,
    pub model_config: ModelConfig,
    pub model_cfg: crate::attrdict::AttrDict,
    pub parallel_config: ParallelConfig,
    pub scheduler_config: SchedulerConfig,
    pub cache_config: CacheConfig,
    pub local_rank: usize,
    /// `parallel_config.engine_rank * context_parallel_size + cp_rank`.
    pub global_rank: usize,
    pub dp_rank: usize,
    pub cp_rank: usize,
    pub rank_topology: RankTopology,
    pub distributed_init_method: String,
    pub is_driver_worker: bool,

    /// Rank-local NCCL world and subgroup communicators. The CPU build keeps
    /// rank metadata only; CUDA workers initialize these before model load.
    #[cfg(feature = "cuda")]
    pub cuda_parallel_state: Option<crate::distributed::parallel_state::CudaParallelState>,

    pub model_runner: ModelRunner,
    pub cache_engine: Option<CacheEngine>,
    pub gpu_cache: Option<GPUCacheInterface>,
    pub hooks: Box<dyn GpuLaunchHooks>,

    /// Decode step deferred by ZOS (see `worker/zos_status.py`).
    pub prev_step_state: Option<WorkerStepState>,
    pub nextn: i32,

    /// `DRAGHAENGINE_CPU_NUM_GPU_BLOCKS`: block budget used because the CPU port
    /// cannot probe device memory.
    pub cpu_num_gpu_blocks: usize,

    /// Whether PD disaggregation copy buffer reservation (`2x` state slots) is enabled.
    pub pd_copy_enabled: bool,

    /// Stream holding the CUDA 13 persisting L2 cache window for `gdn_ssm_state`.
    #[cfg(feature = "cuda")]
    pub gdn_l2_stream: Option<crate::device::cuda::CudaStream>,
    /// Configured L2 persistence window bytes on `gdn_ssm_state`.
    #[cfg(feature = "cuda")]
    pub gdn_l2_persisting_bytes: usize,

    /// Last device free-VRAM profile (terms used to size the CUDA KV cache).
    pub last_vram_profile: Option<DeviceVramProfile>,

    /// Elastic-KV plan from the last VRAM profile (`None` = pre-allocation).
    pub last_elastic_kv_plan: Option<ElasticKvPlan>,
    /// Planned GPU-resident Pool B prefix-cache snapshot slot count.
    pub planned_prefix_cache_gpu_slots: usize,
}

impl Worker {
    /// `Worker.__init__` (`WorkerBase.__init__` folded in).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine_type: EngineType,
        model_config: ModelConfig,
        model_cfg: crate::attrdict::AttrDict,
        parallel_config: ParallelConfig,
        scheduler_config: SchedulerConfig,
        cache_config: CacheConfig,
        local_rank: usize,
        cp_rank: usize,
        distributed_init_method: String,
        is_driver_worker: bool,
    ) -> Worker {
        Self::try_new(
            engine_type,
            model_config,
            model_cfg,
            parallel_config,
            scheduler_config,
            cache_config,
            local_rank,
            cp_rank,
            distributed_init_method,
            is_driver_worker,
        )
        .expect("Worker::new requires a valid ParallelConfig and context rank")
    }

    /// Fallible form of `Worker::new`, validating the global rank and process
    /// group topology before the worker is allowed to initialize a model.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        engine_type: EngineType,
        model_config: ModelConfig,
        model_cfg: crate::attrdict::AttrDict,
        parallel_config: ParallelConfig,
        scheduler_config: SchedulerConfig,
        cache_config: CacheConfig,
        local_rank: usize,
        cp_rank: usize,
        distributed_init_method: String,
        is_driver_worker: bool,
    ) -> Result<Worker, String> {
        let rank_topology = RankTopology::build(&parallel_config, cp_rank)?;
        let block_size = cache_config.block_size.max(1) as usize;
        let model_runner = ModelRunner::new(
            model_config.clone(),
            model_cfg.clone(),
            parallel_config.clone(),
            scheduler_config.clone(),
            is_driver_worker,
            block_size,
        );
        let nextn = Envs::dragha_engine_use_nextn_decode().max(0) as i32;
        let cpu_num_gpu_blocks = std::env::var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(256);
        let pd_copy_enabled = matches!(engine_type, EngineType::Prompt | EngineType::Completion)
            || std::env::var("DRAGHAENGINE_ENABLE_PD_COPY")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Ok(Worker {
            engine_type,
            model_config,
            model_cfg,
            parallel_config,
            scheduler_config,
            cache_config,
            local_rank,
            global_rank: rank_topology.global_rank,
            dp_rank: rank_topology.dp_rank,
            cp_rank,
            rank_topology,
            distributed_init_method,
            is_driver_worker,
            #[cfg(feature = "cuda")]
            cuda_parallel_state: None,
            model_runner,
            cache_engine: None,
            gpu_cache: None,
            hooks: Box::new(CpuLaunchHooks),
            prev_step_state: None,
            nextn,
            cpu_num_gpu_blocks,
            pd_copy_enabled,
            #[cfg(feature = "cuda")]
            gdn_l2_stream: None,
            #[cfg(feature = "cuda")]
            gdn_l2_persisting_bytes: 0,
            last_vram_profile: None,
            last_elastic_kv_plan: None,
            planned_prefix_cache_gpu_slots: 0,
        })
    }

    /// `load_model`.
    pub fn load_model(&mut self, skip_load: bool) -> Result<(), String> {
        if self.model_config.load_format == "cuda" || self.rank_topology.world_size > 1 {
            #[cfg(feature = "cuda")]
            {
                if self.model_config.load_format != "cuda" && self.rank_topology.world_size <= 1 {
                    return self.model_runner.load_model(skip_load);
                }
                // Match WorkerBase.init_model ordering: select local CUDA
                // device before constructing/streaming any CUDA tensors.
                if self.cuda_parallel_state.is_none() {
                    let device_id = self.device_id()?;
                    crate::device::cuda::CudaDevice::new(device_id)?;
                    let state = crate::distributed::parallel_state::CudaParallelState::initialize(
                        self.rank_topology.clone(),
                        device_id,
                        &self.distributed_init_method,
                    )?;
                    self.cuda_parallel_state = Some(state);
                }
            }
            #[cfg(not(feature = "cuda"))]
            return Err(format!(
                "{} requires a binary built with --features cuda",
                if self.model_config.load_format == "cuda" {
                    "load_format=cuda"
                } else {
                    "multi-rank worker execution"
                }
            ));
        }
        #[cfg(feature = "cuda")]
        if self.model_config.load_format == "cuda" {
            return crate::model_executor::models::qwen4::cuda_backend::with_cuda_load_gpu_memory_utilization(
                self.cache_config.gpu_memory_utilization,
                || self.model_runner.load_model(skip_load),
            );
        }
        self.model_runner.load_model(skip_load)
    }

    /// Reduce this rank's block capacity to the even-rounded world average,
    /// matching upstream `all_reduce(SUM) // world_size // 2 * 2`.
    fn reconcile_num_gpu_blocks(&mut self, local_blocks: usize) -> Result<usize, String> {
        if self.rank_topology.world_size <= 1 {
            return Ok(local_blocks);
        }
        if local_blocks > i64::MAX as usize {
            return Err(format!(
                "local KV block count {local_blocks} exceeds the NCCL int64 maximum"
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let blocks = i64::try_from(local_blocks).map_err(|_| {
                format!("local KV block count {local_blocks} does not fit NCCL int64")
            })?;
            let sum = self
                .cuda_parallel_state
                .as_ref()
                .ok_or_else(|| {
                    "rank-local CUDA process groups must initialize before KV block profiling"
                        .to_string()
                })?
                .all_reduce_sum_i64(blocks)?;
            if sum < 0 {
                return Err(format!("NCCL KV block sum must be non-negative, got {sum}"));
            }
            return even_average_block_count(sum as u64, self.rank_topology.world_size);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = even_average_block_count(local_blocks as u64, self.rank_topology.world_size);
            Err("multi-rank KV block reduction requires a CUDA/NCCL build".to_string())
        }
    }

    /// Synchronize profile success before any rank enters the block-count
    /// SUM, so a local VRAM/profiling error does not strand healthy ranks in
    /// NCCL. The originating rank preserves its detailed error; peers receive
    /// a rank-specific coordinated failure.
    fn agree_profile_result(&self, local_error: Option<&str>) -> Result<(), String> {
        if self.rank_topology.world_size <= 1 {
            return local_error.map_or(Ok(()), |error| Err(error.to_string()));
        }
        #[cfg(feature = "cuda")]
        if local_error.is_some() && self.cuda_parallel_state.is_none() {
            return Err(format!(
                "rank {} failed KV profiling before NCCL groups were initialized: {}",
                self.global_rank,
                local_error.expect("checked above")
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let state = self.cuda_parallel_state.as_ref().ok_or_else(|| {
                "rank-local CUDA process groups must initialize before KV block profiling"
                    .to_string()
            })?;
            let success = state.all_reduce_min_i64(i64::from(local_error.is_none()))?;
            if success == 0 {
                return Err(local_error.map_or_else(
                    || {
                        format!(
                            "a peer rank failed KV cache profiling before block-count reduction (local rank {})",
                            self.global_rank
                        )
                    },
                    str::to_string,
                ));
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = local_error;
            Err("multi-rank KV profiling requires a CUDA/NCCL build".to_string())
        }
    }

    /// `WorkerBase.profile_num_available_blocks`.
    ///
    /// An explicit `num_gpu_blocks` always wins. Otherwise a `load_format=cuda`
    /// worker measures the device's free VRAM and derives the block count from
    /// `gpu_memory_utilization`; the CPU port keeps its
    /// `DRAGHAENGINE_CPU_NUM_GPU_BLOCKS` heuristic.
    pub fn profile_num_available_blocks(&mut self) -> Result<usize, String> {
        if let Some(blocks) = self.cache_config.num_gpu_blocks {
            if blocks > 0 {
                if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
                    crate::logger::init_logger("dragha_engine.worker").warning(
                        file!(),
                        line!(),
                        &format!(
                            "elastic KV growth ignored for explicit num_gpu_blocks={blocks}; \
                             the full pool will be pre-allocated (unset the flag or the override)"
                        ),
                    );
                }
                self.agree_profile_result(None)?;
                let local_blocks = blocks as usize;
                let reduced = self.reconcile_num_gpu_blocks(local_blocks)?;
                self.cache_config.num_gpu_blocks =
                    Some(i64::try_from(reduced).map_err(|_| {
                        format!("reduced KV block count {reduced} does not fit i64")
                    })?);
                return Ok(reduced);
            }
        }
        if self.model_config.load_format == "cuda" {
            let profile = self.profile_device_blocks();
            self.agree_profile_result(profile.as_ref().err().map(String::as_str))?;
            let local_blocks = profile?;
            let blocks = self.reconcile_num_gpu_blocks(local_blocks)?;
            self.cache_config.num_gpu_blocks = Some(
                i64::try_from(blocks)
                    .map_err(|_| format!("KV block count {blocks} does not fit in i64"))?,
            );
            return Ok(blocks);
        }
        if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
            crate::logger::init_logger("dragha_engine.worker").warning(
                file!(),
                line!(),
                "elastic KV growth requires load_format=cuda; the CPU block \
                 heuristic is used unchanged",
            );
        }
        self.agree_profile_result(None)?;
        let blocks = self.reconcile_num_gpu_blocks(self.cpu_num_gpu_blocks)?;
        self.cache_config.num_gpu_blocks = Some(
            i64::try_from(blocks)
                .map_err(|_| format!("reduced KV block count {blocks} does not fit i64"))?,
        );
        Ok(blocks)
    }

    /// CUDA ordinal for this worker's `local_rank`.
    pub fn device_id(&self) -> Result<i32, String> {
        i32::try_from(self.local_rank).map_err(|_| {
            format!(
                "local_rank {} does not fit in a CUDA device ordinal",
                self.local_rank
            )
        })
    }

    /// Free-VRAM measurement -> KV block count for the device backend.
    ///
    /// The Python worker measures `free_memory_pre_profile`, runs the profile
    /// forward, then accounts `total * utilization - peak_allocated` and
    /// reserves the fixed state cache twice. The Rust port does the same with a
    /// free-memory sampler running alongside [`ModelRunner::profile_run`]; when
    /// the device forward is not complete yet (TASK-041..TASK-043) the profile
    /// cannot run and the post-load baseline is used instead, with the reason
    /// recorded in [`Worker::last_vram_profile`].
    #[cfg(feature = "cuda")]
    fn profile_device_blocks(&mut self) -> Result<usize, String> {
        use crate::device::cuda::CudaDevice;

        let device_id = self.device_id()?;
        let device = CudaDevice::new(device_id)
            .map_err(|e| format!("CUDA device {device_id} probe failed: {e}"))?;
        let (free_before, total) = device
            .mem_info()
            .map_err(|e| format!("free-VRAM measurement on device {device_id} failed: {e}"))?;

        let gpt = crate::config::cache_gpt_cfg_with_mtp(
            &self.model_cfg,
            self.model_runner.has_native_mtp(),
        );
        let block_size = self.cache_config.block_size.max(1) as usize;
        let block_bytes = CacheEngine::get_block_shape(&gpt, block_size)?;
        let max_num_seqs = self.scheduler_config.max_num_seqs.max(0) as usize;
        let (num_state_slots, state_bytes) = CacheEngine::get_state_shape(&gpt, max_num_seqs)?;
        let state_reserve_bytes =
            compute_state_reserve_bytes(num_state_slots, state_bytes, self.pd_copy_enabled)?;
        let reserve_mult = if self.pd_copy_enabled { 2 } else { 1 };

        // The profile forward must see the final block size (Python does the
        // same before `model_runner.profile_run`).
        self.model_runner
            .set_block_size(self.cache_config.block_size.max(1) as usize);
        let (profile_ran, profile_error, min_free) =
            self.run_vram_profile(device_id, free_before)?;
        let low_vram_mode = crate::device::offload::parse_low_vram_profile_mode(
            &crate::environ::Envs::dragha_engine_low_vram_profile(),
        )
        .unwrap_or(crate::device::offload::LowVramProfileMode::Off);
        let low_vram_active = !matches!(
            low_vram_mode,
            crate::device::offload::LowVramProfileMode::Off
        );
        let cuda_pool_b_slot_bytes = crate::worker::cache_engine::GPUCacheInterface::layout(
            &gpt,
            -1,
            max_num_seqs.max(1),
            0,
        )
        .ok()
        .and_then(|iface| iface.pool_b_layout.map(|pb| pb.cuda_slot_bytes()))
        .unwrap_or(state_bytes);
        let utilization = self.cache_config.gpu_memory_utilization.min(1.0);
        let prelim_budget = (total as f64 * utilization) as usize;
        let prelim_peak = total.saturating_sub(min_free.min(free_before.min(total)));
        let prelim_avail = prelim_budget
            .saturating_sub(prelim_peak)
            .saturating_sub(state_reserve_bytes);
        let planned_gpu_snap_slots =
            crate::worker::cache_engine::plan_prefix_cache_gpu_pool_b_slots(
                prelim_avail,
                cuda_pool_b_slot_bytes,
                self.cache_config.enable_prefix_caching
                    || crate::environ::Envs::dragha_engine_enable_prefix_cache(),
                low_vram_active,
                crate::environ::Envs::dragha_engine_prefix_cache_gpu_slots(),
            );
        self.planned_prefix_cache_gpu_slots = planned_gpu_snap_slots;
        let gpu_snap_reserve_bytes = planned_gpu_snap_slots.saturating_mul(cuda_pool_b_slot_bytes);
        let total_state_reserve_bytes = state_reserve_bytes.saturating_add(gpu_snap_reserve_bytes);
        let mut plan = plan_device_vram(
            device_id,
            total,
            free_before,
            min_free,
            self.cache_config.gpu_memory_utilization,
            block_bytes,
            total_state_reserve_bytes,
        )?;
        plan.profile_ran = profile_ran;
        plan.profile_error = profile_error;

        crate::logger::init_logger("dragha_engine.worker").info(
            file!(),
            line!(),
            &format!(
                "device VRAM profile: device={device_id}, total={} MiB, free={} MiB, \
                 peak_used={} MiB, budget={} MiB (util={:.2}), state_reserve={} MiB \
                 ({reserve_mult} x {num_state_slots} x {state_bytes} B), block={} B -> {} KV blocks \
                 ({} MiB), profile_run={profile_ran}",
                plan.total_bytes / (1 << 20),
                plan.free_before_bytes / (1 << 20),
                plan.peak_used_bytes / (1 << 20),
                plan.budget_bytes / (1 << 20),
                self.cache_config.gpu_memory_utilization,
                plan.state_reserve_bytes / (1 << 20),
                plan.block_bytes,
                plan.num_blocks,
                plan.kv_bytes() / (1 << 20),
            ),
        );
        if let Some(reason) = plan.profile_error.as_deref() {
            crate::logger::init_logger("dragha_engine.worker").warning(
                file!(),
                line!(),
                &format!(
                    "device profile forward did not run ({reason}); sizing the KV cache from the \
                     post-load free-VRAM baseline"
                ),
            );
        }
        let mut effective_blocks = plan.num_blocks;
        if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
            let tokens = self.model_config.runtime_max_model_len.max(0) as usize;
            let logical_blocks = tokens
                .div_ceil(block_size)
                .saturating_add(1)
                .max(plan.num_blocks);
            let slices = crate::worker::cache_engine::GPUCacheInterface::layout(
                &gpt,
                block_size as i64,
                0,
                logical_blocks,
            )
            .map(|iface| crate::worker::cache_engine::elastic_block_slices(&iface))
            .unwrap_or_default();
            let granularity = crate::device::cuda::ffi::CudaVmmBuffer::query_granularity(device_id)
                .unwrap_or(2 * 1024 * 1024);
            let elastic = plan_elastic_kv_with_layout(
                &plan,
                block_size,
                tokens,
                crate::environ::Envs::dragha_engine_kv_grow_chunk_mb(),
                &slices,
                granularity,
            )?;
            crate::logger::init_logger("dragha_engine.worker").info(
                file!(),
                line!(),
                &format!(
                    "elastic KV growth ON: logical_blocks={}, budget_blocks={} ({} MiB ceiling), \
                     initial_commit={} blocks ({} MiB), grow_chunk={} blocks ({} MiB), \
                     max_model_len={} tokens",
                    elastic.logical_blocks,
                    elastic.budget_blocks,
                    elastic.budget_blocks * elastic.block_bytes / (1 << 20),
                    elastic.initial_blocks,
                    elastic.initial_bytes() / (1 << 20),
                    elastic.grow_chunk_blocks,
                    elastic.grow_chunk_bytes / (1 << 20),
                    elastic.max_model_len_tokens
                ),
            );
            effective_blocks = elastic.logical_blocks;
            plan.elastic = Some(elastic.clone());
            self.last_elastic_kv_plan = Some(elastic);
        }
        // QSA tiered KV (`DRAGHAENGINE_QSA_TIERED_KV=auto|ram|disk`) sizes both
        // the full-HBM `idx_k_cache` slab and the cold K/V store from the
        // logical block count. Elastic capacity (the whole util-derived block
        // budget) would demand tens of GiB of cold K/V and a multi-GiB indexer
        // slab, defeating the ~1.1 KiB/token HBM target. Tiering is a fit-first
        // mode: cap logical capacity to one `max_model_len` context.
        if matches!(
            crate::worker::qsa_tiered_kv::QsaTieredKvMode::parse(
                &crate::environ::Envs::dragha_engine_qsa_tiered_kv()
            ),
            Ok(m) if m.is_enabled()
        ) {
            let tokens = self.model_config.runtime_max_model_len.max(0) as usize;
            let context_blocks = tokens.div_ceil(block_size);
            let cap_blocks = if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
                context_blocks.saturating_add(1)
            } else {
                // Without elastic growth the engine admits only 0.8 * block_size *
                // num_gpu_blocks tokens, so size the cap to clear that heuristic.
                context_blocks
                    .saturating_add(context_blocks.div_ceil(4))
                    .saturating_add(1)
            };
            let capped = cap_blocks.min(effective_blocks).max(1);
            if capped < effective_blocks {
                crate::logger::init_logger("dragha_engine.worker").info(
                    file!(),
                    line!(),
                    &format!(
                        "tiered QSA KV: capping logical capacity {} -> {} blocks (one \
                         max_model_len={} context) so hot K/V + idx_k + cold store stay bounded",
                        effective_blocks, capped, tokens
                    ),
                );
                effective_blocks = capped;
                if let Some(elastic) = plan.elastic.as_mut() {
                    elastic.logical_blocks = capped;
                    elastic.initial_blocks = elastic.initial_blocks.min(capped).max(1);
                }
                if let Some(elastic) = self.last_elastic_kv_plan.as_mut() {
                    elastic.logical_blocks = capped;
                    elastic.initial_blocks = elastic.initial_blocks.min(capped).max(1);
                }
            }
        }
        // WS5 advisory: profile terms only (no fabricated tier split here;
        // the tier-byte planner runs in cuda_backend Pass 2). Logs only —
        // never changes the block count.
        let low_vram_mode = crate::device::offload::parse_low_vram_profile_mode(
            &crate::environ::Envs::dragha_engine_low_vram_profile(),
        )
        .unwrap_or(crate::device::offload::LowVramProfileMode::Off);
        if low_vram_mode != crate::device::offload::LowVramProfileMode::Off
            && plan.total_bytes <= 32 * (1usize << 30)
        {
            let capacity_tokens = plan.num_blocks.saturating_sub(1).saturating_mul(block_size);
            crate::logger::init_logger("dragha_engine.worker").warning(
                file!(),
                line!(),
                &format!(
                    "low-VRAM profile ({low_vram_mode:?}): total={} MiB, peak_used={} MiB, KV budget={} blocks ({} MiB), state_reserve={} MiB, elastic-capacity={} tokens, requested runtime={} tokens{}; expert_residency={}; {}",
                    plan.total_bytes / (1 << 20),
                    plan.peak_used_bytes / (1 << 20),
                    plan.num_blocks,
                    plan.kv_bytes() / (1 << 20),
                    plan.state_reserve_bytes / (1 << 20),
                    capacity_tokens,
                    self.model_config.runtime_max_model_len,
                    if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
                        " (elastic ON)"
                    } else {
                        ""
                    },
                    crate::environ::Envs::dragha_engine_expert_residency(),
                    if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
                        "elastic capacity is logical; physical KV grows on demand"
                    } else {
                        "recommend DRAGHAENGINE_KV_ELASTIC_GROWTH=1; DRAGHAENGINE_LOW_VRAM_PROFILE=auto clamps context instead of failing"
                    }
                ),
            );
        }
        if plan.num_blocks == 0 {
            self.last_vram_profile = Some(plan.clone());
            return Err(plan.no_blocks_error());
        }
        self.last_vram_profile = Some(plan);
        Ok(effective_blocks)
    }

    /// A `load_format=cuda` worker needs a binary built with `--features cuda`.
    #[cfg(not(feature = "cuda"))]
    fn profile_device_blocks(&self) -> Result<usize, String> {
        Err("load_format=cuda requires a binary built with --features cuda".to_string())
    }

    /// Run the profile forward while sampling free VRAM; returns
    /// `(profile_ran, profile_error, min_free_bytes)`.
    #[cfg(feature = "cuda")]
    fn run_vram_profile(
        &mut self,
        device_id: i32,
        free_before: usize,
    ) -> Result<(bool, Option<String>, usize), String> {
        use crate::device::cuda::CudaDevice;

        if self.model_runner.model.is_none() {
            return Ok((
                false,
                Some("model not loaded; using the post-load free-VRAM baseline".to_string()),
                free_before,
            ));
        }

        let sampler = VramSampler::start(device_id, free_before, Duration::from_millis(1));
        let outcome = self.model_runner.profile_run_on_device(device_id);
        let (sampled_min, sampler_error) = sampler.finish();

        let mut profile_error = None;
        let profile_ran = match outcome {
            Ok(()) => true,
            Err(err) => {
                profile_error = Some(err);
                false
            }
        };
        if let Some(err) = sampler_error {
            profile_error = Some(match profile_error {
                Some(previous) => format!("{previous}; {err}"),
                None => err,
            });
        }

        // A post-run reading catches memory still held when the sampler stopped.
        let device = CudaDevice::new(device_id)
            .map_err(|e| format!("CUDA device {device_id} probe failed: {e}"))?;
        let (free_after, _) = device.mem_info().map_err(|e| {
            format!("post-profile free-VRAM measurement on device {device_id} failed: {e}")
        })?;
        // When the synthetic profile run itself fails (e.g. OOM on a tight card),
        // fall back to the post-load / post-cleanup free-VRAM baseline rather than
        // preserving transient peak-OOM readings from the aborted run.
        let min_free = if profile_ran {
            sampled_min.min(free_after).min(free_before)
        } else {
            free_after.min(free_before)
        };
        Ok((profile_ran, profile_error, min_free))
    }

    /// `init_cache_engine`: allocate the KV/state cache.
    ///
    /// `load_format=cuda` allocates persistent device buffers through
    /// [`CacheEngine::allocate_cuda_cache`]; everything else keeps the host
    /// layout used by the CPU graph.
    pub fn init_cache_engine(&mut self) -> Result<(), String> {
        if self.cache_config.num_gpu_blocks.unwrap_or(0) <= 0 {
            self.profile_num_available_blocks()?;
        }
        let num_gpu_blocks = self
            .cache_config
            .num_gpu_blocks
            .ok_or_else(|| "num_gpu_blocks not profiled".to_string())?
            .max(0) as usize;
        let max_num_seqs = self.scheduler_config.max_num_seqs.max(0) as usize;
        // The cache layout reads the decoder config (`gpt`), not the HF root.
        let gpt_cfg = crate::config::cache_gpt_cfg_with_mtp(
            &self.model_cfg,
            self.model_runner.has_native_mtp(),
        );
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut engine = CacheEngine::new(
            &mut self.cache_config,
            &gpt_cfg,
            max_num_seqs,
            self.model_config.load_format != "cuda",
            Some(num_gpu_blocks),
        )?;
        if self.model_config.load_format == "cuda" {
            #[cfg(feature = "cuda")]
            {
                let device_id = self.device_id()?;
                if crate::environ::Envs::dragha_engine_kv_elastic_growth() {
                    engine.elastic_plan = self.last_elastic_kv_plan.clone();
                }
                engine.allocate_cuda_cache(&mut self.cache_config, &gpt_cfg, device_id)?;
                if self.planned_prefix_cache_gpu_slots > 0 {
                    engine.init_pool_b_snapshot_pool(
                        self.planned_prefix_cache_gpu_slots,
                        Some(device_id),
                    )?;
                }
                self.configure_cuda_inference_runtime(device_id, &engine.gpu_cache);
                let (kv_bytes, state_bytes) = engine.allocated_bytes();
                let free_after = match crate::device::cuda::CudaDevice::new(device_id)
                    .and_then(|device| device.mem_info())
                {
                    Ok((free, _)) => format!("{} MiB", free / (1 << 20)),
                    Err(err) => format!("unavailable ({err})"),
                };
                let shown_blocks = if engine.gpu_cache.elastic_enabled {
                    engine.gpu_cache.committed_num_blocks
                } else {
                    num_gpu_blocks
                };
                crate::logger::init_logger("dragha_engine.worker").info(
                    file!(),
                    line!(),
                    &format!(
                        "persistent CUDA cache allocated: device={device_id}, \
                         kv={} MiB ({shown_blocks} blocks x {} B), state={} MiB, \
                         l2_persist={} MiB, free_after={free_after}",
                        kv_bytes / (1 << 20),
                        engine.block_bytes(),
                        state_bytes / (1 << 20),
                        self.gdn_l2_persisting_bytes / (1 << 20),
                    ),
                );
            }
            #[cfg(not(feature = "cuda"))]
            return Err(
                "load_format=cuda requires a binary built with --features cuda".to_string(),
            );
        } else if let Some(explicit_slots) =
            crate::environ::Envs::dragha_engine_prefix_cache_gpu_slots()
        {
            if explicit_slots > 0 {
                engine.init_pool_b_snapshot_pool(explicit_slots, None)?;
            }
        }
        self.model_runner
            .set_block_size(self.cache_config.block_size.max(1) as usize);
        self.gpu_cache = Some(engine.gpu_cache.clone());
        self.cache_engine = Some(engine);
        Ok(())
    }

    /// `warm_up_model`: invoke runtime hooks and capture decode CUDA graphs.
    pub fn warm_up_model(&mut self) {
        self.hooks.warm_up();
        if self.model_runner.use_cuda_graph {
            #[cfg(feature = "cuda")]
            if self.model_config.load_format == "cuda"
                && self.last_vram_profile.as_ref().is_none_or(|p| !p.profile_ran)
            {
                if let Ok(device_id) = self.device_id() {
                    if let Err(err) = self.model_runner.profile_run_on_device(device_id) {
                        crate::logger::print_error_line(&format!(
                            "pre-capture workspace warmup skipped: {err}"
                        ));
                    }
                }
            }
            if let Some(gpu_cache) = self.gpu_cache.clone() {
                match self.model_runner.try_capture_model(&gpu_cache) {
                    Ok(()) => {
                        if let Some(runner) = self.model_runner.cuda_graph_runner.as_ref() {
                            let buckets: Vec<usize> = runner
                                .graphs
                                .as_ref()
                                .map(|g| g.iter().map(|(b, _)| *b).collect())
                                .unwrap_or_default();
                            crate::logger::init_logger("dragha_engine.worker").info(
                                file!(),
                                line!(),
                                &format!(
                                    "CUDA graphs captured: buckets={buckets:?}, arena={} MiB",
                                    runner.planned_arena_bytes / (1 << 20),
                                ),
                            );
                        }
                    }
                    Err(err) => {
                        crate::logger::print_error_line(&format!(
                            "CUDA graph capture failed (falling back to eager): {err}"
                        ));
                    }
                }
            }
        }
    }

    /// GPU state cache bytes (`driver_worker.cache_engine.gpu_states`).
    pub fn gpu_states(&self) -> Option<&[u8]> {
        self.cache_engine.as_ref().map(|e| e.gpu_states.as_slice())
    }

    /// Execute CoW state/block clones and zeroing on the worker's cache engine.
    pub fn clone_and_zero_states_and_blocks(
        &mut self,
        clone_states: &[i32],
        clone_blocks: &[i32],
        zero_states: &[i32],
    ) -> Result<(Vec<i32>, Vec<i32>), String> {
        let Some(engine) = self.cache_engine.as_mut() else {
            return Ok((Vec::new(), Vec::new()));
        };
        engine.clone_and_zero_states_and_blocks(clone_states, clone_blocks, zero_states)
    }

    /// Copy one physical KV block (`src_block -> dst_block`) on the worker's cache engine,
    /// ordered asynchronously on the model compute stream when available.
    pub fn clone_single_block(&mut self, src_block: usize, dst_block: usize) -> Result<(), String> {
        let compute_stream = self.model_runner.compute_stream_raw();
        let Some(engine) = self.cache_engine.as_mut() else {
            return Ok(());
        };
        engine.clone_single_block_on_stream(src_block, dst_block, compute_stream)
    }

    /// Capacity (in slots) of the GPU-resident Pool B prefix-cache snapshot slab.
    pub fn pool_b_snapshot_pool_capacity(&self) -> usize {
        self.cache_engine
            .as_ref()
            .map_or(0, |e| e.pool_b_snapshot_pool_capacity())
    }

    /// Allocate one free slot from the GPU-resident Pool B prefix-cache slab.
    pub fn allocate_pool_b_snapshot_slot(&mut self) -> Option<usize> {
        self.cache_engine
            .as_mut()
            .and_then(|e| e.allocate_pool_b_snapshot_slot())
    }

    /// Return a GPU-resident Pool B snapshot slot to the free list.
    pub fn free_pool_b_snapshot_slot(&mut self, snap_slot: usize) {
        if let Some(engine) = self.cache_engine.as_mut() {
            engine.free_pool_b_snapshot_slot(snap_slot);
        }
    }

    /// Capture active Pool B `state_slot` into GPU-resident snapshot slot `snap_slot`
    /// via async D2D copy on `compute_stream` (no PCIe, no host sync).
    pub fn capture_pool_b_to_gpu_slot(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
    ) -> Result<(), String> {
        // Note: on CUDA, prefill graph side streams (if any) must order before
        // compute_stream reads state_slot; `sync_prefill_pending` is a no-op
        // unless an unsynced graphed intermediate chunk ran on a side stream.
        self.model_runner.sync_prefill_pending()?;
        let compute_stream = self.model_runner.compute_stream_raw();
        let Some(engine) = self.cache_engine.as_mut() else {
            return Err("cache_engine not initialized".into());
        };
        engine.capture_pool_b_to_gpu_slot_on_stream(state_slot, snap_slot, compute_stream)
    }

    /// Restore GPU-resident snapshot slot `snap_slot` into active Pool B `state_slot`
    /// via async D2D copy on `compute_stream` (no PCIe, no host sync).
    pub fn restore_pool_b_from_gpu_slot(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
    ) -> Result<(), String> {
        let compute_stream = self.model_runner.compute_stream_raw();
        let Some(engine) = self.cache_engine.as_mut() else {
            return Err("cache_engine not initialized".into());
        };
        engine.restore_pool_b_from_gpu_slot_on_stream(state_slot, snap_slot, compute_stream)
    }

    /// Physically committed KV blocks (== logical count when not elastic).
    pub fn committed_kv_blocks(&self) -> usize {
        self.cache_engine
            .as_ref()
            .map_or(0, |e| e.gpu_cache.committed_num_blocks)
    }

    /// Grow the elastic KV pool to at least `target_blocks` (chunk-rounded,
    /// budget-capped). Err, never panic, on failure.
    pub fn grow_kv_cache(&mut self, target_blocks: usize) -> Result<usize, String> {
        let committed = {
            let engine = self
                .cache_engine
                .as_mut()
                .ok_or("grow_kv_cache before init_cache_engine")?;
            engine.grow_kv_cache(target_blocks)?
        };
        self.gpu_cache = self.cache_engine.as_ref().map(|e| e.gpu_cache.clone());
        Ok(committed)
    }

    /// Reclaim the unused tail of the elastic KV pool down to `keep_blocks`.
    /// Returns `(new_committed_blocks, bytes_unmapped)`; never unmaps live blocks.
    pub fn shrink_kv_cache(&mut self, keep_blocks: usize) -> Result<(usize, usize), String> {
        let result = {
            let engine = self
                .cache_engine
                .as_mut()
                .ok_or("shrink_kv_cache before init_cache_engine")?;
            engine.shrink_kv_cache(keep_blocks)?
        };
        self.gpu_cache = self.cache_engine.as_ref().map(|e| e.gpu_cache.clone());
        Ok(result)
    }

    /// Ensure at least `required_blocks` are committed; returns whether it grew.
    /// No-op (fast path) unless `DRAGHAENGINE_KV_ELASTIC_GROWTH` is on.
    pub fn ensure_kv_blocks_committed(
        &mut self,
        required_blocks: usize,
    ) -> Result<bool, String> {
        if !crate::environ::Envs::dragha_engine_kv_elastic_growth() {
            return Ok(false);
        }
        let before = self.committed_kv_blocks();
        if required_blocks <= before {
            return Ok(false);
        }
        let after = self.grow_kv_cache(required_blocks)?;
        crate::logger::init_logger("dragha_engine.worker").info(
            file!(),
            line!(),
            &format!("elastic KV grow: committed {before} -> {after} blocks"),
        );
        Ok(after > before)
    }

    /// Capture a Pool B (or fallback) state snapshot for `state_slot`,
    /// ordered against the model compute stream when the backend exposes one.
    pub fn capture_pool_b_snapshot(&self, state_slot: usize) -> Result<Vec<u8>, String> {
        // Device state must be stable before the snapshot D2H: drain any
        // deferred prefill work (e.g. graphed chunks on side streams).
        self.model_runner.sync_prefill_pending()?;
        let Some(engine) = self.cache_engine.as_ref() else {
            return Ok(Vec::new());
        };
        engine.capture_pool_b_snapshot_on_stream(
            state_slot,
            self.model_runner.compute_stream_raw(),
        )
    }

    /// Restore a Pool B (or fallback) state snapshot into `state_slot`,
    /// ordered against the model compute stream when the backend exposes one.
    pub fn restore_pool_b_snapshot(&mut self, state_slot: usize, data: &[u8]) -> Result<(), String> {
        let compute_stream = self.model_runner.compute_stream_raw();
        let Some(engine) = self.cache_engine.as_mut() else {
            return Ok(());
        };
        engine.restore_pool_b_snapshot_on_stream(state_slot, data, compute_stream)
    }

    /// Number of state slots (for `state_manager` construction).
    pub fn num_state_seqs(&self) -> usize {
        self.cache_config
            .num_state_seqs
            .map(|v| v.max(0) as usize)
            .unwrap_or_else(|| {
                get_num_state_slots(self.scheduler_config.max_num_seqs.max(0) as usize)
            })
    }

    /// One Forward → Sample round. The engine drives `pre_sampler_sync` and the
    /// post-process phases around this call.
    pub fn execute_forward_and_sample(
        &mut self,
        is_prompt: bool,
        is_placeholder: bool,
        seq_metadata_list: Vec<SequenceMetadata>,
        scheduler_outputs: &SchedulerOutputs,
    ) -> Result<WorkerStepState, String> {
        self.hooks.before_step();
        // Move the cache interface out so `&mut self` (model runner) and the
        // cache borrow do not alias; it is restored even on error.
        let gpu_cache = self
            .gpu_cache
            .take()
            .ok_or_else(|| "init_cache_engine() must run before execute".to_string())?;
        let result = self.execute_forward_and_sample_inner(
            is_prompt,
            is_placeholder,
            seq_metadata_list,
            scheduler_outputs,
            &gpu_cache,
        );
        self.gpu_cache = Some(gpu_cache);
        self.hooks.after_step();
        result
    }

    fn execute_forward_and_sample_inner(
        &mut self,
        is_prompt: bool,
        is_placeholder: bool,
        seq_metadata_list: Vec<SequenceMetadata>,
        scheduler_outputs: &SchedulerOutputs,
        gpu_cache: &GPUCacheInterface,
    ) -> Result<WorkerStepState, String> {
        let total_q = if is_placeholder {
            None
        } else if is_prompt {
            Some(seq_metadata_list.iter().map(|s| s.seqlen_q).sum())
        } else {
            Some(scheduler_outputs.num_batched_tokens.max(0) as usize)
        };

        let seqs = if is_placeholder {
            vec![self.model_runner._placeholder_seq_metadata(is_prompt)]
        } else {
            seq_metadata_list
        };

        let fwd_start = std::time::Instant::now();
        let main = self
            .model_runner
            .execute_main_model(&seqs, gpu_cache, total_q)?;
        let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
        let graph_size = main.graph_size;
        let sample_start = std::time::Instant::now();
        let sampler_output = self.model_runner.execute_sample(
            &seqs,
            &main.input_metadata,
            &main.model_output,
            gpu_cache,
        )?;
        let sample_ms = sample_start.elapsed().as_secs_f64() * 1000.0;

        let mut state = WorkerStepState::new(
            seqs,
            Some(scheduler_outputs.clone()),
            sampler_output,
            is_prompt,
            is_placeholder,
            graph_size,
        );
        state.forward_ms = Some(forward_ms);
        state.sample_ms = Some(sample_ms);
        if std::env::var("DRAGHAENGINE_PHASE_TIMING").is_ok() && is_prompt {
            eprintln!("[phase-fwdsmpl] forward_ms={:.1} sample_ms={:.1}", forward_ms, sample_ms);
        }
        Ok(state)
    }

    /// Whether the loaded model backend has an active DFlash 2 block speculative drafter.
    pub fn has_dflash2(&self) -> bool {
        self.model_runner.has_dflash2()
    }

    /// Block size of the active DFlash 2 drafter (`0` when inactive).
    pub fn dflash2_block_size(&self) -> usize {
        self.model_runner.dflash2_block_size()
    }

    /// Reset the DFlash 2 KV ring metadata for `state_slot`.
    pub fn dflash2_reset_slot(&mut self, state_slot: usize) {
        self.model_runner.dflash2_reset_slot(state_slot);
    }

    /// Snapshot the DFlash 2 KV ring for `state_slot` into host memory (for prefix caching).
    pub fn dflash2_snapshot_slot(
        &self,
        state_slot: usize,
    ) -> Result<Option<crate::model_executor::models::qwen4::dflash2::DFlash2RingSnapshot>, String>
    {
        self.model_runner.dflash2_snapshot_slot(state_slot)
    }

    /// Restore a previously snapshotted DFlash 2 KV ring into `state_slot`.
    pub fn dflash2_restore_slot(
        &mut self,
        state_slot: usize,
        snap: &crate::model_executor::models::qwen4::dflash2::DFlash2RingSnapshot,
    ) -> Result<(), String> {
        self.model_runner.dflash2_restore_slot(state_slot, snap)
    }

    /// Whether a ZOS-deferred previous step state is pending.
    pub fn has_prev_step_state(&self) -> bool {
        self.prev_step_state.is_some()
    }

    /// Execute one DFlash 2 block speculative decode step (draft + multi-token
    /// verify + exact Pool B commit), updating `scheduler_outputs.seqlens_q` to
    /// `block_size` for `Scheduler::process_outputs`.
    pub fn execute_dflash2_decode_step(
        &mut self,
        seq_metadata_list: Vec<SequenceMetadata>,
        scheduler_outputs: &mut SchedulerOutputs,
        eos_token_id: i32,
        max_model_len: i32,
    ) -> Result<WorkerStepState, String> {
        self.hooks.before_step();
        let gpu_cache = self
            .gpu_cache
            .take()
            .ok_or_else(|| "init_cache_engine() must run before execute".to_string())?;
        let fwd_start = std::time::Instant::now();
        let res = self.model_runner.execute_dflash2_decode_step(
            &seq_metadata_list,
            &gpu_cache,
            eos_token_id,
            max_model_len,
        );
        self.gpu_cache = Some(gpu_cache);
        self.hooks.after_step();
        let (sampler_output, block_size) = res?;
        let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
        for q in &mut scheduler_outputs.seqlens_q {
            *q = block_size as i32;
        }
        scheduler_outputs.num_batched_tokens = (seq_metadata_list.len() * block_size) as i32;
        let mut state = WorkerStepState::new(
            seq_metadata_list,
            Some(scheduler_outputs.clone()),
            sampler_output,
            false,
            false,
            0,
        );
        state.forward_ms = Some(forward_ms);
        state.sample_ms = Some(0.0);
        Ok(state)
    }

    /// Whether the loaded model backend has an active checkpoint-bundled native Qwen4 MTP drafter.
    pub fn has_native_mtp(&self) -> bool {
        self.model_runner.has_native_mtp()
    }

    /// Configured speculative draft steps (`K`, e.g. `2`) for the active native MTP drafter (`0` when inactive).
    pub fn native_mtp_spec_steps(&self) -> usize {
        self.model_runner.native_mtp_spec_steps()
    }

    /// True when tiered QSA KV paging is active; speculative verify steps are
    /// incompatible with tiered KV and must fall back to normal decode.
    pub fn tiered_kv_active(&self) -> bool {
        self.cache_engine
            .as_ref()
            .is_some_and(|c| c.tiered_kv_active())
    }

    /// Reset native MTP per-slot state for `state_slot`.
    pub fn native_mtp_reset_slot(&mut self, state_slot: usize) {
        self.model_runner.native_mtp_reset_slot(state_slot);
    }

    /// Snapshot native MTP per-slot pre-final-mixer `multi_hidden` (`[8192]` BF16) for prefix caching.
    pub fn native_mtp_snapshot_slot(&self, state_slot: usize) -> Result<Option<Vec<u8>>, String> {
        self.model_runner.native_mtp_snapshot_slot(state_slot)
    }

    /// Restore a previously snapshotted native MTP `multi_hidden` (`[8192]` BF16) into `state_slot`.
    pub fn native_mtp_restore_slot(
        &mut self,
        state_slot: usize,
        hidden_bytes: &[u8],
    ) -> Result<(), String> {
        self.model_runner
            .native_mtp_restore_slot(state_slot, hidden_bytes)
    }

    /// Async GPU-to-GPU snapshot of native MTP `slot_last_hidden[state_slot]` into `snap_slot`.
    pub fn native_mtp_snapshot_slot_to_gpu(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
    ) -> Result<bool, String> {
        self.model_runner
            .native_mtp_snapshot_slot_to_gpu(state_slot, snap_slot)
    }

    /// Async GPU-to-GPU restore of native MTP `slot_last_hidden[state_slot]` from `snap_slot`.
    pub fn native_mtp_restore_slot_from_gpu(
        &mut self,
        state_slot: usize,
        snap_slot: usize,
    ) -> Result<bool, String> {
        self.model_runner
            .native_mtp_restore_slot_from_gpu(state_slot, snap_slot)
    }

    /// Execute one native Qwen4 MTP-K speculative decode step (draft + multi-token
    /// verify + exact commit/rollback), updating `scheduler_outputs.seqlens_q` to
    /// `spec_steps + 1` for `Scheduler::process_outputs`.
    pub fn execute_native_mtp_decode_step(
        &mut self,
        seq_metadata_list: Vec<SequenceMetadata>,
        scheduler_outputs: &mut SchedulerOutputs,
        eos_token_id: i32,
        max_model_len: i32,
    ) -> Result<WorkerStepState, String> {
        self.hooks.before_step();
        let gpu_cache = self
            .gpu_cache
            .take()
            .ok_or_else(|| "init_cache_engine() must run before execute".to_string())?;
        let fwd_start = std::time::Instant::now();
        let res = self.model_runner.execute_native_mtp_decode_step(
            &seq_metadata_list,
            &gpu_cache,
            eos_token_id,
            max_model_len,
        );
        self.gpu_cache = Some(gpu_cache);
        self.hooks.after_step();
        let (sampler_output, block_size) = res?;
        let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
        for q in &mut scheduler_outputs.seqlens_q {
            *q = block_size as i32;
        }
        scheduler_outputs.num_batched_tokens = (seq_metadata_list.len() * block_size) as i32;
        let mut state = WorkerStepState::new(
            seq_metadata_list,
            Some(scheduler_outputs.clone()),
            sampler_output,
            false,
            false,
            0,
        );
        state.forward_ms = Some(forward_ms);
        state.sample_ms = Some(0.0);
        Ok(state)
    }

    /// `take_prev_step_state`: pop the deferred decode state.
    pub fn take_prev_step_state(&mut self) -> Option<WorkerStepState> {
        self.prev_step_state.take()
    }

    /// Defer this decode step's post-process (ZOS only).
    pub fn set_prev_step_state(&mut self, state: WorkerStepState) {
        self.prev_step_state = Some(state);
    }

    /// Whether the current step must be post-processed immediately.
    pub fn post_process_now(&self, is_prompt: bool) -> bool {
        is_prompt
            || !Envs::dragha_engine_zero_overhead_scheduling()
            || self.has_dflash2()
            || self.has_native_mtp()
            || self.model_runner.nextn > 0
    }

    /// `maybe_gc_collect`. FIXME(gpu): `torch.cuda.empty_cache()` is device work.
    pub fn maybe_gc_collect(&mut self) {
        self.hooks.maybe_gc_collect();
    }

    /// `flush_inflight_reqs`: return the ZOS-deferred state, if any.
    pub fn flush_inflight_reqs(&mut self) -> Option<WorkerStepState> {
        self.prev_step_state.take()
    }

    /// Collectively synchronize the world before coordinated teardown.
    pub fn synchronize_distributed(&self) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        {
            if let Some(state) = self.cuda_parallel_state.as_ref() {
                state.world.comm.try_barrier().map_err(|err| {
                    format!("rank {} stop barrier failed: {err}", self.global_rank)
                })?;
            }
        }
        Ok(())
    }

    /// Release rank-local CUDA state without entering a collective.
    /// `CudaComm` destroys its NCCL communicator and stream when the last
    /// world/subgroup handle is released.
    pub fn shutdown_distributed(&mut self) {
        #[cfg(feature = "cuda")]
        {
            if let Some(stream) = self.gdn_l2_stream.take() {
                let _ = stream.clear_l2_persistence_window();
            }
            if self.gdn_l2_persisting_bytes > 0 {
                if let Ok(device_id) = self.device_id() {
                    if let Ok(device) = crate::device::cuda::CudaDevice::new(device_id) {
                        let _ = device.reset_persisting_l2_cache();
                    }
                }
                self.gdn_l2_persisting_bytes = 0;
            }
            self.cuda_parallel_state = None;
        }
    }

    /// Configure CUDA 13 stream-ordered default memory pool retention and pin
    /// `gdn_ssm_state` in the persisting L2 cache set-aside when supported.
    #[cfg(feature = "cuda")]
    fn configure_cuda_inference_runtime(
        &mut self,
        device_id: i32,
        gpu_cache: &GPUCacheInterface,
    ) {
        use crate::device::cuda::{CudaDevice, CudaStream};

        let Ok(device) = CudaDevice::new(device_id) else {
            return;
        };
        let logger = crate::logger::init_logger("dragha_engine.worker");
        match device.configure_default_mem_pool_for_inference(u64::MAX) {
            Ok(threshold) => {
                logger.info(
                    file!(),
                    line!(),
                    &format!("configured CUDA default mem pool release threshold={threshold}"),
                );
            }
            Err(err) => {
                logger.warning(
                    file!(),
                    line!(),
                    &format!("skipping CUDA default mem pool tuning on device {device_id}: {err}"),
                );
            }
        }

        let Some(gdn_ssm_buf) = gpu_cache.cuda_gdn_ssm_buffer() else {
            return;
        };
        if gdn_ssm_buf.byte_len == 0 || gdn_ssm_buf.ptr == 0 {
            return;
        }
        let l2_enabled_by_policy = matches!(
            std::env::var("DRAGHAENGINE_L2_PERSIST").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        );
        let supports_l2 = device
            .properties()
            .map(|p| p.supports_l2_persistence())
            .unwrap_or(false)
            && l2_enabled_by_policy;
        if !supports_l2 {
            return;
        }

        match device.configure_persisting_l2_cache(gdn_ssm_buf.byte_len) {
            Ok(configured_bytes) if configured_bytes > 0 => {
                if self.gdn_l2_stream.is_none() {
                    if let Ok(stream) = CudaStream::new() {
                        self.gdn_l2_stream = Some(stream);
                    }
                }
                if let Some(stream) = &self.gdn_l2_stream {
                    let window_bytes = gdn_ssm_buf.byte_len.min(configured_bytes);
                    match stream.set_l2_persistence_window(gdn_ssm_buf.ptr, window_bytes, 1.0) {
                        Ok(()) => {
                            self.gdn_l2_persisting_bytes = window_bytes;
                        }
                        Err(err) => {
                            logger.warning(
                                file!(),
                                line!(),
                                &format!("L2 persistence window on gdn_ssm_state failed: {err}"),
                            );
                        }
                    }
                }
            }
            Ok(_) => {}
            Err(err) => {
                logger.warning(
                    file!(),
                    line!(),
                    &format!("persisting L2 cache limit setup skipped: {err}"),
                );
            }
        }
    }

    /// Run one worker lifecycle command, shared by the local rank coordinator
    /// and the single-worker shared-memory command loop.
    pub fn handle_command(&mut self, command: WorkerCommand) -> WorkerReply {
        match command {
            WorkerCommand::LoadModel { skip_load } => match self.load_model(skip_load) {
                Ok(()) => WorkerReply::Ok,
                Err(message) => WorkerReply::Error { message },
            },
            WorkerCommand::ProfileBlocks => match self.profile_num_available_blocks() {
                Ok(blocks) => WorkerReply::Blocks { blocks },
                Err(message) => WorkerReply::Error { message },
            },
            WorkerCommand::InitCache => match self.init_cache_engine() {
                Ok(()) => WorkerReply::Ok,
                Err(message) => WorkerReply::Error { message },
            },
            WorkerCommand::WarmUp => {
                self.warm_up_model();
                WorkerReply::Ok
            }
            WorkerCommand::Barrier => match self.synchronize_distributed() {
                Ok(()) => WorkerReply::Ok,
                Err(message) => WorkerReply::Error { message },
            },
            WorkerCommand::PlaceholderForward { is_prompt } => {
                let placeholder = self.model_runner._placeholder_seq_metadata(is_prompt);
                match self.gpu_cache.as_ref() {
                    None => WorkerReply::Error {
                        message: "cache not initialised".into(),
                    },
                    Some(cache) => match self.model_runner.execute_main_model(
                        &[placeholder],
                        cache,
                        None,
                    ) {
                        Ok(main) => WorkerReply::Forward {
                            num_tokens: main.model_output.num_tokens,
                            graph_size: main.graph_size,
                        },
                        Err(message) => WorkerReply::Error { message },
                    },
                }
            }
            WorkerCommand::Stop => {
                self.shutdown_distributed();
                WorkerReply::Ok
            }
        }
    }

    /// CPU command loop over `crate::shared_memory`.
    ///
    /// Buffer layout: `[u32 request_len][request bytes]` at offset 0 and
    /// `[u32 reply_len][reply bytes]` at [`REPLY_OFFSET`]. The Python ZMQ
    /// pub/sub and overflow channels are `FIXME(device)`.
    pub fn command_loop(
        &mut self,
        shm: &SharedMemory,
        hooks: &mut dyn GpuLaunchHooks,
    ) -> Result<(), String> {
        loop {
            let Some(frame) = read_frame(shm, 0, MAX_FRAME_BYTES)? else {
                return Ok(());
            };
            // Consume the frame so a second `command_loop` call does not replay
            // the same command.
            clear_frame(shm, 0)?;
            let command: WorkerCommand = serde_json::from_slice(&frame)
                .map_err(|err| format!("bad worker command: {err}"))?;
            let stop = matches!(command, WorkerCommand::Stop);
            let reply = self.handle_command(command);
            if stop {
                write_frame(shm, REPLY_OFFSET, &reply)?;
                return Ok(());
            }
            hooks.after_step();
            write_frame(shm, REPLY_OFFSET, &reply)?;
        }
    }
}

/// Reply area offset inside the worker shared-memory region.
pub const REPLY_OFFSET: usize = 1 << 20;
/// Maximum frame payload accepted by the CPU command loop.
pub const MAX_FRAME_BYTES: usize = 1 << 20;
const FRAME_HEADER: usize = 4;

/// Worker command protocol.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "cmd")]
pub enum WorkerCommand {
    LoadModel { skip_load: bool },
    ProfileBlocks,
    InitCache,
    WarmUp,
    Barrier,
    PlaceholderForward { is_prompt: bool },
    Stop,
}

/// Worker reply protocol.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "reply")]
pub enum WorkerReply {
    Ok,
    Error {
        message: String,
    },
    Blocks {
        blocks: usize,
    },
    Forward {
        num_tokens: usize,
        graph_size: usize,
    },
}

fn read_frame(
    shm: &SharedMemory,
    offset: usize,
    max_len: usize,
) -> Result<Option<Vec<u8>>, String> {
    let guard = shm
        .buf()
        .ok_or_else(|| "shared memory is closed".to_string())?;
    let buf = &guard[..];
    if offset + FRAME_HEADER > buf.len() {
        return Err("shared memory region too small for a frame header".into());
    }
    let len = u32::from_le_bytes(buf[offset..offset + FRAME_HEADER].try_into().unwrap()) as usize;
    if len == 0 {
        return Ok(None);
    }
    if len > max_len || offset + FRAME_HEADER + len > buf.len() {
        return Err(format!("frame length {len} exceeds shared memory region"));
    }
    Ok(Some(
        buf[offset + FRAME_HEADER..offset + FRAME_HEADER + len].to_vec(),
    ))
}

fn write_frame<T: Serialize>(shm: &SharedMemory, offset: usize, value: &T) -> Result<(), String> {
    let payload = serde_json::to_vec(value).map_err(|err| err.to_string())?;
    let mut guard = shm
        .buf()
        .ok_or_else(|| "shared memory is closed".to_string())?;
    let buf = &mut guard[..];
    if offset + FRAME_HEADER + payload.len() > buf.len() {
        return Err("frame does not fit in shared memory".into());
    }
    buf[offset..offset + FRAME_HEADER].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    buf[offset + FRAME_HEADER..offset + FRAME_HEADER + payload.len()].copy_from_slice(&payload);
    Ok(())
}

/// Mark a frame slot as empty (`len = 0`).
fn clear_frame(shm: &SharedMemory, offset: usize) -> Result<(), String> {
    let mut guard = shm
        .buf()
        .ok_or_else(|| "shared memory is closed".to_string())?;
    let buf = &mut guard[..];
    if offset + FRAME_HEADER > buf.len() {
        return Err("shared memory region too small for a frame header".into());
    }
    buf[offset..offset + FRAME_HEADER].copy_from_slice(&0u32.to_le_bytes());
    Ok(())
}

/// Write a command frame (writer side of the loop; test/entry-point helper).
pub fn send_command(shm: &SharedMemory, command: &WorkerCommand) -> Result<(), String> {
    write_frame(shm, 0, command)
}

/// Read the reply frame written at [`REPLY_OFFSET`].
pub fn read_reply(shm: &SharedMemory) -> Result<Option<WorkerReply>, String> {
    match read_frame(shm, REPLY_OFFSET, MAX_FRAME_BYTES)? {
        None => Ok(None),
        Some(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|err| format!("bad worker reply: {err}")),
    }
}

// ---------------------------------------------------------------------------
// CUDA graph execution decision (TASK-014)
// ---------------------------------------------------------------------------

/// Whether the worker runs a step through CUDA graph replay or eager mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepExecutionMode {
    Eager,
    CudaGraphReplay,
}

impl StepExecutionMode {
    pub fn select(
        use_cuda_graph: bool,
        captured: bool,
        device_kind: crate::device::DeviceKind,
    ) -> Self {
        if use_cuda_graph && captured && device_kind == crate::device::DeviceKind::Cuda {
            Self::CudaGraphReplay
        } else {
            Self::Eager
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::arg_utils::CacheConfig;
    use crate::engine::scheduler::SchedulerOutputs;
    use crate::model_executor::model_metadata_utils::test_support;
    use crate::worker::model_runner::get_nextn_pad_token_ids;
    #[cfg(feature = "cuda")]
    use serde_json::json;

    /// Minimal worker for cache/profile tests; `load_format` selects the path.
    fn test_worker(load_format: &str) -> Worker {
        // SWA-style layer: the cache layout rejects full attention and the
        // compressor rejects APE checkpoints, so the fixture uses an APE-free
        // sliding-window layer.
        test_worker_with_cfg(load_format, test_support::swa_cfg(32, 1, 8))
    }

    /// Worker over an explicit decoder config (the device profile needs paged
    /// KV, which the SWA-only fixture above does not have).
    fn test_worker_with_cfg(load_format: &str, cfg: crate::attrdict::AttrDict) -> Worker {
        let model_config = ModelConfig::new(
            "cfg",
            "cfg",
            false,
            load_format,
            0,
            4,
            None,
            None,
            Some(64),
            Some(64),
            0,
            "cfg",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal).unwrap();
        let scheduler = SchedulerConfig {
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
        Worker::new(
            EngineType::Normal,
            model_config,
            cfg,
            parallel,
            scheduler,
            cache,
            0,
            0,
            "tcp://127.0.0.1:0".to_string(),
            true,
        )
    }

    /// One compressed-attention layer (`kv_compress_ratio = 2`), i.e. a config
    /// with real paged KV bytes.
    #[cfg(feature = "cuda")]
    fn compressed_cfg(n_layer: usize) -> crate::attrdict::AttrDict {
        let mut cfg = test_support::default_cfg(64, n_layer);
        cfg.set("use_ape", json!(false));
        let list = (0..n_layer)
            .map(|_| {
                json!({"cfg": {
                    "kv_compress_ratio": 2,
                    "sink_mode": "",
                    "index_topk": 0
                }})
            })
            .chain(std::iter::once(json!({})))
            .collect::<Vec<_>>();
        cfg.set("attn_module_list", serde_json::Value::Array(list));
        cfg.set("window_size", json!([4, 4]));
        cfg
    }

    #[test]
    fn step_execution_mode_requires_graph_and_cuda() {
        use crate::device::DeviceKind;
        assert_eq!(
            StepExecutionMode::select(true, true, DeviceKind::Cuda),
            StepExecutionMode::CudaGraphReplay
        );
        assert_eq!(
            StepExecutionMode::select(true, false, DeviceKind::Cuda),
            StepExecutionMode::Eager
        );
        assert_eq!(
            StepExecutionMode::select(true, true, DeviceKind::Cpu),
            StepExecutionMode::Eager
        );
    }

    #[test]
    fn dummy_load_keeps_the_cpu_block_budget() {
        let mut worker = test_worker("dummy");
        assert_eq!(
            worker.profile_num_available_blocks().unwrap(),
            worker.cpu_num_gpu_blocks
        );
    }

    #[test]
    fn multi_rank_block_budget_requires_initialized_process_groups() {
        let mut worker = test_worker("dummy");
        worker.parallel_config = ParallelConfig::new(2, 1, 1, 0, 0, 0, EngineType::Normal).unwrap();
        worker.rank_topology = RankTopology::build(&worker.parallel_config, 0).unwrap();
        worker.global_rank = worker.rank_topology.global_rank;
        worker.dp_rank = worker.rank_topology.dp_rank;
        let err = worker.profile_num_available_blocks().unwrap_err();
        // Without `--features cuda` the not-NCCL guard fires first; with the
        // feature (and no GPUs) the all-reduce path demands initialized
        // process groups. Both rejections are correct for this fixture.
        assert!(
            err.contains("process groups") || err.contains("CUDA/NCCL build"),
            "{err}"
        );
    }

    #[test]
    fn explicit_block_count_always_wins() {
        let mut worker = test_worker("dummy");
        worker.cache_config.num_gpu_blocks = Some(17);
        assert_eq!(worker.profile_num_available_blocks().unwrap(), 17);
    }

    #[test]
    fn elastic_off_is_identical_to_baseline() {
        let plan =
            plan_device_vram(0, 1000 * MIB, 400 * MIB, 400 * MIB, 0.9, MIB, 100 * MIB).unwrap();
        assert_eq!(plan.num_blocks, 200);
        assert!(plan.elastic.is_none());
        assert_eq!(effective_block_count(&plan), plan.num_blocks);
    }

    #[test]
    fn elastic_plan_serves_1m_context_on_a_small_budget() {
        // ~35 GiB card, 0.9 util, ~20 GiB resident => ~11.4 GiB KV budget.
        let plan = plan_device_vram(
            0,
            35_840 * MIB,
            15_000 * MIB,
            15_000 * MIB,
            0.9,
            1_320_960,
            0,
        )
        .unwrap();
        let elastic = plan_elastic_kv(&plan, 64, 1_000_000, 512).unwrap();
        assert!(elastic.logical_blocks > elastic.budget_blocks);
        assert!((elastic.logical_blocks - 1) * 64 >= 1_000_000);
        assert!(elastic.initial_bytes() <= 512 * MIB); // one chunk committed
        assert!(elastic.initial_bytes() < elastic.logical_bytes() / 10);
        assert_eq!(elastic.max_model_len_tokens, 1_000_000);
    }

    #[test]
    fn elastic_plan_chunk_rounding_and_overflow_guards() {
        // Budget 3600 MiB (0.9 x 4000) minus 3000 MiB used leaves exactly one
        // 600 MiB block — a block larger than the 512 MiB grow chunk.
        let big_block = plan_device_vram(0, 4000 * MIB, 1000 * MIB, 1000 * MIB, 0.9, 600 * MIB, 0)
            .unwrap();
        assert_eq!(big_block.num_blocks, 1);
        let e = plan_elastic_kv(&big_block, 64, 4096, 512).unwrap();
        assert_eq!(e.grow_chunk_blocks, 1); // block larger than chunk
        assert_eq!(e.grow_chunk_bytes, 600 * MIB);
        assert!(plan_elastic_kv(&big_block, 0, 4096, 512)
            .unwrap_err()
            .contains("block_size"));
        assert!(plan_elastic_kv(&big_block, 64, 0, 512)
            .unwrap_err()
            .contains("max_model_len"));
        assert!(plan_elastic_kv(&big_block, 64, usize::MAX, 512).is_ok()); // div_ceil(64) + 1 fits
        assert!(plan_elastic_kv(&big_block, 1, usize::MAX, 512)
            .unwrap_err()
            .contains("overflow"));
        assert!(plan_elastic_kv(&big_block, 64, 4096, 0).is_err());
        assert!(plan_elastic_kv(&big_block, 64, 4096, 16_385).is_err());
    }

    #[test]
    fn elastic_plan_with_layout_caps_budget_for_vmm_granularity_overhead() {
        // 4000 MiB total, 1000 MiB used, 0.9 util => 2600 MiB available for KV.
        // Two disjoint 2 MiB slices: each block maps 2 MiB per slice = 4 MiB/block.
        // block_bytes = 1.5 MiB nominal -> nominal budget = 1733 blocks, but
        // granularity-aligned physical bytes hit the 2600 MiB budget sooner.
        let plan = plan_device_vram(
            0,
            4000 * MIB,
            1000 * MIB,
            1000 * MIB,
            0.9,
            3 * MIB / 2,
            0,
        )
        .unwrap();
        let slices = [(0usize, MIB), (100 * MIB, MIB / 2)];
        let no_gran = plan_elastic_kv(&plan, 64, 4096, 512).unwrap();
        let with_gran =
            plan_elastic_kv_with_layout(&plan, 64, 4096, 512, &slices, 2 * MIB).unwrap();
        assert!(with_gran.budget_blocks <= no_gran.budget_blocks);
        assert!(with_gran.initial_blocks >= 1);
        assert!(with_gran.initial_blocks <= with_gran.budget_blocks);
        assert!(with_gran.grow_chunk_blocks <= with_gran.budget_blocks);
        let phys = crate::worker::cache_engine::elastic_physical_bytes(
            Some(&slices),
            3 * MIB / 2,
            0,
            with_gran.budget_blocks,
            2 * MIB,
        )
        .unwrap();
        assert!(phys <= 2600 * MIB, "phys={phys} exceeds available budget");
    }

    #[test]
    fn elastic_plan_with_layout_errors_when_granularity_floor_exceeds_budget() {
        // 1 MiB available KV budget, 30 slices x 2 MiB granularity = 60 MiB/block.
        let plan = plan_device_vram(0, 100 * MIB, 10 * MIB, 10 * MIB, 1.0, MIB, 9 * MIB).unwrap();
        assert_eq!(plan.num_blocks, 1);
        let slices: Vec<(usize, usize)> = (0..30).map(|i| (i * 100 * MIB, 100)).collect();
        let err = plan_elastic_kv_with_layout(&plan, 64, 4096, 512, &slices, 2 * MIB).unwrap_err();
        assert!(err.contains("granularity"), "{err}");
        assert!(err.contains("Pool A slices"), "{err}");
    }

    #[test]
    fn elastic_plan_zero_budget_is_graceful_error() {
        let zero =
            plan_device_vram(0, 1000 * MIB, 400 * MIB, 400 * MIB, 0.9, 1024 * MIB, 100 * MIB)
                .unwrap();
        assert_eq!(zero.num_blocks, 0);
        let err = plan_elastic_kv(&zero, 64, 4096, 512).unwrap_err();
        assert!(err.contains("0 blocks"), "{err}");
    }

    #[test]
    fn elastic_plan_preserves_full_concurrency_budget_for_short_max_model_len() {
        // 96 GiB card, 0.85 util (~81.6 GiB budget), ~39 GiB resident => ~42.6 GiB KV budget.
        // At block_size=16 and ~108 KiB/block => ~414k blocks, while max_model_len=40960 is
        // only 2,561 blocks. Elastic logical capacity must preserve the full VRAM budget so
        // C=64 concurrent requests (needing 5,120+ blocks) never preempt!
        let block_bytes = 108 * 1024;
        let baseline = plan_device_vram(
            0,
            96 * 1024 * MIB,
            57 * 1024 * MIB,
            57 * 1024 * MIB,
            0.85,
            block_bytes,
            0,
        )
        .unwrap();
        assert!(baseline.num_blocks > 400_000);
        let elastic = plan_elastic_kv(&baseline, 16, 40_960, 512).unwrap();
        assert_eq!(elastic.logical_blocks, baseline.num_blocks);
        assert!(
            elastic.logical_blocks > 5_120,
            "C=64 concurrency must not be capped at 1 * max_model_len (2561 blocks)"
        );
        assert!(elastic.initial_bytes() <= 512 * MIB);

        // Granularity-aware wrapper keeps logical_blocks == budget_blocks when 1*max_model_len fits.
        let slices: Vec<(usize, usize)> = (0..33)
            .map(|i| (i * baseline.num_blocks * (block_bytes / 33), block_bytes / 33))
            .collect();
        let with_layout =
            plan_elastic_kv_with_layout(&baseline, 16, 40_960, 512, &slices, 2 * MIB).unwrap();
        assert_eq!(with_layout.logical_blocks, with_layout.budget_blocks);
        assert!(with_layout.logical_blocks > 350_000);
    }

    #[test]
    fn device_id_follows_local_rank() {
        let mut worker = test_worker("dummy");
        worker.local_rank = 3;
        assert_eq!(worker.device_id().unwrap(), 3);
    }

    #[test]
    fn worker_records_context_and_global_rank() {
        let cfg = test_support::swa_cfg(32, 1, 8);
        let model_config = ModelConfig::new(
            "cfg",
            "cfg",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(64),
            Some(64),
            0,
            "cfg",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(2, 2, 2, 0, 1, 0, EngineType::Normal).unwrap();
        let worker = Worker::try_new(
            EngineType::Normal,
            model_config,
            cfg,
            parallel,
            SchedulerConfig::default(),
            CacheConfig::new(4, 0.9, 0).unwrap(),
            1,
            1,
            "tcp://127.0.0.1:23333".to_string(),
            false,
        )
        .unwrap();
        assert_eq!(worker.global_rank, 3);
        assert_eq!(worker.dp_rank, 1);
        assert_eq!(worker.cp_rank, 1);
        assert_eq!(worker.rank_topology.world_size, 4);
    }

    #[test]
    fn worker_rejects_rank_outside_context_parallel_size() {
        let cfg = test_support::swa_cfg(32, 1, 8);
        let model_config = ModelConfig::new(
            "cfg",
            "cfg",
            false,
            "dummy",
            0,
            4,
            None,
            None,
            Some(64),
            Some(64),
            0,
            "cfg",
            EngineType::Normal,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 2, 2, 0, 0, 0, EngineType::Normal).unwrap();
        let result = Worker::try_new(
            EngineType::Normal,
            model_config,
            cfg,
            parallel,
            SchedulerConfig::default(),
            CacheConfig::new(4, 0.9, 0).unwrap(),
            0,
            2,
            "tcp://127.0.0.1:23333".to_string(),
            false,
        );
        match result {
            Ok(_) => panic!("expected invalid context rank to fail"),
            Err(error) => assert!(error.contains("cp_rank")),
        }
    }

    const MIB: usize = 1 << 20;

    #[test]
    fn device_plan_uses_total_memory_and_reserves_state() {
        let plan =
            plan_device_vram(1, 1000 * MIB, 400 * MIB, 400 * MIB, 0.9, MIB, 100 * MIB).unwrap();
        assert_eq!(plan.device_id, 1);
        assert_eq!(plan.budget_bytes, 900 * MIB);
        assert_eq!(plan.peak_used_bytes, 600 * MIB);
        assert_eq!(plan.num_blocks, 200);
        assert_eq!(plan.kv_bytes(), 200 * MIB);
        assert_eq!(plan.state_reserve_bytes, 100 * MIB);
        assert!(!plan.profile_ran);
    }

    #[test]
    fn device_plan_counts_the_peak_from_the_profile_run() {
        // The sampler saw 300 MiB free at peak, not the 500 MiB baseline.
        let plan = plan_device_vram(0, 1000 * MIB, 500 * MIB, 300 * MIB, 0.9, MIB, 0).unwrap();
        assert_eq!(plan.peak_used_bytes, 700 * MIB);
        assert_eq!(plan.num_blocks, 200);
    }

    #[test]
    fn device_plan_reserves_two_state_copies() {
        let with_state =
            plan_device_vram(0, 1000 * MIB, 400 * MIB, 400 * MIB, 0.9, MIB, 100 * MIB).unwrap();
        let without_state =
            plan_device_vram(0, 1000 * MIB, 400 * MIB, 400 * MIB, 0.9, MIB, 0).unwrap();
        assert_eq!(without_state.num_blocks - with_state.num_blocks, 100);
    }

    #[test]
    fn device_plan_never_claims_more_free_memory_than_the_baseline() {
        // A sampler reading above the pre-profile baseline must not shrink the
        // accounted peak.
        let plan = plan_device_vram(0, 1000 * MIB, 400 * MIB, 450 * MIB, 0.9, MIB, 0).unwrap();
        assert_eq!(plan.min_free_bytes, 400 * MIB);
        assert_eq!(plan.peak_used_bytes, 600 * MIB);
    }

    #[test]
    fn device_plan_rejects_a_model_without_paged_kv() {
        let err = plan_device_vram(0, 1000 * MIB, 400 * MIB, 400 * MIB, 0.9, 0, 0).unwrap_err();
        assert!(err.contains("no paged KV cache"), "{err}");
    }

    #[test]
    fn device_plan_rejects_invalid_inputs() {
        let err = plan_device_vram(0, 0, 0, 0, 0.9, MIB, 0).unwrap_err();
        assert!(err.contains("0 bytes of total memory"), "{err}");
        let err = plan_device_vram(0, 1000 * MIB, 400 * MIB, 400 * MIB, 0.0, MIB, 0).unwrap_err();
        assert!(err.contains("gpu_memory_utilization"), "{err}");
        let err =
            plan_device_vram(0, 1000 * MIB, 400 * MIB, 400 * MIB, f64::NAN, MIB, 0).unwrap_err();
        assert!(err.contains("gpu_memory_utilization"), "{err}");
    }

    #[test]
    fn device_plan_reports_a_zero_block_profile_with_every_term() {
        let plan = plan_device_vram(
            0,
            1000 * MIB,
            400 * MIB,
            400 * MIB,
            0.9,
            1024 * MIB,
            100 * MIB,
        )
        .unwrap();
        assert_eq!(plan.num_blocks, 0);
        let err = plan.no_blocks_error();
        assert!(err.contains("no KV blocks fit"), "{err}");
        assert!(err.contains("state reserve=100 MiB"), "{err}");
        assert!(err.contains("one block=1073741824 B"), "{err}");
        assert!(err.contains("total=1000 MiB"), "{err}");
    }

    /// A `load_format=cuda` worker must size the cache from real free VRAM and
    /// allocate persistent device buffers.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a physical CUDA device and the shims"]
    fn cuda_load_profiles_vram_and_allocates_device_cache() {
        let mut worker = test_worker_with_cfg("cuda", compressed_cfg(1));
        // Keep the hardware test small: the profile must still be real, but a
        // 24 GiB card would otherwise allocate ~20 GiB of KV pages. The CUDA
        // context alone uses a few hundred MiB, so 5% leaves a usable budget.
        worker.cache_config.gpu_memory_utilization = 0.05;
        let blocks = worker.profile_num_available_blocks().unwrap();
        assert!(blocks > 0, "device profile produced {blocks} blocks");
        let profile = worker
            .last_vram_profile
            .as_ref()
            .expect("device profile recorded");
        assert_eq!(profile.device_id, 0);
        assert_eq!(profile.num_blocks, blocks);
        assert!(profile.block_bytes > 0);
        assert!(profile.state_reserve_bytes > 0);
        assert!(profile.peak_used_bytes <= profile.total_bytes);
        assert!(!profile.profile_ran, "no model is loaded in this fixture");
        assert!(profile.profile_error.is_some());

        worker.init_cache_engine().unwrap();
        let engine = worker.cache_engine.as_ref().expect("cache engine");
        assert!(
            engine.cuda_cache_allocated(),
            "load_format=cuda must allocate the device KV/state cache"
        );
        assert_eq!(engine.gpu_cache.cuda_device_id(), Some(0));
        let (kv_bytes, state_bytes) = engine.allocated_bytes();
        assert_eq!(kv_bytes, blocks * engine.block_bytes());
        assert_eq!(
            engine.gpu_cache.cuda_cache_bytes(),
            Some((kv_bytes, state_bytes))
        );
        assert!(state_bytes > 0);
    }

    fn worker() -> Worker {
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
        std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "16");
        std::env::remove_var("DRAGHAENGINE_MAX_BACKTRACKING_TOKENS");
        std::env::remove_var("DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE");
        std::env::remove_var("DRAGHAENGINE_PREFILL_STORE_EXTRA_SIZE");
        crate::environ::Envs::refresh_cache();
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
        let scheduler = SchedulerConfig {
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
        let mut worker = Worker::new(
            EngineType::Normal,
            model_config,
            cfg,
            parallel,
            scheduler,
            cache,
            0,
            0,
            "tcp://127.0.0.1:0".to_string(),
            true,
        );
        worker.load_model(true).unwrap();
        worker
    }

    fn empty_scheduler_outputs(is_prompt: bool) -> SchedulerOutputs {
        SchedulerOutputs::new(
            Vec::new(),
            is_prompt,
            0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    }

    #[test]
    fn profile_and_init_cache_use_budget() {
        let mut w = worker();
        assert_eq!(w.profile_num_available_blocks().unwrap(), 16);
        w.init_cache_engine().unwrap();
        assert_eq!(w.num_state_seqs(), 5); // 1.2*4+1 = 5
        assert!(w.gpu_states().is_some());
        // 1 SWA layer, window 4 + backtracking 1 => 5 tokens * 528 bytes,
        // padded to 32B per layer and then to lcm(32,528)=1056 per slot:
        // align(2656, 1056) = 3168 bytes/slot.
        assert_eq!(w.gpu_states().unwrap().len(), 5 * 3168);
    }

    #[test]
    fn placeholder_step_produces_one_token() {
        let mut w = worker();
        w.init_cache_engine().unwrap();
        let state = w
            .execute_forward_and_sample(
                true,
                true,
                Vec::new(),
                &empty_scheduler_outputs(true),
            )
            .unwrap();
        assert_eq!(state.seq_metadata_list.len(), 1);
        assert!(state.seq_metadata_list[0].is_placeholder);
        assert_eq!(state.seq_metadata_list[0].request_id, "placeholder");
        assert_eq!(state.sampler_output.token_ids().len(), 1);
        // The helper mirrors DRAGHAENGINE_USE_NEXTN_DECODE; the worker helper sets
        // it to 0, but other env-sensitive tests may run concurrently.
        assert_eq!(
            get_nextn_pad_token_ids(64).len(),
            Envs::dragha_engine_use_nextn_decode().max(0) as usize
        );
    }

    #[test]
    fn command_loop_handles_lifecycle_and_stop() {
        let mut w = worker();
        // `worker()` (re)sets the CPU block budget to 16; override it on the
        // instance so the ProfileBlocks command has a deterministic answer
        // without racing other tests that mutate the process environment.
        w.cpu_num_gpu_blocks = 8;
        let mut shm = SharedMemory::create("dragha_engine-worker-cmd-test", 2 << 20).unwrap();
        let mut hooks = CpuLaunchHooks;
        // One command per loop pass; the loop returns on Stop.
        send_command(&shm, &WorkerCommand::ProfileBlocks).unwrap();
        w.command_loop(&shm, &mut hooks).unwrap();
        assert_eq!(
            read_reply(&shm).unwrap(),
            Some(WorkerReply::Blocks { blocks: 8 })
        );

        send_command(&shm, &WorkerCommand::InitCache).unwrap();
        w.command_loop(&shm, &mut hooks).unwrap();
        assert_eq!(read_reply(&shm).unwrap(), Some(WorkerReply::Ok));
        send_command(&shm, &WorkerCommand::PlaceholderForward { is_prompt: true }).unwrap();
        w.command_loop(&shm, &mut hooks).unwrap();
        match read_reply(&shm).unwrap() {
            Some(WorkerReply::Forward { num_tokens, .. }) => assert_eq!(num_tokens, 1),
            other => panic!("unexpected reply {other:?}"),
        }

        send_command(&shm, &WorkerCommand::Stop).unwrap();
        w.command_loop(&shm, &mut hooks).unwrap();
        assert_eq!(read_reply(&shm).unwrap(), Some(WorkerReply::Ok));
        shm.close();
    }

    #[test]
    fn state_reserve_uses_single_pool_by_default_and_doubles_only_for_pd_copy() {
        let qwen_cfg = crate::model_executor::models::qwen4::config::Qwen4TextConfig::default();
        let state_geo =
            crate::model_executor::models::qwen4::kv_cache::HybridStateGeometry::from_config(
                &qwen_cfg,
            )
            .unwrap();
        let state_bytes = state_geo.bytes_per_seq();
        let slots = get_num_state_slots(64);
        let single = compute_state_reserve_bytes(slots, state_bytes, false).unwrap();
        let doubled = compute_state_reserve_bytes(slots, state_bytes, true).unwrap();
        assert_eq!(single, slots * state_bytes);
        assert_eq!(doubled, 2 * slots * state_bytes);
        // Reclaims > 3.9 GB (64 * ~61.6 MB = ~3.9+ GB) when PD copy is disabled.
        assert!(doubled - single >= 3_900_000_000);
        assert!(compute_state_reserve_bytes(usize::MAX, 2, false).is_err());
        assert!(compute_state_reserve_bytes(usize::MAX / 2 + 1, 1, true).is_err());
    }

    #[test]
    fn pd_copy_flag_follows_engine_type() {
        let w_normal = worker();
        assert!(!w_normal.pd_copy_enabled);

        let cfg = test_support::swa_cfg(32, 1, 4);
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
            EngineType::Completion,
        )
        .unwrap();
        let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Completion).unwrap();
        let w_completion = Worker::try_new(
            EngineType::Completion,
            model_config,
            cfg,
            parallel,
            SchedulerConfig::default(),
            CacheConfig::new(4, 0.9, 0).unwrap(),
            0,
            0,
            "tcp://127.0.0.1:0".to_string(),
            true,
        )
        .unwrap();
        assert!(w_completion.pd_copy_enabled);
    }
}
