//! WS4 multi-GPU planner gate (`DRAGHAENGINE_MULTI_GPU`, default `off`).
//!
//! Planner-only by design: probe -> plan -> log loudly, then proceed only
//! for a true single-device plan that fits at the requested residency;
//! otherwise fail loudly. Never presents the standalone crate's simulated
//! comm/exec as serving — the engine has no distributed executor yet
//! (single-device `load_format=cuda`; `LLMEngine::step` rejects
//! context_parallel_size > 1 and follower fan-out is unimplemented).
//!
//! Default-off guarantee (3 layers): (1) the `multi-gpu` cargo feature is
//! not in `default`, so the default build graph/code is unchanged; (2)
//! `DRAGHAENGINE_MULTI_GPU` defaults to `off`; (3) `parse_mode == Off` returns
//! before config parsing, probing, planning, or worker spawn.

use crate::engine::arg_utils::{CacheConfig, ModelConfig};
use crate::engine::scheduler::SchedulerConfig;
use crate::environ::Envs;

#[cfg(feature = "multi-gpu")]
use crate::model_executor::models::qwen4::config::Qwen4TextConfig;
#[cfg(feature = "multi-gpu")]
use dragha_engine_multi_gpu::model::{LayerKind, ModelSpec, WeightPrecision};
#[cfg(feature = "multi-gpu")]
use dragha_engine_multi_gpu::planner::{plan_split, PlanRequest, SplitPlan};
#[cfg(feature = "multi-gpu")]
use dragha_engine_multi_gpu::strategy::StrategyKind;
#[cfg(feature = "multi-gpu")]
use dragha_engine_multi_gpu::topology::GpuTopology;

/// Parsed `DRAGHAENGINE_MULTI_GPU`: `off` | `auto` | `<positive cap>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiGpuMode {
    Off,
    Auto,
    Cap(usize),
}

impl MultiGpuMode {
    pub fn cap(self) -> Option<usize> {
        match self {
            Self::Cap(n) => Some(n),
            _ => None,
        }
    }
}

pub fn parse_mode(raw: &str) -> Result<MultiGpuMode, String> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "off" => Ok(MultiGpuMode::Off),
        "auto" => Ok(MultiGpuMode::Auto),
        _ => s
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .map(MultiGpuMode::Cap)
            .ok_or_else(|| {
                format!(
                    "DRAGHAENGINE_MULTI_GPU: '{raw}' must be 'off', 'auto', or a positive device cap"
                )
            }),
    }
}

#[cfg(feature = "multi-gpu")]
pub fn strategy_kind_for(raw: &str) -> Option<StrategyKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pp" => Some(StrategyKind::Pipeline),
        "tp" => Some(StrategyKind::Tensor),
        "ep" => Some(StrategyKind::Expert),
        "ppxtp" => Some(StrategyKind::PipelineTensor),
        "ppxep" => Some(StrategyKind::PipelineExpert),
        "tpxep" => Some(StrategyKind::TensorExpert),
        "3d" => Some(StrategyKind::Hybrid3D),
        _ => None,
    }
}

#[cfg(feature = "multi-gpu")]
pub fn model_spec_from_qwen4(cfg: &Qwen4TextConfig) -> ModelSpec {
    let precision = if Envs::dragha_engine_dense_nvfp4()
        || Envs::dragha_engine_moe_weight_dtype() == "nvfp4"
    {
        WeightPrecision::Fp4Block
    } else {
        WeightPrecision::Fp8Block
    };
    ModelSpec {
        hidden_size: cfg.hidden_size,
        num_hidden_layers: cfg.num_hidden_layers,
        vocab_size: cfg.vocab_size,
        tied_embeddings: false,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        linear_num_key_heads: cfg.linear_num_key_heads,
        linear_num_value_heads: cfg.linear_num_value_heads,
        linear_key_head_dim: cfg.linear_key_head_dim,
        linear_value_head_dim: cfg.linear_value_head_dim,
        linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
        indexer_n_heads: cfg.indexer_n_heads,
        indexer_kv_heads: cfg.indexer_kv_heads,
        indexer_head_dim: cfg.indexer_head_dim,
        indexer_budget: cfg.indexer_budget,
        indexer_compress_ratio: cfg.indexer_compress_ratio,
        hc_count: cfg.hc_count,
        hc_lowrank: cfg.hc_lowrank,
        ple_layer_id: cfg.ple_layer_id_0indexed,
        ple_embed_dim: cfg.ple_embed_dim,
        ple_conv_kernel_size: cfg.ple_conv_kernel_size,
        split_ngram_parts: cfg.split_ngram_parts,
        ngram_vocab_size_base: cfg.ngram_vocab_size_base,
        ngram_size: cfg.ngram_size,
        heads_per_ngram: cfg.heads_per_ngram,
        num_experts: cfg.num_experts,
        num_experts_per_tok: cfg.num_experts_per_tok,
        moe_intermediate_size: cfg.moe_intermediate_size,
        shared_expert_intermediate_size: cfg.shared_expert_intermediate_size,
        layer_kinds: cfg
            .layer_types
            .iter()
            .map(|k| {
                if k == "full_attention" {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect(),
        precision,
    }
}

#[cfg(feature = "multi-gpu")]
pub fn check_startup(
    model_config: &ModelConfig,
    model_cfg: &crate::attrdict::AttrDict,
    scheduler_config: &SchedulerConfig,
    cache_config: &CacheConfig,
) -> Result<Option<SplitPlan>, String> {
    let snap = Envs::snapshot();
    let mode = parse_mode(&snap.dragha_engine_multi_gpu)?;
    if mode == MultiGpuMode::Off {
        return Ok(None);
    }
    let qcfg = qwen4_text_config_for_plan(model_cfg).map_err(|e| {
        format!("DRAGHAENGINE_MULTI_GPU planning needs a parseable Qwen4 text config: {e}")
    })?;
    let model = model_spec_from_qwen4(&qcfg);
    let request = PlanRequest {
        context_len: model_config.runtime_max_model_len.max(1) as usize,
        batch_size: scheduler_config.max_num_seqs.max(1) as usize,
        prefill_tokens: model_config.max_num_batched_tokens.max(0) as usize,
        reserve_fraction: (1.0 - cache_config.gpu_memory_utilization).clamp(0.02, 0.50),
        expert_residency_fraction: snap.dragha_engine_expert_residency,
        preferred_kind: strategy_kind_for(&snap.dragha_engine_multi_gpu_strategy),
        ..Default::default()
    };
    run_guard(mode, &model, &request, || {
        dragha_engine_multi_gpu::topology::probe::probe_all().map_err(|e| e.to_string())
    })
}

/// `load_hf_model_config` keeps the normalized HF backbone under
/// `gpt.text_config`; flat legacy fixtures may carry the backbone directly.
#[cfg(feature = "multi-gpu")]
fn qwen4_text_config_for_plan(
    model_cfg: &crate::attrdict::AttrDict,
) -> Result<Qwen4TextConfig, String> {
    let gpt = crate::model_executor::model_loader::gpt_cfg(model_cfg);
    let text = match gpt.get("text_config") {
        Some(value) => crate::attrdict::AttrDict::from_value(value.clone()),
        None => gpt,
    };
    crate::hugging_face::config::qwen4_text_config_from_runtime(&text)
}

#[cfg(feature = "multi-gpu")]
fn run_guard<F>(
    mode: MultiGpuMode,
    model: &ModelSpec,
    request: &PlanRequest,
    probe: F,
) -> Result<Option<SplitPlan>, String>
where
    F: FnOnce() -> Result<GpuTopology, String>,
{
    if mode == MultiGpuMode::Off {
        return Ok(None);
    }
    let topo = probe().map_err(|e| {
        format!(
            "DRAGHAENGINE_MULTI_GPU={mode:?} needs a CUDA fleet probe before planning: {e}; \
             set DRAGHAENGINE_MULTI_GPU=off for today's single-device path"
        )
    })?;
    if topo.devices.is_empty() {
        return Err("DRAGHAENGINE_MULTI_GPU probe returned zero devices".into());
    }
    if let Some(cap) = mode.cap() {
        if cap > topo.devices.len() {
            eprintln!(
                "[multi-gpu] cap {cap} exceeds visible devices {}; using all",
                topo.devices.len()
            );
        }
    }
    let fleet = match mode.cap() {
        Some(cap) if cap < topo.devices.len() => {
            topo.select(&topo.ordinals()[..cap]).map_err(|e| e.to_string())?
        }
        _ => topo,
    };
    let plan = plan_split(&fleet, model, request, None).map_err(|e| {
        format!(
            "DRAGHAENGINE_MULTI_GPU={mode:?} planner found no feasible mesh: {e}; \
             lower context/batch, reduce residency, or set DRAGHAENGINE_MULTI_GPU=off"
        )
    })?;
    eprintln!("[multi-gpu] {}", summarize_plan(&plan, &fleet, request));
    if is_plan_executable(&plan) {
        let mesh_plan = crate::device::multi_gpu_executor::MultiGpuMeshPlan::from_split_plan(&plan);
        if mesh_plan.is_multi_rank() {
            crate::device::multi_gpu_executor::set_active_mesh_plan(Some(mesh_plan));
        } else {
            crate::device::multi_gpu_executor::set_active_mesh_plan(None);
        }
        Ok(Some(plan))
    } else {
        crate::device::multi_gpu_executor::set_active_mesh_plan(None);
        Err(not_wired_error(mode, &plan))
    }
}

#[cfg(feature = "multi-gpu")]
fn is_plan_executable(plan: &SplitPlan) -> bool {
    plan.fits() && plan.strategy.dp == 1 && !plan.placements.is_empty()
}

#[cfg(feature = "multi-gpu")]
fn gib(b: u64) -> f64 {
    b as f64 / 1_073_741_824.0
}

#[cfg(feature = "multi-gpu")]
fn summarize_plan(plan: &SplitPlan, topo: &GpuTopology, request: &PlanRequest) -> String {
    let spilled: u64 = plan.placements.iter().map(|p| p.spilled_expert_bytes).sum();
    let mut s = format!(
        "plan {} pp={} tp={} ep={} dp={} decode={:.1} tok/s prefill={:.1} tok/s bottleneck={} \
         residency {:.0}%->{:.0}% spilled_experts={:.2} GiB fleet={:.1}/{:.1} GiB",
        plan.strategy.kind().label(),
        plan.strategy.pp,
        plan.strategy.tp,
        plan.strategy.ep,
        plan.strategy.dp,
        plan.estimate.decode_tok_s,
        plan.estimate.prefill_tok_s,
        plan.estimate.bottleneck,
        request.expert_residency_fraction * 100.0,
        plan.expert_residency_fraction * 100.0,
        gib(spilled),
        gib(plan.budgets.iter().map(|b| b.used_bytes()).sum()),
        gib(topo.total_vram_bytes())
    );
    for (p, b) in plan.placements.iter().zip(&plan.budgets) {
        s.push_str(&format!(
            "\n  gpu{} layers[{}..{}) experts={} resident={:.2}GiB spilled={:.2}GiB kv={:.2}GiB headroom={:.2}GiB",
            p.ordinal,
            p.layer_start,
            p.layer_end,
            p.expert_ids.len(),
            gib(p.expert_bytes),
            gib(p.spilled_expert_bytes),
            gib(p.kv_bytes),
            gib(b.remaining_bytes)
        ));
    }
    if spilled > 0 {
        s.push_str("\n  cold-expert spill maps to device::offload pinned-RAM tier (ShardKind::RoutedExpert); single-device offload alone does not make this plan servable");
    }
    if !plan.alternatives.is_empty() {
        s.push_str("\n  ranked alternatives:");
        for a in plan.alternatives.iter().take(5) {
            s.push_str(&format!(
                " {}={:.1}tok/s",
                a.strategy.kind().label(),
                a.decode_tok_s
            ));
        }
    }
    s
}

#[cfg(feature = "multi-gpu")]
fn not_wired_error(mode: MultiGpuMode, plan: &SplitPlan) -> String {
    let spilled: u64 = plan.placements.iter().map(|p| p.spilled_expert_bytes).sum();
    format!(
        "DRAGHAENGINE_MULTI_GPU={mode:?} feasible plan {} (pp={} tp={} ep={} dp={}) is estimate-only: \
         this engine has no distributed executor (single-device load_format=cuda; LLMEngine::step \
         rejects context_parallel_size>1 and follower fan-out is unimplemented). Needed: \
         placement-aware checkpoint sharding, per-device buffers/streams, Mesh->RankTopology \
         (dp/cp/ep) + CudaComm/NCCL collectives, follower-rank step fan-out, and host streaming \
         for {:.2} GiB spilled experts via device/offload tiers. Use DRAGHAENGINE_MULTI_GPU=off for \
         today's path, or =1 only when a single-device plan fits at requested residency.",
        plan.strategy.kind().label(),
        plan.strategy.pp,
        plan.strategy.tp,
        plan.strategy.ep,
        plan.strategy.dp,
        gib(spilled)
    )
}

#[cfg(not(feature = "multi-gpu"))]
pub fn check_startup(
    model_config: &ModelConfig,
    model_cfg: &crate::attrdict::AttrDict,
    scheduler_config: &SchedulerConfig,
    cache_config: &CacheConfig,
) -> Result<Option<()>, String> {
    let _ = (model_config, model_cfg, scheduler_config, cache_config);
    match parse_mode(&Envs::snapshot().dragha_engine_multi_gpu)? {
        MultiGpuMode::Off => Ok(None),
        // The `multi-gpu` profile implies MULTI_GPU=auto; on a single-GPU host
        // the plan degenerates to the normal single-device path, so do not make
        // that profile require the optional planner crate when only one device
        // is visible.
        MultiGpuMode::Auto if single_visible_device_without_planner() => {
            eprintln!(
                "[multi-gpu] DRAGHAENGINE_MULTI_GPU=auto with one visible CUDA device and a binary \
                 built without the `multi-gpu` feature: using the single-device path"
            );
            Ok(None)
        }
        mode => Err(format!(
            "DRAGHAENGINE_MULTI_GPU={mode:?} requested but binary built without `multi-gpu` feature; \
             rebuild with --features cuda,multi-gpu or set DRAGHAENGINE_MULTI_GPU=off"
        )),
    }
}

#[cfg(all(not(feature = "multi-gpu"), feature = "cuda"))]
fn single_visible_device_without_planner() -> bool {
    matches!(
        crate::device::cuda::ffi::visible_cuda_device_count(),
        Some(n) if n <= 1
    )
}

#[cfg(all(not(feature = "multi-gpu"), not(feature = "cuda")))]
fn single_visible_device_without_planner() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parsing_off_auto_cap() {
        assert_eq!(parse_mode("off").unwrap(), MultiGpuMode::Off);
        assert_eq!(parse_mode("").unwrap(), MultiGpuMode::Off);
        assert_eq!(parse_mode("AUTO").unwrap(), MultiGpuMode::Auto);
        assert_eq!(parse_mode("2").unwrap(), MultiGpuMode::Cap(2));
        assert!(parse_mode("0").is_err());
        assert!(parse_mode("bogus").is_err());
    }

    #[test]
    fn off_env_short_circuits() {
        let _guard = crate::environ::environment_test_lock();
        let _restore =
            crate::environ::EnvironmentRestore::capture(&["DRAGHAENGINE_MULTI_GPU"]);
        std::env::set_var("DRAGHAENGINE_MULTI_GPU", "off");
        Envs::refresh_cache();
        assert_eq!(
            parse_mode(&Envs::snapshot().dragha_engine_multi_gpu).unwrap(),
            MultiGpuMode::Off
        );
    }

    #[cfg(feature = "multi-gpu")]
    #[test]
    fn off_never_calls_probe() {
        use dragha_engine_multi_gpu::topology::GpuTopology as Topo;
        let model = ModelSpec::tiny();
        let probe = || -> Result<Topo, String> { panic!("probe must not run when off") };
        assert!(run_guard(MultiGpuMode::Off, &model, &PlanRequest::default(), probe)
            .unwrap()
            .is_none());
    }

    #[cfg(feature = "multi-gpu")]
    #[test]
    fn two_gpu_plan_is_executable_and_registers_mesh_plan() {
        use dragha_engine_multi_gpu::topology::{homogeneous_sm120, LinkKind};
        let topo = homogeneous_sm120(2, 16 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let req = PlanRequest {
            context_len: 4096,
            batch_size: 1,
            ..Default::default()
        };
        let plan = run_guard(
            MultiGpuMode::Auto,
            &ModelSpec::qwen4_35b_a3b_fp8(),
            &req,
            move || Ok(topo),
        )
        .unwrap()
        .expect("two-GPU plan must be accepted by wired distributed executor");
        assert!(plan.fits());
        assert_eq!(plan.placements.len(), 2);
        let active = crate::device::multi_gpu_executor::take_active_mesh_plan()
            .expect("multi-rank mesh plan registered");
        assert_eq!(active.placements.len(), 2);
    }

    #[cfg(feature = "multi-gpu")]
    #[test]
    fn single_large_gpu_degenerates_and_proceeds() {
        use dragha_engine_multi_gpu::topology::{homogeneous_sm120, LinkKind};
        let topo = homogeneous_sm120(1, 96 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let req = PlanRequest {
            context_len: 4096,
            batch_size: 1,
            ..Default::default()
        };
        let plan = run_guard(
            MultiGpuMode::Auto,
            &ModelSpec::qwen4_35b_a3b_fp8(),
            &req,
            move || Ok(topo),
        )
        .unwrap()
        .expect("single-device plan");
        assert_eq!((plan.strategy.pp, plan.strategy.tp, plan.strategy.ep), (1, 1, 1));
        assert!(plan.fits());
    }

    #[cfg(feature = "multi-gpu")]
    #[test]
    fn strategy_env_and_preferred_kind_pin_pp() {
        use dragha_engine_multi_gpu::topology::{homogeneous_sm120, LinkKind};
        assert_eq!(
            strategy_kind_for("ppxep"),
            Some(StrategyKind::PipelineExpert)
        );
        assert_eq!(strategy_kind_for("auto"), None);
        let topo = homogeneous_sm120(2, 32 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let req = PlanRequest {
            context_len: 4096,
            batch_size: 1,
            preferred_kind: Some(StrategyKind::Pipeline),
            ..Default::default()
        };
        let plan = plan_split(&topo, &ModelSpec::qwen4_35b_a3b_fp8(), &req, None).unwrap();
        assert_eq!(plan.strategy.kind(), StrategyKind::Pipeline);
    }
}
