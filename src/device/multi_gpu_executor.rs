//! Wired multi-GPU distributed executor for Qwen4 (`DRAGHAENGINE_MULTI_GPU`, WS4 / Phase 6.1).
//!
//! Turns a planner [`MultiGpuMeshPlan`] (derived from `dragha_engine_multi_gpu::planner::SplitPlan`
//! when built with `--features multi-gpu`, or constructed directly for multi-rank tests) into
//! an executable [`ModelBackend`]:
//! - **Pipeline Parallelism (`PP`)**: each stage loads only `[layer_start..layer_end)` and
//!   exchanges `[hc_count * hidden_size]` hidden activations across stage boundaries; only
//!   stage `0` holds `embed_tokens` and only stage `pp - 1` holds `lm_head`.
//! - **Expert Parallelism (`EP`)**: each rank loads only its assigned `local_expert_ids`
//!   (saving `(ep - 1) / ep` routed-expert memory), evaluates local routed experts plus the
//!   shared expert on `ep_rank == 0`, and sums partial MoE outputs across the EP group via
//!   `all_reduce(Sum)` before BF16 rounding.
//! - **NCCL Collective Bridge (`--features cuda,multi-gpu`)**: adapts [`crate::device::cuda::comm::CudaComm`]
//!   to `dragha_engine_multi_gpu::comm::CollectiveBackend` so multi-GPU fleets use real NCCL
//!   collectives on GPU hardware.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

use crate::attrdict::AttrDict;
use crate::model_executor::model_loader::ModelBackend;
use crate::model_executor::model_metadata_utils::{InputMetadataV4, ModelMetadata};
use crate::model_executor::model_output::CausalLMForwardOutput;
use crate::model_executor::models::qwen4::config::Qwen4TextConfig;
use crate::model_executor::models::qwen4::layers::{CpuPleStorage, HyperConnections, PleWeights};
use crate::model_executor::models::qwen4::model::{
    AttentionWeights, Qwen4ForCausalLM, Qwen4Session,
};
use crate::model_executor::models::qwen4::tensor::Tensor;
use crate::worker::cache_engine::GPUCacheInterface;

/// Per-rank placement describing which layers, experts, and head/embedding weights
/// a shard owns inside a [`MultiGpuMeshPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardPlacement {
    pub rank: usize,
    pub ordinal: usize,
    pub pp_rank: usize,
    pub tp_rank: usize,
    pub ep_rank: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub local_expert_ids: Vec<usize>,
    pub has_embeddings: bool,
    pub has_lm_head: bool,
    pub spilled_expert_bytes: u64,
}

impl ShardPlacement {
    pub fn layer_count(&self) -> usize {
        self.layer_end.saturating_sub(self.layer_start)
    }

    pub fn expert_count(&self) -> usize {
        self.local_expert_ids.len()
    }
}

/// Split `total` items across `parts` buckets so each bucket gets `total / parts`
/// items and the first `total % parts` buckets get one extra. Bucket sizes therefore
/// differ by at most one.
pub fn even_ranges(total: usize, parts: usize) -> Vec<(usize, usize)> {
    if parts == 0 {
        return Vec::new();
    }
    let base = total / parts;
    let rem = total % parts;
    let mut ranges = Vec::with_capacity(parts);
    let mut cursor = 0usize;
    for part in 0..parts {
        let count = base + usize::from(part < rem);
        ranges.push((cursor, cursor + count));
        cursor += count;
    }
    ranges
}

/// Per-shard balance summary: layer/EP split plus the weight bytes resident on
/// that shard. KV cache and GDN recurrent state are also split by stage because
/// each shard's [`Qwen4Session`] only allocates state for its own layer slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardBalance {
    pub rank: usize,
    pub pp_rank: usize,
    pub ep_rank: usize,
    pub layer_count: usize,
    pub expert_count: usize,
    pub has_embeddings: bool,
    pub has_lm_head: bool,
    pub estimated_weight_bytes: u64,
}

/// Aggregate balance report across all shards of a [`MultiGpuMeshPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshBalanceReport {
    pub shards: Vec<ShardBalance>,
    pub min_layers: usize,
    pub max_layers: usize,
    pub min_experts: usize,
    pub max_experts: usize,
    pub min_weight_bytes: u64,
    pub max_weight_bytes: u64,
}

impl MeshBalanceReport {
    fn from_shards(shards: Vec<ShardBalance>) -> Self {
        let min_layers = shards.iter().map(|s| s.layer_count).min().unwrap_or(0);
        let max_layers = shards.iter().map(|s| s.layer_count).max().unwrap_or(0);
        let min_experts = shards.iter().map(|s| s.expert_count).min().unwrap_or(0);
        let max_experts = shards.iter().map(|s| s.expert_count).max().unwrap_or(0);
        let min_weight_bytes = shards
            .iter()
            .map(|s| s.estimated_weight_bytes)
            .min()
            .unwrap_or(0);
        let max_weight_bytes = shards
            .iter()
            .map(|s| s.estimated_weight_bytes)
            .max()
            .unwrap_or(0);
        Self {
            shards,
            min_layers,
            max_layers,
            min_experts,
            max_experts,
            min_weight_bytes,
            max_weight_bytes,
        }
    }

    pub fn layer_skew(&self) -> usize {
        self.max_layers.saturating_sub(self.min_layers)
    }

    pub fn expert_skew(&self) -> usize {
        self.max_experts.saturating_sub(self.min_experts)
    }

    pub fn layers_balanced(&self) -> bool {
        self.layer_skew() <= 1
    }

    pub fn experts_balanced(&self) -> bool {
        self.expert_skew() <= 1
    }
}

fn estimate_layer_weight_bytes(cfg: &Qwen4TextConfig, layer: usize, local_experts: usize) -> u64 {
    let h = cfg.hidden_size as u64;
    let width = h * cfg.hc_count as u64;
    let hyper_floats = width + 2 * cfg.hc_lowrank as u64 * width + cfg.hc_count as u64 * width;
    let attn_floats = if cfg.is_full_attention_layer(layer) {
        let q = 2 * cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let idx = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let input = (q + 2 * kv + idx) * cfg.hidden_size;
        let out = cfg.hidden_size * cfg.num_attention_heads * cfg.head_dim;
        (input + out + 2 * cfg.head_dim + 2 * cfg.indexer_head_dim) as u64
    } else {
        let qk = cfg.gdn_qk_width();
        let v = cfg.gdn_value_width();
        let input = (2 * qk + 2 * v + 2 * cfg.linear_num_value_heads) * cfg.hidden_size;
        let conv = (2 * qk + v) * cfg.linear_conv_kernel_dim;
        let out = cfg.hidden_size * v;
        (input + conv + out + 3 * cfg.linear_num_value_heads + cfg.linear_value_head_dim) as u64
    };
    let shared_floats = (2 * cfg.shared_expert_intermediate_size * cfg.hidden_size
        + cfg.hidden_size * cfg.shared_expert_intermediate_size
        + cfg.hidden_size) as u64;
    let router_floats = (cfg.num_experts * cfg.hidden_size) as u64;
    let expert_floats = (3 * cfg.moe_intermediate_size * cfg.hidden_size) as u64;
    let floats = 2 * hyper_floats
        + attn_floats
        + shared_floats
        + router_floats
        + local_experts as u64 * expert_floats;
    floats * 4
}

fn tensor_weight_bytes(t: &Tensor) -> u64 {
    (t.data.len() as u64) * 4
}

fn hyper_weight_bytes(h: &HyperConnections) -> u64 {
    (h.hc_norm.len() as u64) * 4
        + tensor_weight_bytes(&h.down)
        + tensor_weight_bytes(&h.up)
        + h.inject.as_ref().map_or(0, tensor_weight_bytes)
}

fn ple_weight_bytes(ple: &PleWeights) -> u64 {
    let mut bytes = tensor_weight_bytes(&ple.key)
        + tensor_weight_bytes(&ple.value)
        + tensor_weight_bytes(&ple.conv)
        + (ple.norm_query.len() + ple.norm_key.len() + ple.norm_conv.len()) as u64 * 4
        + ple.offsets.len() as u64 * 8;
    match &ple.storage {
        CpuPleStorage::Fp8 { shards, .. } => {
            bytes += shards.iter().map(|(_, data)| data.len() as u64).sum::<u64>() + 4;
        }
        CpuPleStorage::Nf4 {
            shards,
            row_bytes,
            channel_scales_f16_le,
            codebook_f32,
        } => {
            bytes += shards.iter().map(|(_, data)| data.len() as u64).sum::<u64>();
            bytes += *row_bytes as u64
                + channel_scales_f16_le.len() as u64
                + codebook_f32.len() as u64 * 4;
        }
    }
    bytes
}

fn model_weight_bytes(model: &Qwen4ForCausalLM) -> u64 {
    let mut bytes = tensor_weight_bytes(&model.weights.embedding)
        + tensor_weight_bytes(&model.weights.lm_head)
        + hyper_weight_bytes(&model.weights.mixer);
    for layer in &model.weights.layers {
        let attn = match &layer.attention {
            AttentionWeights::Gdn(w) => {
                tensor_weight_bytes(&w.input)
                    + tensor_weight_bytes(&w.conv)
                    + tensor_weight_bytes(&w.out)
                    + (w.a_log.len() + w.dt_bias.len() + w.norm.len()) as u64 * 4
            }
            AttentionWeights::Qsa(w) => {
                tensor_weight_bytes(&w.input)
                    + tensor_weight_bytes(&w.out)
                    + (w.q_norm.len() + w.k_norm.len() + w.idx_q_norm.len() + w.idx_k_norm.len())
                        as u64
                        * 4
            }
        };
        let moe = tensor_weight_bytes(&layer.moe.router)
            + layer
                .moe
                .gate_up
                .iter()
                .map(tensor_weight_bytes)
                .sum::<u64>()
            + layer
                .moe
                .down
                .iter()
                .map(tensor_weight_bytes)
                .sum::<u64>()
            + tensor_weight_bytes(&layer.moe.shared_gate_up)
            + tensor_weight_bytes(&layer.moe.shared_down)
            + layer.moe.shared_gate.len() as u64 * 4;
        bytes += attn
            + hyper_weight_bytes(&layer.attn_hyper)
            + hyper_weight_bytes(&layer.mlp_hyper)
            + moe
            + layer.ple.as_ref().map_or(0, ple_weight_bytes);
    }
    bytes
}

/// Executable multi-GPU mesh plan consumed by [`DistributedQwen4Backend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiGpuMeshPlan {
    pub pp: usize,
    pub tp: usize,
    pub ep: usize,
    pub dp: usize,
    pub strategy_label: String,
    pub placements: Vec<ShardPlacement>,
}

impl MultiGpuMeshPlan {
    /// Construct a uniform `pp × ep` mesh plan partitioning `num_layers` evenly
    /// across `pp` pipeline stages and `num_experts` evenly across `ep` expert ranks.
    ///
    /// Rank numbering is `rank = pp_rank * ep + ep_rank` (`ep_rank` varies fastest),
    /// matching the `stage_ep_shards` grouping in [`DistributedQwen4Backend::load`].
    /// Layers are contiguous per stage, and experts are contiguous per EP rank; in
    /// both cases remainders are spread over the first ranks so counts differ by at
    /// most one. Every expert belongs to exactly one EP rank per pipeline stage.
    pub fn uniform_pp_ep(
        pp: usize,
        ep: usize,
        num_layers: usize,
        num_experts: usize,
    ) -> Result<Self, String> {
        if pp == 0 || ep == 0 {
            return Err("pp and ep must be positive".into());
        }
        if pp > num_layers {
            return Err(format!("pp={pp} exceeds num_layers={num_layers}"));
        }
        if ep > num_experts {
            return Err(format!("ep={ep} exceeds num_experts={num_experts}"));
        }
        let layer_ranges = even_ranges(num_layers, pp);
        let expert_ranges = even_ranges(num_experts, ep);
        let mut placements = Vec::with_capacity(pp * ep);
        for (pp_rank, &(layer_start, layer_end)) in layer_ranges.iter().enumerate() {
            for (ep_rank, &(expert_start, expert_end)) in expert_ranges.iter().enumerate() {
                let rank = pp_rank * ep + ep_rank;
                let local_expert_ids: Vec<usize> = (expert_start..expert_end).collect();
                placements.push(ShardPlacement {
                    rank,
                    ordinal: rank,
                    pp_rank,
                    tp_rank: 0,
                    ep_rank,
                    layer_start,
                    layer_end,
                    local_expert_ids,
                    has_embeddings: pp_rank == 0,
                    has_lm_head: pp_rank + 1 == pp,
                    spilled_expert_bytes: 0,
                });
            }
        }
        let strategy_label = match (pp > 1, ep > 1) {
            (false, false) => "single".to_string(),
            (true, false) => "pp".to_string(),
            (false, true) => "ep".to_string(),
            (true, true) => "pp×ep".to_string(),
        };
        Ok(Self {
            pp,
            tp: 1,
            ep,
            dp: 1,
            strategy_label,
            placements,
        })
    }

    /// Pipeline-parallel-only uniform plan (`ep = 1`).
    pub fn uniform_pp(pp: usize, num_layers: usize, num_experts: usize) -> Result<Self, String> {
        Self::uniform_pp_ep(pp, 1, num_layers, num_experts)
    }

    /// Expert-parallel-only uniform plan (`pp = 1`).
    pub fn uniform_ep(ep: usize, num_layers: usize, num_experts: usize) -> Result<Self, String> {
        Self::uniform_pp_ep(1, ep, num_layers, num_experts)
    }

    /// Structural per-shard balance report. When `model_cfg` is provided, the
    /// `estimated_weight_bytes` column is estimated from Qwen4 geometry for the
    /// shard's exact layer slice and routed-expert count (excludes PLE tables and
    /// replicated non-layer buffers such as the shared expert).
    pub fn balance_report(&self, model_cfg: Option<&Qwen4TextConfig>) -> MeshBalanceReport {
        let shards = self
            .placements
            .iter()
            .map(|p| {
                let local_experts = p.local_expert_ids.len();
                let estimated_weight_bytes = match model_cfg {
                    Some(cfg) => {
                        let mut bytes = 0u64;
                        for layer in p.layer_start..p.layer_end {
                            bytes += estimate_layer_weight_bytes(cfg, layer, local_experts);
                        }
                        let io_bytes =
                            cfg.vocab_size as u64 * cfg.hidden_size as u64 * 4;
                        if p.has_embeddings {
                            bytes += io_bytes;
                        }
                        if p.has_lm_head {
                            bytes += io_bytes;
                        }
                        bytes
                    }
                    None => 0,
                };
                ShardBalance {
                    rank: p.rank,
                    pp_rank: p.pp_rank,
                    ep_rank: p.ep_rank,
                    layer_count: p.layer_count(),
                    expert_count: local_experts,
                    has_embeddings: p.has_embeddings,
                    has_lm_head: p.has_lm_head,
                    estimated_weight_bytes,
                }
            })
            .collect();
        MeshBalanceReport::from_shards(shards)
    }

    pub fn is_multi_rank(&self) -> bool {
        self.placements.len() > 1
    }

    /// Convert a planner [`dragha_engine_multi_gpu::planner::SplitPlan`] into an
    /// executable [`MultiGpuMeshPlan`].
    #[cfg(feature = "multi-gpu")]
    pub fn from_split_plan(plan: &dragha_engine_multi_gpu::planner::SplitPlan) -> Self {
        let pp = plan.strategy.pp.max(1);
        let tp = plan.strategy.tp.max(1);
        let ep = plan.strategy.ep.max(1);
        let dp = plan.strategy.dp.max(1);
        let _stage_width = tp * ep;
        let placements = plan
            .placements
            .iter()
            .enumerate()
            .map(|(rank, p)| {
                let pp_rank = p.pp_stage.min(pp - 1);
                ShardPlacement {
                    rank,
                    ordinal: p.ordinal,
                    pp_rank,
                    tp_rank: p.tp_rank,
                    ep_rank: p.ep_rank,
                    layer_start: p.layer_start,
                    layer_end: p.layer_end,
                    local_expert_ids: p.expert_ids.clone(),
                    has_embeddings: pp_rank == 0,
                    has_lm_head: pp_rank + 1 == pp,
                    spilled_expert_bytes: p.spilled_expert_bytes,
                }
            })
            .collect();
        Self {
            pp,
            tp,
            ep,
            dp,
            strategy_label: plan.strategy.kind().label().to_string(),
            placements,
        }
    }
}

/// Process-local active mesh plan populated by `multi_gpu_plan::check_startup`
/// when `DRAGHAENGINE_MULTI_GPU` approves a multi-device plan, then consumed by
/// `model_loader::get_model_with_parallel`.
static ACTIVE_MESH_PLAN: Mutex<Option<MultiGpuMeshPlan>> = Mutex::new(None);

pub fn set_active_mesh_plan(plan: Option<MultiGpuMeshPlan>) {
    if let Ok(mut guard) = ACTIVE_MESH_PLAN.lock() {
        *guard = plan;
    }
}

pub fn take_active_mesh_plan() -> Option<MultiGpuMeshPlan> {
    ACTIVE_MESH_PLAN.lock().ok().and_then(|mut g| g.take())
}

struct ShardWorker {
    placement: ShardPlacement,
    local_expert_set: Option<HashSet<usize>>,
    model: Qwen4ForCausalLM,
    /// Per-request execution state for this shard. Each `Qwen4Session` owns the
    /// GDN recurrent / QSA KV state only for the layers in `model.weights.layers`,
    /// so KV cache and recurrent state are split across PP stages automatically:
    /// a rank's state lives next to the layers resident on that shard.
    sessions: HashMap<i64, Qwen4Session>,
}

/// Multi-rank Qwen4 execution backend implementing [`ModelBackend`] over a
/// [`MultiGpuMeshPlan`] (PP × EP × TP).
///
/// Each shard holds only its assigned layer slice `[layer_start..layer_end)` and
/// local expert subset `local_expert_ids`. Pipeline stages run sequentially with
/// explicit hidden-state handoffs; expert-parallel ranks within each stage
/// evaluate disjoint routed experts and synchronize via `all_reduce(Sum)`.
pub struct DistributedQwen4Backend {
    plan: MultiGpuMeshPlan,
    metadata: ModelMetadata,
    cfg: AttrDict,
    shards: Vec<ShardWorker>,
    hidden_size: usize,
    vocab_size: usize,
    embed_shard_idx: usize,
    lm_head_shard_idx: usize,
    /// Per-PP-stage indices into `shards` (one per EP rank for `tp_rank == 0`).
    stage_ep_shards: Vec<Vec<usize>>,
    /// Reused EP scratch buffers so per-layer/per-token execution does not
    /// reallocate hidden-sized vectors on every rank and layer.
    ep_local_hidden: Vec<f32>,
    ep_rank0_post_attn: Vec<f32>,
    ep_partials: Vec<Vec<f32>>,
    ep_mlp_injs: Vec<Vec<f32>>,
    ep_reduced: Vec<f32>,
    spans_scratch: Vec<(usize, usize)>,
}

impl DistributedQwen4Backend {
    /// Load a Qwen4 checkpoint sharded according to `plan`.
    pub fn load(
        checkpoint_dir: impl AsRef<Path>,
        plan: MultiGpuMeshPlan,
        cfg: AttrDict,
    ) -> Result<Self, String> {
        if plan.placements.is_empty() {
            return Err("MultiGpuMeshPlan has no shard placements".into());
        }
        if plan.dp > 1 {
            return Err(format!(
                "DistributedQwen4Backend handles model-parallel meshes (pp/ep/tp); dp={} requires data-parallel engine replicas",
                plan.dp
            ));
        }

        let dir = checkpoint_dir.as_ref();
        let mut shards = Vec::with_capacity(plan.placements.len());
        let mut embed_shard_idx = None;
        let mut lm_head_shard_idx = None;

        for (idx, placement) in plan.placements.iter().enumerate() {
            let local_expert_set = if plan.ep > 1 && !placement.local_expert_ids.is_empty() {
                Some(placement.local_expert_ids.iter().copied().collect::<HashSet<_>>())
            } else {
                None
            };
            let load_emb = placement.has_embeddings && embed_shard_idx.is_none();
            let load_head = placement.has_lm_head && lm_head_shard_idx.is_none();
            let model = Qwen4ForCausalLM::load_sharded(
                dir,
                placement.layer_start,
                placement.layer_end,
                local_expert_set.as_ref(),
                load_emb,
                load_head,
            )?;
            if load_emb {
                embed_shard_idx = Some(idx);
            }
            if load_head {
                lm_head_shard_idx = Some(idx);
            }
            shards.push(ShardWorker {
                placement: placement.clone(),
                local_expert_set,
                model,
                sessions: HashMap::new(),
            });
        }

        let embed_shard_idx =
            embed_shard_idx.ok_or("MultiGpuMeshPlan missing a shard with has_embeddings=true")?;
        let lm_head_shard_idx =
            lm_head_shard_idx.ok_or("MultiGpuMeshPlan missing a shard with has_lm_head=true")?;

        // Group shards by PP stage, choosing one representative per EP rank (tp_rank == 0).
        let mut stage_ep_shards: Vec<Vec<usize>> = vec![Vec::new(); plan.pp];
        for (idx, shard) in shards.iter().enumerate() {
            if shard.placement.tp_rank == 0 {
                stage_ep_shards[shard.placement.pp_rank].push(idx);
            }
        }
        for (pp_rank, group) in stage_ep_shards.iter_mut().enumerate() {
            group.sort_by_key(|&idx| shards[idx].placement.ep_rank);
            if group.is_empty() {
                return Err(format!("MultiGpuMeshPlan missing shards for pp_rank={pp_rank}"));
            }
        }

        let hidden_size = shards[embed_shard_idx].model.hidden_size();
        let vocab_size = shards[lm_head_shard_idx].model.vocab_size();
        let mut gpt = crate::model_executor::model_loader::gpt_cfg(&cfg);
        let mut metadata = match ModelMetadata::new(&gpt) {
            Ok(md) => md,
            Err(_) => {
                let cfg_path = dir.join("config.json");
                let hf_cfg = crate::hugging_face::model_config_loader::load_hf_model_config(&cfg_path)
                    .map_err(|e| format!("load Qwen4 ModelMetadata from {}: {e}", cfg_path.display()))?;
                gpt = crate::model_executor::model_loader::gpt_cfg(&hf_cfg);
                ModelMetadata::new(&gpt)?
            }
        };
        metadata.n_embed = hidden_size as i64;
        metadata.vocab_size = vocab_size as i64;

        Ok(Self {
            plan,
            metadata,
            cfg: gpt,
            shards,
            hidden_size,
            vocab_size,
            embed_shard_idx,
            lm_head_shard_idx,
            stage_ep_shards,
            ep_local_hidden: Vec::new(),
            ep_rank0_post_attn: Vec::new(),
            ep_partials: Vec::new(),
            ep_mlp_injs: Vec::new(),
            ep_reduced: Vec::new(),
            spans_scratch: Vec::new(),
        })
    }

    pub fn plan(&self) -> &MultiGpuMeshPlan {
        &self.plan
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Per-shard balance report measured from the loaded shards: layer count,
    /// assigned routed-expert count, and resident FP32 weight bytes (including
    /// embedding/lm_head on the owning stage and per-shard KV/GDN state is
    /// naturally local to the shard's session).
    pub fn balance_report(&self) -> MeshBalanceReport {
        let shards = self
            .shards
            .iter()
            .map(|worker| {
                let p = &worker.placement;
                let expert_count = if p.local_expert_ids.is_empty() {
                    worker.model.config.num_experts
                } else {
                    p.local_expert_ids.len()
                };
                ShardBalance {
                    rank: p.rank,
                    pp_rank: p.pp_rank,
                    ep_rank: p.ep_rank,
                    layer_count: worker.model.weights.layers.len(),
                    expert_count,
                    has_embeddings: p.has_embeddings,
                    has_lm_head: p.has_lm_head,
                    estimated_weight_bytes: model_weight_bytes(&worker.model),
                }
            })
            .collect();
        MeshBalanceReport::from_shards(shards)
    }

    fn forward_token_distributed_into(
        &mut self,
        state_id: i64,
        token_id: i64,
        reset_state: bool,
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        // Stage 0 embedding lookup.
        let mut hidden = self.shards[self.embed_shard_idx]
            .model
            .embed_tokens(&[token_id])?;

        // Reset sessions on all shards when a request begins at position 0.
        if reset_state && state_id >= 0 {
            for shard in &mut self.shards {
                shard
                    .sessions
                    .insert(state_id, Qwen4Session::new(&shard.model));
            }
        }

        // Pipeline stages 0..pp_size.
        for pp_rank in 0..self.plan.pp {
            let group = &self.stage_ep_shards[pp_rank];
            if group.len() == 1 {
                let shard = &mut self.shards[group[0]];
                let ShardWorker {
                    placement,
                    local_expert_set,
                    model,
                    sessions,
                } = shard;
                let layer_start = placement.layer_start;
                let layer_end = placement.layer_end;
                let mut ephemeral = if state_id < 0 {
                    Some(Qwen4Session::new(model))
                } else {
                    None
                };
                let session = if state_id >= 0 {
                    sessions
                        .entry(state_id)
                        .or_insert_with(|| Qwen4Session::new(model))
                } else {
                    ephemeral.as_mut().unwrap()
                };
                let position = session.state.token_history.len();
                for (local_idx, global_layer) in (layer_start..layer_end).enumerate() {
                    let layer_w = &model.weights.layers[local_idx];
                    session.forward_single_layer_sharded(
                        model,
                        global_layer,
                        layer_w,
                        token_id,
                        position,
                        &mut hidden,
                        local_expert_set.as_ref(),
                        true,
                        |_| Ok(()),
                    )?;
                }
                session.commit_token(token_id, model.eos_token_id);
            } else {
                // Multi-rank EP within this pipeline stage:
                // Every EP rank holds the same layer slice `[layer_start..layer_end)`
                // with disjoint routed experts; after each layer's MoE partial sum,
                // we execute an exact `all_reduce(Sum)` across all EP ranks before
                // BF16 rounding and MLP hyper-connection post-merge.
                let first_idx = group[0];
                let layer_start = self.shards[first_idx].placement.layer_start;
                let layer_end = self.shards[first_idx].placement.layer_end;
                let ep_count = group.len();

                // Ensure every EP shard has a session initialized for `state_id`.
                // Stateless calls (state_id < 0) allocate a throwaway session per
                // EP rank; persistent requests allocate none here and look up the
                // shard-owned session in the execution loop below.
                let mut ephemeral_sessions: Vec<Qwen4Session> = if state_id < 0 {
                    group
                        .iter()
                        .map(|&idx| Qwen4Session::new(&self.shards[idx].model))
                        .collect()
                } else {
                    for &idx in group {
                        let shard = &mut self.shards[idx];
                        shard
                            .sessions
                            .entry(state_id)
                            .or_insert_with(|| Qwen4Session::new(&shard.model));
                    }
                    Vec::new()
                };

                let position = if state_id >= 0 {
                    self.shards[first_idx]
                        .sessions
                        .get(&state_id)
                        .unwrap()
                        .state
                        .token_history
                        .len()
                } else {
                    0
                };

                // Take reusable scratch buffers out of `self` so the shard loop can
                // still borrow `self.shards`; restored at the end of the stage.
                let mut local_hidden_buf = std::mem::take(&mut self.ep_local_hidden);
                let mut rank0_post_attn = std::mem::take(&mut self.ep_rank0_post_attn);
                let mut partials = std::mem::take(&mut self.ep_partials);
                let mut mlp_injs = std::mem::take(&mut self.ep_mlp_injs);
                let mut reduced = std::mem::take(&mut self.ep_reduced);
                if partials.len() != ep_count {
                    partials.resize_with(ep_count, Vec::new);
                }
                if mlp_injs.len() != ep_count {
                    mlp_injs.resize_with(ep_count, Vec::new);
                }

                for (local_idx, global_layer) in (layer_start..layer_end).enumerate() {
                    // 1. Replicated PLE + Attention + MLP pre-HC on each EP rank,
                    //    computing each rank's partial routed-MoE (+ shared on ep_rank=0).
                    for (ep_i, &shard_idx) in group.iter().enumerate() {
                        let shard = &mut self.shards[shard_idx];
                        let session = if state_id >= 0 {
                            shard.sessions.get_mut(&state_id).unwrap()
                        } else {
                            &mut ephemeral_sessions[ep_i]
                        };
                        let layer_w = &shard.model.weights.layers[local_idx];
                        let cfg = &shard.model.config;
                        local_hidden_buf.clear();
                        local_hidden_buf.extend_from_slice(&hidden);

                        if global_layer == cfg.ple_layer_id_0indexed {
                            let ple = layer_w.ple.as_ref().ok_or("missing PLE weights on EP shard")?;
                            let ple_hidden = session.state.ple(
                                token_id,
                                &local_hidden_buf,
                                ple,
                                cfg,
                                shard.model.eos_token_id,
                            )?;
                            local_hidden_buf.clear();
                            local_hidden_buf.extend_from_slice(&ple_hidden);
                        }
                        let (attn_in, attn_inj) = layer_w
                            .attn_hyper
                            .pre(&local_hidden_buf, 1, cfg)
                            .map_err(|e| format!("EP layer {global_layer} attn HC: {e}"))?;
                        let attn_out = match &layer_w.attention {
                            AttentionWeights::Gdn(w) => {
                                let gdn_slot = (0..global_layer)
                                    .filter(|&l| cfg.is_linear_attention_layer(l))
                                    .count();
                                session.state.token(&attn_in, w, cfg, gdn_slot)?
                            }
                            AttentionWeights::Qsa(w) => {
                                let qsa_slot = (0..global_layer)
                                    .filter(|&l| cfg.is_full_attention_layer(l))
                                    .count();
                                session.state.qsa(&attn_in, qsa_slot, position, w, cfg)?
                            }
                        };
                        layer_w
                            .attn_hyper
                            .post(&mut local_hidden_buf, &attn_out, &attn_inj, cfg)?;

                        // Only rank 0's post-attention hidden is needed for the
                        // shared MLP hyper-connection post-merge below; attention
                        // is replicated so all EP ranks produce the same value.
                        if ep_i == 0 {
                            rank0_post_attn.clear();
                            rank0_post_attn.extend_from_slice(&local_hidden_buf);
                        }

                        let (mlp_in, mlp_inj) = layer_w
                            .mlp_hyper
                            .pre(&local_hidden_buf, 1, cfg)
                            .map_err(|e| format!("EP layer {global_layer} MLP HC: {e}"))?;
                        partials[ep_i] = layer_w.moe.forward_token_partial(
                            &mlp_in,
                            cfg,
                            shard.local_expert_set.as_ref(),
                            ep_i == 0,
                        )?;
                        mlp_injs[ep_i] = mlp_inj;
                    }

                    // 2. Collective EP `all_reduce(Sum)` across ranks, followed by BF16 rounding.
                    reduced.clear();
                    reduced.resize(self.hidden_size, 0.0);
                    for p in partials.iter().take(ep_count) {
                        for (dst, &src) in reduced.iter_mut().zip(p.iter()) {
                            *dst += src;
                        }
                    }
                    for v in &mut reduced {
                        *v = crate::model_executor::models::qwen4::tensor::bf16(*v);
                    }

                    // 3. Apply MLP hyper-connection post-merge on rank 0 (identical on all EP ranks).
                    let shard0 = &self.shards[group[0]];
                    let layer_w0 = &shard0.model.weights.layers[local_idx];
                    layer_w0.mlp_hyper.post(
                        &mut rank0_post_attn,
                        &reduced,
                        &mlp_injs[0],
                        &shard0.model.config,
                    )?;
                    hidden.clear();
                    hidden.extend_from_slice(&rank0_post_attn);
                }

                for (ep_i, &shard_idx) in group.iter().enumerate() {
                    let shard = &mut self.shards[shard_idx];
                    let eos = shard.model.eos_token_id;
                    let session = if state_id >= 0 {
                        shard.sessions.get_mut(&state_id).unwrap()
                    } else {
                        &mut ephemeral_sessions[ep_i]
                    };
                    session.commit_token(token_id, eos);
                }

                self.ep_local_hidden = local_hidden_buf;
                self.ep_rank0_post_attn = rank0_post_attn;
                self.ep_partials = partials;
                self.ep_mlp_injs = mlp_injs;
                self.ep_reduced = reduced;
            }
        }

        // Final pipeline stage mixer projection. Write directly into `out` so
        // batched callers avoid an extra per-token Vec allocation/copy.
        let final_hidden = self.shards[self.lm_head_shard_idx]
            .model
            .mix_final_hidden(&hidden)?;
        out.extend_from_slice(&final_hidden);
        Ok(())
    }

    fn resolve_hidden<'a>(
        &'a self,
        hidden_states: &'a [f32],
        needed_tokens: usize,
    ) -> Result<&'a [f32], String> {
        let h = self.hidden_size;
        let needed = needed_tokens
            .checked_mul(h)
            .ok_or_else(|| "DistributedQwen4Backend: hidden size overflow".to_string())?;
        if hidden_states.len() >= needed && !hidden_states.is_empty() {
            return Ok(hidden_states);
        }
        Err(format!(
            "DistributedQwen4Backend: hidden_states len {} < required {}",
            hidden_states.len(),
            needed
        ))
    }
}

impl ModelBackend for DistributedQwen4Backend {
    fn backend_name(&self) -> &'static str {
        "qwen4-distributed"
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn cfg(&self) -> &AttrDict {
        &self.cfg
    }

    fn forward(
        &mut self,
        kv_caches: &GPUCacheInterface,
        input_metadata: &InputMetadataV4,
    ) -> CausalLMForwardOutput {
        self.try_forward(kv_caches, input_metadata)
            .expect("DistributedQwen4Backend forward failed")
    }

    fn try_forward(
        &mut self,
        _kv_caches: &GPUCacheInterface,
        input_metadata: &InputMetadataV4,
    ) -> Result<CausalLMForwardOutput, String> {
        let total_q = input_metadata.total_q;
        let num_reqs = input_metadata.num_reqs;
        let h = self.hidden_size;
        if total_q == 0 || num_reqs == 0 {
            return Ok(CausalLMForwardOutput::new(Vec::new(), h));
        }

        let mut spans = std::mem::take(&mut self.spans_scratch);
        spans.clear();
        if spans.capacity() < num_reqs {
            spans.reserve(num_reqs - spans.capacity());
        }
        if input_metadata.query_start_loc.len() > num_reqs {
            for r in 0..num_reqs {
                let s = input_metadata.query_start_loc[r].max(0) as usize;
                let e = input_metadata.query_start_loc[r + 1].max(0) as usize;
                spans.push((s, e.min(input_metadata.input_ids.len())));
            }
        } else if input_metadata.seq_lens_q.len() >= num_reqs {
            let mut cursor = 0usize;
            for &q in &input_metadata.seq_lens_q[..num_reqs] {
                let next = (cursor + q.max(0) as usize).min(input_metadata.input_ids.len());
                spans.push((cursor, next));
                cursor = next;
            }
        } else {
            spans.push((0, total_q.min(input_metadata.input_ids.len())));
        }

        let mut hidden = Vec::with_capacity(total_q * h);
        for (req_idx, &(start, end)) in spans.iter().enumerate() {
            let state_id = input_metadata.state_ids.get(req_idx).copied().unwrap_or(-1);
            let start_pos = input_metadata.positions.get(start).copied().unwrap_or(0);
            let mut reset = input_metadata.is_prompt && start_pos == 0;
            for &tok in &input_metadata.input_ids[start..end] {
                self.forward_token_distributed_into(state_id, tok as i64, reset, &mut hidden)?;
                reset = false;
            }
        }
        self.spans_scratch = spans;
        if hidden.len() < total_q * h {
            hidden.resize(total_q * h, 0.0);
        }
        Ok(CausalLMForwardOutput::new(hidden, h))
    }

    fn logits(&self, hidden_states: &[f32], num_tokens: usize) -> Vec<f32> {
        self.try_logits(hidden_states, num_tokens)
            .expect("DistributedQwen4Backend logits failed")
    }

    fn try_logits(&self, hidden_states: &[f32], num_tokens: usize) -> Result<Vec<f32>, String> {
        if num_tokens == 0 {
            return Ok(Vec::new());
        }
        let h = self.resolve_hidden(hidden_states, num_tokens)?;
        self.shards[self.lm_head_shard_idx]
            .model
            .project_lm_head(h, num_tokens)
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
        let h = self.resolve_hidden(hidden_states, total_q)?;
        self.shards[self.lm_head_shard_idx]
            .model
            .logits_selected_from_hidden(h, total_q, selected_rows)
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
        let h = self.resolve_hidden(hidden_states, total_q)?;
        let ids = self.shards[self.lm_head_shard_idx]
            .model
            .sample_greedy_from_hidden(h, total_q, selected_rows)?;
        Ok(Some(ids))
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn allocate_output(&mut self, max_batch_size: usize) -> CausalLMForwardOutput {
        CausalLMForwardOutput::new(vec![0.0f32; max_batch_size * self.hidden_size], self.hidden_size)
    }
}

/// Real NCCL collective adapter bridging [`crate::device::cuda::comm::CudaComm`]
/// to `dragha_engine_multi_gpu::comm::CollectiveBackend`.
#[cfg(all(feature = "cuda", feature = "multi-gpu"))]
pub struct CudaNcclCollective {
    comm: crate::device::cuda::comm::CudaComm,
    rank: usize,
    world_size: usize,
}

#[cfg(all(feature = "cuda", feature = "multi-gpu"))]
impl CudaNcclCollective {
    pub fn new(comm: crate::device::cuda::comm::CudaComm) -> Self {
        let rank = comm.layout().rank;
        let world_size = comm.layout().world_size;
        Self {
            comm,
            rank,
            world_size,
        }
    }

    pub fn inner(&self) -> &crate::device::cuda::comm::CudaComm {
        &self.comm
    }
}

#[cfg(all(feature = "cuda", feature = "multi-gpu"))]
impl dragha_engine_multi_gpu::comm::CollectiveBackend for CudaNcclCollective {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce(
        &self,
        buf: &mut [f32],
        op: dragha_engine_multi_gpu::comm::ReduceOp,
    ) -> dragha_engine_multi_gpu::Result<()> {
        let mapped = match op {
            dragha_engine_multi_gpu::comm::ReduceOp::Sum => crate::device::ReduceOp::Sum,
            dragha_engine_multi_gpu::comm::ReduceOp::Max => crate::device::ReduceOp::Max,
            dragha_engine_multi_gpu::comm::ReduceOp::Min => crate::device::ReduceOp::Min,
        };
        self.comm
            .try_all_reduce(buf, mapped)
            .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)
    }

    fn gather(&self, data: &[f32], root: usize) -> dragha_engine_multi_gpu::Result<Vec<Vec<f32>>> {
        self.comm
            .try_gather(data, root)
            .map(|opt| opt.unwrap_or_default())
            .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)
    }

    fn broadcast(&self, buf: &mut [f32], root: usize) -> dragha_engine_multi_gpu::Result<()> {
        self.comm
            .try_broadcast(buf, root)
            .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)
    }

    fn all_to_all(&self, send: &[Vec<f32>]) -> dragha_engine_multi_gpu::Result<Vec<Vec<f32>>> {
        if send.len() != self.world_size {
            return Err(dragha_engine_multi_gpu::MultiGpuError::Collective(format!(
                "all_to_all send len {} != world_size {}",
                send.len(),
                self.world_size
            )));
        }
        let mut received = vec![Vec::new(); self.world_size];
        for dst in 0..self.world_size {
            if let Some(gathered) = self
                .comm
                .try_gather(&send[dst], dst)
                .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)?
            {
                received = gathered;
            }
        }
        Ok(received)
    }

    fn send(&self, _dst: usize, data: &[f32]) -> dragha_engine_multi_gpu::Result<()> {
        let mut tmp = data.to_vec();
        self.comm
            .try_broadcast(&mut tmp, self.rank)
            .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)
    }

    fn recv(&self, src: usize) -> dragha_engine_multi_gpu::Result<Vec<f32>> {
        let mut len_buf = [0.0f32; 1];
        self.comm
            .try_broadcast(&mut len_buf, src)
            .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)?;
        let len = len_buf[0].max(0.0) as usize;
        let mut buf = vec![0.0f32; len];
        if len > 0 {
            self.comm
                .try_broadcast(&mut buf, src)
                .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)?;
        }
        Ok(buf)
    }

    fn barrier(&self) -> dragha_engine_multi_gpu::Result<()> {
        self.comm
            .try_barrier()
            .map_err(dragha_engine_multi_gpu::MultiGpuError::Collective)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_executor::model_metadata_utils::InputMetadataV4;
    use std::path::PathBuf;

    fn tiny_fixture_dir() -> Option<PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
        dir.join("config.json").is_file().then_some(dir)
    }

    fn tiny_attr_cfg(dir: &Path) -> AttrDict {
        let raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        AttrDict::from_value(val)
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        for (a, e) in actual.iter().zip(expected.iter()) {
            let d = (a - e).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        assert!(
            max_diff <= tol,
            "{label}: max_diff={max_diff} exceeds tol={tol}"
        );
    }

    #[test]
    fn distributed_pp2_ep2_and_pp2xep2_match_single_device_qwen4() {
        let Some(dir) = tiny_fixture_dir() else {
            return;
        };
        let single = Qwen4ForCausalLM::load(&dir).unwrap();
        let num_layers = single.config.num_hidden_layers;
        let num_experts = single.config.num_experts;
        let cfg = tiny_attr_cfg(&dir);
        let prompt = [5i64, 6, 7, 8, 9];

        let mut single_sess = Qwen4Session::new(&single);
        let ref_prefill_hidden = single_sess.prefill_hidden(&single, &prompt).unwrap();
        let ref_prefill_logits = single
            .logits_from_hidden(&ref_prefill_hidden, prompt.len())
            .unwrap();
        let (ref_next_tok, ref_step2) = single_sess.greedy(&single, 11).unwrap();

        for (pp, ep) in [(2, 1), (1, 2), (2, 2)] {
            let label = format!("PP={pp},EP={ep}");
            let plan = MultiGpuMeshPlan::uniform_pp_ep(pp, ep, num_layers, num_experts).unwrap();
            assert_eq!(plan.placements.len(), pp * ep);
            let mut backend = DistributedQwen4Backend::load(&dir, plan, cfg.clone()).unwrap();
            assert_eq!(backend.num_shards(), pp * ep);

            // Verify each EP shard actually omitted remote experts.
            if ep > 1 {
                for shard in &backend.shards {
                    let loaded_experts = shard.model.weights.layers[0]
                        .moe
                        .gate_up
                        .iter()
                        .filter(|t| t.rows > 0)
                        .count();
                    assert_eq!(loaded_experts, num_experts / ep, "{label}: expert memory shard");
                }
            }

            let cache = GPUCacheInterface::default();
            let prefill_md = InputMetadataV4 {
                is_prompt: true,
                num_reqs: 1,
                total_q: prompt.len(),
                max_seqlen_q: prompt.len(),
                max_seqlen_k: prompt.len(),
                input_ids: prompt.iter().map(|&t| t as i32).collect(),
                positions: (0..prompt.len() as i32).collect(),
                seq_lens_q: vec![prompt.len() as i32],
                seq_lens_k: vec![prompt.len() as i32],
                query_start_loc: vec![0, prompt.len() as i32],
                block_tables: Vec::new(),
                max_num_blocks: 0,
                context_lens: vec![prompt.len() as i32],
                slot_mapping: Vec::new(),
                state_ids: vec![0],
                swa_valid_starts: vec![0],
                so_status: vec![0],
                ngram_ids: Vec::new(),
                ngram_token_ids: None,
                ngram_row_size: 0,
                images_seq_mask: None,
            };
            let out = backend.try_forward(&cache, &prefill_md).unwrap();
            assert_close(&out.hidden_states, &ref_prefill_hidden, 1e-4, &format!("{label} prefill hidden"));
            let logits = backend.try_logits(&out.hidden_states, prompt.len()).unwrap();
            assert_close(&logits, &ref_prefill_logits, 1e-4, &format!("{label} prefill logits"));

            // Decode step using persistent per-shard state_id=0.
            let decode_md = InputMetadataV4 {
                is_prompt: false,
                num_reqs: 1,
                total_q: 1,
                max_seqlen_q: 1,
                max_seqlen_k: prompt.len() + 1,
                input_ids: vec![11],
                positions: vec![prompt.len() as i32],
                seq_lens_q: vec![1],
                seq_lens_k: vec![(prompt.len() + 1) as i32],
                query_start_loc: vec![0, 1],
                block_tables: Vec::new(),
                max_num_blocks: 0,
                context_lens: vec![(prompt.len() + 1) as i32],
                slot_mapping: Vec::new(),
                state_ids: vec![0],
                swa_valid_starts: vec![0],
                so_status: vec![0],
                ngram_ids: Vec::new(),
                ngram_token_ids: None,
                ngram_row_size: 0,
                images_seq_mask: None,
            };
            let d_out = backend.try_forward(&cache, &decode_md).unwrap();
            let d_logits = backend.try_logits(&d_out.hidden_states, 1).unwrap();
            assert_close(&d_logits, &ref_step2.logits, 1e-4, &format!("{label} decode logits"));
            let greedy = backend
                .try_sample_greedy(&d_out.hidden_states, 1, &[0])
                .unwrap()
                .unwrap();
            assert_eq!(greedy, vec![ref_next_tok as i32], "{label} greedy token parity");
        }
    }

    #[test]
    fn uniform_pp_ep_balance_pp3_ep2_on_40_layers_256_experts() {
        let plan = MultiGpuMeshPlan::uniform_pp_ep(3, 2, 40, 256).unwrap();
        assert_eq!(plan.placements.len(), 6);
        assert_eq!(plan.strategy_label, "pp×ep");

        let report = plan.balance_report(None);
        assert!(report.layers_balanced(), "layer skew {}", report.layer_skew());
        assert!(report.experts_balanced(), "expert skew {}", report.expert_skew());
        assert_eq!(report.min_layers, 13);
        assert_eq!(report.max_layers, 14);
        assert_eq!(report.layer_skew(), 1);
        assert_eq!(report.min_experts, 128);
        assert_eq!(report.max_experts, 128);
        assert_eq!(report.expert_skew(), 0);

        for p in &plan.placements {
            assert_eq!(p.rank, p.pp_rank * plan.ep + p.ep_rank);
            assert_eq!(p.ordinal, p.rank);
            assert_eq!(p.has_embeddings, p.pp_rank == 0);
            assert_eq!(p.has_lm_head, p.pp_rank == 2);
        }

        let mut covered = vec![false; 40];
        for pp_rank in 0..3 {
            let mut stage: Vec<&ShardPlacement> = plan
                .placements
                .iter()
                .filter(|p| p.pp_rank == pp_rank)
                .collect();
            stage.sort_by_key(|p| p.ep_rank);
            assert_eq!(stage.len(), 2);
            assert_eq!(stage[0].ep_rank, 0);
            assert_eq!(stage[1].ep_rank, 1);
            assert!(stage.windows(2).all(|w| {
                w[0].layer_start == w[1].layer_start && w[0].layer_end == w[1].layer_end
            }));
            for l in stage[0].layer_start..stage[0].layer_end {
                assert!(!covered[l], "layer {l} assigned twice");
                covered[l] = true;
            }

            let mut seen = vec![0usize; 256];
            for p in &stage {
                assert!(p.expert_count() >= 128);
                for &e in &p.local_expert_ids {
                    seen[e] += 1;
                }
            }
            assert!(
                seen.iter().all(|&c| c == 1),
                "every expert must be on exactly one EP rank per stage"
            );
        }
        assert!(covered.iter().all(|&c| c), "all 40 layers must be covered");

        let cfg = Qwen4TextConfig::default();
        let estimated = plan.balance_report(Some(&cfg));
        assert!(estimated.min_weight_bytes > 0);
        assert!(estimated.max_weight_bytes >= estimated.min_weight_bytes);
    }

    #[test]
    fn uniform_pp_ep_spreads_remainders_and_constructors() {
        let plan = MultiGpuMeshPlan::uniform_pp_ep(3, 3, 10, 13).unwrap();
        let report = plan.balance_report(None);
        assert_eq!((report.min_layers, report.max_layers), (3, 4));
        assert_eq!(report.layer_skew(), 1);
        assert_eq!((report.min_experts, report.max_experts), (4, 5));
        assert_eq!(report.expert_skew(), 1);
        assert!(report.layers_balanced());
        assert!(report.experts_balanced());

        for pp_rank in 0..3 {
            let mut seen = vec![0usize; 13];
            for p in plan.placements.iter().filter(|p| p.pp_rank == pp_rank) {
                let expected = if p.ep_rank < 1 { 5 } else { 4 };
                assert_eq!(p.expert_count(), expected);
                for &e in &p.local_expert_ids {
                    seen[e] += 1;
                }
            }
            assert!(seen.iter().all(|&c| c == 1));
        }

        let pp_only = MultiGpuMeshPlan::uniform_pp(3, 40, 256).unwrap();
        assert_eq!(pp_only.placements.len(), 3);
        assert_eq!(pp_only.pp, 3);
        assert_eq!(pp_only.ep, 1);
        assert_eq!(pp_only.strategy_label, "pp");
        assert!(pp_only
            .balance_report(None)
            .shards
            .iter()
            .all(|s| s.expert_count == 256));

        let ep_only = MultiGpuMeshPlan::uniform_ep(2, 40, 256).unwrap();
        assert_eq!(ep_only.placements.len(), 2);
        assert_eq!(ep_only.pp, 1);
        assert_eq!(ep_only.ep, 2);
        assert_eq!(ep_only.strategy_label, "ep");
        assert!(ep_only
            .balance_report(None)
            .shards
            .iter()
            .all(|s| s.layer_count == 40 && s.expert_count == 128));
    }

    #[test]
    fn backend_balance_report_matches_loaded_shards() {
        let Some(dir) = tiny_fixture_dir() else {
            return;
        };
        let single = Qwen4ForCausalLM::load(&dir).unwrap();
        let num_layers = single.config.num_hidden_layers;
        let num_experts = single.config.num_experts;
        let cfg = tiny_attr_cfg(&dir);
        let (pp, ep) = (2usize, 2usize);
        let plan = MultiGpuMeshPlan::uniform_pp_ep(pp, ep, num_layers, num_experts).unwrap();
        let backend = DistributedQwen4Backend::load(&dir, plan, cfg).unwrap();
        let report = backend.balance_report();
        assert_eq!(report.shards.len(), pp * ep);
        assert!(report.layers_balanced());
        assert!(report.experts_balanced());
        assert_eq!(report.min_layers, num_layers / pp);
        assert_eq!(report.max_layers, (num_layers + pp - 1) / pp);
        assert_eq!(report.min_experts, num_experts / ep);
        assert_eq!(report.max_experts, (num_experts + ep - 1) / ep);
        for (i, shard) in report.shards.iter().enumerate() {
            let p = &backend.plan().placements[i];
            assert_eq!(shard.rank, p.rank);
            assert_eq!(shard.layer_count, p.layer_end - p.layer_start);
            assert_eq!(shard.expert_count, p.local_expert_ids.len());
            assert!(shard.estimated_weight_bytes > 0);
        }
    }
}
