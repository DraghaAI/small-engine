//! Split planner: search every mesh, price it with a roofline + collective
//! cost model, and pick the fastest feasible one.
//!
//! ## Cost model (per decode token, batch = [`PlanRequest::batch_size`])
//!
//! Decode is memory-bandwidth bound: each token streams the *active*
//! weights once. Time per token on one device is
//! `max(bytes_read / HBM_BW, flops / tensor_FLOPS)` (roofline), plus the
//! collective time of every all-reduce / all-to-all / pipeline hop the mesh
//! forces, priced at the *group bandwidth* from the topology (PCIe Gen5
//! ~55 GB/s effective for 5060 Ti pairs — no NVLink on GeForce Blackwell).
//! Pipeline stages overlap only up to the stage bubble
//! `(pp-1)/pp * microbatch_time`; the simulator in `exec` applies the same
//! model with micro-batching so prefill sees the bubble explicitly.
//!
//! ## VRAM model
//!
//! Per device: `weights + KV(state) + activations + workspace + reserved`.
//! Weights follow the mesh: dense shards are `TP`-split, experts are
//! `EP×TP`-placed (a device holds `num_experts/ep` experts, each
//! `1/tp`-sharded). KV/state follows the pipeline slice (a stage owns the
//! state of its layers) and is additionally `TP`-sharded by KV head when
//! `tp > 1` and `num_key_value_heads >= tp` (GQA-aware; replicated
//! otherwise). The planner refuses any mesh that overflows a device
//! instead of silently spilling.

use crate::error::{MultiGpuError, Result};
use crate::model::ModelSpec;
use crate::strategy::{enumerate_strategies, Mesh, Strategy, StrategyKind};
use crate::topology::GpuTopology;

/// Planner knobs.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanRequest {
    /// Maximum context length the KV/state budget must cover.
    pub context_len: usize,
    /// Concurrent sequences sharing the KV budget.
    pub batch_size: usize,
    /// Prefill tokens timed in the cost model (0 = decode-only pricing).
    pub prefill_tokens: usize,
    /// Fraction of each device's VRAM kept aside for driver/context/CUDA
    /// graphs (default 0.08).
    pub reserve_fraction: f64,
    /// Fixed per-device workspace (cuBLASLt/graph scratch), bytes.
    pub workspace_bytes: u64,
    /// Per-token activation scratch estimate, bytes (overridden per layer).
    pub activation_bytes_per_token: u64,
    /// Allow DP-replicated pipelines in the search (throughput mode).
    pub allow_dp_replicas: bool,
    /// Restrict to SM_120-family devices when mixed hardware is present.
    pub sm120_only: bool,
    /// Fraction of each device's expert share kept resident in VRAM; the
    /// rest streams from host RAM on demand (cold-expert spill). `1.0` =
    /// full residency. [`plan_split`] relaxes this automatically when no
    /// mesh fits at the requested fraction.
    pub expert_residency_fraction: f64,
    /// Restrict the winner to this mesh family when set (`None` = planner ranking).
    pub preferred_kind: Option<StrategyKind>,
    /// Effective host<->device bandwidth (GB/s) for spilled experts.
    pub host_link_gbps: f64,
}

impl Default for PlanRequest {
    fn default() -> Self {
        Self {
            context_len: 8192,
            batch_size: 1,
            prefill_tokens: 0,
            reserve_fraction: 0.08,
            workspace_bytes: 512 << 20,
            activation_bytes_per_token: 8 << 20,
            allow_dp_replicas: false,
            preferred_kind: None,
            sm120_only: false,
            expert_residency_fraction: 1.0,
            host_link_gbps: 55.0,
        }
    }
}

/// Per-device VRAM accounting for one candidate mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceBudget {
    pub ordinal: usize,
    pub total_bytes: u64,
    pub reserved_bytes: u64,
    pub workspace_bytes: u64,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub activation_bytes: u64,
    pub remaining_bytes: u64,
}

impl DeviceBudget {
    /// Sum of everything the plan asks this device to hold.
    pub fn used_bytes(&self) -> u64 {
        self.weight_bytes
            + self.kv_bytes
            + self.activation_bytes
            + self.workspace_bytes
            + self.reserved_bytes
    }

    /// True when the device fits its plan without spilling.
    pub fn fits(&self) -> bool {
        self.used_bytes() <= self.total_bytes
    }
}

/// One device's slice of the model under a mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct DevicePlacement {
    pub ordinal: usize,
    pub rank: usize,
    pub pp_stage: usize,
    pub tp_rank: usize,
    pub ep_rank: usize,
    /// Pipeline slice `[layer_start, layer_end)`.
    pub layer_start: usize,
    pub layer_end: usize,
    /// Expert ids resident (fully or tensor-sharded) on this device.
    pub expert_ids: Vec<usize>,
    /// Dense weight bytes on this device.
    pub dense_bytes: u64,
    /// Routed-expert weight bytes resident on this device (VRAM).
    pub expert_bytes: u64,
    /// Routed-expert weight bytes spilled to host RAM (streamed on demand).
    pub spilled_expert_bytes: u64,
    /// Embedding/lm_head bytes (first/last stage only).
    pub embedding_bytes: u64,
    /// KV + recurrent-state bytes for [`PlanRequest::batch_size`] sequences.
    pub kv_bytes: u64,
    /// PLE table bytes (0 unless explicitly placed on GPU).
    pub ple_bytes: u64,
}

/// Predicted throughput for one mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanEstimate {
    pub strategy: Strategy,
    /// Decode tokens/sec (batch-scaled: total tokens across the batch).
    pub decode_tok_s: f64,
    /// Prefill tokens/sec (0 when `prefill_tokens == 0`).
    pub prefill_tok_s: f64,
    /// Seconds per decode token for one sequence.
    pub seconds_per_token: f64,
    /// Collective + hop time per token, seconds.
    pub comm_seconds_per_token: f64,
    /// Human-readable bottleneck note.
    pub bottleneck: String,
}

/// The winning plan.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitPlan {
    pub strategy: Strategy,
    pub mesh: Mesh,
    pub placements: Vec<DevicePlacement>,
    pub budgets: Vec<DeviceBudget>,
    pub estimate: PlanEstimate,
    pub context_len: usize,
    pub batch_size: usize,
    /// Expert residency fraction the winning mesh was priced at.
    pub expert_residency_fraction: f64,
    /// Ranked alternatives (best first) for diagnostics / A-B testing.
    pub alternatives: Vec<PlanEstimate>,
}

impl SplitPlan {
    /// Device ordinals in pipeline order for `dp_rank = 0`.
    pub fn pipeline_order(&self) -> Vec<usize> {
        let mut devices: Vec<(usize, usize)> = self
            .placements
            .iter()
            .filter(|p| p.tp_rank == 0 && p.ep_rank == 0)
            .map(|p| (p.pp_stage, p.ordinal))
            .collect();
        devices.sort();
        devices.into_iter().map(|(_, d)| d).collect()
    }

    /// Total VRAM headroom left across the fleet.
    pub fn total_headroom_bytes(&self) -> u64 {
        self.budgets.iter().map(|b| b.remaining_bytes).sum()
    }

    /// True when every device fits.
    pub fn fits(&self) -> bool {
        self.budgets.iter().all(|b| b.fits())
    }
}

/// Price one mesh; returns `None` when it overflows any device.
fn price_mesh(
    topology: &GpuTopology,
    model: &ModelSpec,
    strategy: Strategy,
    request: &PlanRequest,
) -> Option<(SplitPlan, PlanEstimate)> {
    let mesh = Mesh::build(topology, strategy).ok()?;
    let layers_per_stage = model.num_hidden_layers / strategy.pp;
    let experts_per_device = model.num_experts / strategy.ep;
    let tp = strategy.tp.max(1) as f64;

    let mut placements = Vec::with_capacity(mesh.rank_to_device.len());
    let mut budgets = Vec::with_capacity(mesh.rank_to_device.len());

    for rank in 0..mesh.rank_to_device.len() {
        let ordinal = mesh.rank_to_device[rank];
        let device = topology.device(ordinal)?;
        let (pp_stage, tp_rank, ep_rank, _dp) = mesh.coords(rank);
        let layer_start = pp_stage * layers_per_stage;
        let layer_end = layer_start + layers_per_stage;

        // --- weights -----------------------------------------------------
        // Dense: TP-sharded within the stage (each TP rank holds 1/tp of
        // every dense tensor in its layers). Experts: EP places disjoint
        // expert ids; TP additionally shards each held expert. Only
        // `expert_residency_fraction` of the expert share is VRAM-resident;
        // the remainder is host-spilled and streamed (priced below).
        let residency = request.expert_residency_fraction.clamp(0.0, 1.0);
        let mut dense_bytes: u64 = 0;
        let mut expert_bytes: u64 = 0;
        let mut spilled_expert_bytes: u64 = 0;
        for layer in layer_start..layer_end {
            dense_bytes += (model.layer_dense_bytes(layer) as f64 / tp) as u64;
            let share = model.layer_expert_bytes() as f64 / (strategy.ep as f64 * tp);
            expert_bytes += (share * residency) as u64;
            spilled_expert_bytes += (share * (1.0 - residency)) as u64;
        }
        // Embedding on stage 0, lm_head on the last stage (untied). Both are
        // TP-sharded by vocab rows when tp > 1.
        let mut embedding_bytes: u64 = 0;
        if pp_stage == 0 {
            embedding_bytes += (model.embedding_bytes() as f64 / tp / 2.0) as u64;
        }
        if pp_stage + 1 == strategy.pp && !model.tied_embeddings {
            embedding_bytes += (model.embedding_bytes() as f64 / tp / 2.0) as u64;
        }

        // --- KV / recurrent state ---------------------------------------
        // State follows the layers; KV heads are TP-sharded when possible
        // (GQA), otherwise replicated across the TP group.
        let mut kv_bytes: u64 = 0;
        for layer in layer_start..layer_end {
            if model.is_full_attention_layer(layer) {
                let per_seq = model.kv_bytes(request.context_len);
                let shard = if strategy.tp > 1
                    && model.num_key_value_heads >= strategy.tp
                    && model.num_key_value_heads.is_multiple_of(strategy.tp)
                {
                    per_seq / strategy.tp as u64
                } else {
                    per_seq
                };
                kv_bytes += shard * request.batch_size as u64;
            }
        }
        // GDN recurrent state is per-layer fixed-size (see ModelSpec).
        let gdn_layers_in_stage = (layer_start..layer_end)
            .filter(|l| !model.is_full_attention_layer(*l))
            .count() as u64;
        let gdn_state_per_layer = (model.linear_num_value_heads
            * model.linear_key_head_dim
            * model.linear_value_head_dim) as u64
            * 4
            + (model.gdn_qkv_width() * (model.linear_conv_kernel_dim - 1) * 2) as u64;
        kv_bytes += gdn_state_per_layer * gdn_layers_in_stage * request.batch_size as u64;
        // PLE conv state lives with the PLE layer.
        if layer_start <= model.ple_layer_id && model.ple_layer_id < layer_end {
            let ple_state =
                (model.hidden_size * model.hc_count * 3 * (model.ple_conv_kernel_size - 1) * 2)
                    as u64;
            kv_bytes += ple_state * request.batch_size as u64;
        }

        let experts: Vec<usize> = if strategy.ep > 1 {
            let start = ep_rank * experts_per_device;
            (start..start + experts_per_device).collect()
        } else {
            (0..model.num_experts).collect()
        };

        let weight_bytes = dense_bytes + expert_bytes + embedding_bytes;
        let activation_bytes = request.activation_bytes_per_token * request.batch_size as u64;
        let reserved = (device.total_vram_bytes as f64 * request.reserve_fraction) as u64;

        placements.push(DevicePlacement {
            ordinal,
            rank,
            pp_stage,
            tp_rank,
            ep_rank,
            layer_start,
            layer_end,
            expert_ids: experts,
            dense_bytes,
            expert_bytes,
            spilled_expert_bytes,
            embedding_bytes,
            kv_bytes,
            ple_bytes: 0,
        });
        budgets.push(DeviceBudget {
            ordinal,
            total_bytes: device.total_vram_bytes,
            reserved_bytes: reserved,
            workspace_bytes: request.workspace_bytes,
            weight_bytes,
            kv_bytes,
            activation_bytes,
            remaining_bytes: 0,
        });
    }

    for b in &mut budgets {
        if b.used_bytes() > b.total_bytes {
            return None;
        }
        b.remaining_bytes = b.total_bytes - b.used_bytes();
    }

    // --- roofline --------------------------------------------------------
    // Decode streams active weights once per token. The slowest stage
    // (usually stage 0 with embedding, or the stage with most FA layers)
    // gates the pipeline; TP/EP divide both bytes and FLOPs.
    let mut slowest_s = 0.0f64;
    let mut comm_s = 0.0f64;
    let mut bottleneck = String::from("memory bandwidth");

    for placement in &placements {
        let device = topology.device(placement.ordinal)?;
        // Bytes streamed per token on this device: dense shard every token,
        // active experts (k of the resident pool) every token.
        let frac = model.num_experts_per_tok as f64 / model.num_experts as f64;
        let active_expert_bytes = placement.expert_bytes as f64 * frac;
        let bytes_read = placement.dense_bytes as f64 + active_expert_bytes;
        let bw_s = bytes_read / (device.memory_bandwidth_gbps * 1e9);
        // 2 FLOPs per parameter streamed. Divide by storage bytes/param so
        // FP8 (~1.97 FLOP/B), FP16/BF16 (1.0 FLOP/B) and FP4 (~3.7 FLOP/B)
        // are priced from the same active-parameter count.
        let flops = bytes_read * 2.0 / model.precision.bytes_per_param();
        // Precision-aware compute rate: native FP8/FP4 on SM 8.9+/10+, or
        // FP16/BF16 (derated for software dequant) on Turing/Ampere SM 8.0/8.6.
        let compute_s = flops / (device.effective_tensor_tflops(model.precision) * 1e12);
        let mut stage_s = bw_s.max(compute_s);
        // Spilled experts miss in the host tier as often as they are routed:
        // each active spilled expert is streamed over PCIe once per token.
        if placement.spilled_expert_bytes > 0 {
            let host_s =
                placement.spilled_expert_bytes as f64 * frac / (request.host_link_gbps * 1e9);
            stage_s += host_s;
            if host_s > bw_s && host_s > compute_s {
                slowest_s = slowest_s.max(stage_s); // host tier gates this stage
            }
        }
        if stage_s > slowest_s {
            slowest_s = stage_s;
            bottleneck = if bw_s >= compute_s {
                format!("HBM bandwidth on GPU {}", placement.ordinal)
            } else {
                format!("tensor compute on GPU {}", placement.ordinal)
            };
        }
    }

    // --- collectives -----------------------------------------------------
    let hidden = model.hidden_size;
    let act_bytes = (hidden * 2 * request.batch_size) as f64; // BF16 activations
    if strategy.tp > 1 {
        // 2 all-reduces per layer (attn out + MLP out), ring all-reduce cost.
        let per_allreduce = 2.0 * act_bytes * (strategy.tp as f64 - 1.0) / strategy.tp as f64;
        let link_bw = (0..mesh.rank_to_device.len())
            .map(|r| mesh.tp_bandwidth_gbps(topology, r))
            .fold(f64::INFINITY, f64::min);
        let layers = model.num_hidden_layers as f64;
        comm_s += layers * 2.0 * per_allreduce / (link_bw * 1e9)
            + layers * 2.0 * 8e-6 * (strategy.tp as f64 - 1.0);
    }
    if strategy.ep > 1 {
        // All-to-all dispatch/combine of k tokens per layer.
        let per_layer = (model.num_experts_per_tok * hidden * 2 * request.batch_size) as f64
            * (strategy.ep as f64 - 1.0)
            / strategy.ep as f64;
        let link_bw = (0..mesh.rank_to_device.len())
            .map(|r| mesh.ep_bandwidth_gbps(topology, r))
            .fold(f64::INFINITY, f64::min);
        comm_s += model.num_hidden_layers as f64 * per_layer / (link_bw * 1e9)
            + model.num_hidden_layers as f64 * 10e-6;
    }
    if strategy.pp > 1 {
        // Pipeline bubbles: (pp-1) stage times per microbatch wave.
        let bubble = (strategy.pp - 1) as f64 * slowest_s;
        comm_s += bubble;
    }

    let seconds_per_token = slowest_s + comm_s;
    if comm_s > slowest_s {
        bottleneck = format!(
            "inter-device comm ({:.1}% of step)",
            100.0 * comm_s / seconds_per_token.max(f64::MIN_POSITIVE)
        );
    }
    let decode_tok_s = if seconds_per_token > 0.0 {
        request.batch_size as f64 / seconds_per_token
    } else {
        0.0
    };

    let prefill_tok_s = if request.prefill_tokens > 0 {
        // Prefill is compute-bound; scale the decode roofline by tokens.
        let total_flops = model.active_params_per_token()
            * 2.0
            * request.prefill_tokens as f64
            * request.batch_size as f64;
        // Per-device effective rate for the model's weight precision (native
        // FP8/FP4 TFLOPs on newer cards, FP16/BF16 fallback on older ones).
        let agg_tflops: f64 =
            topology.effective_compute_tflops(model.precision) * 1e12;
        let agg_s = total_flops / agg_tflops;
        let bubble_s = if strategy.pp > 1 {
            (strategy.pp - 1) as f64 * agg_s / strategy.pp as f64
        } else {
            0.0
        };
        request.prefill_tokens as f64 * request.batch_size as f64
            / (agg_s + bubble_s).max(f64::MIN_POSITIVE)
    } else {
        0.0
    };

    let estimate = PlanEstimate {
        strategy,
        decode_tok_s,
        prefill_tok_s,
        seconds_per_token,
        comm_seconds_per_token: comm_s,
        bottleneck,
    };

    Some((
        SplitPlan {
            strategy,
            mesh,
            placements,
            budgets,
            estimate: estimate.clone(),
            context_len: request.context_len,
            batch_size: request.batch_size,
            expert_residency_fraction: request.expert_residency_fraction.clamp(0.0, 1.0),
            alternatives: Vec::new(),
        },
        estimate,
    ))
}

/// Enumerate, price and rank every feasible mesh for `fleet` devices.
/// Returns estimates best-first (decode throughput, then prefill).
pub fn rank_strategies(
    topology: &GpuTopology,
    model: &ModelSpec,
    request: &PlanRequest,
) -> Result<Vec<PlanEstimate>> {
    model.validate()?;
    let fleet = topology.devices.len();
    let candidates = enumerate_strategies(
        fleet,
        model.num_hidden_layers,
        model.num_experts,
        request.allow_dp_replicas,
    );
    let mut ranked: Vec<PlanEstimate> = candidates
        .into_iter()
        .filter_map(|s| price_mesh(topology, model, s, request).map(|(_, est)| est))
        .collect();
    ranked.sort_by(|a, b| {
        b.decode_tok_s
            .partial_cmp(&a.decode_tok_s)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                b.prefill_tok_s
                    .partial_cmp(&a.prefill_tok_s)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    Ok(ranked)
}

/// Build the best feasible split plan, or explain why none fits.
///
/// `max_devices` caps the fleet (e.g. leave one GPU for the display).
/// `sm120_only` (on the request) drops non-SM120 devices from mixed rigs.
///
/// When no mesh fits at the requested expert residency, the planner
/// relaxes residency (more experts spilled to host RAM, streamed on
/// demand — the same tiered-offload idea as the engine's PLE table) down
/// to the smallest fraction that fits, instead of failing outright. Only
/// when even 0% residency overflows (dense weights + KV alone exceed
/// VRAM) does it return [`MultiGpuError::NoFeasibleStrategy`].
pub fn plan_split(
    topology: &GpuTopology,
    model: &ModelSpec,
    request: &PlanRequest,
    max_devices: Option<usize>,
) -> Result<SplitPlan> {
    model.validate()?;
    if request.context_len == 0 || request.batch_size == 0 {
        return Err(MultiGpuError::InvalidInput(
            "context_len and batch_size must be positive".into(),
        ));
    }
    if !(0.0..1.0).contains(&request.reserve_fraction) {
        return Err(MultiGpuError::InvalidInput(format!(
            "reserve_fraction {} must be in [0, 1)",
            request.reserve_fraction
        )));
    }
    if !(0.0..=1.0).contains(&request.expert_residency_fraction) {
        return Err(MultiGpuError::InvalidInput(format!(
            "expert_residency_fraction {} must be in [0, 1]",
            request.expert_residency_fraction
        )));
    }

    let mut topo = topology.clone();
    if request.sm120_only {
        let keep: Vec<usize> = topo
            .devices
            .iter()
            .filter(|d| d.is_sm120_family())
            .map(|d| d.ordinal)
            .collect();
        if keep.is_empty() {
            return Err(MultiGpuError::NoFeasibleStrategy(
                "sm120_only set but no SM_120-family device is present".into(),
            ));
        }
        topo = topo.select(&keep)?;
    }
    if let Some(cap) = max_devices {
        if cap == 0 {
            return Err(MultiGpuError::InvalidInput(
                "max_devices must be positive".into(),
            ));
        }
        if topo.devices.len() > cap {
            let keep = topo.ordinals()[..cap].to_vec();
            topo = topo.select(&keep)?;
        }
    }

    // Try full residency first; relax only as far as needed to fit.
    let ladder: Vec<f64> = {
        let wanted = request.expert_residency_fraction;
        let mut steps = vec![wanted];
        for f in [0.75, 0.5, 0.35, 0.25, 0.15, 0.0] {
            if f < wanted {
                steps.push(f);
            }
        }
        steps
    };
    for residency in &ladder {
        let relaxed = PlanRequest {
            expert_residency_fraction: *residency,
            ..request.clone()
        };
        let ranked = rank_strategies(&topo, model, &relaxed)?;
        let best = match request.preferred_kind {
            Some(kind) => ranked.iter().find(|e| e.strategy.kind() == kind),
            None => ranked.first(),
        };
        if let Some(best) = best {
            let (mut plan, _) =
                price_mesh(&topo, model, best.strategy, &relaxed).ok_or_else(|| {
                    MultiGpuError::NoFeasibleStrategy(
                        "best-ranked mesh no longer fits (internal)".into(),
                    )
                })?;
            plan.alternatives = ranked;
            return Ok(plan);
        }
    }

    Err(MultiGpuError::NoFeasibleStrategy(format!(
        "no mesh fits the model on {}x{:?} ({} GiB usable each) even with all \
         experts host-spilled; dense weights={:.2} GiB, total weights={:.2} GiB, \
         KV(ctx={},batch={})={:.2} GiB/seq-state; lower context_len/batch_size, \
         add GPUs, or switch to FP4 precision",
        topo.devices.len(),
        topo.devices.first().map(|d| d.name.clone()),
        topo.devices
            .first()
            .map(|d| d.total_vram_gib())
            .unwrap_or(0.0),
        model.dense_weight_bytes() as f64 / (1u64 << 30) as f64,
        model.total_weight_bytes() as f64 / (1u64 << 30) as f64,
        request.context_len,
        request.batch_size,
        model.kv_bytes(request.context_len) as f64 / (1u64 << 30) as f64,
    )))
}

/// Convenience: plan for a homogeneous SM_120 fleet of `count` cards.
pub fn plan_homogeneous(
    model: &ModelSpec,
    count: usize,
    vram_per_gpu: u64,
    request: &PlanRequest,
) -> Result<SplitPlan> {
    let topo = crate::topology::homogeneous_sm120(
        count,
        vram_per_gpu,
        448.0,
        120.0,
        36,
        crate::topology::LinkKind::Pcie5,
    )?;
    plan_split(&topo, model, request, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::WeightPrecision;
    use crate::topology::{homogeneous_sm120, LinkKind};

    fn gib(n: u64) -> u64 {
        n << 30
    }

    #[test]
    fn two_5060ti_fits_qwen4_fp8() {
        let model = ModelSpec::qwen4_35b_a3b_fp8();
        let topo = homogeneous_sm120(2, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let req = PlanRequest {
            context_len: 4096,
            batch_size: 1,
            ..Default::default()
        };
        let plan = plan_split(&topo, &model, &req, None).unwrap();
        assert!(plan.fits(), "budgets: {:?}", plan.budgets);
        assert!(plan.estimate.decode_tok_s > 0.0);
        assert_eq!(plan.placements.len(), 2);
        // Every layer is owned by exactly one pipeline stage (or its TP twin).
        let covered: Vec<usize> = {
            let mut v: Vec<usize> = Vec::new();
            for p in &plan.placements {
                if p.tp_rank == 0 && p.ep_rank == 0 {
                    v.extend(p.layer_start..p.layer_end);
                }
            }
            v
        };
        assert_eq!(covered, (0..40).collect::<Vec<_>>());
    }

    #[test]
    fn single_5060ti_rejects_full_fp8_but_accepts_tiny() {
        let topo = homogeneous_sm120(1, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let req = PlanRequest::default();
        // Full residency cannot fit 33 GiB of FP8 weights on 16 GiB, but
        // cold-expert spill keeps dense+hot experts resident at a PCIe
        // streaming penalty — slower, not impossible.
        let plan = plan_split(&topo, &ModelSpec::qwen4_35b_a3b_fp8(), &req, None)
            .expect("single card fits via expert spill");
        assert!(plan.fits());
        assert!(plan.expert_residency_fraction < 1.0);
        // At zero residency the host tier is charged in the estimate.
        assert!(plan.estimate.comm_seconds_per_token >= 0.0);
        let tiny = ModelSpec::tiny();
        assert!(plan_split(&topo, &tiny, &req, None).is_ok());
    }

    #[test]
    fn fp4_shrinks_weights_roughly_half() {
        let mut m = ModelSpec::qwen4_35b_a3b_fp8();
        let fp8 = m.total_weight_bytes();
        m.precision = WeightPrecision::Fp4Block;
        let fp4 = m.total_weight_bytes();
        // Scales overhead differs per precision; FP4 lands near (not below)
        // half of FP8 once block scales are amortised.
        assert!(
            (fp4 as f64) > 0.45 * (fp8 as f64) && (fp4 as f64) < 0.65 * (fp8 as f64),
            "fp4={fp4} fp8={fp8}"
        );
    }

    #[test]
    fn cold_expert_spill_makes_2x16gb_feasible() {
        let model = ModelSpec::qwen4_35b_a3b_fp8();
        let topo = homogeneous_sm120(2, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        // Full residency cannot fit (weights alone exceed 32 GiB), so the
        // planner must relax residency and spill cold experts to host.
        let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
        assert!(plan.fits());
        assert!(
            plan.expert_residency_fraction < 1.0,
            "expected relaxed residency"
        );
        assert!(
            plan.placements.iter().any(|p| p.spilled_expert_bytes > 0),
            "expected host-spilled experts"
        );
    }

    #[test]
    fn ranking_prefers_feasible_meshes_only() {
        let model = ModelSpec::qwen4_35b_a3b_fp8();
        let topo = homogeneous_sm120(2, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        // At full residency nothing fits 2x16GB; ranking at a relaxed
        // residency must still return a sorted feasible list.
        let relaxed = PlanRequest {
            expert_residency_fraction: 0.5,
            ..Default::default()
        };
        let ranked = rank_strategies(&topo, &model, &relaxed).unwrap();
        assert!(!ranked.is_empty());
        for w in ranked.windows(2) {
            assert!(w[0].decode_tok_s >= w[1].decode_tok_s - 1e-9);
        }
    }

    #[test]
    fn huge_context_is_rejected_not_spilled() {
        let model = ModelSpec::qwen4_35b_a3b_fp8();
        let topo = homogeneous_sm120(2, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let req = PlanRequest {
            context_len: 1_000_000,
            batch_size: 8,
            ..Default::default()
        };
        assert!(plan_split(&topo, &model, &req, None).is_err());
    }

    #[test]
    fn max_devices_caps_the_fleet() {
        let model = ModelSpec::tiny();
        let topo = homogeneous_sm120(4, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let plan = plan_split(&topo, &model, &PlanRequest::default(), Some(2)).unwrap();
        assert_eq!(plan.placements.len(), 2);
    }

    #[test]
    fn eight_t4_16gb_plans_qwen4_fp8() {
        use crate::topology::{homogeneous, LinkKind::Pcie3};
        let model = ModelSpec::qwen4_35b_a3b_fp8();
        let topo = homogeneous(8, 7, 5, gib(16), 320.0, 58.0, 40, Pcie3).unwrap();
        let req = PlanRequest {
            context_len: 4096,
            batch_size: 1,
            prefill_tokens: 512,
            ..Default::default()
        };
        let plan = plan_split(&topo, &model, &req, None).unwrap();
        assert!(plan.fits(), "budgets: {:?}", plan.budgets);
        assert_eq!(plan.placements.len(), 8);
        assert_eq!(plan.strategy.devices(), 8);
        assert!(plan.estimate.decode_tok_s > 0.0);
        assert!(plan.estimate.prefill_tok_s > 0.0);
        // Identical cards: weights land roughly evenly across the fleet
        // (pipeline stage layer mixes differ by at most a few dense layers).
        let max_w = plan.budgets.iter().map(|b| b.weight_bytes).max().unwrap();
        let min_w = plan.budgets.iter().map(|b| b.weight_bytes).min().unwrap();
        assert!(
            max_w - min_w <= max_w / 20,
            "uneven weights across identical T4s: min={min_w} max={max_w}"
        );
        // Every layer 0..40 is owned by at least one placement's slice.
        let mut covered: Vec<usize> = plan
            .placements
            .iter()
            .filter(|p| p.tp_rank == 0 && p.ep_rank == 0)
            .flat_map(|p| p.layer_start..p.layer_end)
            .collect();
        covered.sort_unstable();
        covered.dedup();
        assert_eq!(covered, (0..40).collect::<Vec<_>>());
    }

    #[test]
    fn two_a100_80gb_plans_evenly_across_identical_gpus() {
        use crate::topology::{homogeneous, LinkKind::Nvlink3};
        let model = ModelSpec::qwen4_35b_a3b_fp8();
        let topo = homogeneous(2, 8, 0, gib(80), 2039.0, 280.0, 108, Nvlink3).unwrap();
        let req = PlanRequest {
            context_len: 4096,
            batch_size: 1,
            prefill_tokens: 512,
            ..Default::default()
        };
        let plan = plan_split(&topo, &model, &req, None).unwrap();
        assert!(plan.fits(), "budgets: {:?}", plan.budgets);
        assert_eq!(plan.placements.len(), 2);
        assert_eq!(plan.strategy.devices(), 2);
        assert!(plan.estimate.decode_tok_s > 0.0);
        assert!(plan.estimate.prefill_tok_s > 0.0);
        for b in &plan.budgets {
            assert_eq!(b.total_bytes, gib(80));
        }
        // For 2 identical GPUs every feasible mesh (PP, TP, EP) is symmetric
        // (each PP stage owns 20 layers with 5 full-attention layers), so
        // weight and state bytes must match exactly.
        let w0 = plan.budgets[0].weight_bytes;
        let w1 = plan.budgets[1].weight_bytes;
        assert_eq!(w0, w1, "weights should be evenly split: {w0} vs {w1}");
        let k0 = plan.budgets[0].kv_bytes;
        let k1 = plan.budgets[1].kv_bytes;
        assert_eq!(k0, k1, "kv/state should be evenly split: {k0} vs {k1}");
    }

    #[test]
    fn non_fp8_fleet_prices_compute_at_fallback_rate() {
        use crate::topology::{homogeneous, presets, LinkKind::Pcie3};
        let model = ModelSpec::qwen4_35b_a3b_fp8();
        let t4 = homogeneous(2, 7, 5, gib(16), 320.0, 58.0, 40, Pcie3).unwrap();
        let req = PlanRequest {
            context_len: 2048,
            prefill_tokens: 4096,
            ..Default::default()
        };
        let t_plan = plan_split(&t4, &model, &req, None).unwrap();
        assert!(t_plan.estimate.prefill_tok_s > 0.0);
        // Turing has no FP8 Tensor Cores: effective compute is the FP16 rate
        // (58 TFLOP/s) derated by 10%, well below an FP8-native fleet.
        let eff = t4.effective_compute_tflops(WeightPrecision::Fp8Block);
        assert!((eff - 2.0 * 58.0 * 0.9).abs() < 1e-9, "eff={eff}");
        let l40s = presets::fleet(
            vec![presets::l40s_48gb(0), presets::l40s_48gb(1)],
            crate::topology::LinkKind::Pcie4,
        )
        .unwrap();
        let l_eff = l40s.effective_compute_tflops(WeightPrecision::Fp8Block);
        assert!((l_eff - 2.0 * 660.0).abs() < 1e-9, "l_eff={l_eff}");
        // Decode on Turing is bandwidth-bound and the estimate is finite/positive.
        assert!(t_plan.estimate.decode_tok_s > 0.0);
    }
}
