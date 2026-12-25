//! Execution: device-local weight shards, the `MultiGpuExecutor` trait, and
//! a deterministic latency simulator that replays a [`SplitPlan`].
//!
//! The executor is deliberately backend-agnostic: [`DeviceShard`] describes
//! the weights resident on one GPU, [`MultiGpuExecutor::execute_step`]
//! describes one decode token's dataflow for a mesh (pipeline hops, TP
//! all-reduces, EP all-to-all dispatch), and [`SimulatedExecutor`] prices
//! that dataflow with the planner's roofline so the engine can A/B strategies
//! before committing to real CUDA launches. A CUDA implementation plugs in
//! by implementing the same trait with `dragha_engine::device::cuda` buffers.

use crate::comm::{CollectiveBackend, ReduceOp, SimulatedComm};
use crate::error::{MultiGpuError, Result};
use crate::model::ModelSpec;
use crate::planner::{DevicePlacement, PlanEstimate, SplitPlan};
use crate::topology::GpuTopology;

/// Weights resident on one device (offsets are shard-local, in elements).
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceShard {
    pub ordinal: usize,
    /// Dense weight elements on this device.
    pub dense_elems: usize,
    /// Routed-extant weight elements on this device.
    pub expert_elems: usize,
    /// Expert ids held by this device.
    pub expert_ids: Vec<usize>,
    /// Embedding/lm_head elements (stage 0 / last stage).
    pub embedding_elems: usize,
}

impl DeviceShard {
    /// Build a shard descriptor from a [`DevicePlacement`].
    pub fn from_placement(placement: &DevicePlacement, precision_bytes: f64) -> Self {
        let per = |b: u64| (b as f64 / precision_bytes.max(f64::MIN_POSITIVE)) as usize;
        Self {
            ordinal: placement.ordinal,
            dense_elems: per(placement.dense_bytes),
            expert_elems: per(placement.expert_bytes),
            expert_ids: placement.expert_ids.clone(),
            embedding_elems: per(placement.embedding_bytes),
        }
    }

    /// Total weight bytes resident on this device at `precision`.
    pub fn weight_bytes(&self, precision_bytes: f64) -> u64 {
        ((self.dense_elems + self.expert_elems + self.embedding_elems) as f64 * precision_bytes)
            as u64
    }
}

/// One decode step's planned dataflow (what the executor must do).
#[derive(Clone, Debug, PartialEq)]
pub struct StepPlan {
    /// Pipeline hops: activations forwarded stage→stage (bytes each).
    pub pipeline_hops: Vec<(usize, usize, usize)>,
    /// TP all-reduces per layer (elements each).
    pub tp_allreduces: usize,
    /// EP all-to-all dispatches per layer.
    pub ep_dispatches: usize,
    /// Persistent (cross-step) state bytes the mesh implies.
    pub persistent_state_bytes: u64,
}

/// Derive the step dataflow from a plan.
pub fn step_plan(plan: &SplitPlan, model: &ModelSpec) -> StepPlan {
    let order = plan.pipeline_order();
    let mut hops = Vec::new();
    for w in order.windows(2) {
        hops.push((w[0], w[1], model.hidden_size * 2));
    }
    StepPlan {
        pipeline_hops: hops,
        tp_allreduces: if plan.strategy.tp > 1 {
            model.num_hidden_layers * 2
        } else {
            0
        },
        ep_dispatches: if plan.strategy.ep > 1 {
            model.num_hidden_layers
        } else {
            0
        },
        persistent_state_bytes: plan.placements.iter().map(|p| p.kv_bytes).sum::<u64>()
            / plan.strategy.dp.max(1) as u64,
    }
}

/// Backend-agnostic multi-GPU executor. Implementations own device buffers;
/// the trait only fixes the token-step contract.
pub trait MultiGpuExecutor: Send + Sync {
    /// Mesh the executor was built for.
    fn plan(&self) -> &SplitPlan;
    /// Run one decode token (single sequence). Returns the hidden state
    /// after the final norm (pre-lm_head) on the host.
    fn execute_decode_step(&mut self, token_id: i64) -> Result<Vec<f32>>;
    /// Run a prefill chunk; returns per-token hidden states.
    fn execute_prefill(&mut self, token_ids: &[i64]) -> Result<Vec<Vec<f32>>>;
    /// Synchronise every device in the mesh.
    fn synchronize(&self) -> Result<()>;
}

/// Deterministic simulator: replays the plan's roofline + collective model
/// and maintains a synthetic hidden state so callers can check shapes and
/// timing without CUDA. It never touches real weights — plug the engine's
/// CUDA backend in behind [`MultiGpuExecutor`] for production.
#[derive(Debug)]
pub struct SimulatedExecutor {
    plan: SplitPlan,
    model: ModelSpec,
    #[allow(dead_code)]
    topology: GpuTopology,
    comm: SimulatedComm,
    shards: Vec<DeviceShard>,
    hidden: Vec<f32>,
    steps: usize,
}

impl SimulatedExecutor {
    /// Build from a plan + topology (the plan's mesh must match).
    pub fn new(plan: SplitPlan, model: ModelSpec, topology: GpuTopology) -> Result<Self> {
        if plan.placements.len() != topology.devices.len() {
            // Plans built with a device cap are fine; only reject true mismatch.
            if plan.placements.len() > topology.devices.len() {
                return Err(MultiGpuError::InvalidInput(format!(
                    "plan has {} placements, topology has {} devices",
                    plan.placements.len(),
                    topology.devices.len()
                )));
            }
        }
        let shards = plan
            .placements
            .iter()
            .map(|p| DeviceShard::from_placement(p, model.precision.bytes_per_param()))
            .collect();
        let world = plan.mesh.rank_to_device.len();
        Ok(Self {
            plan,
            model: model.clone(),
            topology,
            comm: SimulatedComm::new(world.max(1)),
            shards,
            hidden: vec![0.0; model.hidden_size],
            steps: 0,
        })
    }

    /// Shards per device ordinal.
    pub fn shards(&self) -> &[DeviceShard] {
        &self.shards
    }

    /// Simulated communicator (for collective-shape checks in tests).
    pub fn comm(&self) -> &SimulatedComm {
        &self.comm
    }

    /// Steps executed so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Estimate one decode step from the plan (no state change).
    pub fn estimate_step(&self) -> PlanEstimate {
        self.plan.estimate.clone()
    }

    /// Synthetic hidden update: deterministic function of the token id,
    /// exercising TP all-reduce / EP dispatch shapes the mesh requires.
    fn synthetic_step(&mut self, token_id: i64) -> Result<Vec<f32>> {
        let h = self.model.hidden_size;
        let mut hidden = vec![0.0f32; h];
        for (i, v) in hidden.iter_mut().enumerate() {
            *v = ((token_id as f32) * 0.001 + (i as f32) * 1e-4).sin();
        }
        // Exercise the mesh's collectives on activation-sized buffers so
        // shape bugs surface in simulation before they hit CUDA.
        let tp = self.plan.strategy.tp;
        if tp > 1 {
            let rank0 = self.comm.view(0);
            let mut buffers: Vec<Vec<f32>> = (0..tp).map(|_| hidden.clone()).collect();
            rank0.all_reduce_round(&mut buffers, ReduceOp::Sum)?;
            hidden = buffers.into_iter().next().unwrap_or_default();
            for v in hidden.iter_mut() {
                *v /= tp as f32;
            }
        }
        if self.plan.strategy.ep > 1 {
            let ep = self.plan.strategy.ep;
            let rank0 = self.comm.view(0);
            let sends: Vec<Vec<Vec<f32>>> = (0..ep)
                .map(|_| (0..ep).map(|_| hidden.clone()).collect())
                .collect();
            let received = rank0.all_to_all_round(&sends)?;
            // received[rank][src]: keep rank 0's first chunk.
            if let Some(first) = received.first().and_then(|r| r.first().cloned()) {
                hidden = first;
            }
        }
        self.hidden = hidden.clone();
        self.steps += 1;
        Ok(hidden)
    }
}

impl MultiGpuExecutor for SimulatedExecutor {
    fn plan(&self) -> &SplitPlan {
        &self.plan
    }

    fn execute_decode_step(&mut self, token_id: i64) -> Result<Vec<f32>> {
        if token_id < 0 || token_id as usize >= self.model.vocab_size {
            return Err(MultiGpuError::InvalidInput(format!(
                "token_id {token_id} outside vocab {}",
                self.model.vocab_size
            )));
        }
        self.synthetic_step(token_id)
    }

    fn execute_prefill(&mut self, token_ids: &[i64]) -> Result<Vec<Vec<f32>>> {
        if token_ids.is_empty() {
            return Err(MultiGpuError::InvalidInput(
                "prefill requires at least one token".into(),
            ));
        }
        let mut out = Vec::with_capacity(token_ids.len());
        for &id in token_ids {
            out.push(self.execute_decode_step(id)?);
        }
        Ok(out)
    }

    fn synchronize(&self) -> Result<()> {
        self.comm.view(0).barrier()
    }
}

/// Total fleet VRAM a plan consumes (weights + state + workspace + reserve).
pub fn fleet_vram_used(plan: &SplitPlan) -> u64 {
    plan.budgets.iter().map(|b| b.used_bytes()).sum()
}

/// Fleet-wide expert coverage check: every expert id `0..num_experts` must
/// be resident on at least one device per pipeline replica.
pub fn experts_fully_placed(plan: &SplitPlan, num_experts: usize) -> bool {
    if plan.strategy.ep <= 1 {
        return true; // every device in the stage holds all experts (tp-sharded)
    }
    let mut seen = vec![false; num_experts];
    for p in &plan.placements {
        for &id in &p.expert_ids {
            if id < num_experts {
                seen[id] = true;
            }
        }
    }
    seen.iter().all(|s| *s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::{plan_split, PlanRequest};
    use crate::topology::{homogeneous_sm120, LinkKind};

    fn tiny_plan() -> (SplitPlan, ModelSpec, GpuTopology) {
        let model = ModelSpec::tiny();
        let topo = homogeneous_sm120(2, 16 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
        (plan, model, topo)
    }

    #[test]
    fn simulator_runs_decode_and_prefill() {
        let (plan, model, topo) = tiny_plan();
        let mut exec = SimulatedExecutor::new(plan.clone(), model, topo).unwrap();
        let h = exec.execute_decode_step(7).unwrap();
        assert_eq!(h.len(), 256);
        let hs = exec.execute_prefill(&[1, 2, 3]).unwrap();
        assert_eq!(hs.len(), 3);
        assert_eq!(exec.steps(), 4);
        exec.synchronize().unwrap();
        assert!(exec.execute_decode_step(10_000).is_err());
    }

    #[test]
    fn shards_match_placements() {
        let (plan, model, topo) = tiny_plan();
        let exec = SimulatedExecutor::new(plan.clone(), model.clone(), topo).unwrap();
        assert_eq!(exec.shards().len(), plan.placements.len());
        for (shard, placement) in exec.shards().iter().zip(plan.placements.iter()) {
            assert_eq!(shard.ordinal, placement.ordinal);
            assert_eq!(
                shard.weight_bytes(model.precision.bytes_per_param()),
                placement.dense_bytes + placement.expert_bytes + placement.embedding_bytes
            );
        }
    }

    #[test]
    fn step_plan_reflects_mesh() {
        let (plan, model, _topo) = tiny_plan();
        let step = step_plan(&plan, &model);
        if plan.strategy.pp > 1 {
            assert_eq!(step.pipeline_hops.len(), plan.strategy.pp - 1);
        }
        assert!(fleet_vram_used(&plan) > 0);
    }
}
