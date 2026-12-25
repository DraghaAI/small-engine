//! Parallelism strategy + 3D mesh layout.
//!
//! The mesh is always `PP × TP × EP` (pipeline × tensor × expert). Data
//! parallelism is *layer* parallelism here: each DP group owns a disjoint
//! slice of the layer stack (exactly like pipeline stages), so DP never
//! replicates weights — it only exists as the outer dimension when the
//! fleet is larger than `PP*TP*EP` (replicated pipelines for throughput).
//! `EP` subsumes the tensor-parallel split inside experts: with `TP > 1`
//! experts are also tensor-sharded when they live inside a TP group.
//!
//! Rank order (row-major, fastest-varying last):
//! `rank = ((pp * TP) + tp) * EP + ep`, generalised in [`Mesh::coords`].

use crate::error::{MultiGpuError, Result};
use crate::topology::GpuTopology;

/// Which parallelism family a candidate mesh represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StrategyKind {
    /// Pure pipeline: whole layers per device, activations forwarded.
    Pipeline,
    /// Pure tensor: every matmul column/row-sharded, all-reduce per layer.
    Tensor,
    /// Pure expert: dense path replicated/shared, experts spread out.
    Expert,
    /// Pipeline × tensor (classic Megatron 2D).
    PipelineTensor,
    /// Pipeline × expert (layers split, experts spread within stage).
    PipelineExpert,
    /// Tensor × expert (dense tensor-parallel, experts expert-parallel).
    TensorExpert,
    /// Full 3D mesh.
    Hybrid3D,
    /// Layer-split with replicated pipelines (DP outer dimension).
    LayerReplicated,
    /// Single device (degenerate mesh, kept for comparison).
    Single,
}

impl StrategyKind {
    /// Short label for reports / logs.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pipeline => "PP",
            Self::Tensor => "TP",
            Self::Expert => "EP",
            Self::PipelineTensor => "PPxTP",
            Self::PipelineExpert => "PPxEP",
            Self::TensorExpert => "TPxEP",
            Self::Hybrid3D => "PPxTPxEP",
            Self::LayerReplicated => "DPxPP",
            Self::Single => "single",
        }
    }
}

/// One concrete mesh configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Strategy {
    /// Pipeline stages (layer slices).
    pub pp: usize,
    /// Tensor-parallel degree (inside attention/dense/expert matmuls).
    pub tp: usize,
    /// Expert-parallel degree (expert placement groups).
    pub ep: usize,
    /// Replicated pipelines (1 = classic split, >1 = throughput replicas).
    pub dp: usize,
}

impl Strategy {
    /// Classify this mesh into its [`StrategyKind`].
    pub fn kind(&self) -> StrategyKind {
        match (self.pp > 1, self.tp > 1, self.ep > 1, self.dp > 1) {
            (_, _, _, true) => StrategyKind::LayerReplicated,
            (false, false, false, false) => StrategyKind::Single,
            (true, false, false, false) => StrategyKind::Pipeline,
            (false, true, false, false) => StrategyKind::Tensor,
            (false, false, true, false) => StrategyKind::Expert,
            (true, true, false, false) => StrategyKind::PipelineTensor,
            (true, false, true, false) => StrategyKind::PipelineExpert,
            (false, true, true, false) => StrategyKind::TensorExpert,
            (true, true, true, false) => StrategyKind::Hybrid3D,
        }
    }

    /// Total devices consumed.
    pub fn devices(&self) -> usize {
        self.pp * self.tp * self.ep * self.dp
    }

    /// Validate degrees against the fleet size and model divisibility.
    pub fn validate(&self, fleet: usize, num_layers: usize, num_experts: usize) -> Result<()> {
        if self.pp == 0 || self.tp == 0 || self.ep == 0 || self.dp == 0 {
            return Err(MultiGpuError::InvalidInput(
                "parallel degrees pp/tp/ep/dp must all be positive".into(),
            ));
        }
        if self.devices() != fleet {
            return Err(MultiGpuError::InvalidInput(format!(
                "strategy {} consumes {} devices, fleet has {fleet}",
                self.kind().label(),
                self.devices()
            )));
        }
        if !num_layers.is_multiple_of(self.pp) {
            return Err(MultiGpuError::InvalidInput(format!(
                "num_hidden_layers {num_layers} must be divisible by pipeline pp={}",
                self.pp
            )));
        }
        if self.ep > 1 && !num_experts.is_multiple_of(self.ep) {
            return Err(MultiGpuError::InvalidInput(format!(
                "num_experts {num_experts} must be divisible by expert ep={}",
                self.ep
            )));
        }
        Ok(())
    }
}

/// Enumerate every mesh that exactly consumes `fleet` devices and satisfies
/// the model's divisibility constraints. `allow_dp_replicas` adds meshes
/// whose outer DP dimension replicates pipelines (only useful when the
/// planner is asked for maximum *throughput* rather than one replica).
pub fn enumerate_strategies(
    fleet: usize,
    num_layers: usize,
    num_experts: usize,
    allow_dp_replicas: bool,
) -> Vec<Strategy> {
    let mut out = Vec::new();
    if fleet == 0 {
        return out;
    }
    let divisors = |n: usize| -> Vec<usize> { (1..=n).filter(|d| n.is_multiple_of(*d)).collect() };
    for pp in divisors(fleet) {
        for tp in divisors(fleet / pp) {
            for ep in divisors(fleet / (pp * tp)) {
                let dp = fleet / (pp * tp * ep);
                if dp > 1 && !allow_dp_replicas {
                    continue;
                }
                if !num_layers.is_multiple_of(pp) {
                    continue;
                }
                if ep > 1 && !num_experts.is_multiple_of(ep) {
                    continue;
                }
                let s = Strategy { pp, tp, ep, dp };
                out.push(s);
            }
        }
    }
    out.sort_by_key(|s| s.devices());
    out.dedup();
    out
}

/// A materialised mesh: strategy + the device ordinal of every rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mesh {
    pub strategy: Strategy,
    /// `rank -> device ordinal`, length = fleet size.
    pub rank_to_device: Vec<usize>,
    /// `[pp][tp][ep][dp]` device ordinals flattened in rank order is
    /// recoverable from `rank_to_device`; groups below are precomputed.
    pub pp_groups: Vec<Vec<usize>>,
    pub tp_groups: Vec<Vec<usize>>,
    pub ep_groups: Vec<Vec<usize>>,
    pub dp_groups: Vec<Vec<usize>>,
}

impl Mesh {
    /// Build the default mesh: devices in topology order, rank = device
    /// index, coordinates `pp = rank / (tp*ep*dp)`, etc. (contiguous blocks
    /// keep pipeline neighbours on adjacent cards).
    pub fn build(topology: &GpuTopology, strategy: Strategy) -> Result<Self> {
        let ordinals = topology.ordinals();
        if strategy.devices() != ordinals.len() {
            return Err(MultiGpuError::InvalidInput(format!(
                "strategy consumes {} devices, topology has {}",
                strategy.devices(),
                ordinals.len()
            )));
        }
        let (pp, tp, ep, dp) = (strategy.pp, strategy.tp, strategy.ep, strategy.dp);
        let rank_to_device = ordinals.clone();

        let coords = |rank: usize| -> (usize, usize, usize, usize) {
            let dp_r = rank % dp;
            let rest = rank / dp;
            let ep_r = rest % ep;
            let rest = rest / ep;
            let tp_r = rest % tp;
            let pp_r = rest / tp;
            (pp_r, tp_r, ep_r, dp_r)
        };

        let mut pp_groups = vec![Vec::new(); pp];
        let mut tp_groups = vec![Vec::new(); tp];
        let mut ep_groups = vec![Vec::new(); ep];
        let mut dp_groups = vec![Vec::new(); dp];
        for (rank, &dev) in rank_to_device.iter().enumerate() {
            let (p, t, e, d) = coords(rank);
            pp_groups[p].push(dev);
            tp_groups[t].push(dev);
            ep_groups[e].push(dev);
            dp_groups[d].push(dev);
        }

        Ok(Self {
            strategy,
            rank_to_device,
            pp_groups,
            tp_groups,
            ep_groups,
            dp_groups,
        })
    }

    /// `(pp, tp, ep, dp)` of a rank.
    pub fn coords(&self, rank: usize) -> (usize, usize, usize, usize) {
        let s = &self.strategy;
        let dp_r = rank % s.dp;
        let rest = rank / s.dp;
        let ep_r = rest % s.ep;
        let rest = rest / s.ep;
        let tp_r = rest % s.tp;
        let pp_r = rest / s.tp;
        (pp_r, tp_r, ep_r, dp_r)
    }

    /// Device ordinal of `rank`.
    pub fn device_of(&self, rank: usize) -> Option<usize> {
        self.rank_to_device.get(rank).copied()
    }

    /// Devices sharing my pipeline stage (the TP×EP stage group).
    pub fn stage_devices(&self, rank: usize) -> Vec<usize> {
        let (pp, _, _, _) = self.coords(rank);
        self.pp_groups.get(pp).cloned().unwrap_or_default()
    }

    /// Devices in my tensor-parallel group.
    pub fn tp_devices(&self, rank: usize) -> Vec<usize> {
        let (_, tp, _, _) = self.coords(rank);
        self.tp_groups.get(tp).cloned().unwrap_or_default()
    }

    /// Devices in my expert-parallel group.
    pub fn ep_devices(&self, rank: usize) -> Vec<usize> {
        let (_, _, ep, _) = self.coords(rank);
        self.ep_groups.get(ep).cloned().unwrap_or_default()
    }

    /// Bandwidth (GB/s) of the tensor-parallel group containing `rank`.
    pub fn tp_bandwidth_gbps(&self, topology: &GpuTopology, rank: usize) -> f64 {
        topology.group_bandwidth_gbps(&self.tp_devices(rank))
    }

    /// Bandwidth of the expert-parallel group containing `rank`.
    pub fn ep_bandwidth_gbps(&self, topology: &GpuTopology, rank: usize) -> f64 {
        topology.group_bandwidth_gbps(&self.ep_devices(rank))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::homogeneous_sm120;

    #[test]
    fn enumeration_covers_two_gpus() {
        let all = enumerate_strategies(2, 40, 256, false);
        assert!(all.iter().any(|s| s.pp == 2 && s.tp == 1 && s.ep == 1));
        assert!(all.iter().any(|s| s.pp == 1 && s.tp == 2 && s.ep == 1));
        assert!(all.iter().any(|s| s.pp == 1 && s.tp == 1 && s.ep == 2));
        assert!(all.iter().all(|s| s.validate(2, 40, 256).is_ok()));
    }

    #[test]
    fn enumeration_respects_divisibility() {
        // 3 stages cannot divide 40 layers.
        let all = enumerate_strategies(6, 40, 256, false);
        assert!(all.iter().all(|s| 40 % s.pp == 0));
        assert!(all.iter().all(|s| s.ep == 1 || 256 % s.ep == 0));
    }

    #[test]
    fn mesh_groups_partition_the_fleet() {
        let topo = homogeneous_sm120(
            4,
            16 << 30,
            448.0,
            120.0,
            36,
            crate::topology::LinkKind::Pcie5,
        )
        .unwrap();
        let mesh = Mesh::build(
            &topo,
            Strategy {
                pp: 2,
                tp: 2,
                ep: 1,
                dp: 1,
            },
        )
        .unwrap();
        assert_eq!(mesh.pp_groups.len(), 2);
        assert_eq!(mesh.tp_groups.len(), 2);
        let all_pp: Vec<usize> = mesh.pp_groups.iter().flatten().copied().collect();
        assert_eq!(all_pp.len(), 4);
        assert_eq!(mesh.coords(3), (1, 1, 0, 0));
    }

    #[test]
    fn strategy_kind_labels() {
        assert_eq!(
            Strategy {
                pp: 2,
                tp: 1,
                ep: 1,
                dp: 1
            }
            .kind(),
            StrategyKind::Pipeline
        );
        assert_eq!(
            Strategy {
                pp: 1,
                tp: 2,
                ep: 1,
                dp: 1
            }
            .kind(),
            StrategyKind::Tensor
        );
        assert_eq!(
            Strategy {
                pp: 2,
                tp: 2,
                ep: 2,
                dp: 1
            }
            .kind(),
            StrategyKind::Hybrid3D
        );
        assert_eq!(
            Strategy {
                pp: 1,
                tp: 1,
                ep: 1,
                dp: 1
            }
            .kind(),
            StrategyKind::Single
        );
    }
}
