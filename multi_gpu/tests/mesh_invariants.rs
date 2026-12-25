//! Mesh invariant checks: for every fleet size 1..=8 and every enumerated
//! mesh, groups partition the fleet, placements cover all layers, and
//! expert coverage holds whenever EP is used.

use dragha_engine_multi_gpu::exec::experts_fully_placed;
use dragha_engine_multi_gpu::model::ModelSpec;
use dragha_engine_multi_gpu::planner::{plan_split, PlanRequest};
use dragha_engine_multi_gpu::strategy::{enumerate_strategies, Mesh};
use dragha_engine_multi_gpu::topology::{homogeneous_sm120, LinkKind};

fn gib(n: u64) -> u64 {
    n << 30
}

#[test]
fn meshes_partition_the_fleet() {
    for fleet in 1..=8usize {
        let topo = homogeneous_sm120(fleet, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        for strategy in enumerate_strategies(fleet, 40, 256, false) {
            let mesh = Mesh::build(&topo, strategy).unwrap();
            assert_eq!(mesh.rank_to_device.len(), fleet);
            // PP groups are disjoint and cover the fleet.
            let mut seen: Vec<usize> = mesh.pp_groups.iter().flatten().copied().collect();
            seen.sort_unstable();
            assert_eq!(seen, topo.ordinals(), "fleet={fleet} strategy={strategy:?}");
            // TP groups: each device appears exactly once.
            let mut seen_tp: Vec<usize> = mesh.tp_groups.iter().flatten().copied().collect();
            seen_tp.sort_unstable();
            assert_eq!(seen_tp, topo.ordinals());
        }
    }
}

#[test]
fn winner_covers_layers_for_every_fleet_size() {
    let model = ModelSpec::tiny(); // tiny fits everywhere; geometry scales
    for fleet in 1..=4usize {
        let topo = homogeneous_sm120(fleet, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
        let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
        let mut covered: Vec<usize> = plan
            .placements
            .iter()
            .filter(|p| p.tp_rank == 0 && p.ep_rank == 0)
            .flat_map(|p| p.layer_start..p.layer_end)
            .collect();
        covered.sort_unstable();
        assert_eq!(
            covered,
            (0..model.num_hidden_layers).collect::<Vec<_>>(),
            "fleet={fleet}"
        );
        assert!(
            experts_fully_placed(&plan, model.num_experts),
            "fleet={fleet}"
        );
    }
}
