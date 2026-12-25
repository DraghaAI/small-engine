//! End-to-end planner + simulator checks for the standalone multi-GPU
//! module. Everything here runs on CPU: the planner is pure arithmetic
//! and the executor is the deterministic simulator.

use dragha_engine_multi_gpu::exec::{experts_fully_placed, MultiGpuExecutor, SimulatedExecutor};
use dragha_engine_multi_gpu::model::{ModelSpec, WeightPrecision};
use dragha_engine_multi_gpu::planner::{plan_split, PlanRequest};
use dragha_engine_multi_gpu::strategy::enumerate_strategies;
use dragha_engine_multi_gpu::topology::{homogeneous_sm120, presets, LinkKind};

fn gib(n: u64) -> u64 {
    n << 30
}

#[test]
fn two_5060ti_plan_covers_all_layers_and_experts() {
    let model = ModelSpec::qwen4_35b_a3b_fp8();
    let topo = homogeneous_sm120(2, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
    let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();

    assert!(plan.fits());
    assert_eq!(plan.placements.len(), 2);
    // Pipeline slices (tp0/ep0 representatives) cover 0..40 exactly once.
    let mut covered: Vec<usize> = plan
        .placements
        .iter()
        .filter(|p| p.tp_rank == 0 && p.ep_rank == 0)
        .flat_map(|p| p.layer_start..p.layer_end)
        .collect();
    covered.sort_unstable();
    assert_eq!(covered, (0..40).collect::<Vec<_>>());
    assert!(experts_fully_placed(&plan, model.num_experts));
    assert!(plan.estimate.decode_tok_s > 0.0);
}

#[test]
fn four_gpus_unlock_hybrid_meshes() {
    let model = ModelSpec::qwen4_35b_a3b_fp8();
    let topo = homogeneous_sm120(4, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
    let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
    assert!(plan.fits());
    assert_eq!(plan.strategy.devices(), 4);
    assert!(
        plan.alternatives.len() > 1,
        "4 GPUs should offer several meshes"
    );
}

#[test]
fn eight_gpus_enumeration_is_complete() {
    let meshes = enumerate_strategies(8, 40, 256, false);
    assert!(meshes.iter().any(|s| s.pp == 8));
    assert!(meshes.iter().any(|s| s.tp == 8));
    assert!(meshes.iter().any(|s| s.ep == 8));
    assert!(meshes.iter().any(|s| s.pp == 2 && s.tp == 2 && s.ep == 2));
    assert!(meshes.iter().all(|s| s.devices() == 8));
}

#[test]
fn mixed_fleet_budget_uses_per_device_vram() {
    let model = ModelSpec::qwen4_35b_a3b_fp8();
    let topo = presets::fleet(
        vec![presets::rtx5060ti_16gb(0), presets::rtx_pro_6000_96gb(1)],
        LinkKind::Pcie5,
    )
    .unwrap();
    let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
    assert!(plan.fits());
    let small = plan.budgets.iter().find(|b| b.ordinal == 0).unwrap();
    let big = plan.budgets.iter().find(|b| b.ordinal == 1).unwrap();
    assert_eq!(small.total_bytes, gib(16));
    assert_eq!(big.total_bytes, gib(96));
}

#[test]
fn sm120_only_filter_rejects_non_sm120_fleets() {
    let model = ModelSpec::tiny();
    let topo = presets::fleet(vec![presets::rtx5060ti_16gb(0)], LinkKind::Pcie5).unwrap();
    let req = PlanRequest {
        sm120_only: true,
        ..Default::default()
    };
    assert!(plan_split(&topo, &model, &req, None).is_ok());

    let mut weird = presets::rtx5060ti_16gb(0);
    weird.major = 9; // pretend Hopper
    let topo9 = presets::fleet(vec![weird], LinkKind::Pcie5).unwrap();
    assert!(plan_split(&topo9, &model, &req, None).is_err());
}

#[test]
fn fp4_precision_makes_single_card_feasible_for_tiny() {
    let mut model = ModelSpec::tiny();
    model.precision = WeightPrecision::Fp4Block;
    let topo = homogeneous_sm120(1, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
    assert!(plan_split(&topo, &model, &PlanRequest::default(), None).is_ok());
}

#[test]
fn simulator_executes_on_winner_mesh() {
    let model = ModelSpec::qwen4_35b_a3b_fp8();
    let topo = homogeneous_sm120(2, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
    let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
    let mut exec = SimulatedExecutor::new(plan, model.clone(), topo).unwrap();
    let hidden = exec.execute_decode_step(42).unwrap();
    assert_eq!(hidden.len(), model.hidden_size);
    let prefill = exec.execute_prefill(&[1, 2, 3, 4]).unwrap();
    assert_eq!(prefill.len(), 4);
    assert_eq!(exec.steps(), 5);
}

#[test]
fn invalid_requests_are_rejected() {
    let model = ModelSpec::qwen4_35b_a3b_fp8();
    let topo = homogeneous_sm120(2, gib(16), 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
    let bad_ctx = PlanRequest {
        context_len: 0,
        ..Default::default()
    };
    assert!(plan_split(&topo, &model, &bad_ctx, None).is_err());
    let bad_reserve = PlanRequest {
        reserve_fraction: 1.5,
        ..Default::default()
    };
    assert!(plan_split(&topo, &model, &bad_reserve, None).is_err());
    assert!(plan_split(&topo, &model, &PlanRequest::default(), Some(0)).is_err());
}
