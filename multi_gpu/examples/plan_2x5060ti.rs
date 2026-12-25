//! Plan Qwen4-35B-A3B-FP8 across 2x RTX 5060 Ti 16 GB and print the
//! ranking, VRAM budgets and the winner's per-device placements.
//!
//! Run: `cargo run --example plan_2x5060ti`

use dragha_engine_multi_gpu::model::ModelSpec;
use dragha_engine_multi_gpu::planner::{plan_split, rank_strategies, PlanRequest};
use dragha_engine_multi_gpu::topology::{homogeneous_sm120, LinkKind};

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn main() {
    let model = ModelSpec::qwen4_35b_a3b_fp8();
    let topo = homogeneous_sm120(2, 16 << 30, 448.0, 120.0, 36, LinkKind::Pcie5)
        .expect("2x5060Ti topology");

    let request = PlanRequest {
        context_len: 8192,
        batch_size: 1,
        prefill_tokens: 2048,
        ..Default::default()
    };

    println!(
        "Qwen4-35B-A3B-FP8: weights {:.2} GiB (dense {:.2} + experts {:.2}), \
         hybrid state/seq {:.2} MiB, KV@8k {:.2} MiB/seq",
        gib(model.total_weight_bytes()),
        gib(model.dense_weight_bytes()),
        gib(model.expert_weight_bytes()),
        model.hybrid_state_bytes_per_seq() as f64 / (1 << 20) as f64,
        model.kv_bytes(8192) as f64 / (1 << 20) as f64,
    );

    // Plan first: at full expert residency nothing fits 2x16 GiB, so the
    // planner relaxes residency (cold experts spill to host). Rank the
    // feasible meshes at the winner's residency for a fair comparison.
    let plan = plan_split(&topo, &model, &request, None).expect("plan split");
    let relaxed = PlanRequest {
        expert_residency_fraction: plan.expert_residency_fraction,
        ..request.clone()
    };
    let ranked = rank_strategies(&topo, &model, &relaxed).expect("rank strategies");
    println!(
        "\nFeasible meshes at {:.0}% expert residency (best first):",
        plan.expert_residency_fraction * 100.0
    );
    for est in &ranked {
        println!(
            "  {:<10} pp={} tp={} ep={} dp={}  decode {:6.1} tok/s  prefill {:7.0} tok/s  comm {:.2} ms/tok  [{}]",
            est.strategy.kind().label(),
            est.strategy.pp,
            est.strategy.tp,
            est.strategy.ep,
            est.strategy.dp,
            est.decode_tok_s,
            est.prefill_tok_s,
            est.comm_seconds_per_token * 1e3,
            est.bottleneck,
        );
    }

    println!(
        "\nWinner: {} (pp={} tp={} ep={} dp={}) — {:.1} tok/s decode, fits={}, residency={:.0}%",
        plan.strategy.kind().label(),
        plan.strategy.pp,
        plan.strategy.tp,
        plan.strategy.ep,
        plan.strategy.dp,
        plan.estimate.decode_tok_s,
        plan.fits(),
        plan.expert_residency_fraction * 100.0,
    );
    println!("Pipeline order: {:?}", plan.pipeline_order());
    for (placement, budget) in plan.placements.iter().zip(plan.budgets.iter()) {
        println!(
            "  GPU {} (rank {}, stage {}): layers [{}..{}), experts {} ids, \
             weights {:.2} GiB (dense {:.2} + experts {:.2} + emb {:.2}), \
             kv {:.2} GiB, headroom {:.2} GiB",
            placement.ordinal,
            placement.rank,
            placement.pp_stage,
            placement.layer_start,
            placement.layer_end,
            placement.expert_ids.len(),
            gib(budget.weight_bytes),
            gib(placement.dense_bytes),
            gib(placement.expert_bytes),
            gib(placement.embedding_bytes),
            gib(placement.kv_bytes),
            gib(budget.remaining_bytes),
        );
    }
    println!(
        "\nFleet VRAM used: {:.2} / {:.2} GiB",
        gib(plan.budgets.iter().map(|b| b.used_bytes()).sum()),
        gib(topo.total_vram_bytes()),
    );
}
