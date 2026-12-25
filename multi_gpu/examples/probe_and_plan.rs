//! Probe live CUDA devices (requires `--features cuda`) and plan the
//! production FP8 checkpoint across whatever SM_120 fleet is present.
//! Falls back to a simulated 2x5060Ti fleet when no driver is visible, so
//! the example always does something useful.
//!
//! Run: `cargo run --features cuda --example probe_and_plan`

use dragha_engine_multi_gpu::model::ModelSpec;
use dragha_engine_multi_gpu::planner::{plan_split, PlanRequest};
use dragha_engine_multi_gpu::topology::{homogeneous_sm120, LinkKind};

fn main() {
    let model = ModelSpec::qwen4_35b_a3b_fp8();
    let request = PlanRequest::default();

    #[cfg(feature = "cuda")]
    let topo = match dragha_engine_multi_gpu::topology::probe::probe_all() {
        Ok(t) => {
            println!("Probed {} device(s):", t.devices.len());
            for d in &t.devices {
                println!(
                    "  [{}] {} sm={} sm_count={} vram={:.1} GiB free={:.1} GiB",
                    d.ordinal,
                    d.name,
                    d.sm(),
                    d.sm_count,
                    d.total_vram_gib(),
                    d.free_vram_bytes as f64 / (1u64 << 30) as f64,
                );
            }
            t
        }
        Err(e) => {
            eprintln!("probe failed ({e}); using simulated 2x5060Ti fleet");
            simulated()
        }
    };

    #[cfg(not(feature = "cuda"))]
    let topo = {
        println!("built without --features cuda; using simulated 2x5060Ti fleet");
        simulated()
    };

    let plan = plan_split(&topo, &model, &request, None).expect("plan");
    println!(
        "\n{} pp={} tp={} ep={}: {:.1} tok/s decode ({}), fits={}",
        plan.strategy.kind().label(),
        plan.strategy.pp,
        plan.strategy.tp,
        plan.strategy.ep,
        plan.estimate.decode_tok_s,
        plan.estimate.bottleneck,
        plan.fits(),
    );
}

fn simulated() -> dragha_engine_multi_gpu::topology::GpuTopology {
    homogeneous_sm120(2, 16 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).expect("simulated fleet")
}
