# dragha-engine-multi-gpu — standalone multi-GPU model splitting (all NVIDIA archs)

Split a model across **N** GPUs (2× RTX 5060 Ti 16 GB = 32 GB today, 8× T4
32 GB, 2× A100 80 GB, L40S, H100/H200, any fleet size) and pick the fastest
feasible layout automatically. This crate is **fully standalone**: it does not
modify, depend on, or link against the engine crate. Plug it in later when the
engine detects multiple GPUs — see [INTEGRATION.md](INTEGRATION.md).

## Why

The engine currently targets one SM_120 card with a 96 GiB RTX PRO 6000.
On consumer rigs the VRAM lives in *several* 16 GiB cards:

| Fleet | Aggregated VRAM | Qwen4-35B-A3B-FP8 (~32.9 GiB weights) |
|---|---|---|
| 1× RTX 5060 Ti | 16 GiB | needs cold-expert host spill |
| **2× RTX 5060 Ti** | **32 GiB** | **fits (TP winner, ~177 tok/s est.)** |
| 4× RTX 5060 Ti | 64 GiB | PP×TP hybrids available |
| 1× RTX PRO 6000 | 96 GiB | single-device path (unchanged) |

## What it does

| Module | Role |
|---|---|
| `topology` | Device descriptors, PCIe/NVLink link bandwidths, presets for SM 7.0/8.0/8.6/8.9/9.0/12.x, precision-aware compute rates, live CUDA probe (`--features cuda`) |
| `model` | Qwen4 geometry + exact weight/state sizing |
| `strategy` | PP×TP×EP(+DP) mesh enumeration for any fleet size |
| `planner` | VRAM budgeting + roofline/comm cost model → fastest feasible `SplitPlan` |
| `kv` | Hybrid KV/GDN state budgeting, stage partitioning |
| `comm` | `CollectiveBackend` trait, in-process simulator, NCCL adapter hook |
| `exec` | `MultiGpuExecutor` trait, per-device shards, latency simulator |

Key behaviours:

- **Searches every mesh** that exactly consumes the fleet (PP, TP, EP and
  hybrids) subject to layer/expert divisibility.
- **Prices each mesh** with a roofline (bytes streamed vs. HBM bandwidth
  and tensor FLOPS per device) plus collective time at the *actual* group
  link bandwidth — PCIe Gen5 ≈ 55 GB/s for 5060 Ti pairs, so the planner
  correctly prefers one all-reduce-heavy TP split over many hops.
- **Budgets VRAM honestly**: weights + KV/GDN state + activations +
  workspace + reserve fraction. If full expert residency overflows, it
  relaxes residency and spills cold experts to host RAM (streamed over
  PCIe, priced in the estimate) — mirroring the engine's tiered offload.
- **Produces an executable plan**: per-device layer slices, expert ids,
  byte budgets, predicted decode/prefill throughput, ranked alternatives.
- **Precision-aware compute**: FP8/FP4 checkpoints use native Tensor Cores on
  Ada SM 8.9+/Hopper SM 9.0/Blackwell SM 10.x/12.x; on Turing SM 7.5 and
  Ampere SM 8.0/8.6 (no FP8) the planner charges the sustained FP16/BF16 rate
  derated for software dequantization (`GpuDevice::effective_tensor_tflops`).

## Supported architectures

**sm_75 (Turing) onwards.** CUDA 13 dropped `compute_70`, so Volta sm_70
(V100) is not supported: `probe::probe_all()` rejects it and the shim build
script fails fast for `sm_70`. Everything CUDA 13.5 compiles — sm75, sm80,
sm86, sm87, sm88, sm89, sm90, sm100, sm103, sm120, sm121 — is fair game
(`scripts/build_cuda_shims.sh` `DRAGHAENGINE_CUDA_ARCHS=multi-gpu|all`).

## Supported device presets

Sustained planning numbers (~90% of vendor dense Tensor Core peaks, cited in
`topology.rs`); `tensor_tflops` is native FP8 on SM 8.9+ and FP16/BF16 on
older cards.

| Preset | Arch | SMs | VRAM | BW (GB/s) | TFLOP/s | Link |
|---|---|---:|---:|---:|---:|---|
| `t4_16gb` | Turing sm75 | 40 | 16 GB | 320 | 58 FP16 | PCIe3 |
| `a100_sxm_40gb` / `a100_pcie_40gb` | Ampere sm80 | 108 | 40 GB | 1555 | 280 BF16 | NVLink 3 (300) / PCIe4 |
| `a100_sxm_80gb` | Ampere sm80 | 108 | 80 GB | 2039 | 280 BF16 | NVLink 3 (300) |
| `rtx_a6000_48gb` | Ampere sm86 | 84 | 48 GB | 768 | 140 BF16 | PCIe4 |
| `a10g_24gb` | Ampere sm86 | 80 | 24 GB | 600 | 112 BF16 | PCIe4 |
| `rtx_4090_24gb` | Ada sm89 | 128 | 24 GB | 1008 | 300 FP8 | PCIe4 |
| `l40s_48gb` | Ada sm89 | 142 | 48 GB | 864 | 660 FP8 | PCIe4 |
| `h100_sxm_80gb` | Hopper sm90 | 132 | 80 GB | 3350 | 1780 FP8 | NVLink 4 (450) |
| `h200_sxm_141gb` | Hopper sm90 | 132 | 141 GB | 4800 | 1780 FP8 | NVLink 4 (450) |
| `rtx5060ti_16gb` / `rtx5070ti_16gb` / `rtx_pro_6000_96gb` | Blackwell sm120 | 36/70/188 | 16/16/96 GB | 448/896/1592 | 120/230/900 FP8 | PCIe5 |

Build a homogeneous fleet of any architecture with
`topology::homogeneous(count, major, minor, vram_bytes, bandwidth_gbps, tflops, sm_count, link)`
or from preset descriptors via `presets::fleet`. `probe::probe_all()` matches
device names (`"t4"`, `"a100"`, `"l40s"`, `"l4"`, `"h100"`, `"h200"`,
`"4090"`, `"a6000"`, `"a10g"`/`"a10"`, etc.) and falls back to an
architecture-aware default keyed on compute capability.

## Quick start

```rust
use dragha_engine_multi_gpu::model::ModelSpec;
use dragha_engine_multi_gpu::planner::{plan_split, PlanRequest};
use dragha_engine_multi_gpu::topology::{homogeneous_sm120, LinkKind};

let model = ModelSpec::qwen4_35b_a3b_fp8();
let topo = homogeneous_sm120(2, 16 << 30, 448.0, 120.0, 36, LinkKind::Pcie5).unwrap();
let plan = plan_split(&topo, &model, &PlanRequest::default(), None).unwrap();
println!("{}: {:.1} tok/s", plan.strategy.kind().label(), plan.estimate.decode_tok_s);
```

## Run it

```powershell
cargo test --manifest-path multi_gpu/Cargo.toml
cargo run  --manifest-path multi_gpu/Cargo.toml --example plan_2x5060ti
cargo run  --manifest-path multi_gpu/Cargo.toml --features cuda --example probe_and_plan
```

Example output (2×5060 Ti, estimated):

```text
Winner: TP (pp=1 tp=2 ep=1 dp=1) — 177.5 tok/s decode
  GPU 0 (rank 0, stage 0): layers [0..40), experts 256 ids, weights 12.66 GiB, kv 0.84 GiB, headroom 0.71 GiB
  GPU 1 (rank 1, stage 0): layers [0..40), experts 256 ids, weights 12.66 GiB, kv 0.84 GiB, headroom 0.71 GiB
```

## Features

- `cuda` — probe real devices via `libcuda` (same libraries the engine
  loads; self-contained FFI, no engine dependency). Planning and tests
  run without it.

## Layout

```text
multi_gpu/
├── Cargo.toml
├── README.md
├── INTEGRATION.md          # how to plug into dragha_engine later
├── examples/
│   ├── plan_2x5060ti.rs    # the motivating 2×16 GiB case
│   └── probe_and_plan.rs   # live probe (or simulated fallback)
├── tests/
│   ├── multi_gpu_e2e.rs
│   └── mesh_invariants.rs
└── src/
    ├── lib.rs  error.rs  topology.rs  model.rs
    ├── strategy.rs  planner.rs  kv.rs  comm.rs  exec.rs
```
