# `multi-gpu` deployment profile — design, sharding & roofline targets

`DRAGHAENGINE_PROFILE=multi-gpu` is the portable NVIDIA profile: it targets
**every NVIDIA GPU architecture supported by CUDA 13 (sm_75 onwards)** —
sm75 (T4 / RTX 20xx Turing), sm80 (A100), sm86/sm87 (Ampere workstation),
sm89 (L40S / RTX 4090 Ada), sm90 (H100/H200), sm100 (B200/GB200) and
sm120 (RTX 50xx / RTX PRO 6000) — and any single- or multi-GPU fleet built
from them. It keeps the `perf` quality/speed stack and adds the multi-GPU
planner/executor (`DRAGHAENGINE_MULTI_GPU=auto`). **sm70 (V100/Volta) is not
supported** (CUDA 13 dropped `compute_70`; the build script, topology probe
and roofline tool all reject it).

AMD GPUs (ROCm/HIP) are an explicit **TODO** — see
[deployment-profiles.md § AMD ROCm](deployment-profiles.md#amd-rocm--todo-not-yet-supported).

The architecture-by-architecture capability matrix (which kernel paths are
native, emulated or no-ops per SM) lives in
[deployment-profiles.md § Architecture support matrix](deployment-profiles.md#architecture-support-matrix).

## 1. What the profile changes

Precedence is unchanged: **explicit env var > profile > built-in default**.
`multi-gpu` implies the `perf` stack (unmodified FP8 MoE + BF16 dense weights,
FP4 KV + INT8 indexer where the arch supports it, elastic KV growth/reclaim,
ZOS, mixed prefill+decode, CUDA graphs, MTP-2, native QSA/MoE shim flags) plus:

| Knob | Value | Why |
|---|---|---|
| `DRAGHAENGINE_MULTI_GPU` | `auto` | Probe all devices, plan PP/TP/EP, degenerate to the single-device path on 1 GPU |
| `DRAGHAENGINE_LOW_VRAM_PROFILE` | `advisory` | Log planner verdicts on small-VRAM GPUs without clamping |
| `DRAGHAENGINE_QSA_TIERED_KV` | `off` | Tiered KV adds per-layer host syncs and caps decode; opt in explicitly if a card cannot hold the context |

The shims are built for the target archs with
`scripts/build_cuda_shims.sh` and `DRAGHAENGINE_CUDA_ARCHS` (see
`docs/deployment-profiles.md`). Supported architectures are **sm_75
(Turing) onwards**; sm_70 (V100) is rejected with an actionable error.
`DRAGHAENGINE_CUDA_ARCHS=multi-gpu` selects a portable multi-arch cubin set for
the toolchain that is present (`75,80,86,87,88,89,90a,100f,103a,120a,121a`,
all accepted by CUDA 13.5), and `=all` selects the same full matrix.
`DRAGHAENGINE_INCLUDE_PTX=1` embeds PTX for the first arch as a
forward-compatible fallback. Verified on CUDA 13.5: all six shims build with
`sm_75/80/86/87/88/89/90a/100f/103a/120a/121a` cubins plus `sm_75` PTX.

**Architecture reality check:** sm80/sm89/sm90/sm100/sm120 compile and pass
the runtime arch gate (`cuda_init` requires compute capability ≥ 8.0).
sm75 compiles but is still rejected by that gate today — the `<800` helper
paths (`cp_async_*`, `ldmatrix_*`, `mma_m16n8k16*`) are deliberate no-ops,
so Turing runtime support is the first kernel follow-up (un-gate the
cache-QSA/indexer/MoE scalar fallbacks and add Turing-compatible paths).

## 2. Even sharding design

The standalone planner (`multi_gpu/`) enumerates every feasible mesh
`PP × TP × EP` (`DP` is rejected in the single-process executor), prices it
with a per-device roofline plus collective cost, and picks the fastest mesh
whose per-device VRAM budget fits. Every device in a homogeneous fleet gets
the same shard (byte-identical budgets); heterogeneous fleets are balanced by
assigning fewer layers to slower/smaller cards.

### 2.1 Weights

| Component | Sharding rule |
|---|---|
| Layers | `layer_start..layer_end` split across `PP` stages via `balanced_stage_bounds`: `floor(L/PP)` or `ceil(L/PP)` layers, remainder spread over the first stages (differ by at most 1 layer) |
| Routed experts | `EP` ranks own disjoint expert ids (`e % EP == ep_rank`), each rank holds `num_experts / EP` (±1) experts per local layer; `TP` additionally shards each held expert |
| Dense projections (attention / GDN / HC / shared expert) | `TP`-sharded within a stage (column/row split; each rank holds `1/TP` of every tensor) |
| `embed_tokens` | Stage 0 only (vocab-row sharded across TP) |
| `lm_head` | Last PP stage only (vocab-row sharded across TP) |
| PLE n-gram table (~20 GiB) | Host RAM (pinned tier), prefetched per step — not HBM-resident on any stage |
| Cold experts when experts overflow VRAM | `expert_residency_fraction` of the expert share stays in HBM; the rest streams from the pinned host tier (`device::offload`) and is priced in the estimate |

### 2.2 KV cache & recurrent state

State follows its layers by construction, so distributing layers distributes
state:

- **Full-attention (QSA) KV:** `TP` shards KV heads when
  `num_key_value_heads % TP == 0` (production has 2 KV heads → TP up to 2
  splits KV; larger TP replicates KV per rank). With FP4 KV + INT8 indexer a
  token costs 6,120 B across all 10 full-attention layers (11,520 B FP8,
  21,120 B BF16); the planner budgets `kv_bytes = per_stage_FA_layers ×
  context_len × per_token_bytes × batch_size / TP_shard`.
- **GDN recurrent state** (per linear-attention layer, fixed per sequence)
  and **PLE conv state** are charged to the stage that owns the layer.
- **Elastic VMM KV growth/reclaim** allocates physical chunks on the owning
  device's ordinal as context grows and returns idle tail chunks, so idle
  footprint is weights-only.

Each rank therefore holds `weights(stage, tp, ep) + kv_state(stage, tp)` and
the planner refuses any mesh whose per-device `used_bytes()` exceeds
`total_vram × (1 − reserve_fraction)`.

### 2.3 Choosing the mesh (cost model)

For each mesh the planner computes, per device:

- **decode** `t_stage = max(bytes_streamed / HBM_BW, FLOPs / effective_TFLOPS)`
  where `bytes_streamed` is the dense shard + the `k/num_experts` active
  expert share actually routed on that rank and `effective_TFLOPS` uses a
  native FP8/FP4 rate on sm89+/sm90/sm100/sm120, or the FP16/BF16 tensor
  rate (with dequant overhead) on sm75/sm80/sm86;
- **collectives**: TP ring all-reduce `2·(r−1)/r·payload` twice per layer;
  EP all-to-all `k·hidden·2·(r−1)/r` per layer; PP bubble `(PP−1)·t_stage`;
  all at the measured/linked bandwidth (NVLink ≈ 450 GB/s on H100/H200,
  PCIe Gen5 ≈ 55 GB/s, PCIe Gen4 ≈ 26 GB/s, Gen3 ≈ 13 GB/s);
- **prefill** is compute-bound: `2·active_params·tokens / Σ effective_TFLOPS`
  plus PP bubble.

The mesh minimizing `t_stage + comm` wins. Rules of thumb that fall out:

- Latency-bound single-stream decode → prefer **TP** or **EP** (all GPUs
  stream their weight shard in parallel; one hop per layer).
- Model does not fit per stage without spilling → **EP** first (MoE experts
  are 85%+ of Qwen4-35B-A3B weights and shard perfectly), then **TP**, then
  **PP** when the number of GPUs exceeds what TP/EP can absorb
  (`num_kv_heads`, `num_experts`, tensor divisibility).
- Large fleets → **PP × EP / PP × TP** hybrids reduce collective size per
  group while keeping every device busy.

## 3. Roofline: theoretical limits and the 85% target

`scripts/bench_multi_gpu_roofline.py` computes the hardware roofline from the
*live* device attributes (via `libcuda` through `ctypes`, `nvidia-smi`
fallback) and measures the engine against it.

```bash
# Theoretical limits only (no GPU work, safe on a busy host)
python3 scripts/bench_multi_gpu_roofline.py --probe-only \
    --model-path ~/models/Qwen4-35B-A3B-FP8

# Offline planning for cards that are not attached
python3 scripts/bench_multi_gpu_roofline.py --probe-only --simulate t4_16gb:4
python3 scripts/bench_multi_gpu_roofline.py --probe-only --simulate h100_sxm_80gb:2 --link-gbps 450

# Measure the engine under the shared GPU lock
flock /tmp/qwen4_gpu.lock -c "python3 scripts/bench_multi_gpu_roofline.py \
    --binary target/release/examples/genai_perf_server \
    --model-path ~/models/Qwen4-35B-A3B-FP8 \
    --shim-dir build/release/cuda_shims \
    --microbench --out reports/multi_gpu_roofline.json"
```

How the numbers are derived:

- **Memory bandwidth** = `mem_clock_MHz × 2 (DDR) × bus_width_bits / 8`.
  RTX PRO 6000: `12,481 × 2 × 512/8 = 1,597.6 GB/s` (rated 1,600).
  G7e measured a 1 GiB copy at 1,454 GB/s (91% of this).
- **Tensor peak** = `FLOPs_per_SM_per_clock × SMs × max_SM_clock`:
  sm75 (Turing) 512 FP16 FLOP/clk/SM (no BF16/FP8 TC), sm80 (A100) 2048 BF16,
  sm86/sm89 1024 BF16, sm89 2048 FP8, sm90 4096 BF16 / 8192 FP8,
  sm100 8192 BF16 / 16384 FP8, sm120 1024 BF16 / 2048 FP8. RTX PRO 6000:
  `1024 × 188 × 2.43 GHz = 467.8 BF16 / 935.6 FP8 TFLOP/s` (cuBLASLt measured
  452 / 883 → 96.6% / 94.4%).
- **Decode (B=1) is memory-bound**: bytes/step = sharded active weights
  (~5.22 GB for FP8-block Qwen4-35B-A3B: 3.11 B active params incl. lm_head +
  dense BF16) + KV read (`FA_layers × min(ctx, indexer_budget) × per-layer
  bytes`). RTX PRO 6000: `1597.6 / 5.22 = 305.8 tok/s` theoretical without
  speculation; `MTP-2` (`--mtp-tokens-per-step 2`) amortizes the stream over 2
  tokens/step → 611.7 tok/s theoretical. Measured `perf` MTP-2 single-stream
  decode on this card is 251 tok/s (W-fixed C=1, 82% of the no-MTP
  theoretical; the gap is draft acceptance + kernel overhead).
- **Decode at batch B**: weights are streamed once per step and amortized over
  B sequences; KV read grows with B; eventually compute- or comm-bound.
- **Prefill is compute-bound**: `2 × 3.11 B active params = 5.21 GFLOP/token`;
  RTX PRO 6000 ceiling 179.7K tok/s. Measured W4 cold prefill is 20.5–24K
  input tok/s (~13% of the naive GEMM ceiling) because the current kernels
  reach only ~25–35% tensor-pipe activity on routed MoE/indexer/sparse-QSA
  kernels and add ~2.9× traffic beyond the ideal GEMM FLOPs — this is the
  optimization headroom the profile exists to close.
- **Multi-GPU**: the aggregate bandwidth/FLOPS grows linearly with device
  count (even sharding) and the model additionally caps throughput by the
  collective cost (`--tp-rank`, `--link-gbps`).

Reference theoretical ceilings for Qwen4-35B-A3B (FP8 weights; BF16/FP16 on
sm75/sm80), decode at B=1 (no MTP) and prefill input tokens/s:

| Fleet | Aggregate HBM BW | Effective TFLOP/s | Decode ceiling | Prefill ceiling | 85% decode target | 85% prefill target |
|---|---:|---:|---:|---:|---:|---:|
| 2× T4-16GB (sm75, PCIe3) | 640 GB/s | 65 (FP16) | 244 tok/s | 12,508 tok/s | 208 tok/s | 10,632 tok/s |
| 2× A100-SXM4-80GB (sm80, NVLink) | 3,110 GB/s | 624 (BF16) | 1,187 tok/s | 76,294 tok/s (comm-bound) | 1,009 tok/s | 64,850 tok/s |
| 2× L40S-48GB (sm89, PCIe) | 2,160 GB/s | 1,466 (FP8) | 826 tok/s | 76,294 tok/s (comm-bound) | 702 tok/s | 64,850 tok/s |
| 2× H100-SXM 80GB (sm90, NVLink) | 6,705 GB/s | 4,282 (FP8) | 2,564 tok/s | 822,404 tok/s | 2,180 tok/s | 699,043 tok/s |
| 1× RTX PRO 6000 96GB (sm120) | 1,598 GB/s | 936 (FP8) | 306 tok/s (612 w/ MTP-2) | 179,688 tok/s | 260 (520 w/ MTP-2) | 152,735 tok/s |
| 2× RTX PRO 6000 96GB (sm120, PCIe5) | 3,195 GB/s | 1,871 (FP8) | 1,223 tok/s | 167,847 tok/s (comm-bound) | 1,040 tok/s | 142,670 tok/s |

(Generated with `--probe-only --simulate <preset>:<n>`; `--link-gbps` uses the
preset link: 13 GB/s T4, 25 GB/s A100-PCIe, 55 GB/s L40S/RTX PRO 6000,
450 GB/s H100.
The table uses theoretical peak clocks/bus widths; the Rust planner presets in
`multi_gpu/src/topology.rs` intentionally use sustained ≈90%-of-peak numbers
for planning, so its estimates are slightly lower than these ceilings.)

## 4. Execution status and roadmap

Implemented today:

- **Planner + topology probe** (`multi_gpu/`, `src/device/multi_gpu_plan.rs`):
  live CUDA probe (arch, SM count, VRAM, links), presets for sm75–sm120,
  PP/TP/EP enumeration with VRAM budgeting and roofline ranking.
- **Distributed executor** (`src/device/multi_gpu_executor.rs`):
  `MultiGpuMeshPlan` (even layer/expert placement via `even_ranges`, ≤1 skew,
  `uniform_pp`/`uniform_ep`/`uniform_pp_ep`, `balance_report`),
  `DistributedQwen4Backend` with PP stage hand-off and EP partial-sum
  verification against single-device Qwen4 (bit-tight parity tests), plus
  reused per-token scratch buffers. This is a **correctness harness running
  CPU-Rust shards per rank**; it does not yet run each rank on its own GPU.
- **NCCL bridge** (`CudaNcclCollective`, `src/device/cuda/comm.rs`):
  `CudaComm::init_rank` / `single_rank` wrapping `ncclAllReduce`,
  `ncclBroadcast`, `ncclAllGather`, barrier.
- **Arch-portable shim build** (`scripts/build_cuda_shims.sh`): multi-arch
  cubins (`DRAGHAENGINE_CUDA_ARCHS=multi-gpu|all`, sm75/80/86/89/90a/100f/103a/120a/121a;
  sm70/V100 rejected), PTX fallback, EP library
  dlopens NCCL/RCCL at runtime. PDL and QSA TC dispatch are now arch-gated so
  the `multi-gpu` profile's `perf` stack is safe on sm80/sm89/sm90.
- **Roofline harness** (`scripts/bench_multi_gpu_roofline.py`).

### Live bring-up: 1× L40S (sm89), 2026-12-18

AWS `g6e.xlarge` On-Demand in us-east-1 (1× L40S 46,068 MiB, 142 SM, driver
620.70.10 / CUDA 13.5.37, 4 vCPU, 30 GiB RAM), DLAMI Ubuntu 24.04,
`DRAGHAENGINE_CUDA_ARCHS=89`, `cargo build --release --features cuda,multi-gpu`.
Model: `Qwen/Qwen4-35B-A3B-FP8` downloaded from HF to local NVMe; PLE n-gram
kept off GPU (`DRAGHAENGINE_PLE_ON_GPU=false`, `DRAGHAENGINE_PLE_STORAGE_TIER=ram`,
~22 GiB RSS).

```bash
DRAGHAENGINE_CUDA_SHIM_DIR=$PWD/build/release/cuda_shims \
DRAGHAENGINE_PROFILE=multi-gpu DRAGHAENGINE_PLE_ON_GPU=false \
DRAGHAENGINE_PLE_STORAGE_TIER=ram DRAGHAENGINE_ENABLE_PREFIX_CACHE=1 \
./target/release/examples/genai_perf_server \
  --model-path /opt/dlami/nvme/qwen4/models/Qwen4-35B-A3B-FP8 \
  --load-format cuda --max-model-len 32768 --max-num-seqs 4 \
  --chunked-prefill --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 --host 0.0.0.0 --port 8000
```

- The planner degenerates `multi-gpu`/`MULTI_GPU=auto` to a single-device plan
  on the one visible L40S (`pp=1 tp=1 ep=1 dp=1`, estimate 278.3 decode /
  91,147 prefill tok/s) and proceeds on the normal CUDA backend; `--max-num-seqs
  16` is rejected by the planner at 32K context (44.4 GiB usable, 32.9 GiB
  weights + 10 GiB KV), `--max-num-seqs 4` fits (40.8 GiB VRAM used, 1.4 GiB
  KV pool, `kv_dtype=fp4`, MTP-2 graphs captured at first request).
- Probe roofline: 864.1 GB/s HBM, 366.4 BF16 / 732.9 FP8 TFLOP/s; decode B=1
  ceiling 165.2 tok/s (330.5 with MTP-2), prefill ceiling 140,749 tok/s.
- Measured (W-fixed, `bench_paper_parity.py`, 2 repeats):
  decode `1024/256` C=1 **138.7 agg / 154.4 per-user tok/s**, TPOT p50
  6.57 ms, TTFT p50 124 ms, exact 12/12 (82% of no-MTP ceiling, 47% of MTP-2
  ceiling); prefill TTFT p50 **679 ms @ 8192** and **1341 ms @ 16384**
  (~12.1K input tok/s, 8.6% of the compute ceiling — same routed-MoE/QSA/GEMM
  prefill headroom as sm120).
- Gotchas found: `--load-format cuda` needs `DRAGHAENGINE_CUDA_SHIM_DIR` pointing
  at `build/release/cuda_shims` (the default search looks at `build/cuda_shims`);
  the planner text-config parse now unwraps `gpt.text_config` produced by
  `load_hf_model_config`.

Next steps (in order):

0. **Turing (sm75) runtime:** implement the `<800` helper paths (`cp_async_*`,
   `ldmatrix_*`, `mma_m16n8k16*` — currently deliberate no-ops), then lift the
   `cuda_init` `properties.major < 8` gate. Shims already compile for
   sm75/sm80/sm89/sm90a/sm120a via `DRAGHAENGINE_CUDA_ARCHS=multi-gpu`.
   (sm70/Volta is out of scope — unsupported since CUDA 13 dropped `compute_70`.)
1. **GPU-resident shards:** give each rank its own CUDA device/context
   (`CudaDevice::new(ordinal)`) and load its `[layer_start..layer_end)` ×
   expert subset through `Qwen4CudaBackend` instead of CPU `load_sharded`;
   allocate KV/GDN state on the owning ordinal.
2. **Rank orchestration:** one host thread per rank (or one process per GPU
   with `CudaComm::init_rank`), lock-step PP stage hand-off and EP/TP
   collectives on the hot path, CUDA graphs captured per rank.
3. **Overlap & pipelining:** micro-batched PP schedule to hide the bubble;
   overlap NCCL all-reduce/all-to-all with independent GEMMs; host pinned
   prefetch for cold experts.
4. **TP kernels:** vocab/column-parallel GEMM split plus per-rank lm_head
   sampling reduction; KV-head split for TP=2.
5. **AMD ROCm:** HIP backend, hipcc shim port, RCCL collectives, gfx presets
   (see the TODO section in `deployment-profiles.md`).
