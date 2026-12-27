# Deployment profiles & lever decision table (WS6)

One selector picks a coherent starting point for the WS1–WS5 levers:

```powershell
$env:DRAGHAENGINE_PROFILE = "perf"      # or low-vram | multi-gpu
# bash: export DRAGHAENGINE_PROFILE=perf
```

**Precedence (hard rule): explicit env var > profile > built-in default.**
The profile is a capture-time transform in `src/environ.rs`
(`DeploymentProfile` / `resolve_profile` / `apply_deployment_profile`):
at snapshot capture it fills **only knobs absent from the process
environment**. Unset `DRAGHAENGINE_PROFILE` ⇒ no transform ⇒ snapshot is
byte-identical to the pre-profile baseline, and no startup log line is
emitted. When set, `LLMEngine::new` logs one line, e.g.
`deployment profile=perf effective: moe_dtype=fp8 dense_fp8=false dense_nvfp4=false ...`.
Invalid profile names fail strict capture and fall back to defaults
(lenient path), exactly like every other knob.

Caveat (native `getenv` knobs): several C++ shim flags are read via
`std::getenv` directly, bypassing the Rust snapshot:
`DRAGHAENGINE_PREFILL_MOE_TILE`, `DRAGHAENGINE_PREFILL_ATTN_TILE`,
`DRAGHAENGINE_PREFILL_TC_OVERLAP`, `DRAGHAENGINE_SM100_PDL`,
`DRAGHAENGINE_MOE_FP8_PREFILL_BM64`, `DRAGHAENGINE_QSA_SELECT_1PASS`,
`DRAGHAENGINE_QSA_SCORE_ASYNC_K`, `DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH` and
`DRAGHAENGINE_KV_FP4_ROTATE`. At snapshot capture `src/environ.rs` publishes
profile-implied values for these native-read keys into the process environment,
so `DRAGHAENGINE_PROFILE=perf` alone is visible to the shims; explicit env vars
still win and profile-injected values are removed when the profile is changed,
unset, or invalid. This publication mutates process-global env during snapshot
capture: run capture/refresh at startup before native GPU threads begin and do
not call `refresh_cache` concurrently with kernel dispatch. Prefill tile knobs
are still only implied as `auto`/`false` (= the C++ unset behaviour); set a
numeric tile explicitly to override.

The `perf` profile optimizes latency and throughput. Peak VRAM is reported for capacity planning; a faster configuration may use more VRAM as long as the workload fits.

## The three profiles

| | `perf` | `low-vram` | `multi-gpu` |
|---|---|---|---|
| Implied knobs (only if unset) | `DENSE_FP8=false`, `DENSE_NVFP4=false`, `HC_SHARED_NVFP4=false`, `MOE_WEIGHT_DTYPE=fp8`, `PLE_DTYPE=fp8` (preserves original checkpoint weights without online weight quantization), `SSM_DTYPE=bf16`, `KV_CACHE_DTYPE=fp4`, `INDEX_KEY_DTYPE=int8`, `ZERO_OVERHEAD_SCHEDULING=true`, `MIXED_PREFILL_DECODE=true`, `DECODE_INTERLEAVE_STEPS=0`, `DECODE_INTERLEAVE_CHUNK_TOKENS=0`, `CUDA_GRAPH=true`, `SM100_PDL=true`, `SM100_MULTI_STREAM=true`, `SM100_CUDA_GRAPH_PADDING=true`, `KV_ELASTIC_GROWTH=true`, `KV_ELASTIC_RECLAIM=true`, `QSA_TIERED_KV=off`, prefill tiles `auto`, `TC_OVERLAP=false`, `MULTI_GPU=off`, `LOW_VRAM_PROFILE=off`, `MTP_SPEC_STEPS=2` (persisting L2 cache stays off unless `DRAGHAENGINE_L2_PERSIST=1`; exact GPU top-k/top-p sampler active; speculative verify auto-falls back to normal decode while tiered KV is opt-in active), plus native shim speed flags `MOE_FP8_PREFILL_BM64=1`, `QSA_SELECT_1PASS=1`, `QSA_SCORE_ASYNC_K=1` (exported to C++ `getenv` at capture; `BM64` is SM120-only guarded, `QSA_SELECT_1PASS` is portable, `QSA_SCORE_ASYNC_K` is sm80+ INT8-paged-path only — see Architecture support matrix). Also auto-enables the worker host KV offload tier (`DRAGHAENGINE_HOST_KV_MB=auto` when raw `DRAGHAENGINE_PROFILE=perf` and the var is unset; RAM+disk for cold/spilled blocks; rollback `DRAGHAENGINE_HOST_KV_MB=0` / `DRAGHAENGINE_HOST_KV_DISK=off`) | `DENSE_NVFP4=true`, `MOE_WEIGHT_DTYPE=nvfp4`, `PLE_DTYPE=nf4`, `PLE_STORAGE_TIER=ram`, `KV_CACHE_DTYPE=fp4`, `KV_ELASTIC_GROWTH=true`, `KV_ELASTIC_RECLAIM=true`, `QSA_TIERED_KV=auto`, `ENABLE_VRAM_OFFLOAD=true`, `LOW_VRAM_PROFILE=auto`, `EXPERT_RESIDENCY=0.75`, `MULTI_GPU=off` | `DENSE_FP8=false`, `DENSE_NVFP4=false`, `HC_SHARED_NVFP4=false`, `MOE_WEIGHT_DTYPE=fp8`, `PLE_DTYPE=fp8`, `SSM_DTYPE=bf16`, `KV_CACHE_DTYPE=fp4`, `INDEX_KEY_DTYPE=int8`, `ZERO_OVERHEAD_SCHEDULING=true`, `MIXED_PREFILL_DECODE=true`, `DECODE_INTERLEAVE_STEPS=0`, `DECODE_INTERLEAVE_CHUNK_TOKENS=0`, `CUDA_GRAPH=true`, `SM100_PDL=true`, `SM100_MULTI_STREAM=true`, `SM100_CUDA_GRAPH_PADDING=true`, `KV_ELASTIC_GROWTH=true`, `KV_ELASTIC_RECLAIM=true`, `QSA_TIERED_KV=off`, prefill tiles `auto`, `TC_OVERLAP=false`, `MULTI_GPU=auto`, `LOW_VRAM_PROFILE=advisory`, `MTP_SPEC_STEPS=2`, plus native shim speed flags `MOE_FP8_PREFILL_BM64=1`, `QSA_SELECT_1PASS=1`, `QSA_SCORE_ASYNC_K=1` (exported to C++ `getenv` at capture) — identical to the full `perf` stack except `MULTI_GPU=auto` and `LOW_VRAM_PROFILE=advisory`; targets all supported NVIDIA GPUs (sm75 Turing onwards; sm70/V100 is not supported) and degenerates to a single-device plan when 1 GPU is visible. Arch-gated knobs: `SM100_PDL` (sm90+), `MOE_FP8_PREFILL_BM64` (sm120 only; no-op elsewhere), `QSA_SCORE_ASYNC_K` (sm80+ INT8 paged path), `SM100_MULTI_STREAM` (inert everywhere), see Architecture support matrix below |
| Pick when | Single large GPU (H100 80–94 GB / RTX PRO 6000 96 GiB); apples-to-apples unmodified FP8+BF16 checkpoint weights vs vLLM with full `perf` execution stack (no context clamp, no expert spill) | Card too small for the full resident set (≤32 GiB class); you would rather serve with spill+clamped context than fail to start | ≥2 GPUs (e.g. 2×5060 Ti 32 GiB total or a multi-GiB node); PP×EP executor wired for `dp == 1` plans; keeps full `perf` quality/speed stack and elastic KV for small-fleet fit. Also valid on a single supported NVIDIA GPU (sm75+): `MULTI_GPU=auto` probes one device and degenerates to the single-device plan |
| Expected VRAM | Weights ≈37–39.7 GB GPU-resident (FP8 MoE + BF16 dense, matching vLLM). PLE table is host RAM (19.1 GiB FP8, 0 GiB VRAM). KV: elastic initial chunk growing on demand; full FP4 KV is 5.98 GiB at 1M (pre-allocated 49–50 GiB only if you override `KV_ELASTIC_GROWTH=0` with util `0.90`). Opt-in `QSA_TIERED_KV=auto` reduces HBM at 1M to ~1.1 GiB (`idx_k_cache` + 768 MiB hot K/V) + ~5.6 GiB cold K/V in RAM/disk, at the cost of decode speed. *(Opt-in NVFP4 weights: ≈19.7 GiB)* | Planner-derived: dense resident + ≤75% experts resident initially (cap may go lower), rest pinned RAM/disk; elastic KV starts at one chunk and reclaims idle tail; QSA tiered KV (`DRAGHAENGINE_QSA_TIERED_KV=auto`) keeps `idx_k_cache` + bounded hot K/V (~1.1 KiB/token total HBM at 1M tokens, see below) in HBM and spills cold K/V to RAM/disk | Per-GPU split from the planner's printed PP/EP plan; each rank owns a layer range and/or expert subset |
| Max practical context | Requested len (1M native). Full-HBM FP4 KV is 5.98 GiB at 1M (10.98 GiB for FP8 rollback); opt-in `QSA_TIERED_KV=auto` drops HBM to ~1.1 GiB + ~5.6 GiB cold K/V in RAM/disk | Elastic logical capacity = requested len; `auto` clamps `runtime_max_model_len` to the KV-derived recommendation (min viable 4096). With `QSA_TIERED_KV=auto`, logical 1M tokens fit in ~1.1 GiB HBM + cold RAM/disk capacity | Planner's `recommended_max_model_len` for the chosen mesh |
| Perf expectation vs Basalt / vLLM | Unmodified FP8+BF16 weights + native `MTP-2` (`reports/unbiased_vllm_parity/MTP2_AND_MODELOPT_REPORT.md`): sweeps `vLLM 0.35.0` (`MTP-2`) **11/11** on paper-parity aggregate tok/s (+0.6% to +23.0%) & energy (-6.9% to -25.1% Wh/1M), **8/11** TTFT, **8/11** TPOT (+1 tie), **-37 to -40 GiB** peak VRAM (`43.6–46.1 GiB`), and beats `vLLM MTP-2` overall on the 77-req coding agentic suite (`205.59 vs 199.90 tok/s`, **+2.85%**, `100%` valid JSON, `2.06×` faster 425K warm TTFT, `49.6 vs 86.0 GiB` VRAM). Prior `no-MTP` parity: `reports/unbiased_vllm_parity/G4_UNBIASED_PARITY_AND_AGENTIC_REPORT.md`. Opt into `DENSE_NVFP4=1 MOE_WEIGHT_DTYPE=nvfp4` only when lower VRAM outweighs strict unmodified-weight parity | No tok/s measured **[UNMEASURED]**; expect below `perf` (host spill H2D per token and tiered K/V paging syncs). Purpose is *fit*, not speed | Basalt measured **265 tok/s agg on 2×5060 Ti [MEASURED, Basalt]**; `DistributedQwen4Backend` PP/EP wiring is landed and parity-tested (PP=2/EP=2/PP×EP=2 bit-exact vs single-device Qwen4), but hardware multi-GPU tok/s remains **UNMEASURED** |

All three profiles now imply **FP4 KV (`KV_CACHE_DTYPE=fp4`) + elastic KV
growth (`KV_ELASTIC_GROWTH=true`) + idle reclaim (`KV_ELASTIC_RECLAIM=true`)**.
**QSA tiered KV is `auto` only in `low-vram`** (fit-first: keeps `idx_k_cache`
+ bounded hot K/V in HBM and spills cold K/V to RAM/disk; engages only when
logical K/V exceeds the 768 MiB hot budget, roughly >140K tokens) and stays
`off` in `perf` and `multi-gpu` because it adds per-layer host syncs, disables
CUDA graph capture while active, forces speculative decode to fall back to
normal decode, and therefore lowers decode throughput. Explicit env vars still
win, so `DRAGHAENGINE_PROFILE=perf DRAGHAENGINE_KV_CACHE_DTYPE=fp8
DRAGHAENGINE_KV_ELASTIC_GROWTH=0 DRAGHAENGINE_KV_ELASTIC_RECLAIM=0` restores the
earlier full-HBM pre-allocated FP8-KV behavior.

## Architecture support matrix

All three profiles emit the same CUDA-facing env knobs on every NVIDIA GPU;
the shims and Rust host dispatch decide what is native, emulated, or a no-op.
Build the shims for the target arch with `DRAGHAENGINE_CUDA_ARCHS=...` (default
build: CUDA ≥13 → `90a,100f,103a,120a`; CUDA <13 → `90a`; `80`, `86`, `87`,
`88`, `89`, `90` pass through as raw `-gencode`). Named profiles:
`DRAGHAENGINE_CUDA_ARCHS=multi-gpu` → `75,80,86,87,88,89,90a,100f,103a,120a,121a`
(same matrix as `=all`), each filtered to the archs the
installed `nvcc --list-gpu-arch` accepts (CUDA 13.5 keeps the full set; PTX
forward compatibility via `DRAGHAENGINE_INCLUDE_PTX=1`). **Supported
architectures are sm_75 (Turing) onwards.** sm_70 (V100/Volta) is *not*
supported — CUDA 13 dropped `compute_70` and the profile does not target it;
requesting `70` fails the build with an actionable error. Verified on CUDA
13.5: `multi-gpu` + PTX built all six shims with `sm_75/80/89/90a/120a`
cubins + `sm_75` PTX (`cuobjdump`), and the default `90a,100f,103a,120a`
build is unchanged.

| Arch (GPU) | FP8 weight kernels | FP4 weights (NVFP4) | FP4 KV (`KV_CACHE_DTYPE=fp4`) | INT8 indexer | QSA kernels | CUDA graph | MTP (`MTP_SPEC_STEPS=2`) | Multi-GPU PP/EP/TP |
|---|---|---|---|---|---|---|---|---|
| **sm75** (T4 / RTX 20xx Turing) — **compile-only today** | Compiles (`75` for all six shims, verified on CUDA 13.5 via `DRAGHAENGINE_CUDA_ARCHS=multi-gpu`); MoE FP8 has a software FMA fallback below sm89. **Runtime is blocked by the `cuda_init` gate (`properties.major < 8` → `QWEN_CUDA_UNSUPPORTED`)**: several `<800` helpers (`cp_async_*`, `ldmatrix_*`, `mma_m16n8k16*`) are deliberate no-ops, so Turing needs real scalar/TC paths before the gate can be lifted. Keep `DENSE_FP8=false`, prefer `KV_CACHE_DTYPE=bf16` when the runtime lands | Software E2M1 decode only; no TC prefill (`__CUDA_ARCH__ >= 800` guards) | TC QSA/FP4-KV inner loops are `__CUDA_ARCH__ >= 800`; host dispatch is gated (`get_arch_major >= 8`), dense prefill falls back to scalar `qsa_sparse_per_query_kernel` on < sm80 | Scalar fallback path (`__match_any_sync` guarded `>= 700`) | Generic scalar `qsa_sparse_per_query_kernel` only; TC paths host-gated on `get_arch_major >= 8` | Yes (arch-agnostic Rust capture) | Yes if checkpoint ships `mtp.layers.0.*` | Planner yes (sm75 preset `t4_16gb` + arch fallback); GPU executor pending (see notes). **sm70/V100 is not supported at all** (CUDA 13 dropped `compute_70`) |
| **sm80** (A100 40/80 GB) | MoE FP8: dedicated `moe_regime_b_sm80_bf16_gemm_kernel` (unpack FP8→BF16 `mma.m16n8k16`); dense FP8 rowwise `>=800` path; no native FP8 tensor cores | Software decode + BF16/FP16 `mma.sync` TC prefill (`>=800`); no native FP4 TC | TC QSA kernels (`get_arch_major >= 8`) + software E2M1/FP8 decode; **compiled, math-validated on sm120 only** | Yes (INT8 index keys, BF16 `mma.sync` score kernels); `QSA_SCORE_ASYNC_K=1` active in tiled INT8 paged path | TC QSA kernels (host gate `>= 8`) + software FP8/E2M1 decode; PDL off (`major < 9`) | Yes | Yes (same kernels as sm89+; software FP8 MoE fallback) | Planner yes; executor in progress |
| **sm89** (L40S / RTX 4090 / Ada) | Native FP8 TC `mma.m16n8k32.e4m3` (`__CUDA_ARCH__ >= 890`), BM16/BK128 low-M + adaptive prefill tiles; dense FP8 native | Software decode + FP16 `mma.sync` TC; no native FP4 TC | Same as sm80, plus native FP8 cvt (`>= 890`) for scale bytes; software E2M1 decode | Yes + `QSA_SCORE_ASYNC_K=1` (cp.async INT8 K staging) | TC QSA kernels + native FP8 cvt; PDL off (`major < 9`); `MOE_FP8_PREFILL_BM64=1` is a **no-op** (sm120 gate) | Yes | Yes | Planner yes; executor in progress |
| **sm90** (H100 / H200) | Native FP8 TC; `MOE_FP8_PREFILL_BM64=1` **no-op** (sm120 gate) | Software decode + TC; FP4 weights are LUT-decoded to FP8-style BF16/FP16 TC math (no native FP4 in shims) | Software E2M1 decode (`QSA_NVFP4_SM120A_HW` only `>= 1200`) | Yes + async-K; PDL `cudaGridDependencySynchronize` PTX active (`__CUDA_ARCH__ >= 900`) | TC QSA kernels + PDL (`get_arch_major(dev) >= 9`) | Yes | Yes | Planner yes (NVLink links are modeled); executor in progress |
| **sm100** (B200 / GB200 / B300) | Native FP8 TC | Shims use the generic sm80+ TC/software path; native `tcgen05` FP4 is via the DeepGEMM vendor path (`src/device/cuda/vendor/deep_gemm.rs`), not the custom shims | Software E2M1 decode + TC QSA + PDL | Yes + async-K | TC QSA + PDL | Yes | Yes | Planner yes; executor in progress |
| **sm120** (RTX 5090 / RTX PRO 6000 96 GiB) | Native FP8 TC; `MOE_FP8_PREFILL_BM64=1` active (`prop.major == 12 && minor == 0 && tokens >= 4096`) | Native SM120a path: `cvt.rn.f16x2.e2m1x2` (`QWEN_NVFP4_SM120A_HW`, `__CUDA_ARCH__ >= 1200`) and block-scaled `use_sm120_fp4_tc` prefill (`tokens >= 128`) | Native SM120a E2M1 cvt + TC QSA; **validated** (broad ΔNLL gates, 425K/1K needles, tiered KV) | Yes + async-K | Native TC QSA paths; **validated** | Yes (captures 9 buckets, graph padding `SM100_CUDA_GRAPH_PADDING=true`) | Yes; **validated** (MTP-2 sweeps 11/11 vs vLLM) | Planner yes; executor in progress |

Notes:

- **`DRAGHAENGINE_SM100_PDL=true` on < sm90:** `qwen_gemm_moe.cpp` and
  `qwen_attn_qsa.cu` gate PDL on `prop.major >= 9` / `get_arch_major(dev) >= 9`,
  device-side `cudaGridDependencySynchronize`/`TriggerProgrammaticLaunchCompletion`
  are compiled out below `__CUDA_ARCH__ 900`, and `qwen_common.cuh`
  `qwen_pdl_enabled()` now checks the device compute major `>= 9` before
  honoring the env var, so `launch_with_pdl` (used by `qwen_gdn.cu`,
  `qwen_ops.cu`, `qwen_dflash2.cu`) is a safe no-op on sm75–sm89.
- **Runtime arch gate:** `qwen_common.cuh::cuda_init` returns
  `QWEN_CUDA_UNSUPPORTED` below compute capability 8.0. sm80/sm89/sm90/sm100/sm120
  pass the gate and have native or software-fallback kernel paths; sm75/Turing
  compiles (CUDA 13.5 minimum supported arch) but requires real `<800` helper
  implementations and removal of the gate as the Turing runtime follow-up.
  **sm70/Volta is out of support entirely** — CUDA 13 removed `compute_70`,
  the build script rejects `70`, and `probe::probe_all()` rejects Volta
  devices (`is_supported_arch`: sm_75 onwards).
  QSA tensor-core kernels are host-gated on `get_arch_major >= 8` (scalar
  fallbacks exist for dense prefill, split-KV decode and the indexer), and the
  dense prefill FA4 path now checks `get_arch_major(dev) >= 8` before launch.
- **`DRAGHAENGINE_SM100_MULTI_STREAM=true`:** captured in `EnvsSnapshot` only —
  no Rust or C++ consumer reads it today, so it is inert on every arch.
- **`DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING=true`:** Rust-side batch-to-nearest-graph
  padding in `src/worker/cuda_graph_runner.rs`; arch-agnostic.
- **`DRAGHAENGINE_MOE_FP8_PREFILL_BM64=1`:** guarded by `prop.major == 12 &&
  prop.minor == 0` in `qwen_gemm_moe.cpp`; harmless no-op on all other archs.
- **`DRAGHAENGINE_QSA_SCORE_ASYNC_K=1`:** dispatched only in the INT8-indexer
  tiled paged score path, inside a host block gated on compute major ≥ 8;
  no-op on sm75 and on BF16 index keys.
- **`DRAGHAENGINE_QSA_SELECT_1PASS=1`:** single-pass streaming top-k kernel,
  portable across sm75+ (no tensor-core requirement).
- **`DRAGHAENGINE_MTP_SPEC_STEPS=2`:** Rust-side drafter depth; only engages when
  the checkpoint carries `mtp.layers.0.*` tensors. On older archs it stays
  active and uses the same FP8 MoE path (software fallback below sm89).
- **Multi-GPU status:** `src/device/multi_gpu_plan.rs` probes the fleet via
  `dragha_engine_multi_gpu::topology::probe::probe_all()` (records real
  major/minor/SM count/VRAM; bandwidth/TFLOPs come from arch-aware presets
  for T4/A100/L40S/H100/H200/RTX 4090/RTX PRO 6000 etc.; Volta probed
  devices are rejected via `is_supported_arch`), then `plan_split`
  searches PP / EP / TP meshes and prints evenly-distributed weight-shard + KV
  budgets. `src/device/multi_gpu_executor.rs` (`MultiGpuMeshPlan`,
  `even_ranges`, `uniform_pp`/`uniform_ep`/`uniform_pp_ep`, `balance_report`)
  splits layers and experts with a ≤1 skew per rank and currently runs
  **CPU-Rust shards per rank with sequential PP stages and an in-process EP
  sum** (no per-ordinal CUDA device placement / real NCCL collective on the
  hot path yet); `CudaNcclCollective` adapter is present. `dp == 1` only.
  Design, cost model and roofline targets: `docs/multi-gpu-profile.md`.
- **Single-GPU old arch:** `DRAGHAENGINE_PROFILE=multi-gpu` on one visible GPU
  yields a single-device plan and the normal single-device CUDA path serves it
  (sm80+; sm75/Turing is compile-only until the runtime arch gate above is lifted).
  A binary built without `--features multi-gpu` still accepts
  `DRAGHAENGINE_MULTI_GPU=auto` on a one-GPU host (logs a warning and uses the
  single-device path) instead of failing startup.

### AMD ROCm — TODO (not yet supported)

There is no ROCm/HIP backend today; `DRAGHAENGINE_PROFILE` does not change that.
Supporting AMD GPUs (e.g. MI300X / MI325X, gfx942/gfx950) would require:

1. **Device/Buffer abstraction:** a HIP backend alongside
   `src/device/cuda/{mod.rs,ffi.rs}` (`hipMalloc`, `hipStream`, device
   properties, HIP VMM equivalents of `cuMemCreate`/`cuMemMap` used by elastic
   KV growth/reclaim) plus `DRAGHAENGINE_ACCELERATOR=rocm` dispatch and arch
   predicates (`is_sm*`, `supports_native_fp8/fp4`, `supports_pdl`) replaced
   by an arch-neutral capability struct (gfx90a/gfx942/gfx950, wave64).
2. **Shims:** port `csrc/cuda_shims/{qwen_gemm_moe.cpp,qwen_attn_qsa.cu,qwen_gdn.cu,qwen_ops.cu,qwen_dflash2.cu,qwen_ep.cpp}`
   and headers to hipcc/HIP: replace inline PTX (`mma.sync`, `ldmatrix`,
   `cp.async`, `__shfl_*`, PDL) with HIP intrinsics/rocWMMA/Composable Kernel
   or arch-specific gfx assembly; wavefront 64 vs 32 assumptions in warp-level
   kernels (MoE, QSA, indexer, GDN, MTP); FP8 E4M3 tensor cores exist on
   gfx942+ (MI300) but NVFP4/FP4 E2M1 has no native equivalent (software
   decode only); `build_cuda_shims.sh` gains a hipcc path
   (`DRAGHAENGINE_CUDA_ARCHS` → `--offload-arch=gfx942,...`).
3. **Multi-GPU/EP:** `qwen_ep.cpp` dlopens NCCL → RCCL/HIP comm; `CudaComm`
   → RcclComm; topology probe uses libcuda `cuDeviceGet*` → HIP
   `hipGetDeviceCount`/`hipDeviceGetAttribute`; planner presets add AMD
   bandwidth/TFLOPS rows (MI300X ~5.3 TB/s HBM3) and interconnect links.
4. **Tiling/arch tables:** `src/perf/tiling.rs::for_sm_arch` and
   `src/deep_cluster/hardware.rs::compute_capability` need a gfx-arch source.
5. **Build, tests & validation:** Cargo feature `rocm`, HIP parity tests for
   QSA/MoE/GDN, quality gates, and docs update of the matrix above.

**1M / 28-session capacity note (`perf`, RTX PRO 6000 96 GiB):** full-HBM
FP4 KV + INT8 idx is **5.98 GiB per 1M-token session** (10.98 GiB for the
`fp8` rollback, 20.63 GiB for `bf16`). With ≈37–39.7 GiB GPU-resident weights
plus activations/state, roughly **8–9 full-1M sessions** fit HBM at once; 28
concurrent sessions each at 1M tokens require ≈167 GiB of FP4 KV and therefore
**cannot all be HBM-resident** on one 96 GiB card. Serving ~28 simultaneous
users needs the engine's admission/backpressure path plus the KV RAM/disk
offload path (owner: engine/KV-offload units; see their reports for measured
28-session behavior). `perf` auto-enables the worker host KV tier
(`DRAGHAENGINE_HOST_KV_MB=auto` when unset: LRU-K RAM budget derived from
available host RAM, default fraction 0.25 with 4 GiB reserve and 16 GiB cap,
plus a lazy disk tier default budget 16 GiB; `DRAGHAENGINE_HOST_KV_DISK=off`
disables disk; explicit `DRAGHAENGINE_HOST_KV_MB=0` disables the whole tier while
leaving GPU fast path untouched). G7e host RAM is 62 GiB (~64 GiB swap), so
cold KV spill is capacity-bounded too, and the engine-side eviction/restore
integration must be present to use it. Short/medium sessions consume proportionally
less KV; elastic growth + reclaim keep idle VRAM near weights alone. Do not
size 28 x 1M from the user's ~2 GB/user napkin — it is ~6 GiB/session for
FP4 KV at 1M.

**GPU validation (2026-12-16, AWS `g7e.2xlarge`, RTX PRO 6000 Blackwell 96 GiB):**

- **FP4 KV broad quality gate — PASS on quality.** On
  `scripts/quality_ab_broad.jsonl` (10,782 scored tokens, sequential
  single-server, `DRAGHAENGINE_PROFILE=perf`, MTP off) FP4+INT8 had mean NLL
  `1.410498` (PPL `4.0980`) vs FP8+INT8 `1.411217` (PPL `4.1009`),
  `ΔNLL = −0.000719`, PPL ratio `0.99928`. Tool-JSON validity `5/5 (100%)`
  in both; needles `3/4` in both with the only miss being content-correct
  output wrapped in Markdown bold (`**47291**` vs `**marigold-4827**` for
  FP8). Roll back with `DRAGHAENGINE_KV_CACHE_DTYPE=fp8` if your workload
  disagrees.
- **Long-context needles (FP4 + elastic KV, `perf`, MTP off):** 425K-token
  needle PASS (`432,159` prompt tokens, `20.4K tok/s` prefill; FP8 control
  `432,157` tokens, `19.1K tok/s`); 998K-token varied-filler needle PASS
  (`997,929` prompt tokens, `17.6K tok/s`; elastic pool grew
  `5,482 → 32,892 → 65,538` blocks, i.e. ~6.04 GiB FP4 KV committed on
  demand). A 996K-token needle over *identical-length repeated filler*
  failed mid-depth on **both** FP4 and FP8 (model/retriever artifact of the
  repeated-filler harness, not KV), see `reports/DRAGHAENGINE_VS_BASALT.md` §8.
- **QSA tiered KV on hardware (FP4, `disk`, hot 200 MiB, max-len 65,536):**
  headroom log `logical_blocks=4098 hot_blocks=2275 idx_hbm=22 MiB
  hot_kv_hbm=199 MiB total_hbm=222 MiB (3557 B/token vs 6120 full)`.
  Broad corpus twice gave mean NLL `1.410498` both passes (`ΔNLL 0.0`
  repeat-2), needles `3/4` (same bold-format miss), tool JSON `5/5 (100%)`;
  24K-token needle PASS (`needle_ok: true`, `KV4-FP4-0-24000`). Three GPU
  bugs found and fixed in this pass: (a) prefix-cache block fork under
  tiering did a raw Pool A DtoD copy at logical offsets (SIGSEGV / wrong
  data) — now clones through `QsaTieredKvRuntime::clone_logical_block`
  plus index-slice copies (`GPUCacheInterface::tiered_clone_blocks`);
  (b) `idx_k_slots` was a static identity array while kernels index by
  per-batch produced-group counter — now built per forward in
  `tiered_begin_forward` (`build_idx_k_slots` / `upload_idx_k_slots`);
  (c) tiered planner inherited the elastic pool's full concurrency-sized
  `logical_blocks` (e.g. 492K blocks for a 65K context, requiring 43 GiB
  cold budget) — `Worker::profile_device_blocks` now caps tiered
  `logical_blocks` to `ceil(max_model_len / block_size) + 1`. Guard:
  `tiered_kv_active()` blocks MTP/DFlash2 speculative verify and CUDA graph
  capture (auto-fallback to normal decode).

`perf` does **not** set `--gpu-memory-utilization` (a server CLI flag, not
an env knob): pair it with `0.35` for the measured §7 footprint or `0.9`
for maximum KV. `low-vram` requires the CUDA path
(`--load-format cuda`): elastic KV without a CUDA-planned pool fails
startup loudly by design — on CPU/dummy it will not start, which is the
honest outcome. `multi-gpu` on a binary built without `--features multi-gpu`
also fails loudly at startup.

## Lever pros / cons

| Lever (env, default) | Pros when on | Cons / risks | Evidence |
|---|---|---|---|
| Elastic KV growth (WS1) `DRAGHAENGINE_KV_ELASTIC_GROWTH=false` (`true` in all profiles) | Startup commits one 512 MiB chunk instead of the whole pool; idle VRAM ≈ weights only; logical capacity tracks `max_model_len` (admits exact capacity, not the 0.8× prealloc heuristic) — this is what makes 1M-token logical context affordable without committing 20+ GiB up front | Growth can fail mid-request when the physical budget (util ceiling) is exhausted; VMM chunk machinery is more fragile than one `cudaMalloc`; needs load_format=cuda + worker plan. `plan_elastic_kv_with_layout` now accounts for 2 MiB VMM granularity per SoA slice so `budget_blocks` never over-commits physical pages | Planner unit-tested (CPU, incl. granularity caps); **[MEASURED]** on RTX PRO 6000 96 GiB: FP4 1M-context needle grew `5,482 → 32,892 → 65,538` blocks on demand and passed; FP8 vs FP4 425K prefill within noise |
| Host KV offload tier `DRAGHAENGINE_HOST_KV_MB` (raw env; `auto` under `perf` when unset, off otherwise; explicit `0`/`off` disables; optional `DRAGHAENGINE_KV_PRESSURE_ADAPTIVE=1`) | Secondary LRU-K host RAM cache (auto budget from available RAM: fraction 0.25, 4 GiB reserve, 16 GiB cap) plus optional disk tier (`DRAGHAENGINE_HOST_KV_DISK`, lazy dir, default budget 16 GiB) holding evicted/spilled cold KV blocks. GPU fast path (CUDA graphs/MTP-2/no host syncs) is untouched while working set fits HBM | Only useful when engine evicts inactive/cold blocks or prefix-cache restore is integrated (engine2 follow-up); host RAM/disk are bounded; disk errors/drops fall back to cache miss, never corrupt model step | Worker host_kv/kv_pressure unit-tested; profile auto-default verified by worker tests; end-to-end 28-session stress **pending @bench**; rollback `DRAGHAENGINE_HOST_KV_MB=0` or `DRAGHAENGINE_HOST_KV_DISK=off` |
| Elastic KV idle reclaim `DRAGHAENGINE_KV_ELASTIC_RECLAIM=false` (`true` in all profiles) | After 4 consecutive idle steps with empty running/waiting queues and no deferred ZOS step, unmaps VMM handles that do not overlap live blocks `[0, max_in_use + 1)` down to `initial_blocks`; VA reservation stays intact for re-grow | cudaMemcpy/map/unmap latency on next burst; reclaimed pages must be re-mapped; only active while `KV_ELASTIC_GROWTH=1`; disabled automatically when tiered KV is active | Pure live-range + overlap logic unit-tested (CPU); runs alongside elastic growth in GPU gates; rollback `DRAGHAENGINE_KV_ELASTIC_RECLAIM=0` |
| QSA index-resident tiered KV `DRAGHAENGINE_QSA_TIERED_KV=off` (`auto` in `low-vram`; off in `perf`/`multi-gpu`) | Keeps 100% of `idx_k_cache` in HBM and caps K/V HBM to `DRAGHAENGINE_QSA_HOT_KV_MB` (default 768 MiB), spilling cold K/V blocks to host RAM (`ram`) or disk (`disk`, backed by `DiskKvSpillStore`, default budget 16 GiB) and promoting on demand when the indexer selects a cold block. With FP4 KV + INT8 idx at 1M tokens: ~1.13 KiB/token total HBM (~1.1 GiB) vs 5.98 GiB full FP4 / 10.98 GiB FP8 / 20.6 GiB BF16 | Not free: host round-trip syncs per layer + D2H of `token_indices` per layer/step lower decode tok/s; CUDA graphs are auto-disabled while active; speculative verify (MTP/DFlash2) auto-falls back to normal decode while active; cold store must hold full K/V payload (RAM/disk planner fails loudly if too small); tiered mode caps logical capacity to one `max_model_len` context (no extra concurrency beyond it) | Planner/disk/LRU/translation unit-tested (CPU); **[MEASURED]** on RTX PRO 6000 96 GiB (`disk`, hot 200 MiB, max-len 65,536, 222 MiB total HBM): broad corpus bit-identical NLL to full-HBM FP4 (`1.410498`, repeat ΔNLL 0.0), tools `5/5`, 24K needle PASS; decode-speed cost **measured** by `perf_gate.py` (perf + tiered `disk`, hot 128 MiB, max-len 32,768): decode `−8.8%` (150.5 vs 164.9 tok/s), prefill 4k `−84.9%` (2,607 vs 17,288 tok/s), prefill 16k `−92.1%` (1,560 vs 19,805 tok/s), 16K TTFT `~10.2 s` vs `~0.75 s`; rollback `DRAGHAENGINE_QSA_TIERED_KV=off` |
| DeepSeek-V4.1-Flash §2.4.4 FP4 main KV `DRAGHAENGINE_KV_CACHE_DTYPE=fp4` (enabled in all profiles) | Exact `E2M1 + E4M3/16` format (no global scale, post-RoPE): 6,120 B/token with INT8 idx (`5.98 GiB / 1M`), 1.84× smaller than FP8, 3.45× smaller than BF16 | Lossy without QAT; synthetic FP4 error higher than FP8 | Kernels + wiring present; **[MEASURED PASS]** on RTX PRO 6000 96 GiB broad corpus `ΔNLL −0.000719` (`PPL ×0.99928`) vs FP8, tool JSON `5/5`, needles `3/4` in both arms (single formatting-only miss in both), 425K and 998K varied needles PASS; rollback `DRAGHAENGINE_KV_CACHE_DTYPE=fp8` |
| QSA exact 1-pass select + async INT8 score K `DRAGHAENGINE_QSA_SELECT_1PASS=1`, `DRAGHAENGINE_QSA_SCORE_ASYNC_K=1` (implied `1` by `perf`; exported to native `getenv`) | Single-pass streaming top-k preserves exact top-k/tie order and removes the second DRAM score read; `cp.async` INT8 K staging overlaps tensor-core score compute | Native C++ flags require rebuilt SM120a shims; legacy `perf_gate.py` for this pair was still pending at promotion time (re-verify on rebuilt profile-level tree) | **[MEASURED]** ABBA W4 cold TTFT **−4.04%** (adjacent pairs −4.06%/−3.90%), no regressions >3%, broad corpus **ΔNLL 0.0** over 10,782 tokens, 425K needle pass both arms, 39/39 CUDA math tests. Rollback `DRAGHAENGINE_QSA_SELECT_1PASS=0 DRAGHAENGINE_QSA_SCORE_ASYNC_K=0` |
| Guarded FP8 MoE prefill BM64 `DRAGHAENGINE_MOE_FP8_PREFILL_BM64=1` (implied `1` by `perf`; native `getenv`, literal `1` only) | Selects BM64 on bulk resident FP8 MoE prefill where auto would use a smaller tile; short-prefill also improves | Native getenv flag; guarded dispatch keeps small-batch decode/verify path unchanged | **[MEASURED]** ABBA W4 cold TTFT **−3.58%** (adjacent −3.46%/−3.72%), ~8K/16K prefill **+4.04%/+3.88%**, no short-prefill/decode metric regressed >3% (largest adverse +0.76% TPOT), broad corpus ΔNLL 0.0, legacy `perf_gate.py` passed. Rollback `DRAGHAENGINE_MOE_FP8_PREFILL_BM64=0` |
| HC/shared NVFP4 (WS2) `DRAGHAENGINE_HC_SHARED_NVFP4=false` | Halves HBM traffic for HC-mix + shared expert | **FAILED broad G4 quality gate (2026-12-14):** `ΔNLL +0.027763` (`PPL ×1.0282`), needle `3/4 (75%)`, tool JSON `4/5 (80%)` on 10,782 scored tokens (`scripts/quality_ab_broad.jsonl`). Keep **OFF** | **[MEASURED FAIL]** Broad G4 A/B (`scripts/run_master_g4_gates.py`) |
| Dense NVFP4 (opt-in lever, off in `perf`) `DRAGHAENGINE_DENSE_NVFP4=false` | Measured +10% decode (226→249 tok/s), peak VRAM 91→33.4 GiB with the §7 config; **no visible quality degradation** in the extended §7 suite (queuing theory, ODE, logic puzzle, code, long-context needle, JSON extraction, agentic planning) | Still lossy vs BF16/FP8 in principle; prefill TC path is custom (cuBLASLt FP4 probe returned NOT_SUPPORTED) | **[MEASURED]** `reports/DRAGHAENGINE_VS_BASALT.md` §7 |
| Prefill tile override (WS3) `DRAGHAENGINE_PREFILL_MOE_TILE=auto`, `…_ATTN_TILE=auto` | Tuning headroom for prefill-bound shapes without recompiling; MoE 64/128 selectable | MoE 256 clamps to 128 (SMEM ceilings, `kBM≤128`); attn-tile 128 currently clamps to the hardcoded Br=64 kernel (no-op until warp-row generalisation); C++ `getenv`, profile only exports `auto`/`false` | Wiring tested; perf effect **UNVERIFIED** — keep default |
| TC overlap (WS3) `DRAGHAENGINE_PREFILL_TC_OVERLAP=false` | Ungathered FC1 NVFP4 quant runs on a side stream concurrently with routing — hides quant latency under large prefills | Extra stream/event complexity; benefit only where quant is exposed (large-prefill shapes) | **UNVERIFIED** perf |
| Multi-GPU distributed executor (WS4) `DRAGHAENGINE_MULTI_GPU=off` | Probe→plan→execute: prints a concrete PP/TP/EP mesh + residency verdict and wires feasible `dp == 1` plans into `DistributedQwen4Backend` (`src/device/multi_gpu_executor.rs`: layer-range PP sharding, disjoint EP expert loading + `all_reduce(Sum)`, and `CudaNcclCollective` adapter under `--features cuda,multi-gpu`) | Multi-GPU hardware tok/s remains **UNMEASURED** until run on a ≥2-GPU host; `dp > 1` plans still fail loudly at startup. Needs `--features multi-gpu` + CUDA fleet probe for auto-detection | PP=2, EP=2, and PP=2×EP=2 bit-exact parity tests pass against single-device Qwen4; multi-GPU hardware throughput **UNMEASURED** |
| Low-VRAM auto clamp (WS5) `DRAGHAENGINE_LOW_VRAM_PROFILE=off` (`advisory` = log only) | `auto`: caps resident experts to the planner fraction and clamps context to a sane step instead of hard-failing startup; `DoesNotFit` still fails loudly; min viable context 4096 | Capability loss is real (shorter context / spilled experts ⇒ slower decode); planner verdict depends on measured free VRAM at load | Planner unit-tested (CPU); end-to-end GPU fit **UNVERIFIED** |
| Sprint 35.0 quality A/B gate `scripts/quality_ab.py` (report-only default) | Teacher-forced `prompt_logprobs` delta vs a named baseline on a fixed corpus, plus needle/tool-JSON checks — the promotion gate for HC/shared NVFP4 and the Sprint 35.1–35.4 format changes | Fixed small short corpus; scoring materializes full-vocab logits per prompt row (≈0.95 MiB/token), so keep prompts short; teacher-forced scores do not measure generation drift, and nothing here validates 425K/1M quality | Harness `--list-cases` validates the suite; example-server `prompt_logprobs` tests cover the contract; see Quality notes |

## Where the VRAM goes (96 GiB RTX PRO 6000, Colab bench shape)

| Consumer | Size | Notes |
|---|---|---|
| Weights, NVFP4 resident (dense NVFP4 + NVFP4 MoE) | **≈19.7 GiB** (§7) | FP8-dense config was ~40 GiB (§2) — the single biggest saving |
| PLE n-gram table | **0 GiB on GPU** | 19.1 GiB FP8 host-RAM table (`DRAGHAENGINE_PLE_STORAGE_TIER=ram`, default) or **10.73 GiB** with `DRAGHAENGINE_PLE_DTYPE=nf4` on a converted pack (`scripts/convert_ple_nf4.py`, −8.35 GiB RAM); `PLE_STORAGE_TIER=gpu` moves it into VRAM |
| KV pool (elastic, all profiles) | 512 MiB initial chunk, grows on demand to the util ceiling, reclaims idle tail after 4 idle steps | Idle footprint ≈ weights only; override `KV_ELASTIC_GROWTH=0` for pre-allocated (util-dependent: ~9.6 GiB at util 0.35 with NVFP4 weights, 38,953 MiB at util 0.94 with FP4 KV) |
| KV pool (tiered, `QSA_TIERED_KV=auto` in `low-vram`; opt-in elsewhere) | ~1.1 GiB HBM at 1M tokens (360 MiB INT8 idx + ≤768 MiB hot K/V) + ~5.6 GiB cold K/V in RAM/disk (FP4) | Kept off in `perf`/`multi-gpu` because decode tok/s drops (per-layer host syncs, CUDA graph/spec decode bypass); full-HBM Pool A at 1,048,576 populated tokens is 20.625 GiB BF16 / 10.98 GiB FP8 / 5.98 GiB FP4 |
| Recurrent state reserve | ~61.6 MB × `max_num_seqs` | e.g. ≈1 GiB at 16 seqs |
| Activations / headroom | remainder of util budget | Prefill activation peak is token-proportional |

Measured peaks: **33,439 MiB** (§7 NVFP4 config) vs 91,015 MiB (§2
FP8/0.94/PLE-on-GPU) vs Basalt 26,745 MiB on the same card.

### Context and cache comparisons

The Colab comparison used a 32k maximum and measured prefill through 16k. It does not establish that Basalt or Strata cannot serve 1M tokens. Compare the same checkpoint, tokenized length, precision, concurrency, and both idle and peak GPU/host memory before attributing a difference to context support.

| Decision | Benefit | Cost / rollback |
|---|---|---|
| Keep separate KV for all ten Qwen QSA layers | Preserves the checkpoint's distinct layer projections | More storage than trained cross-layer reuse. Do not alias caches to meet a byte target. |
| Test `DRAGHAENGINE_KV_CACHE_DTYPE=fp4` separately from elastic growth | 5,760 B/token of packed K/V plus 640 B/token of BF16 grouped index keys, versus 21,120 B/token total in BF16 | Lossy; compare held-out log probabilities and retrieval at multiple depths before promotion. Restart with `bf16` to roll back; rebuild caches when switching formats. |
| `DRAGHAENGINE_KV_CACHE_DTYPE=fp8` (**built-in default**; profiles now imply `fp4`) | 11,520 B/token on the production D=256 geometry, with inline per-token-head F32 scales; dense/sparse/paged/split readers are wired; automatically falls back to `bf16` on non-production `head_dim ∉ {64, 128, 256}` | **Promoted to default (2026-12-14):** passed broad G4 gate (43 cases / 10,782 scored tokens, `ΔNLL -0.000868`, `PPL ×0.9991`, needle 4/4, tool JSON 5/5) + 425K/1M needles 2/2. Set `DRAGHAENGINE_KV_CACHE_DTYPE=bf16` and restart to roll back. |
| `DRAGHAENGINE_INDEX_KEY_DTYPE=int8` (**default**) | 36 B/token of grouped index keys (144 B/row: 128 INT8 codes + inline F32 scale) vs 64 B/token BF16; halved index-scan traffic at long context | **Promoted to default (2026-12-14):** passed broad G4 gate (`ΔNLL 0.000000`, `PPL ×1.0000`, needle 4/4, tool JSON 5/5), real-trace recall@512 `0.9961`, 425K/1M needles 2/2. Set `DRAGHAENGINE_INDEX_KEY_DTYPE=bf16` and restart to roll back. |
| `DRAGHAENGINE_PLE_DTYPE=nf4` (**default**) | Interleaved 72 B/row NF4-block32 + per-channel RMS scaling (`scripts/convert_ple_nf4.py`); cuts host RAM by **8.35 GiB** (`19.07 -> 10.73 GiB`), cuts startup **21%** (`16.53s -> 13.04s`), and cuts PLE H2D DMA by 43.7% across `ram`/`disk`/`gpu` tiers | **Promoted to default (2026-12-14):** passed broad G4 gate (`ΔNLL -0.002540`, `PPL ×0.9975`, needle 4/4, tool JSON 5/5; combined `kv=fp8 + idx=int8 + ple=nf4` `ΔNLL -0.000613`). Unconverted checkpoints fall back to FP8 automatically; set `DRAGHAENGINE_PLE_DTYPE=fp8` to roll back. |
| `DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING=1` & `DRAGHAENGINE_MIXED_PREFILL_DECODE=1` (**defaults**) | Overlaps scheduler CPU work with GPU decode and piggybacks running decode rows onto chunked prefill steps; raises G4 synthetic throughput to **272.9 tok/s `c=1` / 459.3 `c=4` / 557.9 `c=8`** and real 77-req agentic suite to **158.25 s (`208.23 agg tok/s`)** | **Promoted to defaults (2026-12-14):** G4 bit-exact match verified (`zos` 223/223 chars, `mixed_prefill_decode` exact match) + 77/77 real coding-session requests OK. Set `=0` to roll back. |
| Enable elastic growth for fit, not compression | A partial final chunk can use the remaining block budget. Unused capacity needs no payload backing. | Growth can stall or fail; switch `DRAGHAENGINE_KV_ELASTIC_GROWTH=0` and restart with a fitting fixed pool. No reduction in bytes per populated token. |

### DeepSeek-V4.1-Flash (`arXiv:2609.19969`) 890 B/token vs Qwen4-35B-A3B

DeepSeek-V4.1-Flash reaches **890 B/token** of global HBM KV through four multiplicative factors:

1. **MLA compressed latent** (512 + 64 dims instead of separate K/V heads) — pre-trained.
2. **CSA2 sequence compression** (`m=2` tokens merged per entry across 18 encoder layers) — pre-trained.
3. **CSA2 cross-layer KV sharing** (`Full`/`Reindex`/`Reuse` via `layer_kv_map`, 40 layers → 2.5 effective KV layers) — pre-trained.
4. **FP4 main KV (§2.4.4)**: `E2M1` + one `E4M3` scale per 16 channels (`0.5625 B/elem`), post-RoPE — transferable at inference time.

SWA Bounded Replay (§3.2.2) only addresses persistent SSD sliding-window state; Qwen4 instead has 30 GDN linear-attention recurrent layers whose Pool B state is fixed (~61.6 MiB/seq) independent of context length.

Qwen4-35B-A3B has **10 independently trained QSA layers** (`10 × 2 heads × 256 dim × K,V = 10,240` KV scalars/token + `320` compressed indexer scalars/token). Aliasing layers without retraining corrupts attention, and even 1 bit/scalar across 10 independent layers is `1,280 B/token` before scale metadata. The transferable lossless path to ~1,000 B/token HBM is therefore:

| Configuration | Main K/V B/tok | Indexer K B/tok | Total KV B/tok | HBM for 1M tokens |
|---|---:|---:|---:|---:|
| BF16 KV + BF16 idx (legacy) | 20,480 | 640 | **21,120 B** | **20.63 GiB** |
| `KV_CACHE_DTYPE=fp8` + `INDEX_KEY_DTYPE=int8` (default) | 10,880 | 360 | **11,240 B** | **10.98 GiB** |
| `KV_CACHE_DTYPE=fp4` + `INDEX_KEY_DTYPE=int8` (`E2M1+E4M3/16`, enabled in all profiles; GPU-validated) | 5,760 | 360 | **6,120 B** | **5.98 GiB** |
| **QSA tiered HBM (FP4 KV + INT8 idx, 768 MiB hot K/V budget)** | hot slab only | **360** (full HBM) | **~1,127 B/token HBM** | **~1.10 GiB HBM** (+ cold 5.6 GiB RAM/disk) |

The tiered plan (`plan_qsa_tiered_kv`) maps only the first `hot_blocks` rows of each layer's K/V region plus all logical `idx_k_cache` rows through VMM, so `effective_hbm_bytes_per_token` is directly bounded by `DRAGHAENGINE_QSA_HOT_KV_MB`. Cold K/V is stored losslessly in host RAM or on disk (`DiskKvSpillStore`); attention math is unchanged once selected blocks are promoted. It is slower than full-HBM KV (host syncs/promotions), so it is kept **off in `perf`/`multi-gpu`** to protect decode speed and enabled as `auto` only in `low-vram`, where fitting long context into limited HBM matters more than decode speed; override `DRAGHAENGINE_QSA_TIERED_KV=off` to disable it there too.

### Decision summary: which flags to keep

| Decision | Benefit | Cost / risk | Rollback |
|---|---|---|---|
| `perf`: unmodified FP8+BF16 weights, FP4 KV, INT8 idx, elastic KV + reclaim, QSA tiered KV `off`, 1M native context, native shim speed flags `QSA_SELECT_1PASS=1`+`QSA_SCORE_ASYNC_K=1`+`MOE_FP8_PREFILL_BM64=1` | Highest quality weights (no online weight quant); full-HBM FP4 KV is 5.98 GiB at 1M; tiered KV stays off so decode speed is preserved; promoted QSA/BM64 flags cut W4 TTFT ~4%/~3.6% with ΔNLL 0.0 | FP4 KV is slightly lossy in principle; 998K needle passed only with varied filler (identical repeated filler fails in FP8 too); 28x1M does not fit HBM (see capacity note) | `DRAGHAENGINE_QSA_SELECT_1PASS=0`, `DRAGHAENGINE_QSA_SCORE_ASYNC_K=0`, `DRAGHAENGINE_MOE_FP8_PREFILL_BM64=0`, `DRAGHAENGINE_HOST_KV_MB=0`, `DRAGHAENGINE_HOST_KV_DISK=off`, `DRAGHAENGINE_KV_CACHE_DTYPE=fp8`, `DRAGHAENGINE_KV_ELASTIC_GROWTH=0`, `DRAGHAENGINE_KV_ELASTIC_RECLAIM=0`, or profile unset |
| `low-vram`: NVFP4 dense/MoE, NF4 PLE, FP4 KV, elastic KV + reclaim, RAM/disk offload, context clamp, QSA tiered KV `auto` | Fits small cards; tiered KV auto engages above the 768 MiB hot budget, shrinking 1M KV to ~1.1 GiB HBM (+ ~5.6 GiB cold RAM/disk) when fit beats speed | Slower; lossy weights; tiered KV **measured** at `−8.8%` decode and `−85…−92%` prefill when active (max-len 32,768, hot 128 MiB), disables CUDA graphs/spec decode | `DRAGHAENGINE_QSA_TIERED_KV=off`, `DRAGHAENGINE_KV_CACHE_DTYPE=fp8`, `DRAGHAENGINE_KV_ELASTIC_GROWTH=0`, `DRAGHAENGINE_KV_ELASTIC_RECLAIM=0`, or profile unset |
| `multi-gpu`: full `perf` stack (incl. `MTP_SPEC_STEPS=2`, `MOE_FP8_PREFILL_BM64=1`, `QSA_SELECT_1PASS=1`, `QSA_SCORE_ASYNC_K=1`) + `MULTI_GPU=auto` + FP4 KV + elastic KV + QSA tiered KV `off` + `LOW_VRAM_PROFILE=advisory` | Preserves `perf` quality/throughput per rank and on single-GPU old archs; fits 2×16 GiB fleets | Elastic KV can add growth stalls; hardware throughput unmeasured; `dp>1` unsupported; arch-gated knobs follow the Architecture support matrix | `DRAGHAENGINE_KV_ELASTIC_GROWTH=0`, `DRAGHAENGINE_KV_CACHE_DTYPE=fp8`, `DRAGHAENGINE_MULTI_GPU=off` |
| Keep `HC_SHARED_NVFP4=false` | Avoids measured quality regression | Slightly slower HC/shared kernels | Already off in all profiles |
| WS3 prefill knobs (`PREFILL_MOE_TILE`, `PREFILL_ATTN_TILE`, `PREFILL_TC_OVERLAP`) | Potential prefill gains without recompiling | Unverified perf; `ATTN_TILE=128` currently clamps to 64; `MOE_TILE=256` clamps to 128 | Leave `auto`/`false` |
| `quality_ab.py` / `perf_gate.py` ablation config (`scripts/perf_gate_ablation.json`) | One command validates every profile/lever against 3% perf threshold | Requires GPU host and ~sum of case runtimes | Skip cases or set `threshold_pct` |

## Quality notes

- **Dense NVFP4: verified.** No visible degradation vs the FP8-dense
  baseline across the §7 extended suite (correctness spot-checks at
  temp 0, thinking off). That §7 evidence is qualitative; the Sprint 35.0
  harness below is the quantitative bar for new quality gates.
- **HC/shared NVFP4: FAILED broad G4 quality gate — keep OFF.** On
  `scripts/quality_ab_broad.jsonl` (43 cases / 10,782 scored tokens, zero
  repeat noise), `DRAGHAENGINE_HC_SHARED_NVFP4=1` degraded teacher-forced NLL by
  `+0.027763` (`PPL ×1.0282`) and dropped needle accuracy to `3/4 (75%)` and
  tool JSON validity to `4/5 (80%)`. Excluded from every profile.
- MoE NVFP4 conversion is lossy relative to the FP8 checkpoint; validate
  generation quality separately from PLE/storage equivalence
  (`docs/BENCHMARKS_AND_ARCHITECTURE.md`).
- **Sprint 35.0 harness (`scripts/quality_ab.py`): added.** Teacher-forced
  `prompt_logprobs` A/B on a fixed short corpus, plus needle and tool-JSON
  checks (next section). It replaces "qualitative only" as the promotion
  bar for HC/shared NVFP4 and Sprint 35.1–35.4, but its default corpus is
  small/short and says nothing about 425K/1M quality.

## Wave 2 `NVIDIA/Model-Optimizer` Opt-In Levers (`MTP2_AND_MODELOPT_REPORT.md`)

All Wave 2 knobs default **OFF / unchanged** so `DRAGHAENGINE_PROFILE=perf` stays 100% unmodified-checkpoint fair vs `vLLM 0.35.0`. Hardware-verified on AWS `g7e.2xlarge` (`RTX PRO 6000 Blackwell`, `sm_120a`, `39/39` `qwen4_cuda_math` tests PASS):

| Lever (env, default) | Category | Verified Hardware Result | Notes / Rollback |
|---|---|---|---|
| `DRAGHAENGINE_SSM_DTYPE=fp8` (default `fp32`; `bf16` in `perf`) | A1 (Unmodified) | **`ΔNLL +0.000000`**, `1/1` needle, `2/2` tool, **Pool B VRAM `-47.5%`** (`2,430 → 1,275 MiB` for 77 slots), 9/9 CUDA graph buckets | Dynamic per-`[K,64]` tile E4M3 GDN state; rollback `bf16` |
| `DRAGHAENGINE_KV_FP4_ROTATE=1` (default `false`) | A2 (Unmodified) | **`ΔNLL -0.009492` (`-0.95%` PPL)** at `0 B` extra VRAM & `0` speed loss (`W-prefix 512`: `C=4 576.4 tok/s`, `+4.9%` vs vLLM) | Register-only 16-pt Walsh-Hadamard RHT on post-RoPE Q & K (`V` untouched); rollback `=0` |
| `DRAGHAENGINE_KV_CACHE_DTYPE=fp8k_fp4v` (default `fp8`; `fp4` in profiles) | A3 (Unmodified) | **`ΔNLL -0.002016`**, `1/1` needle, `2/2` tool (`152,768 B/block` vs `107,712 B` FP4; `8.28 GiB / 1M`) | Intermediate FP8-K / FP4-V safety tier; rollback `fp4` or `fp8` |
| `DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH=1e-4` (default `0.0`; **kept OFF in `perf`**) | A4 (Unmodified) | Older screen: `ΔNLL +0.000000`, `1/1` needle, `2/2` tool, `-15.0%` uncached 8K `C=16` prefill TTFT (`777.9` vs `912.1 ms`); **fresh G7e W4 screen +1.0% TTFT**, conflicting evidence | `FlashSkipSoftmax` online block-skipping; do not promote until a fresh profile-level A/B resolves the conflict; rollback `=0.0` |
| Sparse GPU penalties (`qwen_apply_penalties_sparse`) | A5 (Automatic) | Live HTTP PASS (`pres=1.5, freq=1.0, rep=1.4` broke 24× repetition loop cleanly) | `O(total_unique)` GPU kernel; avoids vLLM's 4.8× `C=32` penalty cliff |
| `DRAGHAENGINE_SHARED_EXPERT_NVFP4=1` (default `false`) & `DRAGHAENGINE_GDN_AB_BF16=1` (default `true`) | B1 (Opt-in NVFP4) | Decouples shared expert from HC mixers (HC stays BF16/FP8) and keeps `in_proj_a`/`in_proj_b` BF16 under dense quant (`22.5 GiB` MoE / `20.0 GiB` Dense+MoE vs `43.1 GiB`) | Matches ModelOpt Qwen3.5/3.6/3.8 hybrid skip-lists |
| `DRAGHAENGINE_NVFP4_QUANT_MODE=rtn\|4o6\|mse_sweep` (**default `rtn`**) | B2 (Opt-in NVFP4) | Data-free `rtn` (`+0.0083 ΔNLL`, `2/2` tool) beats uncalibrated `4o6` (`+0.0208 ΔNLL`) due to near-zero E2M1 dead-zone / massive-activation `yMSE` inversion | Keep `rtn` for data-free load-time conversion; use `4o6`/`mse_sweep` with AWQ-calibrated ModelOpt offline exports (`scripts/export_modelopt_qwen4_nvfp4.py`) |
| Native ModelOpt Unified HF Loader (`hf_quant_config.json`) | B3 (Automatic) | Auto-detects `quant_method == "modelopt"` (`NVFP4`/`FP8`/`MIXED_PRECISION`), broadcasts scalar `weight_scale_2 → row_gs[N]` | Zero load-time quantization overhead on official ModelOpt exports |
| `DRAGHAENGINE_DFLASH2_FP8=1` (default `false`) | C1 (Lossless) | Calibration-free FP8 rowwise 5-layer DFlash 2 backbone (keeps `conv`, `candidate_selector`, `lm_head` BF16) | Unit-verified; rollback `=0` |
| `DRAGHAENGINE_MTP_ADAPTIVE_K=1` (default `false`) | C3 (Lossless) | **`ΔNLL +0.000000`**, `W-chat C=4` **`584.7 tok/s`** (`+25.4%` vs vLLM) | EMA acceptance adapts `K_eff ∈ 0..=K_max` across existing `MTP_GRAPH_BUCKETS` |
| `DRAGHAENGINE_DRAFT_VOCAB_PATH=<d2t.bin>` (default unset) | C4 (Lossless) | **`ΔNLL +0.000000`**, `1/1` needle, `2/2` tool; **`W-chat` `+19.9% to +31.1%`** vs vLLM (`3,385.3 tok/s`, `30.2 Wh/1M` at `C=64`); `W-prefix C=1` **`250.6 tok/s`** (`+12.5%`) | Generate `d2t.bin` with `scripts/calibrate_draft_vocab.py`; 100% lossless via full-vocab target verification |

Offline ModelOpt helper scripts: `scripts/calibrate_draft_vocab.py` (`C4`), `scripts/export_modelopt_qwen4_nvfp4.py` (`B4`), and `scripts/export_modelopt_mtp_boost.py` (`C1`/`C2`/`C5`).

## Recommendations

- **Pick `perf`** on ≥64 GiB cards for serving with **unmodified FP8+BF16
  checkpoint weights**, native `MTP-2` (`DRAGHAENGINE_MTP_SPEC_STEPS=2`), BF16 SSM state, FP4 KV, INT8 indexer, zero-overhead
  mixed prefill-decode, elastic KV + reclaim, and the A/B-promoted native shim
  flags `DRAGHAENGINE_QSA_SELECT_1PASS=1`, `DRAGHAENGINE_QSA_SCORE_ASYNC_K=1`,
  `DRAGHAENGINE_MOE_FP8_PREFILL_BM64=1` (exported to C++ `getenv` at capture;
  roll each back with explicit `=0`). QSA tiered KV stays `off`
  in profiles to protect decode speed; override `DRAGHAENGINE_KV_CACHE_DTYPE=fp8`
  for the prior FP8-KV behavior. For 28 simultaneous 1M-token sessions use the
  engine admission + KV offload path — full-HBM FP4 KV alone is 5.98 GiB per
  session, so all 28 cannot be HBM-resident on a 96 GiB card. On RTX PRO 6000 Blackwell (96 GiB),
  `perf` sweeps `vLLM 0.35.0` (`MTP-2`) **11/11** on `arXiv:2612.17856`
  paper-parity aggregate throughput and energy (`250.3 tok/s` `W-fixed C=1`,
  `3,224.1 tok/s` `W-chat C=64`, `43.6–46.1 GiB` VRAM) and beats `vLLM MTP-2`
  on the 77-request coding agentic suite (`205.59 agg tok/s`, `342.3 ms` warm
  TTFT at 425K, `100%` valid tool JSON, `49.6 GiB` VRAM); see
  `reports/unbiased_vllm_parity/MTP2_AND_MODELOPT_REPORT.md` (and prior `no-MTP`
  baseline in `reports/unbiased_vllm_parity/G4_UNBIASED_PARITY_AND_AGENTIC_REPORT.md`).
  For raw non-chat completion prefix-reuse workloads (`W-prefix`), also set
  `DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS=512`. For additional lossless speed on
  chat/agentic workloads, opt into `DRAGHAENGINE_DRAFT_VOCAB_PATH=d2t_32k.bin`
  (`+20–31%` on `W-chat`) and/or `DRAGHAENGINE_KV_FP4_ROTATE=1` (`-0.95%` PPL at 0 B VRAM).
  Opt into `DRAGHAENGINE_DENSE_NVFP4=1 DRAGHAENGINE_MOE_WEIGHT_DTYPE=nvfp4` only when
  lower VRAM outweighs strict unmodified-weight parity.
- **Pick `low-vram`** when the resident set doesn't fit: you are trading
  context length and speed for "starts and serves". QSA tiered KV is `auto`
  here, so long-context runs spill cold K/V to RAM/disk (still off for
  contexts that fit the 768 MiB hot budget). Measured cost while tiering is
  active (perf_gate 2026-12-16, hot 128 MiB, max-len 32,768): `−8.8%` decode,
  prefill 4k `−84.9%`, prefill 16k `−92.1%`, 16K TTFT `~10.2 s` vs `~0.75 s`;
  when active it is a fit mechanism, not a speed path. Verify the printed
  planner verdict (`fits-with-spill` + recommended context) matches your intent
  before trusting the clamp; set `DRAGHAENGINE_QSA_TIERED_KV=off` (or raise
  `DRAGHAENGINE_QSA_HOT_KV_MB`) to keep full-HBM speed.
- **Pick `multi-gpu`** on ≥2 GPUs: it inherits the full `perf` quality/speed
  stack plus `MULTI_GPU=auto` and elastic KV (`KV_ELASTIC_GROWTH=true`) for
  small multi-GPU fleets. `DistributedQwen4Backend` wires feasible `dp == 1`
  PP/EP plans (PP=2, EP=2, PP×EP=2 parity tests pass bit-exact vs single-device
  Qwen4); hardware multi-GPU tok/s is still **UNMEASURED**. On large-VRAM
  fleets override `DRAGHAENGINE_KV_ELASTIC_GROWTH=0` for pre-allocated KV
  predictability.
- **Never** enable `DRAGHAENGINE_HC_SHARED_NVFP4` from a profile; if you
  ablate it, gate on `scripts/quality_ab.py` perplexity first, tok/s second.

## Verifying a lever has no regression: `scripts/perf_gate.py`

Stdlib-only ablation harness. Config lists cases (env sets; first or
`baseline`-named case is the reference), a server command template
(`{port}` substituted; built binary preferred), and thresholds
(default 3%). It starts/stops the server per case, waits on `/health`,
runs `scripts/bench_vs_strata.py`, and prints per-knob deltas for decode
tok/s, prefill 4k/16k, TTFT and peak VRAM; exit 1 on regression beyond
threshold or case error. For `perf` cases the threshold applies only to speed metrics. On the Colab box:

```bash
python3 scripts/perf_gate.py --config gate.json            # exit 0 = all PASS
python3 scripts/perf_gate.py --config gate.json --threshold-pct 5 --out gate-report.json
```

A ready-to-run ablation config is provided at
`scripts/perf_gate_ablation.json`: `baseline` → `legacy-perf` (explicit FP8 KV + pre-allocated + tiered off) → `profile-perf` →
`profile-perf-elastic` → `fp4-kv` → `qsa-tiered-kv` → `profile-low-vram` →
`profile-multi-gpu` (multi-GPU host only) → `ws3-prefill-knobs`. Use
`--cases` to limit to cases that fit the current host. Keep `HC_SHARED_NVFP4`
out unless a new quality gate passes (it failed the broad G4 gate).

## Quality gate: `scripts/quality_ab.py` (Sprint 35.0)

Stdlib-only HTTP client (no GPU, no model loading, and — unlike
`perf_gate.py` above — it does not start/stop servers: both endpoints must
already be running). It scores the *same fixed corpus* on a named baseline
and candidate and reports paired deltas. Default suite
`scripts/quality_ab_cases.jsonl`: 8 text, 1 needle, 2 tool cases
(`--cases` overrides). Text cases are teacher-forced: each prompt token is
scored given its predecessors via `POST /v1/completions` with
`{"prompt": ..., "prompt_logprobs": true, "max_tokens": 1, "stream": false}`;
the one generated token is ignored. Needle/tool cases are separate temp-0
chat checks (exact-match answer; tool name + valid-JSON object + argument
shape). Token-weighted perplexity is pooled over text cases
(`exp(total_NLL / total_scored_tokens)`), not a mean of per-case values.

```bash
python3 scripts/quality_ab.py --list-cases   # validate suite, no HTTP
python3 scripts/quality_ab.py \
  --baseline-name bf16   --baseline-url http://127.0.0.1:8000 --baseline-model <served-model> \
  --candidate-name fp8kv --candidate-url http://127.0.0.1:8001 --candidate-model <served-model> \
  --max-delta-nll 0.01 --min-needle-rate 1.0 --min-tool-json-rate 1.0 \
  --out quality_ab_report.json
python3 scripts/quality_ab.py --baseline-url http://127.0.0.1:8000 --baseline-repeats 1  # noise floor
```

Report-only unless a threshold is supplied (`--max-delta-nll`,
`--max-ppl-ratio`, `--min-needle-rate`, `--min-tool-rate`,
`--min-tool-json-rate`): exit 0 = pass/report-only, 1 = gate failure,
2 = hard error. `--baseline-repeats` re-runs the baseline as a noise floor.
Strict validation rejects token-id mismatch between endpoints, misaligned
or non-finite/`> 0` logprobs, and `prompt_logprobs[0] != null`.

Server contract (opt-in, `POST /v1/completions` only): `prompt_logprobs`
must be a boolean — the example server returns 400 for chat completions,
for `stream=true`, and for non-boolean values, and 500 (never a partial
result) if the engine returns incomplete scores. On success,
`choices[0].prompt_token_ids` and `choices[0].prompt_logprobs` are aligned
lists, `[null, score(token_1), ...]` (the first token has no predecessor).
With chunked prefill disabled the server also mirrors the single-prefill
budget and rejects over-long scoring prompts up front
(`--max-num-batched-tokens`).

Limitations — read before citing a result:

- **Fixed, small corpus.** 8 short text passages (~700–1,000 chars each)
  plus 1 needle and 2 tool cases; a different `--cases` file is a
  different measurement. Token ids must match between endpoints, so
  baseline and candidate must share a tokenizer.
- **Teacher-forced, not generation.** Logprob deltas measure scoring of
  given text, not free-running generation drift; the needle/tool
  generation checks are separate and tiny.
- **Short prompts only — full-logits memory.** Scoring materializes
  full-vocab logits for every prompt row in the prefill chunk
  (≈ tokens × 248,320 × 4 B ≈ 0.95 MiB/token: ~0.9 GiB per 1k tokens,
  ~7.6 GiB per 8k chunk) before reducing to one score per token. Keep
  cases short and run scoring requests one at a time.
- **No 425K/1M claim.** Nothing here validates long-context quality at
  425K or 1M tokens; that needs its own long-prompt needle/logprob runs,
  not an extrapolation of this corpus.
- **Broad multi-domain corpus (`scripts/quality_ab_broad.jsonl`) & master G4 gate runner (`scripts/run_master_g4_gates.py`):** Expands the default 11-case / 1,599-token suite to **43 cases** (34 text cases across ~11K tokens spanning Rust/CUDA/Python/SQL/YAML, math, distributed systems, science, economics, legal, prose, debugging logs, logic, and 6 languages, plus 4 needles and 5 tool cases) and automates sequential single-GPU A/B validation for `kv_fp8`, `idx_int8`, `ple_nf4`, `combined_35`, `hc_shared_nvfp4`, `ZOS=1`, and `MIXED_PREFILL_DECODE=1`. Use `python3 scripts/run_master_g4_gates.py --dry-run` locally to validate before running on a G4 GPU host.
