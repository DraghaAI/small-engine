# Performance recipes for SM100 (Blackwell) GPUs

This document catalogs the performance-enhancing recipes used by
[NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) on SM100 (Blackwell:
B200/B300/GB200) GPUs that are applicable to DraghaEngine's Qwen4 V4 (Flash-class)
path, and maps each to this codebase. GPU recipes only take effect under
`--features cuda` on an SM100+ host; the CPU-portable core remains a reference
implementation.

Configuration is controlled through `DRAGHAENGINE_*` environment variables (see
`src/environ.rs`) and, where noted, YAML config. New SM100 knobs default to safe
"enabled" values; opt out by setting the variable to `0`/`false`.

## 1. Precision strategy

| Recipe | TRT-LLM evidence | This codebase | Env / config |
|---|---|---|---|
| NVFP4 MoE weights | 5th-gen TC FLOPS; ~half MoE memory | `csrc/cuda_shims/deep_gemm_shim.cpp` FP4 paths; `model_executor/models/v4_modules/moe.rs` | `DRAGHAENGINE_MOE_BACKEND`, `DRAGHAENGINE_MOE_TACTIC` |
| FP8 KV cache + FP8 attention | +6% E2E, half cache size | `v4_modules/kv_cache.rs`, `mla_attn.rs` | `DRAGHAENGINE_SM100_FP8_KV_CACHE` |
| FP4 AllGather for MoE | 3x comm kernel; -4% E2E | `parallel_utils/communication_op.rs`, `deep_ep` shim | `DRAGHAENGINE_SM100_FP4_ALLGATHER` |
| FP8 indexer K cache (blockwise) | blockwise FP8 Q/K | `v4_modules/index_attn.rs` | model config |
| MXFP8 act x MXFP4 weights MegaMoE | +15.3% throughput (V4 Flash) | `deep_gemm` shim `fp8_fp4_mega_moe` | `DRAGHAENGINE_MOE_BACKEND=megamoe_cutedsl` |

## 2. Parallelism strategy

- Attention Data Parallel (ADP/DP8) instead of TP for MLA — avoids 8x KV duplication
  (400% speedup). Use attention DP; do not TP the indexer (V3.2 note).
- Expert Parallel (EP) for MoE (+142%); Wide-EP + EPLB for large EP (2.28x on GB200).
- Keep EP within one NVLink domain when possible (B300: <=8 GPUs; GB300: <=72).

Config: `DRAGHAENGINE_WIDE_EP`, scheduler/parallel_state settings.

## 3. MLA / sparse-attention kernels

- Weights absorb (`W^UK·W^Q`, `W^UV·W^O`) -> MQA; absorbed path for decode, non-absorbed for prefill (>=256 tokens).
- High-throughput generation MLA kernels: 2CTA Group MMA, interleaved MLA+softmax tiles.
- TMALDG.Gather4 sparse KV gather (V4).
- Fused Q RMSNorm + RoPE + FP8 quant (eliminates standalone quant kernel).
- FMHA epilogue fusion (inverse RoPE + 1x128 FP8 quant): up to 1.62x prefill.
- DeepGEMM MQA: larger MMA tile, flexible paged KV block size, native MTP-3.
- GVR Top-K for indexer (+1.40-2.17x) and radix-select Top-K with short-sequence bypass (N<=K).
- Manual GEMM tactics via `cublasLtMatmul` for non-heuristic shapes.
- Horizontal fusion of Q/KV down-projections with RoPE dims.
- 2-stream overlap (Q norm || KV norm).

Code touch points: `v4_modules/index_attn.rs`, `v4_modules/mla_attn.rs`,
`v4_modules/attn.rs`, `v4_modules/linear.rs`, `device/cuda/vendor/flash_mla.rs`.

## 4. MoE

- Mix I/O dtype router GEMM (BF16 in, FP32 out): 4%.
- Top-K fusion (18 ops -> 2 kernels): 7.4%.
- CUTLASS group GEMM update: 1.3%.
- Multi-stream shared + routed experts: 5.3%.
- SM100 backend selection per moe-perf-guide decision tree
  (TRTLLM / CUTEDSL / MEGAMOE_CUTEDSL / DEEPGEMM) by precision and token count.
- Custom router GEMM for 1-16 token rows (8->3 us).
- Fused MoE input prep (quant + scatter in one kernel).
- mHC fusion (post-mapping + pre-mapping + RMSNorm) with FMA/MMA tactics.
- Compressor fusion (KV+score proj, compression+state update, postprocess+cache write).

Code touch points: `v4_modules/moe.rs`, `v4_modules/mhc_*.rs`, `v4_modules/compress.rs`,
`model_executor/eplb/*`, `device/cuda/vendor/deep_gemm.rs`, `deep_ep.rs`.

## 5. Runtime / scheduling / memory

- CUDA Graph (+22%) with padding to nearest captured batch size.
- Overlap scheduler (+4%), default-on.
- Programmatic Dependent Launch (PDL) for producer/consumer boundaries.
- Metadata preparation reuse + GPU-side block tables.
- SWA scratch reuse for long-context prefill (bounded memory).
- Bounded indexer workspace (heuristic chunk reduction + query tiling).
- Chunked prefill + KV cache reuse.
- Disaggregated serving (prefill/decode pools) + indexer K cache transfer.
- MTP (MTP-1/MTP-3) speculative decoding.

Env: `DRAGHAENGINE_ENFORCE_EAGER`, `DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL`,
`DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING`, `DRAGHAENGINE_SM100_OVERLAP_SCHEDULER`,
`DRAGHAENGINE_SM100_PDL`, `DRAGHAENGINE_SM100_BOUNDED_INDEXER_WORKSPACE`,
`DRAGHAENGINE_SM100_MULTI_STREAM`, `DRAGHAENGINE_SM100_SHORT_SEQ_FASTPATH`,
`DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING`.

Code touch points: `worker/cuda_graph_runner.rs`, `worker/dflash_cuda_graph_runner.rs`,
`worker/scheduler.rs`, `engine/scheduler.rs`, `worker/cache_engine.rs`,
`model_executor/models/v4_modules/index_attn.rs`.

## 6. Pitfalls

- Exact `sm_version ==` gates silently disable fast paths on adjacent arches; use
  `>=` ranges (TRT-LLM `flinear-bias-copy-sm100` case). Audit `csrc/` and vendor
  shims when adding arch-specific paths. This codebase's `csrc/cuda_shims` already
  keys off `query_sm100f_and_sms`, which should be preserved.

## Configuration reference (new knobs)

| Variable | Default | Effect |
|---|---|---|
| `DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING` | true | Pad batch to nearest captured graph size |
| `DRAGHAENGINE_SM100_OVERLAP_SCHEDULER` | true | Overlap compute/comm scheduling |
| `DRAGHAENGINE_SM100_MULTI_STREAM` | true | Parallel streams for small ops |
| `DRAGHAENGINE_SM100_PDL` | true | Programmatic dependent launch |
| `DRAGHAENGINE_SM100_SHORT_SEQ_FASTPATH` | true | Bypass indexer MQA/top-k when N<=K |
| `DRAGHAENGINE_SM100_BOUNDED_INDEXER_WORKSPACE` | true | Tile indexer logits to bounded memory |
| `DRAGHAENGINE_SM100_FP8_KV_CACHE` | true | FP8 KV cache on SM100+ |
| `DRAGHAENGINE_SM100_FP4_ALLGATHER` | true | FP4 AllGather for MoE dispatch |
| `DRAGHAENGINE_SM100_WEIGHTS_ABSORB` | true | Absorbed MLA path for decode |
| `DRAGHAENGINE_MOE_BACKEND` | auto | MoE backend selection |
| `DRAGHAENGINE_MOE_TACTIC` | (empty) | MoE tactic string |
| `DRAGHAENGINE_WIDE_EP` | false | Wide expert parallelism + EPLB |
| `DRAGHAENGINE_MTP_DECODE` | 1 | MTP depth for decode |

## 7. SM 10.3 (Blackwell Ultra / B300) Upgrades Over SM 10.0

The CUDA shim default builds `sm_100f`, `sm_103a`, and `sm_120a` images. The
`sm_100f` family target does not provide an executable image for SM120; keep
`sm_120a` in multi-GPU builds. The DeepSelect cluster-only kernels are compiled
for SM100-family targets only.

Blackwell Ultra (`sm_103a`, B300 / GB300) extends base Blackwell (`sm_100a`) with
four concrete hardware/ISA advantages integrated into this codebase:

1. **256-bit Wide Global Loads/Stores (`LDG.256` / `STG.256`, PTX 8.8+)** + **`L2::evict_last`**:
   `csrc/cuda_shims/tilelang_cuda_kernels.cu` uses `ld.global.v8.f32` / `st.global.v8.f32`
   and `ld.global.L2::evict_last.v8.f32` (pinning broadcast RMSNorm/RoPE weights in B300's
   126 MiB L2 cache) across `tl_row_norm_kernel`, `tl_softmax_f32_kernel`,
   `tl_swiglu_f32_kernel`, and `tl_rope_f32_kernel`, halving LSU issue pressure.
2. **2× MUFU SFU Throughput (`ex2.approx.ftz.f32` / `rcp.approx.ftz.f32`)**:
   On `__CUDA_ARCH__ >= 1030`, `tilelang_cuda_kernels.cu` and `flash_mla_shim.cu`
   issue explicit `ex2.approx.ftz.f32` and `rcp.approx.ftz.f32` PTX intrinsics
   for Softmax, SwiGLU sigmoid, and online attention rescaling, and `build_cuda_shims.sh`
   compiles vendored FlashMLA with `-gencode arch=compute_103a,code=sm_103a`.
3. **Deep-K (`K=96`) Block-Scaled `tcgen05.mma.kind::mxf4nvf4` & 2-CTA Heuristics**:
   `deep_gemm_shim.cpp` auto-sizes per-stream cuBLASLt workspace to **128 MiB** on SM 10.3,
   expands heuristic search to **16 candidates** preferring higher Split-K (`>=4`) for decode
   and **2-CTA cluster** tactics (`cta_group::2`) for prefill/FP4/FP8 GEMMs, and auto-enables
   PDL (`enable_pdl = true`) unless `DRAGHAENGINE_SM100_PDL=0`. `TileShape::for_sm_arch(10, 3, true)`
   selects `sm103_mxf4_k96()` (`256x128x96`, 6 stages).
4. **SM 10.3 `.kind::i8` Removal Guard**:
   SM 10.3 removed `.kind::i8` from `tcgen05.mma`. Both `CudaDeviceProperties::supports_tcgen05_int8()`
   and `deep_gemm_shim.cpp` (`supports_tcgen05_int8`) explicitly distinguish SM 10.0 vs SM 10.3.

## Validation

- FP8 KV cache and FP4 MoE show no meaningful accuracy regression on GSM8K/GPQA per
  TRT-LLM eval tables; re-run when touching precision paths.
- Benchmark with `cargo run --release --example benchmark` and compare TPS/GPU.
- Keep CPU reference kernels semantically unchanged.
