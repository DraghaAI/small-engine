# SM120 FP8 and MXFP8 optimization work (experimental)

This document records the opt-in implementation of the SM120 FP8/MXFP8 plan.
Nothing in this document changes the shipped `perf` defaults until the hardware
and quality gates pass.

## Implemented paths

### 1. SM120 BK128 routed FP8 MoE prefill

Files:
- `csrc/cuda_shims/qwen_moe_fp8_bk128.cuh`
- `csrc/cuda_shims/qwen_gemm_moe.cpp` dispatch

`DRAGHAENGINE_MOE_FP8_PREFILL_BK128=fc1|fc2|all` (default off) enables the
BM64/BK128 kernels for SM120 large contiguous FP8 prefill. FC1 is BM64 x BN32 x
BK128 and FC2 is BM64 x BN64 x BK128; both use two- or three-stage pipelines
(three stages by default), 128-byte XOR-swizzled shared memory, persistent CTAs,
PDL, and one 128-element FP32 scale promotion per stage. Dynamic shared memory
is 33,280 B for two stages and 49,920 B for three stages. The helper configures
the >48 KiB dynamic shared-memory attribute and carveout automatically.

The production dispatch guard requires SM120, at least 4,096 tokens, contiguous
FP8 weights, aligned hidden/inter dimensions, and no explicit
`DRAGHAENGINE_PREFILL_MOE_TILE` override. Decode, verification, pointer-table
and offloaded expert paths retain their existing dispatch. The header also
contains pointer-table and two-stage variants for isolated testing.

### 2. Blackwell packed FP32 arithmetic

File: `csrc/cuda_shims/qwen_moe_fp8.cuh`

`DRAGHAENGINE_MOE_F32X2_PACKED=1` (default off) enables:
- a packed `float2` scatter-combine variant using `f32x2_fma`; it is selected
  only when `DRAGHAENGINE_MOE_SCATTER_F4=1`, hidden is divisible by four, buffers
  are 16-byte aligned, and compute capability is 10.0 or newer;
- packed `f32x2_mul` / `f32x2_fma` scale promotion in the existing BK64
  regime-B kernel (five-template-argument variant); the existing four-argument
  instantiation remains the scalar default.

The packed paths claim bit-exact parity with their scalar counterparts on
Blackwell; that claim still requires SM120 hardware verification before
promotion.

### 3. Native SM120 MXFP8 research prototype

Files:
- `csrc/cuda_shims/qwen_moe_mxfp8.cuh`
- `benches/sm120_mxfp8_gemm.cu`
- `scripts/convert_mxfp8.py`
- `scripts/test_mxfp8.py`

The header implements the SM120a block-scaled PTX instruction
`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`
with a two-stage grouped MoE template and contiguous/pointer-table weight
views. It is not wired into production dispatch.

The standalone CUDA self-test and microbenchmark validate the MMA against a
double-precision CPU reference on K=32/64/128 and check the SM120a native gate.
The converter streams one shard and one row chunk at a time, preserves the
original checkpoint, and writes additive `dragha_engine_mxfp8.*` sidecars with
per-32 UE8M0 scales. Run `python scripts/convert_mxfp8.py --self-test` for
its CPU-only fixture checks. On the SM120 host the instruction self-test passed
9 trials (worst relative error 1.098e-05), and the microbenchmark reached
887.653 TFLOP/s of m16n8k32 MXFP8 MMA issue. The grouped MXFP8 MoE template and
real-checkpoint conversion/quality evaluation remain pending; this prototype is
not a production kernel.

### 4. Validation and benchmark infrastructure

Files:
- `scripts/build_synthetic_w4.py` — deterministic, explicitly synthetic
  420,668-token W4-style fixture with hashes and provenance metadata; it
  refuses to impersonate the lost historical agentic suite.
- `scripts/bench_sm120_moe.py` — baseline/candidate ABBA orchestration and
  CPU-only verdict reduction, reusing `bench_gpu_roofline.py` semantics.
- `tests/sm120_moe_validation.rs` — boundary-focused FFI numeric test plan
  covering small and full Qwen4 shapes, contiguous and pointer-table weights.
- `scripts/test_sm120_tools.py` — CPU tests for fixture and reduction tools.
- `scripts/bench_gpu_roofline.py` — new experimental cases:
  `moe-bk128`, `moe-bk128-fc1`, `moe-bk128-fc2`, `f32x2-packed`,
  and `scatter-f4-packed`.

## Local CPU/static verification

- `python -m unittest scripts/test_quality_ab.py` — prompt-logprob parser tests.
- `python -m unittest scripts/test_sm120_tools.py` — 17 tests.
- `python -m unittest scripts/test_mxfp8.py` — 10 tests.
- `python scripts/convert_mxfp8.py --self-test`.
- `python benches/sm120_bk128/verify_layout.py`.
- `bash benches/sm120_bk128/compile_check.sh` — BK128 kernel variants compile
  for local SM80/89/90 fallback targets; exact SM120a requires CUDA 12.8+.

## Measured SM120 results (2026-12-19)

Host: full NVIDIA RTX PRO 6000 Blackwell Server Edition, compute capability 12.0,
97,887 MiB, 188 SMs, driver 580.196.11. Checkpoint: the original 35B FP8
checkpoint (no converted weights), `DRAGHAENGINE_PROFILE=perf`.

### Validation

- `tests/sm120_moe_validation.rs`: 4/4 tests passed on SM120 with
  `DRAGHAENGINE_MOE_FP8_PREFILL_BK128=all`, `DRAGHAENGINE_MOE_F32X2_PACKED=1` and
  `DRAGHAENGINE_MOE_SCATTER_F4=1`. Coverage spans token boundaries
  1..8192, contiguous and pointer-table weights, and activation/output modes.
  The CPU-reference sanity threshold was relaxed from 0.995 to 0.99 after the
  unmodified baseline path itself measured 0.99438 cosine at token 2048 of the
  4096-token case; candidate and baseline produced the same cosine there.
- Existing `qwen4_cuda_math`: 41/41 tests passed with all three candidate
  switches enabled.
- BK128 compiled for `sm_120a`: FC1/FC2 kernels use 116/111 registers,
  with zero stack and zero local memory; two/three-stage shared memory is
  33,280 B / 49,920 B.

### Performance ABBA gate (synthetic W4)

`scripts/bench_sm120_moe.py run` against the warmed original checkpoint,
with two W4 repeats per arm. Every W4 row validated 420,668 prompt tokens,
0 cached tokens and 8 completion tokens.

| Arm | W4 TTFT median |
|---|---:|
| baseline A1 | 18,006.468 ms |
| candidate BK128 B1 | 16,981.957 ms |
| candidate BK128 B2 | 16,984.158 ms |
| baseline A2 | 18,005.774 ms |

Pooled delta: **-5.678%** (adjacent pairs -5.690% and -5.674%); 8192-token
prefill input rate +8.803%; 16384-token prefill input rate +7.300%. No metric
regressed by more than 3%; the largest adverse decode-guard change was 0.574%
(W-chat C=1 output tok/s). `verdict.json` is passed=true.

This is a synthetic special-token fixture, not the historical real-agentic
suite; its timings must not be compared directly with earlier 641 ms / 114.53
tok/s agentic numbers. The result passes the pre-registered gate for this
synthetic fixture.

### Real-agentic ABBA results (`agentic_suite_colab.jsonl.gz`, 77 requests)

Host: `qwen4-perf-full-a` (`g4-standard-48`, full RTX PRO 6000 Blackwell
Server Edition, CC 12.0, 97,887 MiB, driver 580.196.11). Launch: full `perf`
profile, prefix cache ON, MTP-2, 1M context, `--max-num-seqs 64`,
`--chunked-prefill`, `--max-num-batched-tokens 8192`,
`--gpu-memory-utilization 0.90`, default replay limits
(`--reasoning-effort high --max-tokens 1536 --timeout 300`).
Suite SHA-256: `f758c07c375fe4077cdfbb882a04ace803f444fb307fe856646ac860b5e0164a`.
Artifacts: `reports/sm120_plan/real_agentic_abba_20261219/`.

Order: `baseline_a1` -> `bk128_b1` -> `bk128_b2` -> `baseline_a2`
(all 4 arms **77/77 OK**, 0 errors, 100% tool-call emission, 100% JSON valid,
0 leaked `<think>` tags, peak VRAM **57,071 MiB** in every arm).

| Workload | Metric | Baseline (pooled A1/A2) | BK128=all (pooled B1/B2) | Delta | Adjacent pairs |
|---|---|---:|---:|---:|---:|
| **W1** multiturn 18–52K (20) | Cold TTFT | 863.94 ms | **816.65 ms** | **−5.47%** | −5.65%, −5.30% |
| | Warm TTFT p50 | 154.21 ms | 154.26 ms | +0.03% | — |
| | Cache hit / dec p50 | 92.04% / 270.81 t/s | 92.04% / 272.00 t/s | +0.44% dec | — |
| **W2** deepctx 108–121K (12) | Cold TTFT | 4,605.87 ms | **4,320.78 ms** | **−6.19%** | −6.11%, −6.27% |
| | Warm TTFT p50 | 150.91 ms | 151.42 ms | +0.34% | — |
| | Cache hit / dec p50 | 91.14% / 270.84 t/s | 91.14% / 270.95 t/s | +0.04% dec | — |
| **W3a** burst c=2 (29) | Cold TTFT | 1,200.89 ms | **1,137.86 ms** | **−5.25%** | −4.94%, −5.56% |
| | Cache hit / dec p50 | 91.30% / 230.38 t/s | 91.30% / 241.39 t/s | +4.78% dec | — |
| **W3b** burst c=4 (8) | Cold TTFT | 4,029.98 ms | **3,679.11 ms** | **−8.71%** | −5.82%, −11.35% |
| | Cache hit / dec p50 | 55.19% / 54.50% | 55.19% / 54.50% | — | — |
| **W4** ultralong 420–425K (8) | Cold TTFT | 18,916.16 ms | **17,781.01 ms** | **−6.00%** | −5.96%, −6.04% |
| | Warm TTFT p50 | 19,001.83 ms | **17,854.52 ms** | **−6.04%** | — |
| | Cold prefill rate | 22,238.6 tok/s | **23,658.3 tok/s** | **+6.38%** | — |
| | Wall clock | 168.04 s | **159.06 s** | **−5.34%** | — |
| | Cache hit / dec p50 | **0.00%** / 252.17 t/s | **0.00%** / 253.08 t/s | +0.36% dec | — |
| **Overall (77 reqs)** | Bench wall | 291.78 s | **284.98 s** | **−2.33%** | — |
| | Agg out tok/s | 115.82 t/s | **119.92 t/s** | **+3.54%** | — |

Key observations:
- BK128 beats baseline consistently on **every single cold prefill workload** (W1 −5.47%, W2 −6.19%, W3a −5.25%, W3b −8.71%, W4 −6.00%) with both adjacent pairs improving in every workload.
- **Confirmed open defect:** W4 still reports **0.00% cache hits** on turns #2–#8 despite 592/592 identical leading messages between step 1 and step 2. Fixing W4 prefix caching in `src/engine/llm_engine.rs` remains the largest real-agentic win (~4.5× W4 speedup).
- Completion-length/tool-name variance in W3a/W3b/W4 (e.g. W3a wall 36.4–40.7 s on baseline alone, W3b agg_out −7.4% due to shorter completions 3,045 vs 3,617) is run-to-run variance already present between `baseline_a1` and `baseline_a2`; W1/W2 (deterministic 20/20 and 12/12) are identical.
- Exact-name tool match: baseline 35/73 and 36/73 (overlap 63/73); BK128 36/73 and 38/73 (overlap 63/73 and 65/73).

### Quality parity (original FP8 checkpoint)

- Broad suite (43 cases, 10,782 scored tokens): candidate
  `BK128=all + F32X2_PACKED=1 + SCATTER_F4=1` versus baseline gave
  **ΔNLL 0.0**, valid paired comparison, zero mismatches and zero request errors.
  Baseline and candidate each passed 3/4 needle cases (the telemetry needle case
  failed in both) and 5/5 valid tool JSON responses; no pass was lost.
- Direct BK128 long-prefill case (5,830 prompt tokens, threshold 4,096):
  identical token IDs and all 5,829 scored logprobs identical, max absolute
  logprob difference 0.0 and ΔNLL 0.0. This specifically exercises the new
  SM120 large-prefill kernel.

## Gates before any default change

1. **Correctness:** BK128 output matches the existing FP8 kernel on deterministic
   inputs (exact target for FP8 optimizations); MXFP8 is evaluated separately
   against the original FP8 checkpoint with broad paired ΔNLL <= +0.001 and no
   lost needle/tool passes.
2. **Hardware/static evidence:** inspect SASS for native block-scaled MMA,
   record register usage, shared-memory residency, spills, and bank conflicts.
3. **Performance ABBA:** W4 cold TTFT improvement greater than 3%, both adjacent
   pairs improving, and no measured metric regressing more than 3%, with exact
   token and cache-hit checks.
4. **Regression safety:** C=1/C=64 decode guards, CUDA Graph paths, pointer-table
   and low-VRAM/multi-GPU compatibility, and no unreviewed default changes.

Use `scripts/bench_sm120_moe.py` on the full RTX PRO 6000 (SM120) with the
built SM120a shims and the synthetic W4 fixture. For quality measurements use
`scripts/quality_ab.py` with raw prompt token IDs/logprobs retained.
