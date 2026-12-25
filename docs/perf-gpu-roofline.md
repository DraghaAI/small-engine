# RTX PRO 6000: `perf` roofline and optimization results

> Note: older raw artifact folders under `reports/gpu_roofline/` were removed during the 2026-12-17 handoff cleanup. Current QSA confirmation artifacts are in `reports/gpu_roofline/qsa-confirm/`; see `HANDOFF.md` at the repo root.


## Evidence so far

### Fresh G7e baseline, 2026-12-17

One exclusive RTX PRO 6000 Blackwell Server Edition (driver 620.70.10,
600 W power limit), unmodified FP8 checkpoint, same deployed binary and CUDA
shims for both arms. Raw reports and checksums:
`reports/gpu_roofline/g7e-20261217`. Throughput is aggregate output tok/s;
short cells report three-repeat means.

| Workload | No MTP | MTP-2 | Change |
|---|---:|---:|---:|
| W-fixed C=1 | 161.4 | 251.1 | +55.6% |
| W-chat C=1 | 159.1 | 216.1 | +35.8% |
| W-fixed C=64 | 1,854.6 | 2,339.7 | +26.2% |
| W-chat C=64 | 2,561.4 | 3,479.8 | +35.9% |
| W4 decode p50 | 142.9 | 242.4 | +69.6% |
| W4 cold TTFT, 420,668 uncached tokens | 20.49 s | 20.64 s | +0.7% |
| W4 warm TTFT p50 | 350 ms | 341 ms | −2.6% |

No-MTP medium prefill produced approximately 24.1K and 24.2K input tok/s
at approximately 8K and 16K tokens, respectively (actual prompt tokens divided
by request wall time; one output token per request). W4 cold prefill was
approximately 20.5K input tok/s in both runs, based on time to first token.
MTP-2 improved decode substantially but left cold TTFT essentially unchanged.
W4 completion lengths differed, so total suite wall time is not a fixed-work speedup.

#### W4 cold prefill: Nsight Systems

The trace covered 420,668 prompt tokens with zero cache hits and eight output
tokens. GPU kernels occupied 20.12 s of the 21.11 s between the first kernel
start and last kernel end (95.3%, counting overlapping kernels once). The
largest kernel families by summed duration were routed FP8 MoE GEMMs (4.69 s)
and sparse QSA with indexer score and selection (4.68 s). MoE scatter/combine
added 0.85 s. Two of the largest dense GEMM variants totaled 3.46 s. The trace
also recorded 0.88 GB of explicit host-to-device copies; this does not account
for DRAM traffic inside kernels. Raw Nsight CSVs are in the G7e results directory;
the full trace is at `/opt/dlami/nvme/roofline.jYJmTP/w4-cold-v2.nsys-rep`.

The timeline makes GPU kernels the first place to optimize for this workload.
Kernel-active time alone does not measure bandwidth or Tensor Core utilization.

#### W4 kernel counters: Nsight Compute

One launch per named kernel (the 400th invocation in the profiled process),
using graph-node replay on SM120 with unmodified clocks and cache settings.
These are sampled counters, not workload averages. Tensor Core activity
is the fraction of cycles with the tensor pipe active, not a FLOP estimate.
The durations used for the workload breakdown above are from Nsight Systems.

Same-G7e references: **1,454 GB/s** sustained device-memory copy (one read
and one write, 1 GiB per buffer, 128 MiB L2), and **452 BF16 / 883 FP8
TFLOP/s** for dense cuBLASLt 8192³ GEMMs (FP32 accumulation, BF16 output).
These run separately from serving; the copy rate is a sustained reference
for that access pattern, not a universal cap. The indexer select's 1,483 GB/s
is about 93% of the rated 1,600 GB/s interface and close to the copy reference.
Microbenchmark output (artifact removed in cleanup).

| Kernel | DRAM GB/sample¹ | DRAM GB/s (% peak) | Tensor pipe active | Achieved occupancy |
|---|---:|---:|---:|---:|
| Dense BF16 GEMM, largest variant | 0.250 | 287 (18.0%) | 88.1% | 16.6% |
| Routed FP8 MoE gate/up (FC1) | 0.849 | 535 (33.5%) | 24.9% | 33.1% |
| Routed FP8 MoE down (FC2) | 0.856 | 985 (61.7%) | 22.8% | 33.2% |
| QSA indexer score | 2.622 | 568 (35.6%) | 32.0% | 16.7% |
| QSA indexer select | 5.289 | 1,483 (92.9%) | 0.0% | 65.8% |
| QSA FP4 sparse attention (S33) | 0.530 | 130 (8.1%) | 31.4% | 32.9% |

¹ Read plus write volume, derived from the sampled DRAM rate and GPU duration.
G7e toolchain and deployed checksums (artifact removed in cleanup).

MoE warps spent substantial time at barriers and waiting for dependent memory
operations. Reducing synchronization or improving FC2 traffic is a better
first experiment than replacing the sampled dense GEMM. Indexer selection is
close to the interface limit on this launch; reducing score-buffer traffic
between score generation and exact top-k is the relevant optimization.
The indexer's score kernel is a different problem: it uses about 98 KiB of
shared memory per block and achieves only one resident block per SM.
For scale, a 3% W4 TTFT gain is about 0.62 s: roughly 53% of the measured
selection time alone, or 23% of the combined score and selection time.
Raw counters: CSV export (artifact removed in cleanup).

#### FlashAttention-4 fit

The current engine already uses an FA4-style dense prefill kernel and a custom
tensor-core path for sparse FP4. The dense attention kernel contributed just
11 ms to W4. Sparse attention itself contributed 1.94 s; indexer scoring and
selection contributed another 2.74 s. Even a 2x speedup in the sparse attention
kernel alone would save about 0.97 s (~4.7% of the 20.6 s baseline) before any
layout conversion or dispatch overhead.

[Upstream FA4's SM120 path](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1627-L1645)
is available for supported layouts, but its
[top-k gather path does not accept paged KV](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/interface.py#L1064-L1086).
Our path also uses a custom FP4 KV layout and per-query token selection. An
upstream integration would need an adapter or new kernel. Keep the existing
sparse kernel for `perf`; the closest native alternative regressed in the A/B
below. Fusing parts of scoring and selection to cut score-buffer traffic is a
separate optimization that would have to preserve exact top-k and tie order.

#### Prefill ablations on G7e

Same deployed binary, shims and benchmark fixture as the fresh baseline.
Prefix caching disabled; each arm used two W4 requests of exactly 420,668
uncached input tokens and eight output tokens. The two baseline runs bracketed
the candidate runs. The baseline row pools the four W4 samples; deltas are
relative to that pooled median.

| Change | W4 TTFT | W4 delta | ~8K / ~16K input tok/s |
|---|---:|---:|---:|
| Baseline | 20.50 s | — | 23.0K / 23.8K |
| Global MoE BM=64 override | 19.76 s | −3.6% | 23.8K / 24.5K |
| FP4 query blocking (`DRAGHAENGINE_QSA_FP4_QBLK=1`) | 22.07 s | +7.6% | 22.6K / 23.1K |
| QSA softmax skipping (`1e-4`) | 20.71 s | +1.0% | 22.8K / 23.5K |

The separate baseline W4 medians were 20.73 s and 20.44 s. Query blocking
and softmax skipping both increased W4 TTFT.
The global MoE setting also overrides low-M decode/verify tiles. The narrower
`DRAGHAENGINE_MOE_FP8_PREFILL_BM64=1` candidate applies only to bulk, resident
FP8 MoE on SM120, preserving the existing small-batch path. Raw timings (artifact removed in cleanup).
After rebuilding `libdragha_engine_gemm_moe.so`, set this flag alongside
`DRAGHAENGINE_PROFILE=perf` to opt in. It selects BM64 where auto would use
BM128 (at least 4,096 forward rows and an integer average of at least 193
routed pairs per expert). With 256 experts and top-8 routing, that condition
first holds at 6,176 rows, so an 8,192-row chunk qualifies. An explicit
`DRAGHAENGINE_PREFILL_MOE_TILE` still takes precedence.

#### Guarded BM64 confirmation on G7e

Both variants used the same rebuilt MoE shim, serving binary, and unmodified
FP8 checkpoint. The four arms ran in baseline/candidate/candidate/baseline
order. Each arm ran two W4 trials with 420,668 uncached prompt tokens and
eight output tokens, plus matched short-prefill and C=1/C=64 decode cells.

| Metric | Baseline | Guarded BM64 | Change |
|---|---:|---:|---:|
| W4 cold TTFT | 20.455 s | 19.722 s | −3.58% |
| ~8K prefill input tok/s | 23,044 | 23,974 | +4.04% |
| ~16K prefill input tok/s | 23,674 | 24,594 | +3.88% |
| W-fixed C=1 output tok/s | 254.2 | 254.4 | +0.08% |
| W-chat C=1 output tok/s | 215.1 | 215.9 | +0.37% |
| W-fixed C=64 output tok/s | 2,308.7 | 2,382.1 | +3.18% |
| W-chat C=64 output tok/s | 3,441.5 | 3,474.5 | +0.96% |

The adjacent-pair W4 gains were 3.46% and 3.72%. No short-prefill or decode
metric regressed by more than 3%; the largest adverse delta was +0.76% in
W-chat C=1 p50 time per output token. These decode cells check for regressions;
the guarded dispatch is inactive at their decode and verification batch sizes.
Raw timings (artifact removed in cleanup) ·
Performance verdict (artifact removed in cleanup).

The isolated SM120a shim passed all 39 CUDA math tests. With BM64 enabled,
the bulk FP8 MoE test passed its CPU reference and pointer-table checks. Both
serving variants retrieved the expected tag from a matched 432,159-token
prompt (425K target).
The broad quality comparison passed: identical mean NLL over 10,782 scored
tokens, 5/5 valid tool JSON responses in both arms, and no lost needle or
tool passes (the telemetry needle failed in both arms). The legacy
`perf_gate.py` comparison also passed (decode +1.8%, 16K prefill +4.3%,
4K prefill −0.0%, TTFT −0.4%, peak VRAM +0.0%).
Build and test logs (artifact removed in cleanup) ·
Quality verdict (artifact removed in cleanup) ·
Legacy perf gate (artifact removed in cleanup).

#### QSA exact score/select kernels on G7e

Two opt-in exact QSA changes were implemented and gated together with the
isolated SM120a shim (`libdragha_engine_attn_qsa.so` SHA-256
`87e24882b952b97eef69342e39540f819e568d5d389c118c7865bb9bb064b62c`):

- `DRAGHAENGINE_QSA_SELECT_1PASS=1`: single-pass streaming top-k select using a
  2048-entry SMEM candidate buffer and strict threshold compaction, removing
  the second DRAM read of the score buffer while preserving exact top-k and
  tie order.
- `DRAGHAENGINE_QSA_SCORE_ASYNC_K=1`: int8 indexer score kernel with `cp.async`
  raw-K staging overlapped with tensor-core compute, dequantized into bf16
  `sK`.

Both flags default off. The corrected W4 screen measured baseline 20,894.6 /
20,906.1 ms vs `qsa-both` 20,100.8 ms (~3.83% reduction). The full ABBA
confirmation passed the performance and quality gates:

| Metric | Result |
|---|---:|
| W4 cold TTFT delta | **−4.04%** |
| Adjacent-pair W4 deltas | −4.06% / −3.90% |
| Regressions >3% | none |
| Quality ΔNLL | 0.0 over 10,782 tokens |
| Long 425K retrieval | pass both arms (432,159 prompt tokens) |

The legacy `perf_gate.py` step was interrupted when work was paused and must be
completed before promotion. Details and raw verdicts:
[HANDOFF.md](../HANDOFF.md) and [qsa-confirm artifacts](../reports/gpu_roofline/qsa-confirm/).
#### MTP-2 decode ablations on G7e

The unprofiled screen used the deployed FP8 build, prefix caching disabled,
and two repeats per arm. The baseline pools both bracketing arms. Throughput
is aggregate output tok/s; prompt token counts and completion lengths matched
across arms (256 completion tokens for W-fixed and 512 for W-chat).

| Change | W-fixed C=1 | W-chat C=1 | W-fixed C=64 | W-chat C=64 |
|---|---:|---:|---:|---:|
| MTP-2 baseline | 250.1 | 214.2 | 2,338.3 | 3,456.1 |
| 32K hot draft vocabulary | 245.2 (−1.9%) | 233.1 (+8.8%) | 2,254.0 (−3.6%) | 3,423.4 (−0.9%) |
| Adaptive draft depth | 248.3 (−0.7%) | 213.3 (−0.4%) | 2,353.0 (+0.6%) | 3,449.8 (−0.2%) |

The 32K draft head helped single-user chat, but exceeded the 3% guardrail
on C=64 W-fixed throughput and raised W-fixed p50 time per output token by
7.1% at C=1 and 6.6% at C=64. Adaptive depth was within 1% on all four
throughput cells. Neither setting is a default candidate on these results.
Raw throughput (artifact removed in cleanup) ·
Screen verdict (artifact removed in cleanup).

Separate timing runs used C=1 W-chat with stochastic sampling. These are
cumulative per-step means with CUDA synchronization enabled; use the table
above for serving throughput. Acceptance is the share of drafted tokens
accepted by the verifier. The adaptive run reported K=2 at all periodic
samples; the cumulative acceptance counts can include steps at other depths.

| Change | Draft acceptance | Tokens emitted / speculative step | Draft | Verify | Total |
|---|---:|---:|---:|---:|---:|
| MTP-2 baseline | 61.6% | 2.232 | 2.325 ms | 8.081 ms | 10.612 ms |
| 32K hot draft vocabulary | 55.0% | 2.101 | 0.989 ms | 8.084 ms | 9.278 ms |
| Adaptive draft depth | 61.8% | 2.218 | 2.288 ms | 8.066 ms | 10.561 ms |

The smaller vocabulary cut draft time by 57% and acceptance by 6.6 percentage
points. Verify still cost about 8.1 ms, or 76% of the baseline step, making it
the largest measured decode cost in this diagnostic. Snapshot, rollback, and
catch-up together cost about 0.20 ms per step in all three arms. This timing
run measured C=1 only; it does not attribute the C=64 W-fixed regression.
Raw diagnostics (artifact removed in cleanup).

### Previous runs

| Workload | Archived result | Source |
|---|---:|---|
| No-MTP, concurrency 1, Dec 16 perf gate | 161.74 output tok/s | [Perf gate](../reports/DRAGHAENGINE_VS_BASALT.md#gpu-validation--2026-12-16-aws-g7e2xlarge-rtx-pro-6000-blackwell-96-gib) |
| MTP-2, short prompts, concurrency 1 | 214–250 aggregate output tok/s | MTP-2 results (artifact removed in cleanup) |
| MTP-2, short prompts, concurrency 64 | 2,362–3,224 aggregate output tok/s | MTP-2 results (artifact removed in cleanup) |
| MTP-2, W4 cold / warm TTFT | 20.53 s / 342 ms | MTP-2 results (artifact removed in cleanup) |

Historical Sprint 34 traces (artifact removed in cleanup) covered an NVFP4/DFlash2 configuration. They rank dense projections, sparse QSA, routed MoE, indexer score/select, and GDN among the larger prefill costs. The traces are a shortlist for investigation; their kernel times do not transfer to the BF16/FP8 MTP-2 build.

The published 1.6 TB/s is the GDDR7 interface peak. The earlier ~285 tok/s figure is a weight-streaming estimate for concurrency 1 without speculation. It assumes one DRAM read per active weight per step and omits state, KV, and serving overhead. Use it as a reference, not a prediction or a measured utilization figure.

## Capture matrix

Run on one exclusive RTX PRO 6000 with the unmodified FP8 checkpoint, `DRAGHAENGINE_PROFILE=perf`, and no extra tuning overrides. Use the same binary, shims, and checkpoint for every cell. Record the build commit and any working-tree patch, checkpoint revision, server startup config, driver, clocks and power limits, profiler versions, and GPU ID. When two engines are compared, use the same host sequentially and compare actual token counts and cache state.

| Cell | Existing harness | Modes | Record |
|---|---|---|---|
| Short decode | `bench_paper_parity.py`: `W-fixed` 1024/256 and `W-chat`, C=1 and 64 | MTP=0, 2 | Aggregate output tok/s, p50/p95 TTFT, p50 TPOT, power/VRAM; per-kernel duration and DRAM counters |
| Medium prefill | `bench_paper_parity.py`: `W-fixed` 8192/1 and 16384/1, C=1, prefix cache disabled | MTP=0 | Actual prompt tokens, TTFT and GPU prefill time |
| Long prefill | `bench_real_agentic_3engines.py`: W4 on a fresh server with prefix cache enabled | MTP=0, 2 | First request TTFT and actual uncached tokens, GPU prefill time, warm TTFT separately |

From the repo root on Linux, set `SERVER`, `MODEL_PATH`, and `DRAGHAENGINE_CUDA_SHIM_DIR` to absolute paths, and point `SUITE` at `reports/real_world_agentic/three_engine_bench/agentic_suite.jsonl.gz` or the same fixture on the host. Use a fresh output directory per campaign. Example unprofiled decode baseline (run sequentially with `MTP=0` and `MTP=2`):

```bash
export DRAGHAENGINE_PROFILE=perf DRAGHAENGINE_CUDA_SHIM_DIR
MODEL=Qwen4-35B-A3B-FP8
OUT="$PWD/reports/gpu_roofline/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
nvidia-smi -q > "$OUT/gpu.txt"

# Server terminal. Wait for /health and verify the effective configuration.
"$SERVER" --host 127.0.0.1 --port 18034 --model "$MODEL" \
  --model-path "$MODEL_PATH" --load-format cuda --mtp-spec-steps "$MTP" \
  --max-model-len 40960 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --chunked-prefill --gpu-memory-utilization 0.85 --disable-prefix-cache \
  > "$OUT/mtp${MTP}-server.log" 2>&1
```

In a second shell with the same `OUT`, `MTP`, and `MODEL`:

```bash
python3 scripts/bench_paper_parity.py --url http://127.0.0.1:18034 \
  --model "$MODEL" --engine-label "dragha_engine-mtp${MTP}" \
  --workloads W-fixed,W-chat --fixed-cells 1024/256 --concurrency 1,64 \
  --out-json "$OUT/mtp${MTP}-decode.json"
```

Use `--workloads W-fixed --fixed-cells 8192/1,16384/1 --concurrency 1` with a distinct output file for medium prefill. For W4 set `--max-model-len 524288 --max-num-seqs 16 --gpu-memory-utilization 0.90 --answer-room off` on the server and remove `--disable-prefix-cache`. Start with an empty server cache and issue W4 before any request that would populate its prefix:

```bash
python3 scripts/bench_real_agentic_3engines.py --suite "$SUITE" \
  --url http://127.0.0.1:18034 --engine dragha_engine --tag "perf-mtp${MTP}" \
  --workloads W4 --out "$OUT/mtp${MTP}-w4.json"
```

## Profile separately from throughput measurements

- **Nsight Systems:** launch a dedicated copy of the server with `nsys profile --trace=cuda,nvtx,osrt --sample=none --cuda-graph-trace=node --output "$OUT/<cell>"`, followed by the server command. Run one benchmark cell per trace, with reduced request counts for decode. End the profiler cleanly to flush the report. Export `cuda_gpu_kern_sum`, `cuda_gpu_mem_size_sum`, and `cuda_api_sum` via `nsys stats`. Use the timeline to isolate the request window from startup, warmup, and graph capture. Measure inter-step gaps and overlapping work from the timeline; kernel sums rank hotspots but can double-count concurrent work.
- **Nsight Compute:** use a release with SM120 support and confirm counter access first. Profile a small sample of the dominant kernels identified by Systems, under the same shapes and dtypes. Use `--kernel-name` and `--launch-count` to bound replay; start with `SpeedOfLight`, `MemoryWorkloadAnalysis`, and `Occupancy`. On CUDA graphs use the installed version's graph-profiling support and verify the expected kernel was captured. If eager mode is needed to collect counters, label it separately and compare its kernel shapes with the graph trace before using the results. Record DRAM bytes and throughput, Tensor Core activity, and stall reasons. Do not use replay timings as end-to-end benchmark numbers.
- **MTP:** rerun with `DRAGHAENGINE_MTP_LOG_STATS=1` for acceptance and emitted tokens per sequence-step. Use a separate `DRAGHAENGINE_MTP_TIMING=1` run for draft/verify/rollback phase attribution. Check the log actually contains the relevant samples, and keep these diagnostics out of the unprofiled throughput baseline.
- **Same-host reference peaks:** measure sustained device-memory throughput with a streaming buffer larger than L2; record the byte-counting convention. Measure dense BF16 and FP8 GEMM throughput at stable clocks. Keep these sustained reference peaks alongside the vendor peaks. FP4 KV storage alone does not make FP4 Tensor Core peak the relevant compute denominator.

### Reproduce the candidate screens

Run from the repository root with the same paths as the baseline. The example
uses the shared G7e lock; use the appropriate lock on another host.

```bash
flock /tmp/qwen4_gpu.lock python3 scripts/bench_gpu_roofline.py \
  --phase prefill --binary "$SERVER" --model-path "$MODEL_PATH" \
  --shim-dir "$DRAGHAENGINE_CUDA_SHIM_DIR" --suite "$SUITE" \
  --cases baseline,moe-bm64,qsa-qblk4,qsa-skip,baseline \
  --w4-repeats 2 --out "$OUT/prefill-screen"

flock /tmp/qwen4_gpu.lock python3 scripts/bench_gpu_roofline.py \
  --phase decode --binary "$SERVER" --model-path "$MODEL_PATH" \
  --shim-dir "$DRAGHAENGINE_CUDA_SHIM_DIR" --draft-vocab "$DRAFT_VOCAB" \
  --cases baseline,draft-vocab,adaptive-k,baseline --decode-repeats 2 \
  --out "$OUT/decode-screen"

flock /tmp/qwen4_gpu.lock python3 scripts/bench_gpu_roofline.py \
  --phase decode --binary "$SERVER" --model-path "$MODEL_PATH" \
  --shim-dir "$DRAGHAENGINE_CUDA_SHIM_DIR" --draft-vocab "$DRAFT_VOCAB" \
  --cases baseline,draft-vocab,adaptive-k --diagnostics --out "$OUT/mtp-diag"

nvcc -O3 -std=c++17 -arch=sm_120a benches/gpu_roofline_reference.cu -lcublasLt \
  -o "$OUT/gpu_roofline_reference"
flock /tmp/qwen4_gpu.lock "$OUT/gpu_roofline_reference"
```

Use a separate decode invocation with `--diagnostics` for acceptance and phase
times, which synchronize the CUDA stream and distort the throughput gate.
The MoE tile override reaches FP8; `DRAGHAENGINE_PREFILL_TC_OVERLAP` applies only
to eager NVFP4, so it is not an FP8 `perf` candidate. The nonzero softmax-skip
threshold also changes FP4 sparse-kernel dispatch; treat it as a full path A/B.
For the guarded MoE A/B, use the same rebuilt shim set in both arms. On G7e,
the shim build targets `compute_120a,code=sm_120a`
(`DRAGHAENGINE_CUDA_ARCHS=120a` with `scripts/build_cuda_shims.sh`).

```bash
flock /tmp/qwen4_gpu.lock python3 scripts/bench_gpu_roofline.py \
  --phase prefill --binary "$SERVER" --model-path "$MODEL_PATH" \
  --shim-dir "$DRAGHAENGINE_CUDA_SHIM_DIR" --suite "$SUITE" \
  --cases baseline,moe-prefill-bm64,moe-prefill-bm64,baseline \
  --guard-decode --gate --w4-repeats 2 --decode-repeats 2 \
  --out "$OUT/guarded-bm64"
```

The gate uses all raw W4 samples from each arm and requires a reduction
greater than 3%, with both adjacent pairs improving and no metric in the
shorter cells regressing by more than 3%. The quality comparison uses the
broad suite from `quality_ab.py` (paired NLL increase ≤0.005, valid tool JSON,
and no lost needle or tool passes) and a matching ~425K-token retrieval
request that exercises the guarded dispatch.
Archived G7e commands (artifact removed in cleanup).

## Decision criteria

For each cell report GPU active time, DRAM read/write bytes, bytes per emitted token (decode) or uncached input token (prefill), and achieved bandwidth relative to the same-host reference. Report dominant per-kernel Tensor Core activity separately. Use unprofiled TTFT and throughput to judge end-to-end impact. For W4, inspect prefill alone before choosing a change: high DRAM utilization points toward traffic reduction; low DRAM and high tensor activity toward compute or tiling; substantial GPU idle gaps toward synchronization or scheduling. Validate one candidate at a time against the existing [`perf_gate.py`](../scripts/perf_gate.py) and [`quality_ab.py`](../scripts/quality_ab.py) before promoting it.
