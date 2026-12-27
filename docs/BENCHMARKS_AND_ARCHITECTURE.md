# Dragha Small Engine (`Qwen4-35B-A3B-FP8`) — Wave 13b Benchmarks & Blackwell Architecture

> **Single Source of Truth:** This document consolidates all benchmark results through **Wave 13b**, paired quality gates, sustained stability runs, Blackwell `sm_120a` kernel architecture, and runtime optimization subsystems (superseding legacy `perf-gpu-roofline.md`, `sm120-architecture-and-optimization-roadmap.md`, `sm120-fp8-mxfp8-optimization.md`, `perf-sm100.md`, `perf-fastmm.md`, `perf-heteromoe.md`, `perf-servecast.md`, `perf-vram-offload.md`, and `dflash2-parity.md`).
>
> **Machine-Readable Dataset:** [`benchmarks/wave13b_data.json`](../benchmarks/wave13b_data.json) (canonical schema v1.0).

---

## 1. Wave 13b 4-Engine Benchmark Results (RTX PRO 6000 Blackwell · 96 GB · `sm_120a`)

### Test Protocol & Hardware
- **Cloud Hardware:** Verified live on **AWS `g7e.12xlarge`** — NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GB`, `sm_120a`, `188` SMs, `128 MiB` L2, CUDA `13.5`)
- **Model:** Identical unmodified `Qwen/Qwen4-35B-A3B-FP8` checkpoint (`57 GB`, 33 safetensors shards, bundled `mtp.layers.0.*`) across all four engines
- **SLO Gates:** `TTFT p95 ≤ 2,000 ms`, `TPOT p95 ≤ 50 ms`, `error rate ≤ 1%`
- **Quality Gate:** Paired broad-corpus `ΔNLL ≤ +0.001` (`scripts/quality_ab_broad.jsonl`, 43 cases / 10,782 scored tokens) + `>2K` sparse QSA paired NLL + needle retrieval + `100%` valid structured tool JSON
- **Peer Engine Max-Knobs Configurations:**
  - **`vLLM 0.35.0`:** FlashInfer `0.7.6.post1` GDN prefill & sampling, `--gpu-memory-utilization 0.92`, `--max-num-batched-tokens 16384`, `VLLM_USE_RUST_FRONTEND=1`, `MTP-3`, `fp8` KV + `fp8` indexer KV.
  - **`SGLang 1.0.1`:** `--speculative-algorithm NEXTN` (`MTP-2/3`, `trtllm-gen` paged decode, QSA index sharing), `--kv-cache-dtype fp8_e4m3`, `--chunked-prefill-size 8192` (`--enable-mixed-chunk` omitted due to `CUDA_ERROR_ASSERT 710` at `C=2`).
  - **`TensorRT-LLM 1.4.0rc7`:** PyTorch backend, `--free_gpu_memory_fraction 0.88`, `MTP max_draft_len=3`, `--kv_cache_dtype fp8`, `--omit-min-tokens`.

### 1.1 Uncached `1024/256` Capacity (`C=64` SLO PASS + `C=128` Ceiling)

| Engine | Track | SLO Status | TTFT p50 / p95 | Agg Output | Agg Prompt | Peak VRAM | Quality (`ΔNLL`) | vs `vLLM 0.35.0` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Dragha Small Engine (`w13b` NVFP4, `C=128`)** | Opt-in batch ceiling | `C=128` *(max-tput)* | `1,925 / 3,554.8 ms` | **4,205.2 tok/s** | 17,313.9 tok/s | **61.5 GiB** | `+0.008291` *(opt-in)* | **`+81.3%`** (`−45.6%` cost) |
| **Dragha Small Engine (`w13b` NVFP4, opt-in)** | Routed-MoE NVFP4 (`M ≥ 33`) | **`C=64 PASS`** | **1,079 / 1,723.5 ms** | **3,345.2 tok/s** | 13,756.1 tok/s | **61.5 GiB** | `+0.008291` *(opt-in)* | **`+44.2%`** (`−25.2 GiB`) |
| **Dragha Small Engine (`w13b` FP8, default)** | Lossless unmodified FP8 | **`C=64 PASS`** | **1,195 / 1,904.7 ms** | **2,685.0 tok/s** | 11,050 tok/s | **73.7 GiB** | **`−0.001256` PASS** | **`+15.7%`** (`−13.0 GiB`) |
| `vLLM 0.35.0` (`FI + MTP-3 + b16k`) | Lossless FP8 | `C=64 PASS` | `1,640 / 1,923.6 ms` | 2,320.0 tok/s | — | 86.7 GiB | baseline | baseline |
| `SGLang 1.0.1` (`NEXTN MTP-2/3`) | Lossless FP8 | `C=48 PASS` | `1,242 / 1,763.4 ms` *(C=48)* | 2,000.0 tok/s *(C=32/64)* | — | 86.6 GiB | — | `−13.8%` |
| `TensorRT-LLM 1.4.0rc7` (`MTP d3, f88`) | Lossless FP8 | `C=32 PASS` | `1,404 / 1,407.7 ms` *(C=32)* | 980.1 tok/s | — | 85.1 GiB | — | `−57.8%` |

### 1.2 Shared-Prefix Multi-Turn Capacity (`4K/256` & `16K/256`)

| Regime | Engine | Concurrency / SLO | TTFT p50 / p95 | Agg Output (tok/s) | Agg Prompt (tok/s) | 50-User Agentic Margin @ Target |
|---|---|---|---|---:|---:|---:|
| **`4K/256` (74% cached)** | Dragha `w10` FP8 *(before)* | `C=16 PASS` | — | 901.0 | 14,416 | `−310.0%` |
| **`4K/256` (74% cached)** | `SGLang 1.0.1` FP8 | `C=48 PASS` | `1,578 / 1,952.7 ms` | 1,725.0 | 27,600 | `−114.1%` |
| **`4K/256` (74% cached)** | **Dragha `w13b` FP8 (default)** | `C=32 PASS` (`C=48 @ 2,041 ms`) | `847 / 1,275 ms` (`1,138 / 2,041`) | **1,678.7** (`2,048.6`) | 26,848 (`32,764`) | `−120%` (`−80.4%`) |
| **`4K/256` (74% cached)** | **Dragha `w13b` NVFP4 (opt-in)** | **`C=48 PASS`** (`C=64 @ 2,096 ms`) | **1,040 / 1,580.9 ms** (`1,286 / 2,096`) | **2,405.0** (`2,648.0`) | 38,483 (`42,374`) | `−53.6%` (`−39.5%`) |
| **`16K/256` (87.1% cached)** | Dragha `w10` FP8 *(before)* | `C=8 PASS` | — | 575.0 | 35,880 | `−116.0%` |
| **`16K/256` (87.1% cached)** | `SGLang 1.0.1` FP8 | `C=24 PASS` | `1,310 / 1,841.9 ms` | 1,009.0 | 62,962 | `−23.1%` |
| **`16K/256` (87.1% cached)** | **Dragha `w13b` FP8 (default)** | **`C=24 PASS`** (`C=32 @ 2,347 ms`) | **1,188 / 1,920.7 ms** (`1,458 / 2,347`) | **1,216.7** (`1,374.6`) | 75,851 (`85,691`) | **`−2.2%` (`+9.6%`)** |
| **`16K/256` (87.1% cached)** | **Dragha `w13b` NVFP4 (opt-in)** | **`C=24 PASS`** (`C=32 @ 2,026 ms`) | **1,087 / 1,533.4 ms** (`1,333 / 2,026`) | **1,463.8** (`1,626.5`) | 91,268 (`101,409`) | **`+15.1%` (`+23.6%`)** |

**50-User Agentic Capacity & Unit Economics (single RTX PRO 6000 GPU, 20s think time):**
- `Dragha Small Engine w13b FP8 (C=24 PASS)`: **39–52 users/GPU** (`+33.6%` gross margin, `1.51×` cost coverage; `C=32`: **44–59 users/GPU**, `+41.3%` margin)
- `Dragha Small Engine w13b NVFP4 (C=24 PASS)`: **47–63 users/GPU** (`+44.8%` gross margin, `1.81×` cost coverage; `C=32`: **52–70 users/GPU**, `+50.4%` margin)
- `SGLang 1.0.1 FP8`: 32–43 users/GPU (`+20.0%` margin) · Prior `Dragha w10 FP8`: 22–30 users/GPU (`−17.0%`)

### 1.3 Real 77-Request Coding Agentic Suite (`18K → 425K`) & Cold `16K/256`

| Workload | Dragha `w13b` FP8 (Default) | Dragha `w13b` NVFP4 (Opt-In) |
|---|---|---|
| **Total Suite (77 reqs, 100% valid tool JSON)** | **77/77 OK · `139.0 s` · `73.7 GiB` VRAM** | **77/77 OK · `108.1 s` (`−22.2%`) · `61.5 GiB` VRAM** |
| `W1` Multi-Turn `18K–52K` (20 reqs) | `30.9 s` · `298.2 t/s` dec p50 · `145.8 ms` warm TTFT | `19.5 s` · `~348 t/s` dec p50 · `~82 ms` warm TTFT |
| `W2` DeepCtx `108K–121K` (12 reqs) | `32.2 s` · `296.5 t/s` dec p50 · `122.0 ms` warm TTFT | `31.2 s` · `~340 t/s` dec p50 · `~95 ms` warm TTFT |
| `W3a` Burst `C=2` (29 reqs) | `31.8 s` · `314.3 t/s` agg out · `143.0 ms` warm TTFT | `21.5 s` · `386.7 t/s` agg out · `128.9 ms` warm TTFT |
| `W3b` Burst `C=4` (8 reqs) | `12.0 s` · `415.1 t/s` agg out · `104.5 ms` warm TTFT | `6.9 s` · `509.4 t/s` agg out · `93.7 ms` warm TTFT |
| `W4` Ultra-Long `420K–425K` (8 reqs) | `32.1 s` · `15.63 s` cold / **`246.8 ms` warm (`63.3×`)** · `287.7 t/s` dec | `29.0 s` · `14.43 s` cold / **`234.8 ms` warm (`61.5×`)** · `310.2–341.9 t/s` dec |
| **Cold `16K/256` (`C=1`)** | **`513.7 ms` TTFT (`30.9K t/s`, `−80 ms` vs w10)** · `308.5 t/s` dec | **`471.9 ms` TTFT (`33.7K t/s`, ties vLLM `471.4 ms`)** · `363.5 t/s` dec |
| **1M-Token Context & 256K Completion** | **1,040,025-token prompt needle PASS** · **262,144-token exact completion PASS** | Same elastic NVFP4 KV (`5.98 GiB / 1M` tokens) |

### 1.4 Paired Quality Gates (`quality_ab_broad.jsonl` + `>2K` Sparse QSA)

| Candidate | Scope | `ΔNLL` | PPL Delta | Verdict | Notes |
|---|---|---:|---:|---|---|
| **Wave 13b FP8 Default** | 43-case (10,782 tok) + 4,341-tok `>2K` sparse | **`−0.001256`** (`−0.003543` sparse) | `−0.126%` | **PASS (Default)** | 4/4 needle, 5/5 tool JSON, 0 `<think>` leaks |
| **SM120 MXFP8 Prefill (`all_inner`)** | 43-case (10,782 tok) | **`−0.000203`** | `−0.020%` | **PASS (Default)** | 72 inner attn weights (layers 2–37, `M ≥ 256`, `1,148 MiB`) |
| **Wave 10 Promoted Lossless Stack** | 43-case (10,782 tok) | **`+0.000000`** | `+0.000%` | **PASS (Default)** | `mean_nll = 1.4104984464682535` (identical to 16 digits) |
| **Wave 13b NVFP4 Routed MoE** | 43-case (10,782 tok) + `>2K` sparse | `+0.008291` (`+0.016178` sparse) | `+0.833%` | **OPT-IN** | 3/4 needle, 5/5 tool/JSON, 16/16 coherent (`DRAGHAENGINE_MOE_WEIGHT_DTYPE=nvfp4`) |
| Target `lm_head` NVFP4 | 43-case (10,782 tok) | `+0.017485` | `+1.764%` | **FAIL (Rejected)** | 17.5× over `+0.001` gate; target `lm_head` stays exact BF16 |
| Shared Expert NVFP4 + MXFP8 `all` | 43-case (10,782 tok) | `+0.031600` | `+3.210%` | **FAIL (Rejected)** | Needle fell to 2/4; replaced by routed-MoE-only NVFP4 |

### 1.5 Sustained Multi-Wave Stability (`C=32×6` / `C=64×3`, 192 Requests, 0 Errors)

| Engine | Workload | OK / Err | TTFT p50 / p95 | TPOT p50 / p95 | Agg Output | TTFT / TPOT Drift | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dragha Small Engine (w10 FP4 KV)** | `C=32 × 6` | `192 / 0` | `1,049.9 / 1,432.3 ms` | `13.59 / 17.27 ms` | 1,594.8 tok/s | `−1.3% / +0.6%` | **54.1 GiB** |
| **Dragha Small Engine (w10 FP4 KV)** | `C=64 × 3` | `192 / 0` | `1,751.5 / 2,925.5 ms` | `19.46 / 26.07 ms` | 2,087.4 tok/s | `+47.9% / −5.8%` | **54.6 GiB** |
| `vLLM 0.35.0` (`FI + MTP-2`) | `C=32 × 6` | `192 / 0` | `700.5 / 1,071.2 ms` | `13.55 / 16.43 ms` | 1,698.6 tok/s | `+0.1% / −1.2%` | 87.9 GiB |
| `SGLang 1.0.1` (`NEXTN MTP-2`) | `C=32 × 6` | `192 / 0` | `1,084.4 / 1,197.5 ms` | `15.05 / 17.55 ms` | 1,560.3 tok/s | `−6.5% / +0.9%` | 87.9 GiB |
| `TensorRT-LLM 1.4.0rc7` (`MTP d3`) | `C=32 × 6` | `192 / 0` | `1,413.4 / 1,418.4 ms` | `16.28 / 26.16 ms` | 951.3 tok/s | `+0.1% / +1.9%` | 92.1 GiB |

---

## 2. Milestone Progression (Baseline → Wave 13b)

| Milestone | W4 425K Cold TTFT | W4 Decode | W4 Wall | 16K Cold TTFT | 16K Decode | Key Landed Engineering |
|---|---:|---:|---:|---:|---:|---|
| **G7e Baseline (`MTP-2`)** | `20,640 ms` | `242.4 t/s` | `167.9 s` | — | — | Initial SM120 profile; 0% W4 turn cache hits |
| **Dec 18 Capacity Ref** | `18,994 ms` | `253.8 t/s` | `167.9 s` | `641.5 ms` | `294.9 t/s` | Passed `1K C=48` SLO (`44.2 GiB` VRAM) before P1 prefix-cache fix |
| **Wave 3 (`D1 + P4d-3stage`)** | `17,678 ms` | `281.2 t/s` | `34.05 s` | — | — | P1 hybrid prefix-cache checkpoints (`4.93×` W4 wall cut) + private NVFP4 draft `lm_head` + BK128 3-stage MoE (`ΔNLL = 0.0`) |
| **Wave 9 Lossless Stack** | `17,674 ms` | `285.4 t/s` | `31.92 s` | — | — | `TMA2D` + `PACKGQA` + `PREP_FUSED` + `EVICT_FIRST` (`5.26×` W4 wall vs baseline, `ΔNLL = 0.0`) |
| **Wave 10 Promoted Stack** | `17,698 ms` | `285.9 t/s` | `31.93 s` | `593.7 ms` | `330.1 t/s` | Promoted defaults ON (`41/41` CUDA math PASS); `16K` TTFT `−7.4%`; `386.8 t/s` lossless `16K` decode with adaptive-k |
| **Wave 13b FP8 (Default)** | **`15,630 ms`** | **`287.7 t/s`** | **`32.1 s`** | **`513.7 ms`** | **`308.5 t/s`** | CUTLASS SM120 `.shared::cta` FP8 MoE + cuBLASLt autotuner + `uint4` split-1 GDN verify + selective inner MXFP8 shadows; **`1K C=64 PASS` (`2,685.0 t/s`)**, `ΔNLL = −0.001256` |
| **Wave 13b NVFP4 (Opt-In)** | **`14,430 ms`** | **`326.0 t/s`** | **`29.0 s`** | **`471.9 ms`** | **`363.5 t/s`** | Routed-MoE NVFP4 (`M ≥ 33` TC cutoff); **ties vLLM `16K` TTFT**, **`3,345.2 t/s` @ `C=64`**, **`4,205.2 t/s` @ `C=128`**, 77-req suite `108.1 s` (`−22.2%`) |

---

## 3. Blackwell (`sm_120a`) Kernel Architecture & Wave 13b Techniques

1. **`.shared::cta` CUTLASS SM120 FP8 Grouped GEMM (`libdragha_engine_cutlass_moe.so`, `csrc/cuda_shims/qwen_cutlass_moe_sm120.cu`):**
   - Direct `dlopen` invocation of CUTLASS SM120 `1×128 × 128×128` groupwise FP8 grouped GEMMs with exact `UMMA::Major::K` scales (zero weight repacking) and fused `BF16 → SwiGLU → FP8` quant epilogue (`qwen_cutlass_sm120_fc1_swiglu_quant_bf16`).
   - Enforces `ClusterShape=<1,1,1>` and `.shared::cta` TMA to avoid `sm_12x` `ptxas` local-spill traps: **`1.29×–1.43×` faster MoE (`M ≥ 256`), `0 B` spill, `0.999998` cosine parity, CUDA Graph capture `rc=0`**.
2. **Selective Inner-Layer MXFP8 Prefill Shadows:**
   - Caches `1.15 GiB` of native SM120 `VEC32_UE8M0` MXFP8 shadow weights strictly on the 72 inner attention projections (layers 2–37, prefill `M ≥ 256`) while keeping decode, edge layers (`0/1/38/39`), `lm_head`, Hyper-Connections, and shared experts in exact BF16 (`1.31×–1.75×` dense prefill at `689 TF/s`, `ΔNLL = −0.000203`).
3. **Dual-Pool Hybrid Prefix Cache + Zero-PCIe GPU Slab:**
   - Unifies paged QSA KV + INT8 indexer keys (**Pool A**) with GDN recurrent states, causal conv windows, and PLE history (**Pool B**) in `207–256` pre-allocated GPU VRAM slots, using a single 128-bit `uint4` batch D2D launch and `O(1)` `first_block_hash` prefilter (`63.3×` W4 warm TTFT speedup to `246.8 ms`, `89.6%` cache hit rate, `0` PCIe stalls).
4. **Private NVFP4 Draft `lm_head` + Exact BF16 Target Verify (`D1`):**
   - Gives the checkpoint-bundled `mtp.layers.0.*` drafter a private `273.8 MiB` full-vocabulary (`248,320`) NVFP4 `lm_head` while keeping target verification logits exact BF16, paired with CUDA Graph buckets scaled to `C=128` and lossless rejection sampling (`ΔNLL = 0.000000`, `+9.2%` decode).
5. **Single-CTA Bank-Conflict-Free GDN Verify (`uint4`, `split1_v8`):**
   - Dispatches 1 CTA per `(seq, head)` with 512 threads, padded `s_red[32][144]` SMEM (`20,016 B` = exact 2 CTAs/SM, 64 regs, `0 B` spill), and 128-bit `uint4` coalesced BF16 loads/stores when `batch * v_heads >= 256`, removing 8× CTA launches, global `o_tmp` traffic, and atomic barriers.
6. **QSA 1-Pass Streaming Top-K, Async INT8 K & PackGQA (`QP1`/`QP4`/`QP6`/`QD4`):**
   - Single-pass 2,048-entry SMEM streaming top-k (`DRAGHAENGINE_QSA_SELECT_1PASS=1`) + `cp.async` INT8 K staging (`DRAGHAENGINE_QSA_SCORE_ASYNC_K=1`) removes the second DRAM pass over `scores_scratch` (`−4.04%` W4 cold TTFT, bit-exact ties, `ΔNLL = 0.0`).
   - `PackGQA` folds 8 GQA query heads per CTA in `48 KiB` SMEM (`2 CTAs/SM`, `1.51×` dense prefix, `diffs=0`), paired with fused `qsa_prep_and_compress` (`QP6`) and `L2::evict_first` index streaming (`QD4`).
7. **Elastic VMM NVFP4 KV + Index-Resident Tiering:**
   - Stores paged KV in `E2M1 + E4M3/16` (`6,120 B/tok` with INT8 indexer = `5.98 GiB / 1M` tokens) via lazy CUDA VMM chunks with idle tail reclaim (`1,040,025`-token needle PASS on a single 96 GB GPU).
8. **Capture-Safe cuBLASLt Autotuner & Mixed GDN Split:**
   - Pins `CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET=15` (`188` SMs), hardware-times top-8 heuristic candidates guarded by `cudaStreamIsCapturing`, and separates 1-token decoders from 64-token GDN prefills with compacted `block_tables`.
9. **Routed-Only NVFP4 MoE Track (`DRAGHAENGINE_MOE_WEIGHT_DTYPE=nvfp4`, opt-in):**
   - Quantizes only routed MoE experts to Blackwell NVFP4 (leaving shared experts & edge dense layers intact) and lowers SM120 FP4 Tensor Core dispatch from `M ≥ 128` to `M ≥ 33` (`+44.2%` @ `1K C=64`, `4,205.2 t/s` @ `C=128`).

---

## 4. Runtime Subsystems & Control-Plane Primitives

- **VRAM-Scarcity Tandem Offload (`src/device/offload.rs`, `DRAGHAENGINE_PROFILE=low-vram`):**
  - Priority order: keep dense layers + shared experts + active KV resident in VRAM, spill cold routed MoE experts to pinned host RAM and NVMe disk shards (`DRAGHAENGINE_EXPERT_RESIDENCY`), optionally pack PLE into NF4 (`72 B/row`, `19.1 → 10.7 GiB` host RAM, `−21%` startup via `scripts/convert_ple_nf4.py`), and enable index-resident QSA tiered KV (`DRAGHAENGINE_QSA_TIERED_KV=auto`, `~1.13 KiB/tok` HBM at 1M context).
- **HeteroMoE (`src/perf/heteromoe/`):** Activation-aware CPU/GPU expert cost model and hot-expert residency planner (`100%` placement agreement in SM120 validation).
- **FastMM (`src/perf/fastmm/`):** Mixed accurate Strassen-Winograd / `<3×3×6:40>` fused CUDA GEMM planner over cuBLASLt with fail-closed numerical policy.
- **ServeCast (`src/engine/servecast/`, `POST /predict`):** 3-parameter iteration-time analytical model (`6.80%` TPOT MAPE on SM120), closed-workload simulator, conservative GPU hardware SKU adapter, and drift-guarded admission control (`>25%` drift reverts to measured decode curve).
- **DFlash2 Speculative Decoding (`src/model_executor/models/qwen4/dflash2.rs`, `scripts/dflash2_greedy_gate.py`):** Block drafter with lean GDN verify (record factors, replay accepted prefix), per-batch CUDA Graph pools, and greedy promotion parity gate.
- **Commercial Multi-GPU Engine (`B200`/`B300`):** For multi-GPU datacenter serving (including DeepSeek-V4.1 and Kimi-K3.1), contact **[info@dragha.ai](mailto:info@dragha.ai)**.

---

## 5. Verification & Reproducibility

### CPU-Only Tests (Zero GPU Required)
```bash
cargo test --lib -- --test-threads=1
cargo test --example genai_perf_server -- --test-threads=1
cargo test --test qwen4_golden_parity --test qwen4_engine_coverage -- --test-threads=1
```

### Live SM120 GPU Kernel & Benchmark Validation
```bash
# 1. Build all SM120a CUDA shims (install flashinfer-python==0.7.6.post1 for CUTLASS MoE)
DRAGHAENGINE_CUDA_ARCHS=120a bash scripts/build_cuda_shims.sh

# 2. Run live GPU math suite
DRAGHAENGINE_CUDA_SHIM_DIR="$(pwd)/build/release/cuda_shims" \
  cargo test --release --features cuda --test qwen4_cuda_math -- --test-threads=1

# 3. Run 4-engine uncached capacity sweep (SLO: TTFT p95 <= 2000 ms, TPOT p95 <= 50 ms)
python3 scripts/bench_concurrency_sweep.py \
  --url http://127.0.0.1:8000 --endpoint completions \
  --cells 1024/256,16384/256 --concurrencies 1,2,4,8,16,24,32,48,64 \
  --waves 2 --repeats 2 --warmup-waves 1 \
  --temperature 0 --top-p 1 --ignore-eos true \
  --mode capacity --slo-ttft-p95-ms 2000 --slo-tpot-p95-ms 50 --max-error-rate 0.01 \
  --out results_dragha_fp8.jsonl

# 4. Run paired 43-case broad quality gate (ΔNLL <= +0.001, 100% tool JSON)
python3 scripts/quality_ab.py \
  --cases scripts/quality_ab_broad.jsonl \
  --baseline-name ref --baseline-url http://127.0.0.1:8000 --baseline-model Qwen4-35B-A3B-FP8 \
  --candidate-name cand --candidate-url http://127.0.0.1:8001 --candidate-model Qwen4-35B-A3B-FP8 \
  --max-delta-nll 0.001 --min-tool-json-rate 1.0 \
  --out quality_ab_report.json
```
