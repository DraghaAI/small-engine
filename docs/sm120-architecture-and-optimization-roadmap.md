# SM120 (RTX PRO 6000 Blackwell) Architecture & Qwen4-35B-A3B Optimization Roadmap

This document synthesizes SM120 (`sm_120` / `sm_120a` / `sm_120f`, GB202) hardware
and ISA capabilities from NVIDIA's CUDA 13.5 / Blackwell Tuning Guide / PTX ISA 9.5
specifications and December 2026 SM120 optimizations across vLLM, SGLang (NVIDIA's
Qwen4-35B-A3B SM120 stack), TensorRT-LLM, FlashAttention, FlashInfer, and CUTLASS,
mapped directly onto DraghaEngine's measured RTX PRO 6000 Nsight Systems / Nsight
Compute profile and codebase (`csrc/cuda_shims/`, `src/`).

---

## 1. SM120 Hardware Profile vs Ada (`sm_89`) and Datacenter Blackwell (`sm_100`)

SM120 is **not** a scaled-down SM100. It pairs 5th-generation warp-synchronous
Tensor Cores with an Ada-sized per-SM cache/warp geometry scaled out to **188 SMs**
and **128 MiB L2**:

| Hardware Property | Ada (`sm_89`) | Datacenter Blackwell (`sm_100`) | **RTX PRO 6000 (`sm_120`)** | Impact on Qwen4 Kernels |
|---|---:|---:|---:|---|
| SMs / VRAM / L2 | 142 / 48 GiB / 96 MiB | 148-160 / 180 GiB HBM3e / 126 MiB | **188 SMs / 96 GiB GDDR7 / 128 MiB L2** | Small CTA grids (e.g., 32 GDN heads or 128 CTAs) underfill 188 SMs; 128 MiB L2 can hold hot states/weights |
| Sustained DRAM BW | ~860 GB/s | ~7.5 TB/s | **~1.6 TB/s** (1,454 GB/s measured copy) | Decode is strictly DRAM-bandwidth bound; redundant BF16/FP32 round-trips directly cost latency |
| Tensor Core ISA | 4th-gen `mma.sync` | 5th-gen async `tcgen05.mma` + TMEM | **5th-gen warp-sync `mma.sync.aligned`** (NO TMEM, NO `tcgen05`) | Operands feed from SMEM -> registers via `ldmatrix`, not TMEM; no 2-CTA cluster MMA |
| Native Block-Scaled MMA | None | `tcgen05` MXFP8/MXFP6/MXFP4/NVFP4 | **`mma.sync` `kind::mxf8f6f4` (`16x8x32`, UE8M0) & `kind::mxf4nvf4` (`16x8x64`, UE8M0/UE4M3)** | **2x FP8** and **4x FP4** peak math over BF16, with block scales applied inside Tensor Cores |
| Unified L1 + SMEM / SM | 128 KB (max 100 KB SMEM, 99 KB/CTA) | 256 KB (max 228 KB SMEM, 227 KB/CTA) | **128 KB** (max **100 KB** SMEM/SM, **99 KB / 101,376 B** per CTA) | A 98 KiB CTA gets only **1 CTA/SM (16.7% occ)**; staying <= 49.5 KiB unlocks **2 CTAs/SM** |
| Max Warps / Blocks / Regs per SM | 48 warps / 24 blocks / 64K regs | 64 warps / 32 blocks / 64K regs | **48 warps / 24 blocks / 64K regs** | At 2 CTAs x 256 threads (33% occ), each thread gets **128 regs** with zero spill |
| Cluster / TMA | None | Clusters <= 16, TMA multicast, `tile::gather4` | **TMA (`cp.async.bulk`) with `ClusterShape=<1,1,1>`**; NO multicast, NO `tile::gather4`, NO `redux.sync.f32` | **Critical pitfall:** `.shared::cluster` TMA on `sm_12x` triggers a `ptxas` syscall fallback inflating per-thread stack to ~14.6 KB and pinning GiBs of local memory. Always use `.shared::cta` |

### Key SM120 ISA Features (PTX 8.6-9.5)

**Available on CUDA 13.0 / driver r580+ (`sm_120a` / `sm_120f`, PTX <= 9.0):**
1. **Warp-synchronous block-scaled MMA:**
   - `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.<A>.<B>.f32.ue8m0` for any Cartesian pair of `{e4m3, e5m2, e3m2, e2m3, e2m1}` (`VS=32`). Note: `.e2m1` in `kind::mxf8f6f4` lives in bits `[5:2]` (`0b00ABCD00`), requiring `v << 2` after `ldmatrix...b4x16_p64`.
   - `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::{2X,4X}.m16n8k64.row.col.f32.e2m1.e2m1.f32.{ue8m0,ue4m3}` (densely packed nibbles, no shift).
   - `{bid, tid}` selector registers allow packing 4 consecutive K-block scales into one `uint32_t` register and stepping across 4 K-tiles without extra LDS/shuffles.
2. **256-bit global loads/stores (`ld.global.v8.f32`, `st.global.v8.f32`, `ld.global.v4.u64`) + `L1::evict_last.L2::256B`:** halves LSU issue pressure and pins hot states/weights in the 128 MiB L2 (while `evict_first` prevents streaming expert weights from thrashing L2).
3. **Hardware sub-byte `cvt` and 8-bit `ldmatrix`/`stmatrix`:**
   - `cvt.rn.f16x2.e2m1x2`, `cvt.rn.satfinite.e2m1x2.f32`, `cvt` for `ue8m0x2 <-> bf16x2`.
   - `ldmatrix.m8n16.b8x16.b4x16_p64` (hardware 4-bit -> 8-bit unpack from SMEM).
   - Native transposed 8-bit `ldmatrix.m16n16.b8` (enables FP8 attention without V-cache repacking, per FlashAttention PR #2980).
4. **Packed FP32 (`f32x2` - `__ffma2_rn` / `__fmul2_rn` / `__fadd2_rn`):** 2x FP32 ALU issue throughput for non-TC work (RMSNorm, scale promotions, scatter-combine, online softmax).
5. **Programmatic Dependent Launch (PDL - `griddepcontrol`):** overlaps kernel N epilogue with kernel N+1 prologue address math and weight prefetching.
6. **On-device `tensormap.replace` + `setmaxnreg` + `clusterlaunchcontrol.try_cancel` (CLC):** warp-specialized register reallocation (e.g., 40 regs for DMA warp, 232 regs for MMA warps), hardware persistent work-stealing, and in-kernel MoE TMA descriptor updates.

**Unlocked by driver r590-r595+ (PTX 9.1 / 9.2 on `sm_120f`):**
- Direct hardware `cvt` between `.bf16x2` and `.e4m3x2 / .e5m2x2 / .e2m1x2` (removes intermediate FP32/FP16 conversion).
- Packed 8-bit/16-bit SIMD (`add/sub/min/max` on `.s8x4/.u8x4/.u16x2/.s16x2`).
- `scale_vec::4X.ue8m0` (`VS=16` MXFP4, PTX 9.1 / CUDA 13.1+).

---

## 2. Measured Qwen4-35B-A3B-FP8 Bottlenecks on RTX PRO 6000

Grounded in `docs/perf-gpu-roofline.md`, `docs/perf-benchmark-resume-notes-20261218.md`, and `HANDOFF.md`:

- **QSA geometry in `Qwen4-35B-A3B-FP8` (`src/hugging_face/config.rs`, `mtp.rs`):** **10 target `full_attention` (QSA) layers** (every 4th layer, interleaved 3:1 with 30 GDN `linear_attention` layers) + **1 native MTP QSA layer** (`mtp.layers.0`, `qsa_layer_idx = 10` in Pool A). Main attention is **8:1 GQA** (`16 Q / 2 KV`, `head_dim = 256`, `rotary_dim = 64` interleaved MRoPE, zero-centered `(1+w)` Q/K RMSNorm, per-head sigmoid output gate). The sparse indexer is **4:1 MQA** (`4 Q / 1 KV`, `idx_head_dim = 128`, `compress_ratio = 4`, `indexer_budget = 2,048` tokens -> `top_groups = 512` groups + `causal_len % 4` tail, `dense_bypass_len = 2,048`, ReLU-summed across 4 heads with exact descending-score / ascending-group tie order).
- **16K Prefill gap vs vLLM:** DraghaEngine `641 ms` (`24.8K tok/s`) vs vLLM `492 ms` (`32.3K tok/s`) — **~26% gap**. On `1K–16K` prompts, the `<= 2,048` dense prefix runs `qsa_fa4_prefill_kernel` (`qwen_attn_qsa.cu:4275`) with `grid.y = q_heads = 16` (`BM=64, BN=16`, `64 KiB` SMEM -> 1 CTA/SM), fetching and software-dequantizing every KV tile **8x redundantly** across the 8 GQA query heads.
- **W4 cold 420K prefill breakdown (20.12 s GPU active / 21.11 s wall; QSA total = `4.68 s` / 23.3%, tied with routed MoE GEMMs):**
  1. **Routed FP8 MoE GEMMs + scatter-combine:** `4.69 s + 0.85 s = 5.54 s` (~27.5%). FC1/FC2 measured only **24.9% / 22.8% Tensor pipe active** (BK128 already cut synthetic W4 TTFT by **-5.68%** and lifted 8K/16K prefill by **+8.8% / +7.3%**).
  2. **QSA Indexer score + exact top-k select:** `2.74 s` (~13.6%). Score uses **90–98 KiB SMEM/CTA -> 16.7% occupancy (1 CTA/SM)**, **35.6% DRAM**, **32.0% Tensor active** (BF16 `m16n8k16`); baseline 2-pass select is **92.9% DRAM-bound** (`1,483 GB/s`, `5.29 GB/sample` reading materialized `scores_scratch`; 1-pass select + async INT8 K staging already cut W4 cold TTFT by **-4.04%**).
  3. **QSA FP4 sparse attention (S33):** `1.94 s` (~9.6%). Only **8.1% DRAM** and **31.4% Tensor active** (FP16 `m16n8k16` + per-tile E2M1->FP16 ALU unpack + 2-`d_warp` `s_qk` SMEM barrier + 50% empty `m16` rows at `kQRows=8`).
  4. **Dense projections (2 largest variants alone):** `3.46 s` (~17.2%).
  5. **Hyper-connections (81 calls/forward), GDN chunk prefill, QSA 3–4-launch prep/compress, norms/quant:** ~6.4 s.
- **MTP-2 Decode breakdown at C=1 (`10.61 ms/step`):**
  - **Draft (2 steps):** `2.325 ms` (**22%**) — dominated by reading the **1.02 GB BF16 `lm_head`** (`248,320 x 2,048`) once per draft step (MTP draft step 1 already reuses step 0's QSA indices via `DRAGHAENGINE_MTP_INDEX_SHARE=true`).
  - **Target verify (3 tokens):** `8.081 ms` (**76%**) — DRAM-bandwidth and launch-overhead bound across target `lm_head` (1.02 GB), active routed experts (8 experts x 40 layers), dense/HC projections, GDN recurrent verify, and **QSA target verify across 10 layers** (which currently treats `total_q = 3 * B` as independent decode sequences — reading sparse KV **3x redundantly**, launching **50 `indexer_select_mc_*` kernels** above 16K context + **30 prep/compress kernels**, and falling back to non-TC scalar split-KV when `KV = fp8` or `fp8k_fp4v`).
  - **Snapshot/rollback/catch-up:** `0.20 ms` (~2%).

---

## 3. Decode Optimization Recommendations (Ranked)

### D1. Private Full-Vocab NVFP4 Draft `lm_head` (Lossless: Delta-NLL = 0.0)
- **Why:** Under MTP-2, the 1.02 GB BF16 `lm_head` is read 3x per decode step (~712 us/read at 1.6 TB/s; ~27% of a C=1 step). Keeping the target `lm_head` in **exact BF16** while giving **only the MTP drafter** a private runtime-quantized **NVFP4 copy (~0.27 GiB)** preserves the exact target output distribution (`Delta-NLL = 0.0`) and full 248,320 vocabulary (avoiding the 6.6 pp acceptance loss seen with 32K hot-vocab truncation).
- **External evidence:** Both vLLM PR #73784 and SGLang PR #58047 landed this for `Qwen4-35B-A3B-FP8` on RTX PRO 6000 SM120. vLLM measured **+15.0% C=1 decode** (`233.2 -> 268.1 tok/s`), **+16.9% C=2**, **+8.8% C=4**, **+6.9% C=8**, **+4.8% C=16**, **+3.3% C=32**, **+3.2% C=64**.
- **Codebase touchpoints:** Reuse existing `qwen_quantize_bf16_to_nvfp4_dense` (`csrc/cuda_shims/qwen_gemm_moe.hpp:170`) and `qwen_lm_head_nvfp4_argmax` (`csrc/cuda_shims/qwen_ops.cu:6614`), wired into `src/model_executor/models/qwen4/mtp.rs` behind an opt-in flag first, then promote after ABBA + quality validation.

### D2. SM120 Hyper-Connection (HC) Layer-Boundary Fusion + PDL
- **Why:** Qwen4-35B-A3B executes **81 HC calls per forward pass** (40 layers x 2 mixes + final mixer). Running `hc_combine`, `RMSNorm`, `hc_mix_down`, and `hc_mix_up` as separate launches wastes `[M, 4*2048]` BF16 DRAM round-trips and adds 40-80 launch boundaries per step.
- **External evidence:** SGLang PRs #55375 and #55378 fold `hc_combine` into the next stage's norm + down GEMV (computing the 4 inject dots as extra rows of the down GEMV) with PDL weight prefetching before `griddepcontrol.wait`. For prefill (`M > 32`), vLLM PR #73348 fused `hc_up_gate_mix` on SM120 and cut **8K prefill TTFT by -2.8%** (`6.8 ms` saved across 81 calls).
- **Codebase touchpoints:** `csrc/cuda_shims/qwen_ops.cu` (`hc_inject_norm_*`, `hc_mix_down_splitk_kernel`, `hc_mix_up_reduce_splitk_kernel`).

### D3. GDN Target Verify 8-Column Value Tiles + One-Pass Verify Conv
- **Why:** Qwen4 has 32 GDN value heads (`K=V=128`). 32-column tiles produce only 128 CTAs — leaving 60 of 188 SMs idle during MTP verify. Dropping to 8-column tiles (`BV=8`) is bit-identical and launches 512 CTAs to saturate all 188 SMs (SGLang PR #55370).
- **Codebase touchpoints:** Audit `csrc/cuda_shims/qwen_gdn.cu` (`gdn_recurrent_decode_split8_kernel`, `launch_gdn_recurrent_decode_impl`) to ensure MTP-2 verify (`T=3` rows/seq) hits `split8` + `LDG.256` (`ld_global_l2persist_v8_f32`), and fuse multi-token verify causal conv + PLE verify conv into one pass (per SGLang PR #55489).

### D4. Low-M (1..64 Rows) Fused Persistent MoE Decode / Verify & Skinny Dense GEMM Plans
- **Why:** At C=1..16 decode and MTP-2 verify (`M = 3..48`), separate router/route/FC1/SwiGLU/FC2 launches and non-optimal cuBLAS heuristics underutilize 188 SMs and thrash the 128 MiB L2.
- **External evidence:** TensorRT-LLM PR #24188 fuses `1..128`-row SM120 MoE into 2 launches (single-launch fused router + persistent FC1+SwiGLU+FC2) with shared expert on a side stream; SGLang PR #55372 and vLLM PR #75631 add PDL-enabled split-K skinny GEMV/GEMM plans tuned for Qwen4-35B-A3B's 19 dense shapes at `M <= 16`.
- **Codebase touchpoints:** `csrc/cuda_shims/qwen_moe_fp8.cuh` (`moe_regime_a_fused_kernel`, `moe_regime_b_bm16_bk128_kernel`), `csrc/cuda_shims/qwen_gemm_moe.cpp` (Regime A/B crossover + `ld_global_evict_first_v4_u64` streaming hints for expert weights so they don't evict KV/GDN states from L2), and `csrc/cuda_shims/qwen_dense_fp8.cuh`.

### D5. Hybrid Prompt-Lookup / Suffix-Automaton Speculative Drafting with MTP-2
- **Why:** Agentic coding workloads contain frequent verbatim copies (JSON tool schemas, file paths, code blocks). Zero-weight n-gram suffix lookup yields free accepted tokens with zero extra weight reads.
- **Codebase touchpoints:** `src/engine/spec_prompt_lookup.rs` (`DRAGHAENGINE_PROMPT_LOOKUP_SPEC=1`) is already implemented; benchmark it alongside MTP-2 on `agentic_suite_colab.jsonl.gz`.

### D6. QSA MTP-2 Target-Verify & Split-KV Decode Overhaul (Detailed in Section 7.3, `QD1–QD5`)
- **Why:** Across 10 target QSA layers + 1 MTP QSA layer, MTP-2 verify (`cuda_backend.rs:15280-15470`) currently scores/selects all `K+1 = 3` verify tokens independently, launches a **5-kernel `indexer_select_mc_*` chain per layer (`55 launches/step` above 16K context)**, reads sparse KV **3x redundantly** by passing `total_q = 3 * B` as independent batch rows to `qsa_split_kv_decode`, and silently drops out of Tensor Cores into scalar warp-per-Q-head `qsa_split_kv_decode_kernel` whenever `DRAGHAENGINE_KV_CACHE_DTYPE` is `fp8` or `fp8k_fp4v` (`qwen_attn_qsa.cu:4513-4515`).
- **SM120 Fix:** Co-process all `K+1 = 3` verify queries (`24` Q rows = `3 x 8` GQA heads) over shared/union sparse KV tiles (**up to 3x less verify KV traffic**, `QD1`), collapse `55 -> 11` top-k launches via tuned `1pass` crossover + single-launch cooperative/CLC radix top-k (`QD2`), extend `qsa_split_kv_decode_tc_kernel` to native SM120 FP8 `m16n8k32` for `fp8` / `fp8k_fp4v` KV with context-bounded split counts (`QD3`), group `(4 MQA heads x 3 verify queries = 12 rows)` into Tensor-Core `m16n8k32` Split-K verify scoring with `L2::evict_first` (`QD4`), and overlap cold tiered-KV DMA across the 3 intervening GDN layers (`QD5`).

---

## 4. Prefill Optimization Recommendations (Ranked)

### P1. Fix W4 Hybrid Prefix-Cache Miss Defect (`src/engine/llm_engine.rs`)
- **Why:** On Dec 18 real-agentic runs, W4 turns #2-#8 hit **0.00% cache** (`167.9 s` wall vs `~36 s` if cached — **>4.5x speedup** on W4).
- **Root cause:** `prepare_hybrid_prefix_cache_before_schedule` (`src/engine/llm_engine.rs:1388`) requires exact all-or-nothing slice equality `prompt_tokens[..plen] == e.tokens[..]`. A 1-2 token chat-template tail difference or missing intermediate checkpoint invalidates all ~420K cached tokens.
- **Fix:** Capture periodic hybrid checkpoints (e.g., every 16K/32K tokens) and match longest-common-prefix checkpoints rather than only full-turn exact slices.

### P2. QSA Indexer Score + Exact Top-K Select Overhaul (`2.74 s` = 13.6% of W4; Detailed in Section 7.2, `QP1–QP3`, `QP6`)
Four SM120 upgrades in `csrc/cuda_shims/qsa_indexer.cuh` and `csrc/cuda_shims/qwen_attn_qsa.cu`:
1. **Bit-exact non-`I2F` INT8 K unpack + async INT8 K staging + 1-pass streaming top-k (`P2a` + `QP1`, `-4.04%` W4 TTFT confirmed):** Quarter-rate `I2F` casts were replaced with full-rate `word ^ 0x80808080` -> `prmt.b32` into `0x4B000000` (`2^23`) -> `FADD -(2^23 + 128)` (TRT-LLM PR #22779, default ON). Together with `DRAGHAENGINE_QSA_SCORE_ASYNC_K=1` (`cp.async` raw-K staging) and `DRAGHAENGINE_QSA_SELECT_1PASS=1` (2048-entry SMEM threshold compaction), ABBA confirmed **-4.04% W4 cold TTFT** at **`Delta-NLL = 0.0`** (`src/environ.rs:559-560` implies both in `Perf`; finish legacy `perf_gate.py` and promote raw C++ defaults).
2. **Epilogue-fused in-score strip partial top-k (`QP2`, replacing unfused `P2c`):** Wave 2/follow-up microbenchmarks (`benches/sm120_p2c_strip_bench.cu`) proved a standalone 2-kernel `strip_topk` is 6–8x slower than `1pass` because it still writes and re-reads `5.29 GB/sample` of FP32 `scores_scratch`. Fusing ReLU-zero skipping (`score > 0.0f`, discarding ~70% zeros) + warp/SMEM streaming top-k compaction directly into `indexer_score_paged_tiled_opt_*`'s epilogue eliminates `scores_scratch` DRAM round-trips (`Delta-NLL = 0.0`).
3. **Native SM120 INT8/FP8 `m16n8k32` Indexer Score at full `kBM=64` in `<= 43.5 KiB` SMEM (`QP3`, replacing `kBM=32` `P2b`):** Naive `SMEM48` (`kBM=32, kBN=32`) regressed W4 TTFT by `+4.7%` because halving `kBM` halved K-tile reuse across queries. Pre-quantizing `q_idx` (`[Q, 4, 128]`) once to INT8+scale (or FP8 E4M3) cuts `sQ` from `64 KiB -> 32 KiB` *without* shrinking `kBM=64`, eliminates `16 KiB` BF16 `sK` + `convert_raw_to_sk()`, and fits double-buffered `sRawK[2][32][128]` (`8 KiB`) + scales + driver carveout in **~43.5 KiB <= 49.5 KiB/CTA** — unlocking **2 CTAs/SM (33.3% occupancy)** and **2x Tensor Core throughput** (`s32.s8.s8.s32` / `e4m3` `m16n8k32`).
4. **Single-kernel QSA prep + KV scatter + group-4 `k_idx` compression (`QP6`):** Collapse `qsa_prep_kv_store_impl`'s 3–4 launches/layer (including `compute_compressed_bases_indexed_kernel<<<1, 1>>>`) into one PDL-enabled kernel across all 11 QSA layers.

### P3. Upgrade QSA Dense-Prefix FA4 (`1K–16K`) & Sparse FP4 Attention (`1.94 s` = 9.6% of W4; Detailed in Section 7.2, `QP4–QP5`)
- **Why:** (a) On `<= 2,048` dense-prefix tiles (`1K–16K` prompts), `qsa_fa4_prefill_kernel` launches 16 Q-head CTAs for 2 KV heads, reading and dequantizing KV **8x redundantly** in BF16 `m16n8k16` (`64 KiB` SMEM, 1 CTA/SM). (b) On `> 2,048` sparse tokens, `qsa_sparse_per_query_gqa_tc_fp4_s33_kernel` (`csrc/cuda_shims/qwen_attn_qsa.cu:2156`) unpacks E2M1 -> FP16 in ALU registers per tile, splits `D=256` across 2 `d_warp`s with a `s_qk` `__syncthreads()` barrier, leaves 50% of `m16n8` rows empty (`kQRows = 8`), and runs half-rate FP16 `m16n8k16` (8.1% DRAM, 31.4% TC active).
- **SM120 Hardware Fix:**
  - **`PackGQA` (`grid.y = kv_heads = 2`) + FP8 `m16n8k32` in `qsa_fa4_prefill_kernel` (`QP4`):** Fold the 8 GQA heads into `BM=64` (`8 Q_pos x 8 Q_heads`) with compressed `BN=32/64` KV staging (`<= 48 KiB` -> **2 CTAs/SM**), cutting dense-prefix KV memory/unpack work by **8x** to attack the 16K vLLM TTFT gap.
  - **Exact-scale native NVFP4 `QK^T` (`kind::mxf4nvf4.scale_vec::4X.m16n8k64.e2m1.e2m1.f32.ue4m3`, `QP5a`):** Matches QSA NVFP4 KV's `VS=16 UE4M3` layout natively (**1,656.2 TFLOP/s** verified in `benches/sm120_qsa_mxf4_bench.cu`, **4x** FP16 TC peak), executing `D=256` on a single warp without ALU unpack or the `s_qk` barrier (gated on 43-case `Delta-NLL <= +0.001`).
  - **Lossless-Q FP8 `m16n8k32` + transposed 8-bit `ldmatrix.m16n16.b8` + 2-query `m16` packing (`QP5b`):** Keeps `Q` and softmax `P` in FP8 E4M3 (**2x** TC FLOPS over FP16, zero V repack per FlashAttention PR #2980; pairs cleanly with `fp8k_fp4v`) while packing 2 adjacent queries (`2 x 8 = 16` rows) to fill 100% of `m16` and share overlapping L2 KV lines.

### P4. Complete the SM120 FP8 / MXFP8 MoE Prefill Pipeline (`5.54 s` = 27.5% of W4)
- **Near-term (unmodified FP8 checkpoint, `Delta-NLL = 0.0`):**
  - Decide promotion of `DRAGHAENGINE_MOE_FP8_PREFILL_BK128=all` based on the real-agentic ABBA results.
  - Gate `DRAGHAENGINE_MOE_SCATTER_F4=1` + `DRAGHAENGINE_MOE_F32X2_PACKED=1` against the `0.85 s` scatter-combine pass.
  - Add **TMA (`cp.async.bulk` with `.shared::cta` only!) + warp specialization (`setmaxnreg`)** to `qwen_moe_fp8_bk128.cuh` to hide barrier/memory-dep stalls.
  - Fuse **SwiGLU + 1x128 FP8 quant** into FC1's epilogue to eliminate the intermediate BF16 write and standalone `moe_quant_1x128_fp8_kernel`.
- **Research track (additive MXFP8 sidecar checkpoint):**
  - `qwen_moe_mxfp8.cuh` already measured **887.65 TFLOP/s** of native `kind::mxf8f6f4` `m16n8k32` MMA issue on RTX PRO 6000. Convert a copy of `Qwen4-35B-A3B-FP8` with `scripts/convert_mxfp8.py`, verify broad paired `Delta-NLL <= +0.001` + needle/tool parity, and only then wire grouped MXFP8 MoE with offline `128x4` swizzled UE8M0 scales.

### P5. Dense FP8 Prefill Projections (`3.46 s` = 17.2% of W4) & GDN Chunk-Parallel Cutoff
- **Dense FP8 GEMMs (`csrc/cuda_shims/qwen_dense_fp8.cuh`):** Audit `M >= 1024` prefill dense projections to route them to 3-stage `BK=128` TMA or SM120 `cuBLASLt` `FP8xFP8` (883 TFLOP/s roofline vs 452 TFLOP/s BF16).
- **GDN chunk-parallel cutoff (`csrc/cuda_shims/qwen_gdn.cu`):** Verify single-prefill chunk-parallel threshold (vLLM PR #74853 saved **-4.5% TTFT at 8K** by lowering the single-prefill cutoff from `8192 -> 4096`) and ensure `LDG.256`/`STG.256` and Tensor Core WY solve are active.

---

## 5. Recommended Execution Order & Gates

Every candidate must pass our pre-registered promotion gates on an exclusive full RTX PRO 6000:
- **Quality gate:** Broad 43-case paired `Delta-NLL <= +0.001` (target `0.0` for lossless/bit-exact changes), zero lost needle or tool-JSON passes, plus 425K long-context retrieval verification.
- **Performance gate:** Matched ABBA (`baseline / candidate / candidate / baseline`), >3% target improvement with both adjacent pairs improving and no >3% regression on C=1/C=64 decode or prefill guards, plus `ptxas -v` verification of **0 B stack / 0 B local spill** (`.shared::cta` compliance on `sm_120a`).

1. **Completed / Ready Wave 1–3 Promotions:** Keep `P4a` (`DRAGHAENGINE_MOE_FP8_PREFILL_BK128=all`), `P1` (hybrid prefix-cache checkpoints), and `P2a` (non-`I2F` INT8 unpack) default ON; promote Wave 3 ABBA winners **`D1` (`DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4=1`) + `P4d-3stage` (`DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT=3`)** (`-6.36%` wall, `+9.22%` decode p50, `Delta-NLL = 0.0`).
2. **Next-Wave QSA Priority Tier 1 — Prefill TTFT First (`16K` vLLM Gap & `425K W4` Cold `4.68 s`; Section 7.2):**
   - **Step 2a (Bit-exact, `Delta-NLL = 0.0`):** `QP1` (finish legacy `perf_gate.py` + flip raw C++ defaults for `SELECT_1PASS` + `SCORE_ASYNC_K`, `-4.04%` W4 TTFT) -> `QP4` (`PackGQA` `grid.y=kv_heads` + compressed staging in `qsa_fa4_prefill_kernel` for `1K–16K` TTFT) -> `QP2` (epilogue-fused in-score strip partial top-k removing `5.29 GB/sample` `scores_scratch` traffic) -> `QP6` (1-kernel fused QSA prep + KV scatter + group-4 `k_idx` compress).
   - **Step 2b (`Delta-NLL <= +0.001`-gated SM120 native Tensor Core):** `QP3` (full-`kBM=64` INT8 `s32.s8.s8` / FP8 `e4m3` `m16n8k32` indexer score in `<= 43.5 KiB` SMEM -> 2 CTAs/SM) -> `QP5` (`S33` sparse attention upgrade: `QP5a` native `mxf4nvf4.scale_vec::4X.ue4m3` `m16n8k64` vs `QP5b` lossless-Q FP8 `m16n8k32` + transposed `ldmatrix.m16n16.b8` + 2-query `m16` packing).
3. **Next-Wave QSA Priority Tier 2 — MTP-2 Target-Verify, Decode & Concurrency (`QD1–QD5`; Section 7.3):**
   - `QD2` (collapse `55 -> 11` `indexer_select_mc_*` launches/step via tuned `1pass` crossover + 1-launch cooperative/CLC top-k) -> `QD1` (multi-query `K+1=3` shared-KV split-KV verify + gated `DRAGHAENGINE_QSA_VERIFY_INDEX_SHARE=1`) -> `QD3` (native FP8 `m16n8k32` TC split-KV decode for `fp8` / `fp8k_fp4v` KV + dynamic `choose_split_kv_count`) -> `QD4` (TC `m16n8k32` `12`-row verify indexer score + `L2::evict_first`) -> `QD5` (zero-sync 3-GDN-layer-lookahead async tiered QSA KV).
4. **Non-QSA SM120 Follow-Ups:** Integrate validated 2D `CUtensorMap` (`CU_TENSOR_MAP_SWIZZLE_128B`, 2 CTAs/SM) into `bk128` MoE (`P4c-2D`), wire real-checkpoint MXFP8 sidecar MoE with `128x4` swizzled `UE8M0` scales (`P4e`), and evaluate `FP8 block-128` offline dense pack (`P5a`) with `cuBLASLt FP8xFP8`.

---

## 6. Measured Implementation & Validation Results (Dec 19, 2026 — RTX PRO 6000 Blackwell, `sm_120a`, CUDA 13.5)

All benchmarks ran on an exclusive RTX PRO 6000 Blackwell Server Edition (188 SMs, 97,887 MiB VRAM, driver 580.196.11) using `agentic_suite_colab.jsonl.gz` (`W1, W2, W3a, W3b, W4`, 77 requests, `--reasoning-effort high --max-tokens 1536 --mtp-spec-steps 2 --load-format cuda`). Quality checks used `scripts/quality_ab_broad.jsonl` (43 cases, 10,782 scored tokens, paired against the exact BF16 baseline).

### 6.1 Roadmap Status Matrix (D1–D6, P1–P5, QSA Wave 1)

| Item | Flag / Location | Status | Key Measured Result | Recommendation |
|---|---|---|---|---|
| **D1** | `DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4=1` (`src/model_executor/models/qwen4/mtp.rs`, `cuda_backend.rs`) | **PASSED ABBA + Quality** | 273.8 MiB private NVFP4 draft `lm_head` (target stays exact BF16). Wave 2: **-10.50% wall**, **+10.01% dec p50** (`254.3 -> 279.8 t/s`). Wave 3 ABBA (`D1 + P4d-3stage`): **-6.36% wall**, **+5.83% agg t/s**, **+9.22% dec p50** (`253.4 -> 276.7 t/s`), **ΔNLL = 0.0**, needle 3/4, tool JSON 5/5. | **Promote** (opt-in flag verified ready) |
| **D2** | `hc_prefill_act_fused_vec8_kernel` + PDL (`csrc/cuda_shims/qwen_ops.cu`) | Built & tested | `libdragha_engine_ops.so` rebuilt for `sm_120a`; `qwen4_cuda_math` **41/41 PASS**. | Keep |
| **D3** | `L1::evict_last.L2::256B` (`qwen_dflash2.cu`) + `split8` (`qwen_gdn.cu`) | Built & active | `split8` (256 CTAs) already default on for `batch=1` / `seqs * v_heads <= 48`. `qwen4_cuda_math` **41/41 PASS**. | Keep |
| **D4** | `evict_first` low-M MoE (`qwen_gemm_moe.cpp:2258`) | Already active | Streaming `evict_first` enabled for `tokens == 1` on SM120. | Keep |
| **D5** | `DRAGHAENGINE_PROMPT_LOOKUP_SPEC=1` (`src/engine/spec_prompt_lookup.rs`) | Tested (Wave 2) | `w2_all_d5` vs `w2_all`: W3a dec p50 `247.9 -> 264.2 t/s` (+6.6%), W1 `298.4 -> 294.4`, W4 `282.2 -> 277.6`. | Keep opt-in |
| **D6** | QSA MTP-2 verify & split-KV overhaul (`qwen_attn_qsa.cu`, `cuda_backend.rs`) | Planned (Tier 2) | Audit identified 3x verify KV reload, 55-launch `mc_*` chain (`>16K`), and non-TC scalar fallback on `fp8` / `fp8k_fp4v` split-KV decode. | **Execute `QD1–QD5`** (Sec. 7.3) |
| **P1** | Widened 256-tok `turn_boundary` + sparse 32K checkpoints >=64K (`src/engine/llm_engine.rs`) | **Active & Verified** | 15/15 prefix-cache unit tests PASS. W4 cache hit **87.44%** (vs 0.00% on Dec 18 turns #2–#8), warm TTFT p50 **279.3 ms** (**64.1x** cold-to-warm), W4 wall **34.05 s** (vs 167.9 s, **4.93x** faster). | **Keep default ON** |
| **P2a** | Non-`I2F` exact INT8 unpack (`qsa_indexer.cuh`) | **Active & Verified** | Zero remaining `static_cast<float>(static_cast<int8_t>(...))` in `qsa_indexer.cuh`. | **Keep default ON** |
| **QSA-W1** | `DRAGHAENGINE_QSA_SELECT_1PASS=1` + `DRAGHAENGINE_QSA_SCORE_ASYNC_K=1` (`qsa_indexer.cuh`, `src/environ.rs:559-560`) | **PASSED ABBA + Quality** (`Perf`-implied) | ABBA (`reports/gpu_roofline/qsa-confirm/`): **-4.04% W4 cold TTFT** (`20.44 -> 19.63 s`, pairs `-4.06% / -3.90%`), 0 regressions >3%, **ΔNLL = 0.0** (10,782 tok), 432K retrieval pass (`20.83 -> 19.83 s`). Legacy `perf_gate.py` paused mid-run. | **Finish legacy gate & flip C++ default** (`QP1`, Sec. 7.2) |
| **P2b** | `DRAGHAENGINE_QSA_SCORE_SMEM48=1` (`kBM=32, kBN=32`) | Tested (Wave 2) | 49,152 B SMEM (2 CTAs/SM), `qsa_indexer` 4/4 PASS, **but** W4 cold TTFT `17,910 -> 18,751 ms` (+4.7% slower) due to halved tile reuse. | Keep OFF -> **Replace with full-`kBM=64` INT8/FP8 `m16n8k32` (`QP3`)** |
| **P2c** | `DRAGHAENGINE_QSA_SELECT_STRIP_TOPK=1` (`qsa_indexer.cuh`) | Tested (Wave 2 + fix) | Bit-exact on 425K unit tests; fixed parallel tie/zero hist (`14/14` QSA tests PASS), **but** unfused 2-kernel path still reads full `scores_scratch` (`6–8x` slower than `1pass`). | Keep OFF -> **Fuse into score epilogue (`QP2`)** |
| **P3** | `qwen_attn_qsa_mxf8.cuh` + `benches/sm120_qsa_mxf4_bench.cu` | Hardware-verified primitives | Both `mxf8f6f4` (`e4m3 x e2m1`) and exact-match `mxf4nvf4.scale_vec::4X.ue4m3` (`e2m1 x e2m1`, **1,656.2 TFLOP/s**) verified **0 B stack, 0 B spill, `max_rel=0.000e+00 PASS`**. | **Integrate `QP4` (`PackGQA` FA4) + `QP5` (`S33`)** (Sec. 7.2) |
| **P4a** | `DRAGHAENGINE_MOE_FP8_PREFILL_BK128=all` (`qwen_moe_fp8_bk128.cuh`) | Default ON | Exact Qwen4-35B-A3B bench (`M=8192 top-8, 256 experts`): FC1 `bk128<3>` **0.676 ms (406.7 TFLOP/s)**, FC2 `bk128<3>` **0.649 ms (211.7 TFLOP/s)**. | **Keep default ON** |
| **P4c** | `qwen_moe_fp8_bk128_tma.cuh` (`.shared::cta` TMA + `setmaxnreg`) | Verified, **10x slower** | **0 B stack, 0 B spill, 128 regs, bit-exact** (`FC1 max_rel=2.383e-07`, `FC2 0.000e+00`). Exact-shape bench: **38.4 TFLOP/s** vs `406.7 TFLOP/s` because 1D row-by-row `cp.async.bulk` + 1 CTA/SM lacks 2D `CUtensorMap`, XOR swizzle, and 2 CTAs/SM. | Keep OFF |
| **P4d** | `DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT={1,2,3}` (`qwen_moe_fp8_bk128.cuh`) | **PASSED ABBA + Quality** | Upgraded to 3-stage `s3` reusing `smem_raw` (0 extra SMEM, `diffs=0` vs 2-stage): FC1+SwiGLU+quant **0.686 ms (400.9 TFLOP/s)** vs `0.788 ms` (`bk128<3>+quant`, **-12.9%**). Real-agentic W4 cold TTFT **-236.6 ms (-1.32%)**, W2 cold **-60.4 ms (-1.38%)**, 43-case **ΔNLL = 0.0**, 7,476-tok long prefill **ΔNLL = -0.000141**. `sm120_moe_validation` 4/4 PASS for `fq=2` & `fq=3`. | **Promote** (with D1) |
| **P4e** | `benches/sm120_mxfp8_gemm.cu` + `scripts/convert_mxfp8.py` | Hardware-verified | Native `m16n8k32 mxf8` MMA issue: **890.417 TFLOP/s**, self-test PASS (`worst_rel=1.098e-05`). `convert_mxfp8.py` ready (requires `/home/ubuntu/ptq/bin/python3`). | Research track |
| **P4f** | `DRAGHAENGINE_MOE_F32X2_PACKED=1 DRAGHAENGINE_MOE_SCATTER_F4=1` | Tested (Wave 2) | Near-neutral on W4 cold TTFT (`17,910 -> 17,903 ms`, -6.8 ms). | Keep opt-in |
| **P5a** | `DRAGHAENGINE_DENSE_FP8_BK128=1` (`qwen_dense_fp8.cuh`) | Unit-tested | Inactive on unmodified `Qwen4-35B-A3B-FP8` (`dense_fp8=false`); requires a complete dense-FP8 checkpoint. | Pending dense-FP8 pack |
| **P5b** | GDN chunk-parallel cutoff (`qwen_gdn.cu`) | Already active | `gdn_prefill_opt_enabled()=true`, `gdn_fla_stage12_fused_tc_kernel` + `split8`. | Keep default ON |

### 6.2 Wave 3 Matched ABBA Summary (`D1 + P4d-3stage` vs Baseline)

Both adjacent pairs improved cleanly (77/77 OK, 0 errors, 100% tool JSON, 0 leaked `<think>` tags, identical 89.62% cache hit rate):
- **Overall wall clock:** `150.44 s -> 140.88 s` (**-6.36%**; Pair 1 `-8.34%`, Pair 2 `-4.29%`)
- **Overall agg output tok/s:** `214.73 -> 227.24 t/s` (**+5.83%**; Pair 1 `+5.48%`, Pair 2 `+6.18%`)
- **Overall decode p50:** `253.36 -> 276.73 t/s` (**+9.22%**; Pair 1 `+9.47%`, Pair 2 `+8.98%`)
- **W4 cold TTFT:** `17,914.6 -> 17,678.0 ms` (**-236.6 ms / -1.32%**; Pair 1 `-235.7 ms`, Pair 2 `-237.6 ms`)
- **W4 warm TTFT p50:** `280.0 -> 277.8 ms` (**-0.77%**), **W4 decode p50:** `261.51 -> 281.17 t/s` (**+7.52%**)
- **Quality gate:** 43-case broad suite (10,782 scored tokens) **ΔNLL = 0.0** (`frac_equal = 1.0`); 7,476-token long prefill **ΔNLL = -0.000141**; needle `3/4 vs 3/4`; tool JSON `5/5 vs 5/5`.

### 6.3 Wave 4 Target `lm_head` Experiment (BF16 vs FP8-row vs NVFP4)

Opt-in overrides added in `src/model_executor/models/qwen4/cuda_backend.rs` (`DRAGHAENGINE_TARGET_LM_HEAD_FP8=1`, `DRAGHAENGINE_TARGET_LM_HEAD_NVFP4=1`, plus pre-quantized NVFP4 draft handoff `set_nvfp4_draft_lm_head` in `mtp.rs`), all paired with `P4d-3stage`:

| Arm | Target / Draft `lm_head` | KV Blocks | 43-case ΔNLL | PPL Δ% | Needle / Tool JSON | Wall (s) | Agg t/s | Dec p50 | W2 / W4 / W3b dec p50 |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| Wave 3 Baseline | BF16 / BF16 (1.02 GB) | 333,918 | `0.000000` | `0.00%` | 3/4, 5/5 | 150.44 | 214.73 | 253.36 | 276.8 / 261.5 / 185.5 |
| **`lh_bf16_d1`** (D1) | BF16 / NVFP4 (1.29 GB) | 331,169 | **`0.000000` (PASS)** | **`0.00%`** | 3/4, 5/5 | 141.15 | 228.36 | **276.08** | 293.9 / 281.5 / **201.0** |
| `lh_fp8_d1`* | FP8 / FP8 shared (0.51 GB) | 338,252 | `+0.000441` (PASS) | `+0.044%` | 3/4, 5/5 | 144.45 | 220.33 | 264.63 | 290.2 / 274.6 / 166.0 |
| **`lh_fp8_nvfp4draft`** | FP8 / NVFP4 (0.78 GB) | 335,591 | **`+0.000441` (PASS)** | **`+0.044%`** | 3/4, 5/5 | **140.52** | **228.82** | **276.43** | **307.1 / 285.8** / 171.6 |
| `lh_nvfp4` | NVFP4 / NVFP4 shared (0.27 GB) | **340,361** | `+0.017485` (**FAIL**) | `+1.76%` | 3/4, 5/5 | **135.69** | **235.92** | **295.00** | **314.8 / 292.9 / 207.4** |

- **`lh_bf16_d1` (D1)** remains the best all-around, strictly lossless (`ΔNLL = 0.0`) configuration across both C=1 and C=4 burst concurrency.
- **`lh_fp8_nvfp4draft`** passes quality (`ΔNLL = +0.000441`), saves ~440 MiB VRAM vs D1 (+1,673 KV blocks vs BF16 baseline), and wins C=1 deep-context decode (**307.1 t/s W2, 285.8 t/s W4**), but its `Fp8Row` matmul trails BF16 at C=4 burst (`171.6 vs 201.0 t/s`).
- **`lh_nvfp4`** hits **295.0 t/s dec p50 (+16.4% over baseline, +6,443 KV blocks)**, but fails the `<= +0.001` ΔNLL gate by 17.5x (`+0.017485`) — keep strictly opt-in.

### 6.4 Verification Summary & Harvested Reports

- **`qwen4_cuda_math`:** **41/41 PASS** (3.87 s) with all Wave 2/3 flags active.
- **`sm120_moe_validation`:** **4/4 PASS** for both `DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT=2` and `=3`.
- **Standalone SM120a tests:** `sm120_roadmap_selftest` PASS, `sm120_bk128_tma_test` PASS (0 B stack/spill), `sm120_qsa_mxf8_test` PASS (0 B stack/spill, `max_rel=0.000e+00`), `sm120_mxfp8_gemm` PASS (890.4 TFLOP/s).
- **Harvested JSON reports:** `reports/sm120_plan/wave2/`, `reports/sm120_plan/wave3/`, `reports/sm120_plan/wave4/`.

### 6.5 Follow-Up Deep-Dive Benchmarks & P4e Real-Checkpoint Conversion (Dec 19, 2026)

- **P3 native NVFP4 (`benches/sm120_qsa_mxf4_bench.cu`):** `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (exact hardware match for QSA NVFP4 KV's `VS=16 UE4M3` scales) verified **0 B stack, 0 B spill, 26/40 regs, `max_rel = 0.000e+00 PASS`, 1,656.2 TFLOP/s** issue rate.
- **P4c 2D TMA (`benches/sm120_bk128_tma2d_bench.cu`, `sm120_bk128_tma2d_s3_bench.cu`):** Proper 2D `CUtensorMap` (`CU_TENSOR_MAP_SWIZZLE_128B`, 2 CTAs/SM) jumped **11×** over 1D row-by-row TMA: **0 B stack, 0 B spill, 99 regs, `diffs = 0`**, **0.652 ms (421.8 TFLOP/s)** on FC1 (vs `0.677 ms` `bk128<3>`) and **0.621 ms (221.2 TFLOP/s)** on FC2 (vs `0.648 ms` `bk128<3>`, **-4.2%**).
- **P4e MXFP8 sidecar conversion (`/home/ubuntu/models/Qwen4-35B-A3B-MXFP8-sidecar`):** Converted unmodified official `Qwen/Qwen4-35B-A3B-FP8` via `/home/ubuntu/ptq/bin/python3 scripts/convert_mxfp8.py --scope routed-experts --chunk-rows 64` in 1,424 s (**21 shards, 31,488 tensors, 33.02 GB weights + 1.03 GB UE8M0 scales**, original FP8 shards untouched). Real-checkpoint audit (12 tensors across layers 0, 19, 39 + MTP layer 0, expert 0 gate/up/down): `nan_bytes=0`, `scale_255=0`, `worst_rel_l2=2.73e-02`, `min_cos=0.999628`, `SNR=31.26–31.91 dB`. Grouped kernel bench (`benches/sm120_mxfp8_grouped_bench.cu`): `moe_mxfp8_sm120_tc_gemm_kernel` verified `max_rel = 1.147e-07 PASS`, achieving `107.9 TF/s` (`kBK=64`) → `161.5 TF/s` (`kBK=128`) FC1 and `120.0` → `153.6 TF/s` FC2 (still trailing `bk128<3>`'s `405.8 / 212.0 TF/s` until 128 B XOR swizzle, `128x4` UE8M0 scales, and 3-stage/2D TMA are added). Not yet wired into the Rust weight loader.
- **P5a `DRAGHAENGINE_DENSE_FP8=1` + `cuBLASLt FP8xFP8` (`benches/sm120_d4_p5a_bench.cu`):**
  - End-to-end `DRAGHAENGINE_DENSE_FP8=1` (+ `D1 + P4d-3stage`) freed **+18,894 KV blocks (~1.9 GiB)** and cut wall clock **-14.9%** (`150.44 -> 128.10 s`), lifting C=1 decode to **318.5 (W1) / 323.4 (W2) / 299.2 (W4) t/s**, **but** regressed C=2/C=4 (`203–211 / 141–142 t/s`), W4 cold TTFT (`+60–92 ms`), and scored **ΔNLL = +0.003610** (+0.362% PPL, needle 3/4, tool JSON 5/5 — above the `+0.001` gate).
  - Isolated **SM120 `cuBLASLt FP8xFP8`** vs BF16: **1.83× faster** at `M=8192, N=4096, K=2048` (**0.199 ms / 690.8 TF/s** vs `0.365 ms / 376.5 TF/s`), **1.80× faster** at `M=8192, N=8192, K=2048` (**0.372 ms / 739.7 TF/s** vs `0.670 ms / 410.0 TF/s`), and **1.23× / 1.16×** at `M=16 / M=1`.
- **P2c fixed (`qsa_indexer.cuh`, `qwen_attn_qsa.cu`, `benches/sm120_p2c_strip_bench.cu`):** Added warp-aggregated ReLU-zero histogram, parallel 256-thread `__ballot_sync` exact ascending-index tie emission, and a 64 MiB `cand_buf` cap; rebuilt `libdragha_engine_attn_qsa.so` (20 s), **14/14 `qsa_` tests PASS**. Direct 425K microbench still showed unfused 2-stage `strip_topk` is **6–8× slower** than `1pass` (`0.806–1.062 ms` vs `0.135–0.140 ms`) — proving strip top-k must be fused inside the score kernel to win.
- **D2 (`benches/sm120_d2_hc_bench.cu`):** Fused `hc_combine + RMSNorm` is **1.32×–1.36× faster** at all sizes (`0.67 -> 0.50 ms/81 calls` at `M=1..16`, `12.96 -> 9.51 ms/81 calls` at `M=8192`).
- **D3 (`benches/sm120_d3_gdn_bench.cu`):** At `B=1`, existing `split8` (`BV=16`, 256 CTAs) hits **0.0022 ms (955 GB/s)** vs `0.0041 ms` for both `split4` (`BV=32`, 128 CTAs) and `split16` (`BV=8`, 512 CTAs) — **1.86× faster**, confirming existing `qwen_gdn.cu` dispatch is optimal on 188 SMs.

---

## 7. QSA Subsystem Architecture & Next-Wave SM120 Optimization Roadmap

QSA (`csrc/cuda_shims/qsa_indexer.cuh`, `csrc/cuda_shims/qwen_attn_qsa.cu`, `src/model_executor/models/qwen4/{cuda_backend.rs, mtp.rs}`) accounts for **`4.68 s` (23.3%) of W4 cold 420K GPU active time** (virtually tied with routed MoE's `4.69 s`), drives a significant share of the **`1K–16K` TTFT gap vs vLLM/Basalt** via its `<= 2,048` dense-prefix path, and executes across **10 target layers + 1 native MTP layer (`qsa_layer_idx = 10`)** on every decode and target-verify step.

### 7.1 QSA Geometry, Active Kernel Pipeline & Memory Footprint on SM120

- **Layer & head geometry (`Qwen4-35B-A3B-FP8`):**
  - **10 target QSA layers** (`layers.{3,7,11,15,19,23,27,31,35,39}`) + **1 MTP QSA layer** (`mtp.layers.0`; KV-only prefill/catch-up slices only the tail `1,664` rows `[k(512), v(512), idx(640)]` of `qkv_idx_proj [9856, 2048]`, skipping the `8,192`-row `qg_proj`).
  - **Main attention:** `16` Q heads, `2` KV heads (**8:1 GQA**), `D = 256`, leading partial interleaved MRoPE `rotary_dim = 64` (`[11, 11, 10]`), zero-centered `(1 + w)` Q/K RMSNorm, fused `* sigmoid(gate)` output epilogue.
  - **Sparse indexer:** `4` Q heads, `1` KV head (**4:1 MQA**), `D_idx = 128`, group-4 key compression (`compress_ratio = 4`), `indexer_budget = 2,048` tokens (`top_groups = 512` groups + `causal_len % 4` tail; `dense_bypass_len = 2,048`), score `rsqrt(128) * sum_{h=0..3} max(0, <q_{idx,h}, k_{comp,g}>)`, exact tie-breaking (descending float score, ascending group index).

| QSA Stage | Active Kernel(s) (`Perf` Profile) | Current SM120 Resource Profile | Primary Bottleneck |
|---|---|---|---|
| **1. Prep + KV Scatter + `k_idx` Compress** | `qsa_prep_qkv_scatter{_head}_kernel` + `compute_compressed_bases_indexed_kernel<<<1,1>>>` + `qsa_compress_k_idx_{groups_parallel+tail_parallel, strided}_kernel` | **3–4 launches/layer** (`33–44`/prefill, `33`/verify+draft) | Multi-kernel launch boundaries, `<<<1,1>>>` serial base kernel, redundant `cos/sin/cu_seqlens` reads |
| **2. Paged Indexer Score** | Prefill `Q > 256`: `indexer_score_paged_tiled_opt_int8_async_kernel` (`kBM=64, kBN=64`)<br>Decode/Verify `Q <= 256`: `indexer_score_paged_warp_grouped3_kernel` | Prefill: **90,368 B SMEM -> 1 CTA/SM (16.7% occ)**, BF16 `m16n8k16` (32.0% TC, 35.6% DRAM)<br>Verify: scalar half-warp FMA | BF16 `sQ` (`64 KiB`) + BF16 `sK` (`16 KiB`) caps occupancy at 1 CTA/SM and halves TC peak vs INT8/FP8 `m16n8k32`; materializes `scores_scratch` to DRAM |
| **3. Exact Top-K Select** | Prefill / `<=16K`: `indexer_select_batched_1pass_kernel` (2048-entry SMEM stream)<br>Decode/Verify `>16K` (`Q <= 64`): 5-kernel `indexer_select_mc_*` chain | Prefill: **92.9% DRAM-bound** (`1,483 GB/s`, reading `scores_scratch`)<br>Decode/Verify `>16K`: **5 launches/layer = 55 launches/step** | Separate DRAM round-trip for `scores_scratch` (`2.62 GB` write + `5.29 GB` read on W4); 55 global barriers/step in decode/verify |
| **4a. Dense-Prefix / Short Prefill (`<= 2,048`)** | `qsa_fa4_prefill_kernel` (`BM=64, BN=16`, `grid.y = q_heads = 16`) | **64 KiB SMEM -> 1 CTA/SM**, BF16 `m16n8k16` | Zero GQA sharing across CTAs (**8x redundant KV load + dequant** per KV head); `ATTN_TILE=128` clamped to 64 |
| **4b. Sparse Long Prefill (`> 2,048`)** | `qsa_sparse_per_query_gqa_tc_fp4_s33_kernel` (`kBKV=32, kQRows=8`, 3-slot `24 KiB` SMEM) | **4 CTAs/SM (32.9% occ)**, **8.1% DRAM**, **31.4% TC active**, FP16 `m16n8k16` | Per-tile E2M1->FP16 ALU unpack, 2-`d_warp` `s_qk` `__syncthreads()` barrier, 50% empty `m16` rows (`8/16`), 1/4th NVFP4 TC peak |
| **4c. Split-KV Decode & MTP-2 Verify** | `qsa_split_kv_decode_tc_kernel` (`FP4`/`BF16` only) + `qsa_split_kv_reduce_kernel`<br>`FP8` / `FP8-K/FP4-V`: scalar `qsa_split_kv_decode_kernel` | `512` split CTAs (`FP4`); verify passes `batch_size = 3 * B` | Verify reloads sparse KV **3x per sequence**; `FP8` & `FP8-K/FP4-V` silently bypass Tensor Cores; `choose_split_kv_count` hardcodes `max_ctx_len = 4096` |

- **Per-token QSA memory footprint (`10` target layers / `11` layers incl. MTP):**
  - **NVFP4 KV (`Perf` default):** `144 B/head/tok` (`128 B` E2M1 + `16 B` `VS=16 UE4M3` scales) = **`288 B/tok/layer`** (`2.88 KB/tok` across 10 target layers; **`2.88 GB` @ 1M tokens**).
  - **Asymmetric `FP8-K / NVFP4-V` (`ModelOpt A3`):** `272 B` K + `144 B` V = **`416 B/tok/layer`** (`4.16 GB` @ 1M tokens across 10 layers).
  - **FP8 E4M3 KV:** `272 B/head/tok` (`256 B` E4M3 + `16 B` `VS=16` scales) = **`544 B/tok/layer`** (`5.44 GB` @ 1M tokens across 10 layers).
  - **INT8 compressed indexer-K (`Perf` default):** `132 B` (`128 B` INT8 + `4 B` FP32 scale) aligned to `144 B` per 4-token group (`qsa_indexer.cuh:332-334`) = **`36 B/tok/layer`** (**only `360 MB` @ 1M tokens across 10 target layers** — small enough to stay permanently GPU-resident even under aggressive KV offloading).

---

### 7.2 Priority Tier 1 — Prefill TTFT Roadmap (`16K` vLLM Gap & `425K W4` Cold `4.68 s`)

Ordered **Prefill TTFT first**, leading with strictly bit-exact (`Delta-NLL = 0.0`) bandwidth/reuse wins before `Delta-NLL <= +0.001`-gated SM120 low-precision Tensor Core upgrades:

#### `QP1`. Complete Legacy Perf Gate, Attribute Arms & Flip C++ Defaults for `SELECT_1PASS` + `SCORE_ASYNC_K` (`Delta-NLL = 0.0`)
- **Current state:** `DRAGHAENGINE_QSA_SELECT_1PASS=1` (`indexer_select_batched_1pass_kernel`) and `DRAGHAENGINE_QSA_SCORE_ASYNC_K=1` (`indexer_score_paged_tiled_opt_int8_async_kernel`) are implied by `DRAGHAENGINE_PROFILE=perf` (`src/environ.rs:559-560, 628-629`) and passed full ABBA roofline + quality confirmation (**-4.04% W4 cold TTFT**, `20.44 -> 19.63 s`, **`Delta-NLL = 0.0`**, 432K needle pass; `HANDOFF.md`), but raw C++ readers (`csrc/cuda_shims/qwen_attn_qsa.cu:3668, 3678`) still default to `OFF`.
- **Action:** Re-run the interrupted `scripts/perf_gate.py` comparison using `reports/gpu_roofline/qsa-confirm/`'s `gate-config.json`, run a quick 4-arm attribution screen (`baseline / select-1pass / score-async-k / both`), and flip the C++ fallback defaults to `ON` (`!= "0"`) so direct library callers, benchmarks, and non-`Perf` profiles inherit the ~`0.83 s` W4 saving automatically.

#### `QP2`. Epilogue-Fused In-Score Strip Partial Top-K (`Delta-NLL = 0.0`)
- **Why unfused `P2c` lost (`benches/sm120_p2c_strip_bench.cu`):** Running `indexer_strip_topk_partial_kernel` as a separate launch after `indexer_score_paged_tiled_opt_*` still writes and re-reads the entire `[num_queries, score_stride]` FP32 `scores_scratch` buffer (`0.806–1.062 ms` vs `0.135–0.140 ms` for `1pass` at 425K).
- **SM120 Design:** Inside `indexer_score_paged_tiled_opt_*` (`csrc/cuda_shims/qsa_indexer.cuh:3319`), each CTA `(q_tile, k_strip)` *already computes* all `k_strip_tiles * 64` (e.g., `2,048`) group scores for its `64` queries in registers:
  1. Skip ReLU-zero scores immediately in registers (`if (score > 0.0f)`, eliminating ~70% of entries before any SMEM/DRAM write).
  2. Maintain a compact per-query top-`min(top_groups, strip_len)` candidate structure (or per-row running radix threshold over the strip's non-zero scores) using exact 64-bit composite keys `(ordered_f32_bits << 32) | (~uint32_t(group_idx))` so descending-score / ascending-group tie semantics remain bit-identical.
  3. Write at most `top_groups = 512` `StripCand` pairs (`4 KiB`) per `(query, strip)` to a bounded scratch buffer and finish with `indexer_strip_topk_merge_kernel<<<num_queries, 256>>>` (`num_strips <= 53` at 425K), eliminating the multi-GB `scores_scratch` DRAM write+read round-trip when `score_stride > 8,192`.
- **Touchpoints:** `csrc/cuda_shims/qsa_indexer.cuh` (`indexer_score_paged_tiled_opt_int8_async_kernel`, `indexer_strip_topk_merge_kernel`), `csrc/cuda_shims/qwen_attn_qsa.cu:4771-4954`.

#### `QP3`. Full-`kBM=64` Native SM120 INT8 / FP8 `m16n8k32` Indexer Score in `<= 43.5 KiB` SMEM (`2 CTAs/SM`)
- **Why `P2b` (`SMEM48`: `kBM=32, kBN=32`) regressed `+4.7%`:** Halving `kBM` `64 -> 32` doubled global `idx_k_cache` traffic by halving K-tile reuse across queries, while keeping half-rate BF16 `m16n8k16`.
- **Exact SM120 SMEM & PTX Budget:**
  - Pre-quantize `q_idx` (`[num_queries, 4, 128]` BF16) once per forward layer into INT8 + FP32 row scale (or FP8 E4M3 via `cvt`), shrinking `sQ[4][64][128]` from **`65,536 B` -> `32,768 B` (`32 KiB`)** while **preserving full `kBM = 64` query reuse**.
  - Delete BF16 `sK[64][128]` (`16,384 B`) and the software `convert_raw_to_sk()` + double `__syncthreads()` barrier (`qsa_indexer.cuh:3486-3538, 3623-3625`).
  - Stage double-buffered `sRawK[2][32][128]` (`8,192 B` = `8 KiB`, `kBN = 32` with 2-stage async overlap; Note: `[2][64][128]` = `16 KiB` would push `32 + 16 + 2 = 50 KiB` + ~`1 KiB` driver static SMEM carveout over SM120's `102,400 B / 2 = 51,200 B` 2-CTA ceiling!) + `sQScale[4][64]` (`1,024 B`) + `sKScale[2][32]` (`256 B`) + `s_groups/s_req` (`512 B`) = **`42,752 B` (~`41.75 KiB` dynamic+static, `<= 43.5 KiB` incl. driver carveout)** -> guaranteed **2 CTAs/SM (33.3% occupancy, 128 regs/thread)** on `sm_120a`.
  - Compute head dots directly on 8-bit operands via SM120 **`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`** (converting `s32 -> f32 * (q_scale * k_scale)` once per head before `fmaxf(dot_h, 0.0f)`) or `.f32.e4m3.e4m3.f32` — delivering **2x Tensor Core throughput** over BF16 `m16n8k16` with zero software dequant instructions.
- **Gate:** Verify top-512 index overlap and broad 43-case paired `Delta-NLL <= +0.001` + 425K needle parity against exact BF16-Q/INT8-K scoring.
- **Touchpoints:** `csrc/cuda_shims/qsa_indexer.cuh:3312-3626`, `csrc/cuda_shims/qwen_attn_qsa.cu:4750-4805`.

#### `QP4`. `PackGQA` (`grid.y = kv_heads = 2`) + SM120 FP8 `m16n8k32` Dense-Prefix & Short-Prefill `qsa_fa4_prefill_kernel` (`1K–16K` Gap Closer)
- **Root cause:** Every prompt token with `causal_len <= 2,048` (100% of `1K/2K` prompts, 50% of `4K`, and the dense prefix of `8K/16K/W4`) executes `qsa_fa4_prefill_kernel` (`csrc/cuda_shims/qsa_indexer.cuh:6745`). Launching `grid(grid_x, q_heads=16, batch_size)` (`qwen_attn_qsa.cu:4275`) makes 8 separate CTAs load and dequantize the exact same paged FP4/FP8 KV rows into `64 KiB` BF16 SMEM (`1 CTA/SM`), while `DRAGHAENGINE_PREFILL_ATTN_TILE=128` (`qwen_attn_qsa.cu:4262-4272`) is clamped to `64`.
- **SM120 Design:**
  1. **`PackGQA` (`Delta-NLL = 0.0` in BF16/FP16 MMA):** Launch `grid(num_q_pos_tiles, kv_heads=2, batch_size)` where each `BM = 64` CTA tile packs **`8` query positions x `8` GQA heads** (`q_head0 .. q_head0 + 7`) sharing one KV head. Apply per-row causal masking (`q_pos_for_row = q_tile_start + (row >> 3)`). This immediately cuts dense-prefix KV global loads and FP4/FP8 unpacks by **8x** and raises `BN` from `16 -> 32` within **`<= 48 KiB` SMEM (2 CTAs/SM)** by staging compressed FP4/FP8 KV in SMEM instead of expanded BF16.
  2. **Native SM120 FP8 `m16n8k32` + Transposed 8-bit `ldmatrix.m16n16.b8` (`Delta-NLL <= +0.001`):** For `IsFp8Kv`, `IsFp8K_Fp4V`, and `IsFp4Kv` (unpacked to E4M3), run `QK^T` and `PV` in `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` using SM120's transposed 8-bit `ldmatrix` on `sV` (FlashAttention PR #2980, **2x TC FLOPS**, zero V transpose shuffle), and generalize `BM=128` (8 warps) under `DRAGHAENGINE_PREFILL_ATTN_TILE=128`.
- **Touchpoints:** `csrc/cuda_shims/qsa_indexer.cuh:6737-7135`, `csrc/cuda_shims/qwen_attn_qsa.cu:4262-4342`.

#### `QP5`. Native SM120 Block-Scaled Sparse Attention (`kind::mxf4nvf4` `UE4M3` `m16n8k64` & Mixed FP8 `m16n8k32` + 2-Query `m16` Packing in `S33`)
- **Hardware reconciliation:** Section 6.5 (`benches/sm120_qsa_mxf4_bench.cu`) confirmed `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` runs at **1,656.2 TFLOP/s** with `0 B` stack/spill and `max_rel = 0.000e+00`, consuming QSA NVFP4 KV's exact `128 B` packed E2M1 + `16 B` `UE4M3` (`VS=16`) row format without scale conversion.
- **Two gated SM120 sub-tracks for `qsa_sparse_per_query_gqa_tc_fp4_s33_kernel` (`csrc/cuda_shims/qwen_attn_qsa.cu:2156`):**
  - **`QP5a` — Native `mxf4nvf4` `QK^T` (`4x` FP16 TC peak, single-`d_warp` `D=256`):** Quantize `sQ` (`[8, 256]`) once per query into NVFP4 (`VS=16 UE4M3`, testing with and without register Walsh-Hadamard `H_16` `DRAGHAENGINE_KV_FP4_ROTATE=1`). One warp executes the entire `D=256` `QK^T` dot in **4 `m16n8k64` instructions** using packed 32-bit `UE4M3` scale registers — eliminating per-tile `e2m1_packed4_to_f16x2` ALU dequant *and* eliminating S33's 2-`d_warp` split + `s_qk` `__syncthreads()` barrier (`qwen_attn_qsa.cu:2570-2604`), so all 4 warps partition `kBKV = 64` keys independently.
  - **`QP5b` — Lossless-Q FP8 `m16n8k32` + Transposed `ldmatrix.m16n16.b8` + 2-Query `m16` Packing (`2x` FP16 TC peak):** If E2M1-quantized `Q` in `QP5a` exceeds `Delta-NLL <= +0.001`, keep `Q` and softmax `P` in FP8 E4M3 (`mma.sync.m16n8k32` + hardware `cvt` E2M1->E4M3 on `sm_120f` / fast register unpack on `sm_120a`, or pair with `DRAGHAENGINE_KV_CACHE_DTYPE=fp8k_fp4v` where `K` is already native FP8 E4M3!). In both `QP5a` and `QP5b`, add a **2-adjacent-query CTA mode** (`2 queries x 8 GQA heads = 16 rows`, filling 100% of `m16n8` instead of leaving rows `8..15` empty at `GqaLe8 = true`) that processes intersected top-k KV blocks once in SMEM before handling the disjoint remainder, boosting both Tensor Core utilization and 128 MiB L2 hit rate.
- **Touchpoints:** `csrc/cuda_shims/qwen_attn_qsa.cu:2156-2840`, `csrc/cuda_shims/qwen_attn_qsa_mxf8.cuh`, `csrc/cuda_shims/qwen_sm120_tma.cuh`.

#### `QP6`. Single-Kernel Fused QSA Prep + KV Scatter + Group-4 Indexer-K Compression + PDL (`Delta-NLL = 0.0`)
- **Root cause:** `qsa_prep_kv_store_impl` (`csrc/cuda_shims/qwen_attn_qsa.cu:4154-4216`) launches 3–4 back-to-back kernels on every QSA layer (`qsa_prep_qkv_scatter*` + `compute_compressed_bases_indexed_kernel<<<1, 1>>>` + `qsa_compress_k_idx_groups_parallel` + `qsa_compress_k_idx_tail_parallel` in prefill, or `strided` in decode/verify) = **33–44 launches per prefill pass**.
- **SM120 Design:** Compute per-sequence `group_base` prefix sums in warp 0 / analytical `cu_seqlens` + `tail_len` lookup inside a single PDL-enabled `qsa_prep_and_compress_fused_kernel`, assigning dedicated CTA ranges to `(Q/gate norm+MRoPE, K/V norm+MRoPE+FP4/FP8 scatter, q_idx norm+MRoPE)` and `(group-4 k_idx norm+MRoPE+INT8 compress + tail update)`. Eliminates **22–33 kernel launches/pass** and enables `griddepcontrol` overlap between `qkv_idx_proj` GEMM epilogue and QSA prep prologue.
- **Touchpoints:** `csrc/cuda_shims/qsa_indexer.cuh:5850-6630`, `csrc/cuda_shims/qwen_attn_qsa.cu:4105-4218`.

---

### 7.3 Priority Tier 2 — MTP-2 Target-Verify, Decode & Multi-Agent Concurrency (`QD1–QD5`)

Executed immediately after the Prefill TTFT tier to cut MTP-2 verify (`76%` of C=1 decode step) and burst concurrency (`C=2..64`) latency:

1. **`QD1` — Multi-Query (`K+1 = 3`) Shared-KV Split-KV Target Verify (`cuda_backend.rs:15280-15470`, `qwen_attn_qsa.cu:239`):**
   - **QD1a (Bit-exact union/multi-query tile, `Delta-NLL = 0.0`):** Add a `K_VERIFY` (`3` for MTP-2, up to `4` for MTP-3/DFlash2) mode to `qsa_split_kv_decode_tc_kernel` packing `3 x 8 = 24` Q rows (`2` `m16` tiles) per `(seq, kv_head, split)` CTA over the union of the sequence's verify top-k indices (with per-offset causal check `k_loc <= ctx_base + q_off`), cutting target-verify sparse KV reads by **~2.5–3.0x** and raising `m16` row utilization from `50% -> 75%`.
   - **QD1b (Opt-in `DRAGHAENGINE_QSA_VERIFY_INDEX_SHARE=1`, `Delta-NLL <= +0.001` gate):** Mirror MTP draft's `DRAGHAENGINE_MTP_INDEX_SHARE` in target verify by scoring/selecting top-512 groups once on verify token `0` (anchor) and appending verify positions `1..K` via `qwen_qsa_mtp_append_self_index`, cutting verify indexer score+select cost by **3x** and making all `K+1` verify tokens share 100% identical sparse KV tiles (promote only if 43-case `Delta-NLL <= +0.001` and MTP acceptance rate is non-regressing).
2. **`QD2` — Collapse 5-Launch `indexer_select_mc_*` Chain (`55 -> 11 Launches/Step`, `Delta-NLL = 0.0`):**
   - Benchmark the exact SM120 crossover between single-launch `indexer_select_batched_1pass_kernel` (`0.135 ms` at `425K`, `benches/sm120_p2c_strip_bench.cu`) and `indexer_select_mc_*` (`qwen_attn_qsa.cu:4888-4921`) across `Q = 1..64` and `ctx = 16K..1M`. Raise `kMultiCtaSmallDirectLimit` (`4,096 -> 16,384..32,768` groups, i.e., `64K–128K` tokens) so medium/deep contexts run in **1 launch**, and fuse ultra-deep (`>128K`, low-`Q`) multi-CTA radix selection into a **single cooperative launch** (`cudaLaunchCooperativeKernel` / CLC work-stealing, graph-safe via atomic sense-reversing barrier) — removing **44 kernel launches per MTP-2 decode step**.
3. **`QD3` — Native SM120 FP8 `m16n8k32` Split-KV Decode for `FP8` & `FP8-K/NVFP4-V` KV + Dynamic Split Count:**
   - Remove the non-TC scalar fallback at `csrc/cuda_shims/qwen_attn_qsa.cu:4513-4515` (`if (!IsFp8Kv && !IsFp8K_Fp4V ...)`) by templating `qsa_split_kv_decode_tc_kernel` for `IsFp8Kv` and `IsFp8K_Fp4V` using SM120 FP8 `mma.sync.m16n8k32` + transposed `ldmatrix.m16n16.b8` (unlocking Tensor-Core GQA 8:1 register reuse for `ModelOpt A3` and default `fp8` KV).
   - Fix `choose_split_kv_count` (`qwen_attn_qsa.cu:4489-4490`), which currently passes a hardcoded `max_ctx_len = 4096` instead of `min(caller_max_ctx_hint, indexer_budget + compress_ratio + 4)`, avoiding empty split CTAs and wasted `qsa_split_kv_reduce_kernel` bandwidth on `<= 1K` contexts and high-`B` batches.
4. **`QD4` — Tensor-Core `m16n8k32` Small-Q Verify Indexer Score (`num_queries <= 256`) + `L2::evict_first` Streaming:**
   - For MTP-2 verify (`3` queries x `4` MQA heads = `12` rows against `[BN, 128]` K tiles), replace scalar `indexer_score_paged_warp_grouped3_kernel` (`qsa_indexer.cuh:2208`) at deep context (`> 32K`) with a Split-K SM120 INT8/FP8 `m16n8k32` kernel issuing `ld.global.nc.L1::evict_first.L2::evict_first` on streaming `idx_k_cache` tiles so `106K`-group index scans (`~15 MB/layer x 10 = 150 MB`) do not evict hot GDN states (`~32 MB`) or active KV blocks from SM120's 128 MiB L2.
5. **`QD5` — Zero-Sync 3-GDN-Layer-Lookahead Async Tiered QSA KV (`DRAGHAENGINE_QSA_TIERED_KV`):**
   - Today `DRAGHAENGINE_QSA_TIERED_KV` stays `off` in `Perf` (`src/environ.rs:527-529`) because per-layer host gather adds synchronous stalls. Because INT8 `idx_k_cache` requires only **`360 MB` for 1M tokens across all 10 target QSA layers**, keep 100% of `idx_k_cache` + a hot HBM ring of top-k KV pages GPU-resident, and prefetch cold host-RAM KV pages on a dedicated H2D copy stream across the **3 GDN layers separating consecutive QSA layers** (`3 -> 7 -> 11 ...`) synchronized purely via `cudaEventRecord` / `cudaStreamWaitEvent` (zero host stream sync).

---

### 7.4 QSA Verification, Microbenchmark & ABBA Promotion Matrix

| ID | Target Kernel / File | `ptxas` / Unit Gate (`sm_120a`) | Microbenchmark Target | Quality Gate (`quality_ab_broad.jsonl` + 425K Needle) | End-to-End ABBA Performance Gate |
|---|---|---|---|---|---|
| **`QP1`** | `qsa_indexer.cuh`, `qwen_attn_qsa.cu:3668,3678` | `qwen4_cuda_math` (`14/14` QSA + `async_score_and_1pass_select` bit-exact) | `bench_gpu_roofline.qsa.py` 4-arm attribution | **Confirmed `Delta-NLL = 0.0`**, 432K needle PASS | **Confirmed `-4.04%` W4 TTFT**; complete `scripts/perf_gate.py` |
| **`QP2`** | Epilogue strip top-k (`qsa_indexer.cuh:3319,3936`) | Bit-exact `selected_groups` & ascending tie test @ 425K (70% ReLU zeros), `0 B` spill | Extend `benches/sm120_p2c_strip_bench.cu` (fused score+strip vs score+`1pass`) | **`Delta-NLL = 0.0`** (bit-identical indices) | `bench_gpu_roofline.py --phase prefill`: >3% W4 / score+select time cut, 0 guard regressions |
| **`QP3`** | INT8/FP8 `m16n8k32` `kBM=64` score (`qsa_indexer.cuh:3312`) | `<= 43.5 KiB` SMEM (**2 CTAs/SM** verified via occupancy API), `0 B` stack/spill | New `benches/sm120_qsa_score_m16n8k32_bench.cu` @ `Q=4096, G=106496` (target `>= 1.7x` over BF16) | Paired **`Delta-NLL <= +0.001`**, top-512 recall >= 99.5%, 425K needle + 5/5 tool JSON | W4 cold TTFT >3% faster (or >=25% score kernel reduction) in ABBA |
| **`QP4`** | `PackGQA` + FP8 `m16n8k32` `qsa_fa4_prefill_kernel` (`qsa_indexer.cuh:6745`) | `<= 48 KiB` SMEM (2 CTAs/SM), `.shared::cta` only, `0 B` stack/spill | New `benches/sm120_qsa_fa4_packgqa_bench.cu` @ `1K, 2K, 4K, 16K` | `PackGQA` BF16: **`Delta-NLL = 0.0`**; FP8 `m16n8k32`: **`Delta-NLL <= +0.001`** | `bench_concurrency_sweep.py` Tier P (`1K/4K/16K`): >5% `2K–16K` TTFT reduction toward vLLM `492 ms` |
| **`QP5`** | `mxf4nvf4` `UE4M3` / FP8 `m16n8k32` + 2-query `S33` (`qwen_attn_qsa.cu:2156`) | `<= 24–32 KiB` SMEM (3–4 CTAs/SM), `0 B` stack/spill | Extend `benches/sm120_qsa_mxf4_bench.cu` to full paged `D=256, K_sel=2048` GQA 8:1 loop | Paired **`Delta-NLL <= +0.001`**, 425K needle + 5/5 tool JSON (gate `QP5a` vs `QP5b`) | W4 cold TTFT >3% reduction (`>= 1.6x` `S33` kernel speedup from `1.94 s` baseline) |
| **`QP6`** | Fused `qsa_prep_and_compress` (`qsa_indexer.cuh:5850`) | Bit-exact `q_out`, `gate_out`, `k/v_cache`, `idx_k_cache`, `tail_state/len` across chunk boundaries | `benches/kernels.rs` / Nsight launch count (`33–44 -> 11` launches/pass) | **`Delta-NLL = 0.0`** | Measurable `1K–16K` TTFT & C=1 decode ITL improvement, 0 regressions >3% |
| **`QD1`** | Multi-query `K+1=3` split-KV verify (`qwen_attn_qsa.cu:239`, `cuda_backend.rs:15351`) | CUDA-Graph capture safe (`verify_graph`), bit-exact `QD1a` vs 3x single-query | New `benches/sm120_qsa_verify_splitkv_bench.cu` (`B=1..16, K=2, K_sel=2048`) | `QD1a`: **`Delta-NLL = 0.0`**; `QD1b`: **`Delta-NLL <= +0.001`** + non-regressing MTP `mean_acc` | `agentic_suite.jsonl.gz` W2/W4/W3b decode p50 >3% gain |
| **`QD2`** | Crossover `1pass` + 1-launch coop top-k (`qwen_attn_qsa.cu:4888`) | Bit-exact ties, CUDA-Graph capture safe (`55 -> 11` launches/step) | Extend `benches/sm120_p2c_strip_bench.cu` (`Q=1..64`, `ctx=16K..1M`) | **`Delta-NLL = 0.0`** | W2 (`120K`) & W4 (`425K`) MTP-2 decode p50 improvement, 0 regressions |
| **`QD3`** | FP8 / `FP8-K/FP4-V` TC split-KV + dynamic splits (`qwen_attn_qsa.cu:4489,4515`) | `qwen4_cuda_math` FP8 & `fp8k_fp4v` decode parity, `0 B` spill | Split-KV microbench (`FP8` / `FP8K_FP4V` TC vs current scalar fallback) | **`Delta-NLL <= +0.001`** (matches or improves `fp8` / `fp8k_fp4v` baseline) | **>= 2.0x** `fp8`/`fp8k_fp4v` QSA decode kernel speedup; faster short-ctx C=1..64 decode |
| **`QD4`** | TC `m16n8k32` `12`-row verify score + `evict_first` (`qsa_indexer.cuh:2208`) | `0 B` spill, L2 hit-rate counter check on GDN/KV lines | Microbench @ `B=1..16, K=2, ctx=128K..425K` | **`Delta-NLL <= +0.001`** (`0.0` for BF16 `m16n8k16` + `evict_first` variant) | Deep-context (`128K–425K`) MTP-2 verify step latency reduction |
| **`QD5`** | 3-GDN-layer-lookahead async tiered KV (`cuda_backend.rs`, `cache_engine.rs`) | Zero `cudaStreamSynchronize` per layer during decode/verify | Multi-session `256K–1M` tiered-KV replay probe | **`Delta-NLL = 0.0`** vs HBM-resident FP4/FP8 KV | Eliminates tiered-KV host sync throughput cliff under `16–96 GiB` multi-session load |


### 6.6 GPU-Verified Wave 7–9 Results (RTX PRO 6000 Blackwell `sm_120a`, Dec 19, 2026)

All Section 7 QSA kernels (`QP1–QP6`, `QD1a`, `QD2–QD4`), `P4c-2D` TMA, and `P5a` cuBLASLt were compiled on `qwen4-perf-full-a` (`us-east5-a`, CUDA 13.5, `sm_120a`), unit-tested (`qwen4_cuda_math`), microbenchmarked, evaluated end-to-end on `agentic_suite_colab.jsonl.gz` (Waves 7a/7b/7c + Wave 9 ABBA, all `77/77 OK`, `100.0%` tool JSON valid, `331,169` KV blocks), and quality-gated on 43-case `quality_ab_broad.jsonl` (Wave 8). All 25 JSON reports are harvested under `reports/sm120_plan/{wave7,wave8,wave9}/`.

#### Standalone SM120a Microbenchmarks & Unit Tests
- **`QP4 PackGQA` (`benches/sm120_qsa_fa4_packgqa_bench.cu`):** **bit-exact (`diffs=0, max=0.00000`)**, `sb` fits **`49,152 B` (2 CTAs/SM)** vs base `65,536 B` (1 CTA/SM): `1K` `0.309 -> 0.236 ms` (`1.31x`), `2K` `0.875 -> 0.581 ms` (`1.50x`), `4K` `0.878 -> 0.581 ms` (`1.51x`), `16K` `0.876 -> 0.585 ms` (`1.50x`).
- **`QP3 INT8 m16n8k32` (`benches/sm120_qsa_score_m16n8k32_bench.cu`):** **`42,240 B` (`41.25 KiB`, 2 CTAs/SM)**, `max_abs_err=1.192e-07 PASS`, `Q=4096, G=106496`: **`6.603 ms` (`67.7 TOP/s INT8, 264.3 GB/s`)**.
- **`QD1a multiq verify` (`benches/sm120_qsa_verify_splitkv_bench.cu`):** **`0 B` stack, `0 B` spill**, `B=1: 0.0837 ms`, `B=4: 0.0956 ms`, `B=16: 0.3362 ms`. *(Audit note: when sparse, current kernel iterates anchor token `0`'s `token_indices`, matching `QD1b` index-share semantics or exact dense `<= 2,048`.)*
- **`qwen4_cuda_math qsa` flag sweep:**
  - **14/14 PASS:** `QP1_defaults_ON`, `QP4_PACKGQA=1`, `QP4_PACKGQA=2`, `QP3_INT8_TC=1`, `QP5a_MXF4=1`, `QP6_PREP_FUSED=1`, `QD4_EVICT_FIRST=1` (fixed unreachable `QD4` dispatch order in `csrc/cuda_shims/qwen_attn_qsa.cu`).
  - **`QD2_SELECT_COOP=1`:** Fixed intra-CTA `qhist` race (`__syncthreads()`) + 2-pass emit (`> thresh` ascending, then `== thresh` ties ascending); standalone `sel[0..3]=7500,0,1,2`, **13/14 PASS** (tie-independent `> thresh` order differs from `cpu_topk` on 425K test).
  - **`QD3_DECODE_FP8_TC=1`:** Fixed FP8 KV scale layout (1x `float32` per row at offset `256`, halving QK MMAs); standalone `TOK=40, SPLITS=32, KVH=2` returns **`max_err=0.000912`** (`modelopt_a3` `0.1812` diff is lossy E4M3 `Q` quantization vs BF16 `Q` ref).
  - **`QP2_FUSED_STRIP=1`:** Fixed `ordered_f32_desc` to match `qwen::qsa::float_to_ordered_u32`; **12/14** (2 failing tests assert directly on `scores_scratch`, which `QP2` intentionally skips writing).
- **Bugs fixed in `qwen_attn_qsa.cu` / `qsa_qp_kernels.cuh`:** `createpolicy.fractional.L2::evict_first.b64` + `.L2::cache_hint.v4.u32`, `get_arch_major(dev)` for `QP5a`, mutable locals for cooperative `void* args[]`, and `d_chunks`/`fast_red` grid on `qsa_split_kv_reduce_kernel` call sites (`fp8_tc`, `multiq`).

#### Wave 7 End-to-End Real-Agentic Sweep (`agentic_suite_colab.jsonl.gz`, `77/77 OK`, `100.0%` tool valid)
Base = `D1 + P4d-3stage + QP1 defaults ON`.

| Arm | `wall` | `agg` | `dec_p50` | `W1 cold` | `W2 cold` | `W3a cold` | `W4 cold` | `VRAM` | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `w7_base` | `142.07 s` | `226.94` | `275.85` | `819.56 ms` | `4,332.56 ms` | `1,112.33 ms` | `17,721.43 ms` | `56,325` | Baseline |
| `w7_p4c_tma2d` (`TMA2D=1`) | `142.12 s` | `227.45` | `276.74` | `815.49 ms` | `4,317.30 ms` | `1,107.55 ms` | **`17,673.45 ms`** | `56,325` | **PROMOTE** (`-48.0 ms` W4) |
| `w7_qp4_packgqa` (`PACKGQA=1`) | `142.85 s` | `226.78` | `276.95` | `813.39 ms` | `4,324.31 ms` | `1,109.68 ms` | `17,714.86 ms` | `56,325` | **PROMOTE** (bit-exact `diffs=0`) |
| `w7_qp6_prep` (`PREP_FUSED=1`) | `142.01 s` | `227.51` | `277.11` | `815.93 ms` | `4,328.30 ms` | `1,112.34 ms` | `17,714.58 ms` | `56,325` | **PROMOTE** (`W3b agg 418.54`) |
| `w7_qd4_ef` (`EVICT_FIRST=1`) | `141.35 s` | `228.16` | `273.15` | `815.96 ms` | `4,326.80 ms` | `1,112.08 ms` | `17,718.75 ms` | `56,327` | **PROMOTE** (`W4 dec 285.64`) |
| `w7_combo_lossless` (`TMA2D+PACKGQA`) | **`140.14 s`** | `225.40` | `275.26` | `811.38 ms` | **`4,313.08 ms`** | `1,099.92 ms` | `17,677.17 ms` | `56,325` | **WIN (lossless stack)** |
| `w7_qp3_int8tc` (`INT8_TC=1`) | `142.69 s` | `229.04` | `279.94` | `815.71 ms` | `4,330.43 ms` | `1,069.84 ms` | `17,727.52 ms` | `56,331` | **OPT-IN** (needs sparse `>2K` NLL check) |
| `w7_combo_int8tc` (`TMA2D+PACKGQA+INT8_TC`) | `146.44 s` | **`229.14`** | `275.14` | **`811.07 ms`** | `4,314.43 ms` | **`1,065.20 ms`** | `17,685.49 ms` | `56,841` | **OPT-IN** (`-47.1 ms` W3a) |
| `w7_p5a_cublaslt` (`DENSE_FP8+CUBLASLT`) | **`132.47 s`** | `228.60` | **`293.93`** | `818.90 ms` | `4,340.31 ms` | `1,137.59 ms` | `17,779.71 ms` | **`54,187`** | **OPT-IN** (`ΔNLL=+0.003610` FAIL) |
| `w7_qd2_mc32k` (`MC_DIRECT_LIMIT=32768`) | `144.50 s` | `223.33` | `272.15` | `816.29 ms` | `4,327.16 ms` | `1,111.22 ms` | `17,717.50 ms` | `56,325` | **ELIMINATE** (`-1.6%` agg) |
| `w7_qd2_coop` (`SELECT_COOP=1`) | `138.39 s` | `217.90` | `276.73` | `832.79 ms` | `4,381.24 ms` | `1,113.38 ms` | `17,922.36 ms` | `56,325` | **ELIMINATE** (`W4 warm +73%`) |
| `w7_qp5a_mxf4` (`FP4_MXF4=1`) | `164.69 s` | `202.37` | `275.10` | `1,279.01 ms` | `7,285.94 ms` | `1,784.16 ms` | `29,390.99 ms` | `56,325` | **ELIMINATE** (`+66%` W4 cold vs `S33`) |

#### Wave 8 — 43-Case `quality_ab_broad.jsonl` Gate & Short-Prefill TTFT Probe
- **43-case paired gates vs `w8_base` (`nll=1.410498`, `needle=3/4`, `tool=5/5`, `json=5/5`):**
  - `w8_combo_lossless_p6` (`TMA2D=1 + PACKGQA=1 + PREP_FUSED=1`): **`ΔNLL = +0.000000` (`PPL +0.000%`), PASS**
  - `w8_qp3_int8tc` (`INT8_TC=1`): **`ΔNLL = +0.000000`, PASS** *(note: 43-case texts are mostly `<= 2K`; sparse `> 2,048` paired NLL still pending before promoting `INT8_TC` default)*
  - `w8_qd4_ef` (`EVICT_FIRST=1`): **`ΔNLL = +0.000000`, PASS**
  - `w8_combo_all_int8tc`: **`ΔNLL = +0.000000`, PASS**
  - `w8_p5a_cublaslt` (`DENSE_FP8=1 + CUBLASLT=1`): **`ΔNLL = +0.003610` (`PPL +0.362%`), FAIL** (matches Wave 5 `DENSE_FP8=1` exactly — loss is dense FP8 quantization, not cuBLASLt)
- **Short-prefill cold TTFT probe (`w8_base` -> `w8_combo_lossless_p6`, 3-rep median):**
  - `pt=2,710`: `117.19 -> 114.65 ms` (**`-2.17%`**)
  - `pt=5,526`: `214.05 -> 210.39 ms` (**`-1.71%`**)
  - `pt=11,182`: `430.42 -> 426.30 ms` (**`-0.96%`**)
  - `pt=52,142`: `1,945.82 -> 1,936.80 ms` (**`-0.46%`**)

#### Wave 9 — Final Matched `ABBA` (Lossless Stack: `TMA2D=1 + PACKGQA=1 + PREP_FUSED=1 + EVICT_FIRST=1` on `D1 + P4d-3stage + QP1`)
- **`A` mean (`w9_a1`, `w9_a2`) vs `B` mean (`w9_b1`, `w9_b2`), `308/308 OK`, `100.0%` tool valid, `ΔNLL = +0.000000`:**
  - **Overall agg:** `225.48 -> 228.28 t/s` (**`+1.24%`**)
  - **Overall wall:** `140.85 -> 141.12 s` (noise; `W4` wall **`33.82 -> 31.92 s`, `-5.62%`**)
  - **`W1` cold TTFT:** `817.25 -> 810.62 ms` (**`-6.63 ms / -0.81%`**)
  - **`W2` (108K–121K):** cold `4,328.63 -> 4,315.80 ms` (`-12.83 ms`), dec **`293.18 -> 304.57 t/s` (`+3.89%`)**, agg **`224.60 -> 233.68 t/s` (`+4.04%`)**
  - **`W4` (420K–425K):** cold **`17,724.21 -> 17,674.08 ms` (`-50.14 ms / -0.28%`)**, dec **`280.08 -> 285.41 t/s` (`+1.90%`)**
  - Replicate tightness: `w9_b1` vs `w9_b2` W4 cold `17,672.96` vs `17,675.19 ms`, W2 dec `304.58` vs `304.56 t/s`.

#### Remaining Open Items (Optional Next Phase)
- Flip verified lossless winners (`TMA2D=1`, `PACKGQA=1`, `PREP_FUSED=1`, `EVICT_FIRST=1`) to default-ON in `src/environ.rs` / C++ once reviewed (currently kept opt-in per repo policy).
- Run sparse `> 2,048`-token paired NLL check for `QP3` (`INT8_TC=1`) before considering promotion.
- Wire remaining Rust-only items: `QD1a`/`QD1b` (`qwen_qsa_split_kv_verify_multiq_fp4` + `DRAGHAENGINE_QSA_VERIFY_INDEX_SHARE=1` with `blk_row_stride=k_verify`), `QD5` (3-GDN-layer-lookahead async tiered KV), and `P4e` MXFP8 Rust loader (only after MXFP8 grouped kernel closes the gap vs `bk128<3>`'s `405.8 / 212.0 TF/s`).
- Confirm `D2` (`qwen_hc_inject_and_norm` already exported in `csrc/cuda_shims/qwen_ops.cu:5589`) and `D3` (`conv_prefill_vec8_opt_kernel<true>` already live in `csrc/cuda_shims/qwen_gdn.cu:5201`).

### 6.7 Wave 10 Closure, Stage C Live 4-Engine Max-Knobs, Stability & VM Teardown (Dec 19–20, 2026)

Full details and tables live in `reports/sm120_plan/FOUR_ENGINE_BEST_KNOBS_COMPARISON.md`; raw JSON/MD/CSV artifacts are harvested under `reports/sm120_plan/{wave10,stage_c}/`.

- **Remaining QSA & Roadmap Items Closed:**
  - **`QP2` fused strip+merge (`benches/sm120_p2c_strip_bench.cu`, `425K`):** `score+1pass` beats `fused_strip+merge` everywhere (`Q=1`: `0.145 vs 0.724 ms`, `Q=64`: `0.598 vs 1.417 ms`, `Q=128`: `1.009 vs 1.994 ms`) — **eliminated**.
  - **`QP3 INT8_TC=1`:** passes **both** 43-case (`ΔNLL = +0.000000`, `needle 3/4`, `tool 5/5`, `json 5/5`) and `4,558`-token sparse `>2K` (`ΔNLL = -0.000113`, `PPL -0.011%`, `PASS`). Agentic `77/77 OK`: `agg 230.55 t/s` (`+1.4%`), `W3a cold 1,061.81 ms` (`-3.8%`), `W4 agg 114.65 t/s` (`+9.7%`).
  - **`QD1a` exact union & `QD1b` index-share:** standalone 3-list exact union `max_err=2.235e-08 PASS`; 43-case & `4,558`-token sparse NLL both `ΔNLL=+0.000000` (`exact=1.0000`). Kept **OFF/opt-in** because `agentic_suite_colab.jsonl.gz` decode regressed `-10.1%` (`QD1a: 249.22 t/s`) / `-5.8%` (`QD1b: 260.92 t/s`) vs default `S33` (`277.12 t/s`).
  - **`QD5` (`tiered_lookahead.rs`) & `P4e` (`mxfp8_loader.rs`):** release unit tests **`4/4 PASS` (`0.00 s`)**.
  - **Promoted defaults ON (`TMA2D=2u`, `PACKGQA=1`, `PREP_FUSED=1`, `EVICT_FIRST=1`):** `qwen4_cuda_math` **`41/41 PASS` (`4.92 s`)**, 43-case `mean_nll=1.4104984464682535` (exact match to `w8_base`), `w10_defaults` agentic **`77/77 OK`, `wall=132.65 s`, `dec_p50=278.83 t/s`**.
- **Stage C Live 4-Engine Best-Knobs Summary (exact same `Qwen4-35B-A3B-FP8` weights, RTX PRO 6000 `sm_120a`):**
  - **DraghaEngine (`w10` lossless / `adaptive-k` / `all-optin`):** **`386.8 t/s` lossless @ `16K`**, **`367.9 t/s` opt-in / `337.2 t/s` lossless (`FP8 KV`) @ `1K`**, `16K` TTFT `593.7 ms` (`26.7K tok/s`), **`49.5–51.7 GiB` VRAM** (`~42–45%` less than peers); `C_max = 32 / 2` (`~92–157` active `1K` users @ `10–20 s` think; `C=48` missed SLO at `2,129–2,193 ms` due to `+7.5 ms` `1K` prefill delta vs Dec 18's `C=48` PASS / `126–211` users).
  - **vLLM `0.35.0` (`FI + MTP-3 + b16k` / `MTP-2 + async`):** enabling FlashInfer (`nvcc`/`ninja`) + `gpu_mem=0.92` + `b16k` + `MTP-3` jumped `1K C_max` **`24 -> 64 PASS`** (`agg 2,320.0 t/s`, `~146–237` active users), `16K` TTFT **`471.4 ms` (`33.7K tok/s`)**, decode `323.4 / 322.9 t/s`, `88.8 GiB` VRAM.
  - **SGLang `1.0.1` (`NEXTN MTP-2/3`, no `--enable-mixed-chunk`):** unlocking `NEXTN` boosted decode `+65%` (`156.0 -> 257.1 t/s` @ `1K`, `152.8 -> 253.0 t/s` @ `16K`), `1K C_max = 48` (`agg 1,859.8 t/s`, `~115–188` active users), `88.7–89.7 GiB` VRAM.
  - **TensorRT-LLM `1.4.0rc7` (`MTP d3, f88`):** `1K C_max = 32` (`agg 980.1 t/s`, `~60–98` active users), `16K C_max = 1` (`1,352 ms` TTFT, `12.5K tok/s`), `87.1–94.4 GiB` VRAM.
- **Sustained `C=32×6` Stability (`192/192 OK`, `0` errors on all 4 engines):**
  - DraghaEngine: `TTFT -1.3%` / `TPOT +0.6%`, `RSS 31,526 -> 31,558 MiB` (zero leak), `55.9 GiB` VRAM max, `63°C` / `433 W` max. (`C=64×3`: `192/0`, `2,087.4 t/s`, saturated queue drift `TTFT +47.9%`.)
  - vLLM: `TTFT +0.1%` / `TPOT -1.2%`; SGLang: `TTFT -6.5%` / `TPOT +0.9%`; TRT-LLM: `TTFT +0.1%` / `TPOT +1.9%`.
- **GCP Teardown Verified:** `qwen4-perf-full-a` VM and `350 GB` disk deleted (`instances list: 0 items`, `disks list: 0 items`); all 3 `200 GB` snapshots preserved `READY`.