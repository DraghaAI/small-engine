# Dragha Small Engine (`Qwen4-35B-A3B` · Blackwell `sm_120a`)

**Zero-PyTorch, clean-room Rust + Blackwell CUDA (`sm_120a`) inference runtime for `Qwen/Qwen4-35B-A3B-FP8`**, published under a **Source-Available Non-Commercial Evaluation License** so anyone can inspect the code, compile from source (or run our prebuilt `sm_120a` binary), and independently validate our 4-engine Blackwell benchmarks published at **[dragha.ai/dragha-engine](https://dragha.ai/dragha-engine/)**.

> **Licensing & Product Split:**
> - **`DraghaAI/small-engine` (this repo):** Free to compile, inspect, reproduce benchmarks, and evaluate internally under the [Dragha Benchmark & Evaluation License](LICENSE). Any production serving, hosted API, or commercial integration requires a Dragha Commercial License.
> - **Flagship Dragha Engine (Commercial):** Our multi-family, multi-GPU datacenter engine (`B200 sm_100f` / `B300 Ultra sm_103a`, DeepSeek-V4.1, Kimi-K3.1, Wide-EP NVLink 5, ServeCast SLA control plane) is commercially licensed. Contact **[info@dragha.ai](mailto:info@dragha.ai)**.

---

## Wave 13b 4-Engine Benchmark Summary (RTX PRO 6000 Blackwell · 96 GB · `sm_120a`)

**Verified live on AWS `g7e.12xlarge`** (NVIDIA RTX PRO 6000 Blackwell Server Edition, `96 GB`, `sm_120a`, CUDA `13.5`). All four engines evaluated on identical unmodified **`Qwen/Qwen4-35B-A3B-FP8`** weights (`57 GB`, 33 shards), CUDA `13.5`, SLO gates `TTFT p95 ≤ 2,000 ms`, `TPOT p95 ≤ 50 ms`, `error rate ≤ 1%`, quality gate `ΔNLL ≤ +0.001`. Full dataset in [`benchmarks/wave13b_data.json`](benchmarks/wave13b_data.json) and interactive charts at **[dragha.ai/dragha-engine/benchmarks](https://dragha.ai/dragha-engine/benchmarks/)**.

### 1. Uncached `1024/256` Capacity (`C=64` SLO PASS)

| Engine | Track | SLO Status | TTFT p50 / p95 | Agg Output | Peak VRAM | Quality (`ΔNLL`) | vs `vLLM 0.35.0` |
|---|---|---|---:|---:|---:|---:|---:|
| **Dragha Small Engine (`w13b` FP8 — default)** | Lossless unmodified FP8 | **`C=64 PASS`** | **1,195 / 1,904.7 ms** | **2,685.0 tok/s** | **73.7 GiB** | **`−0.001256` PASS** | **`+15.7%` (−13.0 GiB)** |
| **Dragha Small Engine (`w13b` NVFP4 — opt-in)** | Routed-MoE NVFP4 (`M ≥ 33`) | **`C=64 PASS`** | **1,079 / 1,723.5 ms** | **3,345.2 tok/s** *(4,205.2 @ C=128)* | **61.5 GiB** | `+0.008291` *(opt-in)* | **`+44.2%` (−25.2 GiB)** |
| `vLLM 0.35.0` (`FI + MTP-3 + b16k`) | Lossless FP8 | `C=64 PASS` | 1,640 / 1,923.6 ms | 2,320.0 tok/s | 86.7 GiB | baseline | baseline |
| `SGLang 1.0.1` (`NEXTN MTP-2/3`) | Lossless FP8 | `C=48 PASS` | 1,242 / 1,763.4 ms *(C=48)* | 2,000.0 tok/s *(C=32/64)* | 86.6 GiB | — | `−13.8%` |
| `TensorRT-LLM 1.4.0rc7` (`MTP d3, f88`) | Lossless FP8 | `C=32 PASS` | 1,404 / 1,407.7 ms *(C=32)* | 980.1 tok/s | 85.1 GiB | — | `−57.8%` |

### 2. Shared-Prefix Multi-Turn (`16K/256`, 87.1% Cached) & Real 77-Request Coding Agentic Suite (`18K → 425K`)

| Benchmark | Dragha `w13b` FP8 (Default) | Dragha `w13b` NVFP4 (Opt-In) | Nearest Peer |
|---|---|---|---|
| **16K Cached (`C=24 PASS`)** | **1,216.7 tok/s** (`+20.6%` vs SGLang) | **1,463.8 tok/s** (`+45.1%` vs SGLang) | SGLang `1.0.1`: `1,009.0 tok/s` |
| **Real 77-Req Coding Agent (`W1–W4`)** | **77/77 OK · 139.0 s · 100% tool JSON** | **77/77 OK · 108.1 s · 100% tool JSON** | 0 `<think>` leaks, `89.6%` cache hit |
| **W4 `425K` Warm TTFT** | **246.8 ms** (`63.3×` vs 15.63 s cold) | **234.8 ms** (`61.5×` vs 14.43 s cold) | — |
| **1M-Token Context Needle** | **1,040,025 tokens PASS** (single 96 GB GPU) | — | Elastic NVFP4 KV (`5.98 GiB / 1M`) |

---

## Quickstart (`sm_120a` Blackwell / `sm_89` Ada)

### Option A: Build from Source (Recommended)

#### Prerequisites
- Linux `x86_64` with **CUDA Toolkit 13.5** (or 12.8+ for `sm_120a`)
- **Rust 1.85+** (`cargo`, `rustc`)
- Optional (recommended for full Wave 13b speed): `pip install --no-deps flashinfer-python==0.7.6.post1` so `scripts/build_cuda_shims.sh` compiles the direct CUTLASS SM120 FP8 grouped GEMM shim (`libdragha_engine_cutlass_moe.so`).
- Local copy of `Qwen/Qwen4-35B-A3B-FP8` safetensors weights.

```bash
# 1. Build all 7 SM120a CUDA shims (including CUTLASS FP8 grouped GEMM)
DRAGHAENGINE_CUDA_ARCHS=120a bash scripts/build_cuda_shims.sh

# 2. Build the zero-PyTorch OpenAI-compatible server binary
cargo build --release --features cuda --example genai_perf_server

# 3. Launch (default lossless FP8 track, ΔNLL -0.001256 PASS)
DRAGHAENGINE_PROFILE=perf \
DRAGHAENGINE_CUDA_SHIM_DIR="$(pwd)/build/release/cuda_shims" \
./target/release/examples/genai_perf_server \
  --model-path /path/to/Qwen4-35B-A3B-FP8 \
  --model Qwen4-35B-A3B-FP8 \
  --load-format cuda \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --mtp-spec-steps 2 \
  --port 8000
```

To run the **opt-in routed-MoE NVFP4 track** (`3,345.2 tok/s` @ `C=64`, `4,205.2 tok/s` @ `C=128`), prepend `DRAGHAENGINE_MOE_WEIGHT_DTYPE=nvfp4`.

### Option B: Build & Run with Docker (`Dockerfile.sm120`)

```bash
docker build -f Dockerfile.sm120 -t dragha-small-engine:sm120 .
docker run --gpus all --rm -p 8000:8000 \
  -v /path/to/Qwen4-35B-A3B-FP8:/models/Qwen4-35B-A3B-FP8:ro \
  -e DRAGHAENGINE_PROFILE=perf \
  dragha-small-engine:sm120 \
  --model-path /models/Qwen4-35B-A3B-FP8 --model Qwen4-35B-A3B-FP8 \
  --load-format cuda --max-num-seqs 128 --max-num-batched-tokens 8192 --mtp-spec-steps 2
```

---

## Reproducing the 4-Engine Benchmarks

All benchmark scripts in [`scripts/`](scripts/) are **stdlib-only Python 3.10+** OpenAI-compatible HTTP/SSE clients with zero engine-specific code paths:

### 1. Uncached Capacity Sweep (`1K/256` & `16K/256`, SLO Gate `TTFT p95 ≤ 2,000 ms`, `TPOT p95 ≤ 50 ms`)
```bash
python3 scripts/bench_concurrency_sweep.py \
  --url http://127.0.0.1:8000 \
  --endpoint completions \
  --cells 1024/256,16384/256 \
  --concurrencies 1,2,4,8,16,24,32,48,64 \
  --waves 2 --repeats 2 --warmup-waves 1 \
  --temperature 0 --top-p 1 --ignore-eos true \
  --mode capacity --slo-ttft-p95-ms 2000 --slo-tpot-p95-ms 50 --max-error-rate 0.01 \
  --out results_dragha_fp8.jsonl
```

### 2. Unbiased `arXiv:2612.17856` Paper-Parity Suite (`W-fixed`, `W-chat`, `W-prefix`)
```bash
# Print exact matched server commands for Dragha, vLLM, SGLang, TRT-LLM:
python3 scripts/bench_paper_parity.py --print-fair-commands

# Run parity sweep against any running OpenAI server:
python3 scripts/bench_paper_parity.py --url http://127.0.0.1:8000 --out parity.json
```

### 3. Paired Quality Gate (`ΔNLL ≤ +0.001` on 43-Case Broad Corpus + `>2K` Sparse QSA)
```bash
# 43-case broad corpus (10,782 scored tokens + needle + tool JSON)
python3 scripts/quality_ab.py \
  --cases scripts/quality_ab_broad.jsonl \
  --baseline-name ref --baseline-url http://127.0.0.1:8000 --baseline-model Qwen4-35B-A3B-FP8 \
  --candidate-name cand --candidate-url http://127.0.0.1:8001 --candidate-model Qwen4-35B-A3B-FP8 \
  --max-delta-nll 0.001 --min-tool-json-rate 1.0 \
  --out quality_ab_report.json

# >2K sparse QSA paired NLL check
python3 scripts/check_sparse_nll.py --url http://127.0.0.1:8000 --out base_sparse.json
python3 scripts/check_sparse_nll.py --url http://127.0.0.1:8001 --baseline base_sparse.json --out cand_sparse.json
```

### 4. Peer Engine Comparison Reference Flags
- **vLLM `0.35.0`**: FlashInfer `0.7.6.post1` GDN prefill & sampling, `--gpu-memory-utilization 0.92`, `--max-num-batched-tokens 16384`, MTP-3 speculative decoding, `VLLM_USE_RUST_FRONTEND=1`.
- **SGLang `1.0.1`**: `--speculative-algorithm NEXTN` (MTP-2/3), `--kv-cache-dtype fp8_e4m3`, `--chunked-prefill-size 8192` (`--enable-mixed-chunk` omitted due to `CUDA_ERROR_ASSERT 710` at `C=2`).
- **TensorRT-LLM `1.4.0rc7`**: PyTorch backend, `--free_gpu_memory_fraction 0.88`, MTP `max_draft_len=3`, `--omit-min-tokens`.

---

## Running Automated Tests

```bash
# CPU unit + integration tests (no GPU required)
cargo test --lib -- --test-threads=1
cargo test --example genai_perf_server -- --test-threads=1
cargo test --test qwen4_golden_parity --test qwen4_engine_coverage -- --test-threads=1

# Live Blackwell CUDA math & kernel tests (requires NVIDIA GPU + built shims)
DRAGHAENGINE_CUDA_SHIM_DIR="$(pwd)/build/release/cuda_shims" \
cargo test --release --features cuda --test qwen4_cuda_math -- --test-threads=1
```

---

## Documentation & Deep-Dive Engineering

- **[Dragha Engine Benchmarks & Methodology](https://dragha.ai/dragha-engine/)** — Interactive 4-engine comparison charts, Little's Law session calculator, and unit economics
- **[Engineering Blog — Inside Dragha Engine](https://dragha.ai/blog/)** — 7-part deep systems series covering Blackwell kernel fusion, CUTLASS-free `tcgen05`/TMEM FP4 PTX, YOCO prefix caching, and honest NLL benchmarking
- [`docs/deployment-profiles.md`](docs/deployment-profiles.md) — `perf`, `low-vram`, and `multi-gpu` profiles & precision knobs
- [`docs/genai-perf.md`](docs/genai-perf.md) — OpenAI HTTP/SSE flags and telemetry
- [`docs/dashboard.md`](docs/dashboard.md) — Live `/dashboard` and `/metrics` endpoints
- [`docs/BENCHMARKS_AND_ARCHITECTURE.md`](docs/BENCHMARKS_AND_ARCHITECTURE.md) — Consolidated Wave 13b benchmarks, quality gates, and Blackwell `sm_120a` kernel architecture

---

## License & Commercial Use

This repository is licensed under the **[Dragha Benchmark & Evaluation License v1.0](LICENSE)** (Source-Available, Non-Commercial):
- **Free:** Compile, inspect, reproduce benchmarks, conduct academic research, and evaluate internally.
- **Commercial License Required:** Production serving, hosted/managed APIs, SaaS/cloud offerings, or commercial product integration.

For **commercial licensing**, **custom pilots**, or access to the flagship multi-GPU **Dragha Engine** (`B200`/`B300`, DeepSeek-V4.1, Kimi-K3.1):
- **Email:** [info@dragha.ai](mailto:info@dragha.ai)
- **Website:** [https://dragha.ai/](https://dragha.ai/)
