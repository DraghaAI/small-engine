# GenAI-Perf (NVIDIA) for the Qwen4 engine

[GenAI-Perf](https://github.com/triton-inference-server/perf_analyzer/tree/main/genai-perf)
is NVIDIA's load generator for LLM serving. It streams requests at an
OpenAI-compatible endpoint and reports the metrics that describe prefill and
decode separately:

| Metric | Meaning | Qwen4 bottleneck it exposes |
| --- | --- | --- |
| **TTFT** | time from request to first streamed token | prefill: attention (MLA), MoE routing, long-context indexer |
| **ITL** | gap between streamed tokens | decode: memory-bandwidth-bound MLA / MoE / MTP steps |
| **Output token throughput** | aggregate output tokens/s at a concurrency | batching efficiency (KV budget, scheduler) |
| **Request throughput** | completed requests/s | end-to-end capacity |
| **Request latency** | p50/p99 request time | tail behaviour under load |

This repository ships two pieces:

| Piece | Purpose |
| --- | --- |
| `examples/genai_perf_server.rs` | OpenAI-compatible HTTP front end (`/v1/completions`, `/v1/chat/completions`, SSE streaming) over the CPU-portable Qwen4-V4 engine topology |
| `scripts/genai_perf_qwen4.py` | Qwen4 ISL/OSL/concurrency presets, artifact capture, Markdown report |

```mermaid
flowchart LR
    A["GenAI-Perf (NVIDIA)<br/>ISL / OSL / concurrency sweep"] -->|"OpenAI + SSE"| B["genai_perf_server<br/>(examples/)"]
    B -->|"AddRequest / step()"| C["LLMEngine<br/>(scheduler + KV blocks)"]
    B -.->|"same client, real weights"| D["vLLM / SGLang / TRT-LLM<br/>Qwen4 endpoint"]
```

## 1. Install GenAI-Perf

GenAI-Perf runs on Linux (native, WSL2, or a container). On Windows, use WSL2
or the NVIDIA Triton SDK image:

```bash
# Linux / WSL2 (Python 3.10+)
pip install genai-perf --extra-index-url https://pypi.ngc.nvidia.com

# or containerised (no host install)
docker run --rm --net=host -v "$PWD:/work" -w /work \
    nvcr.io/nvidia/tritonserver:25.01-py3-sdk genai-perf profile --help
```

Verify with `genai-perf --version`. The harness targets the current GenAI-Perf
CLI (`--endpoint-type`, `--num-dataset-entries`, `--measurement-interval`).
`--dry-run` on the harness prints the exact commands and does not require
GenAI-Perf. When GenAI-Perf runs inside a container, map the repository (and
`--artifact-root`) so the paths in the commands resolve inside the container.

## 2. Quickstart A — measure the Rust engine

Terminal 1 (serves the CPU-portable V4 topology with dummy weights):

```bash
cargo run --offline --release --example genai_perf_server -- --port 8000
```

Terminal 2:

```bash
# Fast sanity sweep (128 in / 32 out, concurrency 1-4)
python scripts/genai_perf_qwen4.py --preset smoke

# Balanced 1K-2K context sweep, 256-512 output tokens
python scripts/genai_perf_qwen4.py --preset standard

# Inspect the matrix without running anything
python scripts/genai_perf_qwen4.py --preset full --dry-run
```

Results are written to:

- `reports/GENAI_PERF_REPORT.md` — Markdown table + reproduction command.
- `reports/genai_perf/<UTC-stamp>/<case>/` — raw GenAI-Perf JSON/CSV exports,
  captured stdout/stderr.
- `reports/genai_perf/<UTC-stamp>/summary.json` — machine-readable results.

## 3. Quickstart B — measure a real Qwen4 deployment

The harness is a client, so it works unchanged against a GPU server with real
weights (vLLM, SGLang, TensorRT-LLM, a hosted API):

```bash
python scripts/genai_perf_qwen4.py \
    --url 10.0.0.5:8000 \
    --model qwen4-ai/Qwen4-V4-Flash \
    --endpoint-type chat \
    --preset standard \
    --header "Authorization: Bearer $DEEPSEEK_TOKEN" \
    --artifact-root reports/genai_perf/gpu-b200
```

Use `--endpoint-type completions` if the server only exposes
`/v1/completions`. `--isl`, `--osl`, `--concurrency`, and
`--prompts-per-concurrency` override the preset.

## 4. Presets

| Preset | ISL | OSL | Concurrency | Use |
| --- | ---: | ---: | --- | --- |
| `smoke` | 128 | 32 | 1, 2, 4 | endpoint / server sanity |
| `standard` | 1024, 2048 | 256, 512 | 1, 8, 32, 64 | chat & RAG profile |
| `long` | 4096, 8192 | 512, 1024 | 1, 4, 16 | long-context Qwen4 |
| `full` | 128, 1024, 2048, 4096 | 128, 512 | 1, 4, 16, 32, 64, 128 | capacity report |

Default is `max(concurrency * 10, 20)` unique synthetic payloads per case;
GenAI-Perf reuses them for the measurement interval. All cases are streaming
(`--streaming`), with fixed ISL and OSL (`stddev = 0`) and `ignore_eos:true` so
decode length is exactly OSL.

## 5. What the bundled server does and does not measure

`examples/genai_perf_server.rs` runs the real Rust scheduler, block manager,
sequence state machine, and V4 decoder topology, but:

- weights are **dummy** (`load_format = "dummy"`), so output quality is
  meaningless — the numbers measure the engine path, not model quality;
- the prompt is tokenized with the **byte tokenizer**, so `usage.prompt_tokens`
  and GenAI-Perf's client-side prompt tokenization differ; the server's
  `--max-model-len` (default 131072 bytes) is sized so an 8K-token synthetic
  prompt still fits after several-fold byte expansion;
- streaming chunks are one printable character per sampled token, keeping chunk
  and token counts aligned;
- there is no authentication, prefix caching, or chunked prefill.

Use it for regression testing of the engine loop (batching, KV accounting, SSE
latency) on any host, including this Windows dev box. For production Qwen4
numbers (real weights, MLA/MoE kernels, GPU batching), point `--url` at the GPU
deployment instead.

## 6. Reading the numbers

- **Compare only at equal ISL/OSL/concurrency.** TTFT grows with ISL; ITL and
  throughput depend on batch shape.
- **TTFT ≈ prefill cost.** On Qwen4 this is dominated by MLA attention and
  MoE routing; chunked prefill (when enabled) trades TTFT for decode smoothness.
- **ITL p50 ≈ decode step time / tokens accepted per step.** MTP/speculative
  decoding lowers ITL because more tokens are accepted per step.
- **Output tok/s saturates when the KV budget or scheduler cap binds.** If it
  flattens while TTFT keeps rising, requests are queueing — a capacity, not a
  kernel, result.
- **p99 matters.** A low p50 with a high p99 usually means preemption
  (`insufficient_system_resource`) or uneven expert load.
- Warmup requests (`--warmup-requests`, default 5) are issued before measurement
  to avoid charging CUDA graph capture / FlashBoot / first-batch costs to the
  measured interval.

## 7. Notes and pitfalls

- GenAI-Perf needs an **OpenAI-compatible** endpoint. DraghaEngine's upstream
  Python package exposes `LLM.generate`, not HTTP; use
  `examples/genai_perf_server.rs` or deploy the same weights behind vLLM /
  SGLang / TRT-LLM for the HTTP path.
- Some GenAI-Perf releases do not support `--use-server-token-count`; the
  harness adds it only when `genai-perf profile --help` advertises it. Without
  it, output-token throughput is derived from client-side tokenization.
- `--measurement-interval` is milliseconds; GenAI-Perf measures for
  `3 * interval` with the default stability percentage, so a slow CPU run still
  yields samples. The presets use 5-15 s.
- GenAI-Perf reports client-observed latency, so a slow client or network adds
  to TTFT/ITL. Keep the load generator on the same host or network segment as
  the server when comparing kernels.
- A run needs at least `num_dataset_entries >= concurrency`; the harness
  enforces this.
- If `/health` is absent on the target, pass `--skip-health-check`.
- NVIDIA has marked GenAI-Perf as being phased out in favour of
  [AIPerf](https://github.com/ai-dynamo/aiperf). The presets and OpenAI server
  here are tool-agnostic, so the same endpoint can be driven by AIPerf.

## 8. Verification status

On this Windows host the full GenAI-Perf client is not installed. The
following are verified here:

```bash
python -m py_compile scripts/genai_perf_qwen4.py
python scripts/genai_perf_qwen4.py --preset full --dry-run
cargo check --offline --example genai_perf_server
```

The server itself is smoke-tested against live traffic: streaming chat
completions, a non-streaming token-id completion, 8 concurrent streaming
requests, a 20,000-byte prompt (after the 128K-byte default context change), and
the over-long-prompt `400` path for prompts beyond `--max-model-len`. Run the
harness on a Linux/WSL2 host with GenAI-Perf installed to produce measurements.
