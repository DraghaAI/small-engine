# Engine dashboard

The GenAI-Perf server (`examples/genai_perf_server.rs`) serves a dependency-free
web dashboard from the same binary — no CDN, no build step, works offline.

## Run

```text
cargo run --offline --release --example genai_perf_server -- --port 8000
```

Then open <http://127.0.0.1:8000/dashboard> (also served at `/`).

## What it shows

| Panel | Source |
|---|---|
| Status pill (ready / loading / unreachable), uptime, served model | `GET /health`, `GET /metrics` |
| Requests started/completed/failed, in-flight (HTTP layer) | `GET /metrics` → `totals` |
| Prefill requests, active requests (engine scheduler: decoding + prefill breakdown) | `GET /metrics` → `engine` |
| Prefill tok/s (live prompt-processing rate) and total prefilled tokens | `GET /metrics` → `engine.prefilled_tokens` differentiated between polls |
| Host load: CPU %, load averages, memory used/total, per-GPU util/memory/temp/power (via `nvidia-smi`), KV-cache block occupancy | `GET /metrics` → `system` + `engine` |
| Prompt / completion / cached token totals | `GET /metrics` → `totals` |
| Completion & prompt tok/s, plus per-request latency/TTFT charts | browser-derived rates between `/metrics` polls + latest samples |
| TTFT and end-to-end latency avg/p50/p95 (last 512 completed requests) | `GET /metrics` → `latency` |
| Recent requests table (id, type, status, token counts, TTFT, duration) | `GET /metrics` → `recent` (last 50) |
| Engine configuration (layers, vocab, context, blocks, load format, …) | `GET /metrics` → `config` |
| Playground: send a streaming or non-streaming chat completion and see TTFT/tok/s | `POST /v1/chat/completions` (in dummy load format the returned text is a per-token placeholder — the Playground says so inline) |

Polling defaults to 1 s (0.5–5 s selectable) and can be paused. The **Engine base
URL** field lets the same page monitor a remote engine (`Access-Control-Allow-Origin: *`
is already sent by the server); it is remembered in `localStorage`. Opening
`examples/dashboard.html` as a `file://` page defaults the base URL to
`http://127.0.0.1:8000`.

## Endpoints

- `GET /`, `GET /dashboard` — the dashboard HTML (`text/html`)
- `GET /metrics` — JSON snapshot: `model`, `engine_ready`, `uptime_s`, `totals`,
  `latency` (avg/p50/p95 for TTFT and request duration), `engine`
  (`prefill_requests`, `running_requests`, `active_requests`,
  `kv_used_blocks`, `kv_total_blocks`), `system` (`cpu_pct`, `load1/5/15`,
  `cpu_count`, `mem_total_mib`, `mem_used_mib`, `gpus[]`), `recent`, `config`
- `GET /health` — unchanged shape (`status`, `model`), plus `engine_ready` and `uptime_s`

## Disabling

```text
cargo run --offline --release --example genai_perf_server -- --disable-dashboard
# or: DRAGHAENGINE_GENAI_PERF_DASHBOARD=0
```

`GET /` and `GET /dashboard` then return 404; `/metrics` and the inference
endpoints are unaffected.

## Scope / limitations

Counters live in the HTTP front end (`DashboardStats` in
`examples/genai_perf_server.rs`), updated by `handle_completion` on every
`/v1/completions` and `/v1/chat/completions` request:

- token totals come from the `usage` values the server already computes
  (byte-tokenizer counts in dummy mode),
- TTFT is the time from request handling to the first sampled token,
- client disconnects mid-stream are recorded as `aborted`.

In the default dummy load format (synthetic topology, no checkpoint) the server returns one printable placeholder character per sampled token — e.g. `token_text()` in `genai_perf_server.rs`. Random-looking characters in the Playground output are therefore expected in dummy mode; use `--model-path <checkpoint> --load-format auto|cuda` for real decoded text.

The engine thread owns the `LLMEngine` behind a channel, so it publishes a
small scheduler snapshot (`EngineLiveStats` in `examples/genai_perf_server.rs`)
into shared atomics after every loop iteration; `GET /metrics` reads those.
`prefill_requests` counts sequences whose prompt is not fully in the KV cache
yet (queued, mid chunked prefill, or prompted-but-not-decoding);
`running_requests` counts decoding sequences; `active_requests` is the
scheduler's unfinished total. KV occupancy comes from the block manager.
`prefilled_tokens` is the scheduler's cumulative count of prompt tokens
processed by prefill steps; the dashboard differentiates it between polls to
show live prefill tok/s (the KPI reads `—` when connected to a server that
does not report it).

Host load is sampled on demand by the HTTP side and cached for 2 s:

- CPU % and load averages come from `/proc/stat` / `/proc/loadavg` (Linux
  only; the CPU % sample takes two snapshots ~120 ms apart),
- memory comes from `/proc/meminfo` (`used = total - available`),
- GPU rows come from a single `nvidia-smi --query-gpu=...` call when the
  binary is on PATH; without it the GPU cards are omitted and the dashboard
  still shows the engine's KV-cache occupancy.

Deeper scheduler internals (preemptions, block-level detail) and per-step
engine stats remain available in the server log via `--log-stats`
(`StatsLogger` in `src/engine/stats_logger.rs`).