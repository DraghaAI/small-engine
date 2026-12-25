#!/usr/bin/env python3
"""
Unbiased arXiv:2612.17856-Parity Benchmark Harness (Stdlib-Only Python 3.10+).

Implements the workloads and methodology of arXiv:2612.17856 ("Qwen4-35B-A3B
on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention
Mixture-of-Experts Model"):
  - W-fixed:  (128,128), (1024,256), (8192,512), (32768,512) with unique
              per-(cell, repeat, req_idx) nonce prefixes (no prefix-cache reuse),
              ignore_eos=True, min_tokens=n_out, max_tokens=n_out, temperature=0.0
  - W-chat:   Multi-turn chat prompts at T=1.0, top_p=0.95, top_k=20
              (configurable via --temperature / --top-p / --top-k)
  - W-prefix: 8,192 shared prefix + 256 unique nonce suffix -> 256 output tokens

Zero engine-specific code paths: uses a single OpenAI-compatible HTTP SSE
client identically against every backend (`--url`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional


# Two-sided Student-t 95% critical values indexed by df = n - 1
_T_CRIT_95 = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    15: 2.1314,
    20: 2.0860,
    30: 2.0423,
}


def t_crit_95(n: int) -> float:
    if n <= 1:
        return 0.0
    df = n - 1
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    for k in sorted(_T_CRIT_95):
        if k >= df:
            return _T_CRIT_95[k]
    return 1.9600


def mean_ci95(values: list[float]) -> tuple[float, float]:
    """Return (mean, 95% Student-t CI half-width)."""
    if not values:
        return (0.0, 0.0)
    m = statistics.fmean(values)
    if len(values) < 2:
        return (m, 0.0)
    sd = statistics.stdev(values)
    hw = t_crit_95(len(values)) * sd / math.sqrt(len(values))
    return (m, hw)


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


_FILLER_VOCAB = (
    "system",
    "kernel",
    "memory",
    "cache",
    "attention",
    "router",
    "expert",
    "tensor",
    "vector",
    "matrix",
    "stream",
    "buffer",
    "token",
    "layer",
    "block",
    "graph",
    "batch",
    "queue",
    "device",
    "host",
    "scale",
    "weight",
    "state",
    "index",
    "query",
    "value",
    "output",
    "prefix",
    "decode",
    "prefill",
    "worker",
    "metric",
)


def make_nonce_tag(cell_id: str, repeat_idx: int, req_idx: int) -> str:
    seed = f"{cell_id}|{repeat_idx}|{req_idx}".encode("utf-8")
    digest = hashlib.sha256(seed).hexdigest()[:16]
    return f"[id:{cell_id}:r{repeat_idx}:q{req_idx}:{digest}] "


def make_filler_text(word_count: int, seed_offset: int = 0) -> str:
    if word_count <= 0:
        return ""
    n = len(_FILLER_VOCAB)
    words = [_FILLER_VOCAB[(i + seed_offset) % n] for i in range(word_count)]
    return " ".join(words)


def build_fixed_prompt(
    cell_id: str,
    repeat_idx: int,
    req_idx: int,
    filler_words: int,
) -> str:
    """
    Build a W-fixed prompt with the unique nonce at position 0 so prefix caching
    cannot match across any (cell, repeat, req_idx) tuple.
    """
    nonce = make_nonce_tag(cell_id, repeat_idx, req_idx)
    body = make_filler_text(max(0, filler_words - 12), seed_offset=req_idx % 31)
    return f"{nonce}{body}\nContinue sequentially with technical prose:\n"


def build_shared_prefix_chunk(shared_words: int = 8192) -> str:
    return (
        "Shared system architecture context: "
        + make_filler_text(max(0, shared_words - 6), seed_offset=0)
        + "\n---\n"
    )


def build_prefix_prompt(
    shared_prefix: str,
    repeat_idx: int,
    req_idx: int,
    unique_words: int = 256,
) -> str:
    """
    Build a W-prefix prompt with an identical shared prefix followed by a
    unique per-(repeat, req_idx) suffix so prefix caching helps on the shared block.
    """
    nonce = make_nonce_tag("prefix8192", repeat_idx, req_idx)
    tail = make_filler_text(max(0, unique_words - 14), seed_offset=(req_idx * 7) % 31)
    return f"{shared_prefix}{nonce}{tail}\nSummarize the unique tail:\n"


_CHAT_SEEDS = [
    [
        {"role": "system", "content": "You are a systems performance engineer. Give detailed, concrete technical analysis."},
        {"role": "user", "content": "We observe higher TPOT at batch=64 on a hybrid GatedDeltaNet + sparse MoE model when FP8 MoE stays on a SIMT GEMM instead of Tensor Cores. Explain why arithmetic intensity crosses over cleanly around M_per_expert and how split-K vs weight-stationary tiling interacts with L2 residency."},
        {"role": "assistant", "content": "At low active tokens per expert (M_e <= 4), DRAM weight bandwidth limits throughput so warp-per-row SIMT with streaming stores wins. As batch grows, per-expert M_e increases and compute/SMEM staging dominate."},
        {"role": "user", "content": "Walk through the exact roofline transition for 8 active experts out of 256 with hidden=2048, moe_inter=512 at concurrency 1, 16, and 64, and write clean pseudo-CUDA scheduling logic."},
    ],
    [
        {"role": "system", "content": "You are an experienced distributed database architect."},
        {"role": "user", "content": "Compare Raft log compaction strategies for write-heavy multi-tenant metadata stores under spiky NVMe tail latency."},
        {"role": "assistant", "content": "Dual-ring snapshot streaming with rate-limited catchup prevents follower stalls while bounding WAL growth."},
        {"role": "user", "content": "Design a lock-free snapshot chunk scheduler that respects read-IOPS budgets and handles leader step-down cleanly without orphaned temp files."},
    ],
    [
        {"role": "system", "content": "You are a senior Rust compiler and runtime engineer."},
        {"role": "user", "content": "Explain why pinned host-to-device DMA overlap matters less when CUDA Graph capture covers every decode bucket, and identify where host allocator jitter still leaks into p99 TPOT."},
        {"role": "assistant", "content": "Inside CUDA graphs, kernel launches are pre-recorded, shifting host bottlenecks into dynamic table copies and tokenizer detokenization."},
        {"role": "user", "content": "Show how to structure zero-allocation ring buffers for SSE detokenization and metrics snapshots so p99.9 decode tail stays flat at concurrency 64."},
    ],
    [
        {"role": "system", "content": "You are a quantitative applied mathematician."},
        {"role": "user", "content": "Derive the variance reduction achieved when combining two correlated speculative draft evaluators versus a single depth-3 MTP head under nucleus sampling (T=1.0, top_p=0.95, top_k=20)."},
        {"role": "assistant", "content": "Acceptance probability alpha(t) governs expected tokens per verify pass E[tau] = (1 - alpha^(K+1)) / (1 - alpha) when drafts are i.i.d."},
        {"role": "user", "content": "Extend this formula cleanly to batch concurrency C where verification cost grows sublinearly with verify tokens up to the Tensor Core saturation point, and solve for optimal draft length K*."},
    ],
]


def build_chat_messages(repeat_idx: int, req_idx: int) -> list[dict[str, str]]:
    base = [dict(m) for m in _CHAT_SEEDS[req_idx % len(_CHAT_SEEDS)]]
    # Keep first message unique so uncached W-chat does not spuriously hit prefix cache
    tag = make_nonce_tag("chat", repeat_idx, req_idx)
    base[0]["content"] = f"{tag}{base[0]['content']}"
    return base


@dataclass
class RequestResult:
    ok: bool
    ttft_ms: float
    total_ms: float
    tpot_ms: float
    completion_tokens: int
    prompt_tokens: int
    cached_tokens: int
    finish_reason: str
    error: str = ""


def parse_sse_line(raw_line: str) -> Optional[dict[str, Any]]:
    line = raw_line.strip()
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return {"_done": True}
    return json.loads(payload)


def send_streaming_request(
    parsed_url: urllib.parse.ParseResult,
    endpoint_path: str,
    payload: dict[str, Any],
    timeout_s: float = 300.0,
) -> RequestResult:
    body_bytes = json.dumps(payload).encode("utf-8")
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    conn_cls = (
        http.client.HTTPSConnection
        if parsed_url.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    first_tok_t: Optional[float] = None
    last_tok_t: Optional[float] = None
    token_events = 0
    usage_completion = 0
    usage_prompt = 0
    usage_cached = 0
    finish_reason = ""
    try:
        conn.request(
            "POST",
            endpoint_path,
            body=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(1024).decode("utf-8", errors="replace")
            return RequestResult(
                ok=False,
                ttft_ms=0.0,
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                tpot_ms=0.0,
                completion_tokens=0,
                prompt_tokens=0,
                cached_tokens=0,
                finish_reason="error",
                error=f"HTTP {resp.status}: {err_body}",
            )

        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace")
            try:
                evt = parse_sse_line(line)
            except json.JSONDecodeError:
                continue
            if evt is None:
                continue
            if evt.get("_done"):
                break
            if "error" in evt:
                return RequestResult(
                    ok=False,
                    ttft_ms=0.0,
                    total_ms=(time.perf_counter() - t_start) * 1000.0,
                    tpot_ms=0.0,
                    completion_tokens=0,
                    prompt_tokens=0,
                    cached_tokens=0,
                    finish_reason="error",
                    error=str(evt["error"]),
                )
            now = time.perf_counter()
            usage = evt.get("usage")
            if isinstance(usage, dict):
                usage_completion = int(usage.get("completion_tokens", usage_completion) or 0)
                usage_prompt = int(usage.get("prompt_tokens", usage_prompt) or 0)
                ptd = usage.get("prompt_tokens_details") or {}
                if isinstance(ptd, dict):
                    usage_cached = int(ptd.get("cached_tokens", usage_cached) or 0)
            choices = evt.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                has_tok = False
                if isinstance(c0.get("text"), str) and c0["text"] != "":
                    has_tok = True
                delta = c0.get("delta")
                if isinstance(delta, dict):
                    for key in ("content", "reasoning_content", "reasoning"):
                        val = delta.get(key)
                        if isinstance(val, str) and val != "":
                            has_tok = True
                            break
                    if delta.get("tool_calls"):
                        has_tok = True
                if has_tok:
                    token_events += 1
                    if first_tok_t is None:
                        first_tok_t = now
                    last_tok_t = now

        t_end = time.perf_counter()
        comp_toks = usage_completion if usage_completion > 0 else token_events
        total_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t is not None else total_ms
        decode_end = last_tok_t if last_tok_t is not None else t_end
        if comp_toks > 1 and first_tok_t is not None:
            tpot_ms = ((decode_end - first_tok_t) * 1000.0) / float(comp_toks - 1)
        elif comp_toks == 1:
            tpot_ms = 0.0
        else:
            tpot_ms = 0.0
        return RequestResult(
            ok=True,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tpot_ms=tpot_ms,
            completion_tokens=comp_toks,
            prompt_tokens=usage_prompt,
            cached_tokens=usage_cached,
            finish_reason=finish_reason or "stop",
        )
    except Exception as exc:
        return RequestResult(
            ok=False,
            ttft_ms=0.0,
            total_ms=(time.perf_counter() - t_start) * 1000.0,
            tpot_ms=0.0,
            completion_tokens=0,
            prompt_tokens=0,
            cached_tokens=0,
            finish_reason="error",
            error=str(exc),
        )
    finally:
        try:
            conn.close()
        except Exception:
            pass


class TelemetryMonitor:
    """Best-effort NVML (`nvidia-smi`) + optional PID RSS sampler."""

    def __init__(self, gpu_index: int = 0, server_pid: Optional[int] = None, interval_s: float = 0.25):
        self.gpu_index = gpu_index
        self.server_pid = server_pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.powers_w: list[float] = []
        self.vram_mib: list[float] = []
        self.rss_mib: list[float] = []

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Optional[float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "mean_power_w": statistics.fmean(self.powers_w) if self.powers_w else None,
            "peak_vram_mib": max(self.vram_mib) if self.vram_mib else None,
            "peak_rss_mib": max(self.rss_mib) if self.rss_mib else None,
        }

    def _sample_once(self) -> None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=power.draw,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                text=True,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 2:
                    try:
                        self.powers_w.append(float(parts[0]))
                    except ValueError:
                        pass
                    try:
                        self.vram_mib.append(float(parts[1]))
                    except ValueError:
                        pass
        except Exception:
            pass

        if self.server_pid is not None:
            try:
                status_path = f"/proc/{self.server_pid}/status"
                with open(status_path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("VmRSS:"):
                            kb = float(line.split()[1])
                            self.rss_mib.append(kb / 1024.0)
                            break
            except Exception:
                pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)


def compute_wh_per_million_tokens(
    mean_power_w: Optional[float],
    wall_s: float,
    total_output_tokens: int,
) -> Optional[float]:
    if mean_power_w is None or wall_s <= 0.0 or total_output_tokens <= 0:
        return None
    wh = mean_power_w * (wall_s / 3600.0)
    return wh * (1_000_000.0 / float(total_output_tokens))


def discover_model(parsed_url: urllib.parse.ParseResult, timeout_s: float = 15.0) -> str:
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    conn_cls = (
        http.client.HTTPSConnection
        if parsed_url.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        data = body.get("data") or []
        if not data:
            raise RuntimeError(f"/v1/models returned no models: {body}")
        return str(data[0]["id"])
    finally:
        conn.close()


def calibrate_filler_words(
    parsed_url: urllib.parse.ParseResult,
    model: str,
    target_tokens: int,
) -> int:
    """
    Calibrate the filler word count against the live server tokenizer so
    W-fixed / W-prefix hit target_tokens closely without any engine bias.
    """
    probe_words = max(16, min(target_tokens, 512))
    prompt = build_fixed_prompt("cal", 0, 0, probe_words)
    res = send_streaming_request(
        parsed_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": 1,
            "min_tokens": 1,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        timeout_s=60.0,
    )
    if res.ok and res.prompt_tokens > 0:
        ratio = float(probe_words) / float(res.prompt_tokens)
        return max(16, int(round(target_tokens * ratio)))
    return target_tokens


def run_closed_loop(
    concurrency: int,
    num_requests: int,
    make_request: Callable[[int], tuple[str, dict[str, Any]]],
    parsed_url: urllib.parse.ParseResult,
) -> tuple[list[RequestResult], float]:
    next_idx = 0
    idx_lock = threading.Lock()
    results: list[Optional[RequestResult]] = [None] * num_requests

    def worker() -> None:
        nonlocal next_idx
        while True:
            with idx_lock:
                if next_idx >= num_requests:
                    return
                idx = next_idx
                next_idx += 1
            endpoint, payload = make_request(idx)
            results[idx] = send_streaming_request(parsed_url, endpoint, payload)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(worker) for _ in range(concurrency)]
        for fut in futs:
            fut.result()
    wall_s = time.perf_counter() - t0
    return ([r for r in results if r is not None], wall_s)


def summarize_repeat(
    results: list[RequestResult],
    wall_s: float,
    hw_stats: dict[str, Optional[float]],
    expected_out_tokens: Optional[int] = None,
) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    total_out = sum(r.completion_tokens for r in ok)
    total_prompt = sum(r.prompt_tokens for r in ok)
    total_cached = sum(r.cached_tokens for r in ok)
    ttfts = sorted(r.ttft_ms for r in ok)
    tpots = sorted(r.tpot_ms for r in ok if r.completion_tokens > 1)
    tpot_p50 = percentile(tpots, 50.0)
    per_user_tps = (1000.0 / tpot_p50) if tpot_p50 > 0.0 else 0.0
    agg_out_tps = (float(total_out) / wall_s) if wall_s > 0.0 else 0.0
    exact_matches = (
        sum(1 for r in ok if r.completion_tokens == expected_out_tokens)
        if expected_out_tokens is not None
        else len(ok)
    )
    wh_per_m = compute_wh_per_million_tokens(hw_stats.get("mean_power_w"), wall_s, total_out)
    return {
        "ok_count": len(ok),
        "err_count": len(results) - len(ok),
        "exact_len_matches": exact_matches,
        "wall_s": wall_s,
        "total_prompt_tokens": total_prompt,
        "total_output_tokens": total_out,
        "total_cached_tokens": total_cached,
        "agg_out_tps": agg_out_tps,
        "ttft_p50_ms": percentile(ttfts, 50.0),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "tpot_p50_ms": tpot_p50,
        "per_user_tps": per_user_tps,
        "mean_power_w": hw_stats.get("mean_power_w"),
        "wh_per_m_tok": wh_per_m,
        "peak_vram_mib": hw_stats.get("peak_vram_mib"),
        "peak_rss_mib": hw_stats.get("peak_rss_mib"),
    }


def aggregate_repeats(repeat_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def ci(key: str) -> dict[str, Optional[float]]:
        vals = [float(r[key]) for r in repeat_rows if r.get(key) is not None]
        if not vals:
            return {"mean": None, "ci95": None}
        m, hw = mean_ci95(vals)
        return {"mean": m, "ci95": hw}

    return {
        "repeats": len(repeat_rows),
        "ok_total": sum(r["ok_count"] for r in repeat_rows),
        "err_total": sum(r["err_count"] for r in repeat_rows),
        "exact_len_matches_total": sum(r["exact_len_matches"] for r in repeat_rows),
        "agg_out_tps": ci("agg_out_tps"),
        "per_user_tps": ci("per_user_tps"),
        "ttft_p50_ms": ci("ttft_p50_ms"),
        "ttft_p95_ms": ci("ttft_p95_ms"),
        "tpot_p50_ms": ci("tpot_p50_ms"),
        "mean_power_w": ci("mean_power_w"),
        "wh_per_m_tok": ci("wh_per_m_tok"),
        "peak_vram_mib": max((r["peak_vram_mib"] for r in repeat_rows if r.get("peak_vram_mib") is not None), default=None),
        "peak_rss_mib": max((r["peak_rss_mib"] for r in repeat_rows if r.get("peak_rss_mib") is not None), default=None),
        "per_repeat": repeat_rows,
    }


def format_fair_commands(model_path: str) -> str:
    return f"""=== Matched Unbiased Launch Commands (arXiv:2612.17856 Parity) ===

# 1. vLLM (no-MTP baseline, paper-recommended flags)
VLLM_USE_RUST_FRONTEND=1 vllm serve {model_path} \\
  --served-model-name Qwen4-35B-A3B-FP8 \\
  --max-model-len 40960 --max-num-seqs 64 \\
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \\
  --no-enable-prefix-caching --disable-flashinfer-autotune \\
  --port 8000

# 2. vLLM + MTP-2 (paper §4.1/4.3 best-throughput speculative setting)
VLLM_USE_RUST_FRONTEND=1 vllm serve {model_path} \\
  --served-model-name Qwen4-35B-A3B-FP8 \\
  --max-model-len 40960 --max-num-seqs 64 \\
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \\
  --speculative-config '{{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}}' \\
  --no-enable-prefix-caching --disable-flashinfer-autotune \\
  --port 8000

# 3. dragha_engine (unmodified weights via DRAGHAENGINE_PROFILE=perf; matched cache/batching)
DRAGHAENGINE_PROFILE=perf ./target/release/examples/genai_perf_server \\
  --model-path {model_path} \\
  --model Qwen4-35B-A3B-FP8 \\
  --load-format cuda \\
  --max-model-len 40960 --max-num-seqs 64 \\
  --chunked-prefill --max-num-batched-tokens 8192 \\
  --gpu-memory-utilization 0.90 --disable-prefix-cache \\
  --port 8000

# Note: Remove --no-enable-prefix-caching / --disable-prefix-cache ONLY when running W-prefix on both engines.
# Sweep --kv-cache-dtype fp8 vs nvfp4 (vLLM) / DRAGHAENGINE_KV_CACHE_DTYPE and DRAGHAENGINE_MOE_FP8_REGIME_B_MIN_TOKENS cleanly.
"""


def render_markdown_table(cells: list[dict[str, Any]], engine_label: str) -> str:
    lines = [
        f"## arXiv:2612.17856 Parity Results ({engine_label})",
        "",
        "| Workload | Cell | C | Agg tok/s (mean±95%CI) | User tok/s | TTFT p50 (ms) | TPOT p50 (ms) | Exact Len | Wh/1M tok | Peak VRAM (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cells:
        s = c["summary"]
        agg = s["agg_out_tps"]
        usr = s["per_user_tps"]
        ttft = s["ttft_p50_ms"]
        tpot = s["tpot_p50_ms"]
        wh = s["wh_per_m_tok"]
        agg_str = f"{agg['mean']:.1f} ± {agg['ci95']:.1f}" if agg["mean"] is not None else "-"
        usr_str = f"{usr['mean']:.1f}" if usr["mean"] is not None else "-"
        ttft_str = f"{ttft['mean']:.1f}" if ttft["mean"] is not None else "-"
        tpot_str = f"{tpot['mean']:.2f}" if tpot["mean"] is not None else "-"
        wh_str = f"{wh['mean']:.1f}" if wh["mean"] is not None else "-"
        vram_str = f"{s['peak_vram_mib']:.0f}" if s["peak_vram_mib"] is not None else "-"
        exact_str = f"{s['exact_len_matches_total']}/{s['ok_total']}"
        lines.append(
            f"| {c['workload']} | {c['cell']} | {c['concurrency']} | {agg_str} | {usr_str} | {ttft_str} | {tpot_str} | {exact_str} | {wh_str} | {vram_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_self_test() -> int:
    # 1. Nonce uniqueness across (cell, repeat, req_idx) for W-fixed
    seen_nonces = set()
    for cell in ("128x128", "1024x256"):
        for rep in range(3):
            for idx in range(32):
                p = build_fixed_prompt(cell, rep, idx, filler_words=64)
                nonce = p.split("] ", 1)[0]
                assert nonce not in seen_nonces, f"duplicate nonce {nonce}"
                seen_nonces.add(nonce)

    # 2. Shared prefix invariance + unique suffix in W-prefix
    shared = build_shared_prefix_chunk(128)
    p0 = build_prefix_prompt(shared, 0, 0, unique_words=64)
    p1 = build_prefix_prompt(shared, 0, 1, unique_words=64)
    assert p0.startswith(shared) and p1.startswith(shared)
    assert p0 != p1

    # 3. Chat prompt uniqueness & message schema
    m0 = build_chat_messages(0, 0)
    m1 = build_chat_messages(1, 0)
    assert m0[0]["content"] != m1[0]["content"]
    assert m0[-1]["role"] == "user"

    # 4. SSE parsing (text_completion, chat.completion.chunk, keep-alive, [DONE])
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("data: [DONE]") == {"_done": True}
    evt = parse_sse_line('data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"completion_tokens":42}}')
    assert evt is not None and evt["usage"]["completion_tokens"] == 42

    # 5. Mean +/- 95% Student-t CI and energy Wh/1M tokens math
    m, hw = mean_ci95([100.0, 102.0, 104.0])
    assert abs(m - 102.0) < 1e-9
    expected_hw = 4.3027 * 2.0 / math.sqrt(3.0)
    assert abs(hw - expected_hw) < 1e-6
    wh = compute_wh_per_million_tokens(mean_power_w=360.0, wall_s=10.0, total_output_tokens=10_000)
    # 360W * (10/3600)h = 1.0 Wh for 10,000 tok -> 100.0 Wh / 1M tok
    assert wh is not None and abs(wh - 100.0) < 1e-9

    # 6. Summary aggregation with exact_len_matches check
    rep = summarize_repeat(
        [
            RequestResult(True, 50.0, 1050.0, 10.0, 256, 1024, 0, "length"),
            RequestResult(True, 60.0, 1060.0, 10.0, 255, 1024, 0, "stop"),
        ],
        wall_s=2.0,
        hw_stats={"mean_power_w": 300.0, "peak_vram_mib": 40000.0, "peak_rss_mib": 25000.0},
        expected_out_tokens=256,
    )
    assert rep["exact_len_matches"] == 1
    assert rep["ok_count"] == 2
    assert abs(rep["agg_out_tps"] - (511.0 / 2.0)) < 1e-6

    print("[self-test] ALL CHECKS PASSED")
    return 0


def parse_fixed_cells(spec: str) -> list[tuple[int, int]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        sep = "/" if "/" in item else "x"
        a, b = item.split(sep, 1)
        out.append((int(a), int(b)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Unbiased arXiv:2612.17856 Parity Benchmark Harness")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit self-tests and exit")
    ap.add_argument("--print-fair-commands", action="store_true", help="Print matched vLLM vs dragha_engine launch commands and exit")
    ap.add_argument("--model-path", default="/path/to/Qwen4-35B-A3B-FP8", help="Checkpoint path used with --print-fair-commands")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL")
    ap.add_argument("--engine-label", default="engine", help="Display label in output tables/JSON (never alters requests)")
    ap.add_argument("--model", default=None, help="Served model name (auto-discovered from /v1/models if omitted)")
    ap.add_argument("--workloads", default="W-fixed,W-chat,W-prefix", help="Comma-separated: W-fixed,W-chat,W-prefix")
    ap.add_argument("--fixed-cells", default="128/128,1024/256,8192/512,32768/512", help="Comma-separated in/out cells for W-fixed")
    ap.add_argument("--concurrency", default="1,4,8,16,32,64", help="Comma-separated closed-loop concurrencies")
    ap.add_argument("--warmup", type=int, default=None, help="Warmup requests per cell (default: max(10, C))")
    ap.add_argument("--requests", type=int, default=None, help="Measured requests per repeat (default: max(min(8*C, 256), 64))")
    ap.add_argument("--repeats", type=int, default=3, help="Measured repeats per (cell, C)")
    ap.add_argument("--temperature", type=float, default=1.0, help="W-chat temperature (paper §4.3 default: 1.0)")
    ap.add_argument("--top-p", type=float, default=0.95, help="W-chat top_p (paper §4.3 default: 0.95)")
    ap.add_argument("--top-k", type=int, default=20, help="W-chat top_k (paper §4.3 default: 20)")
    ap.add_argument("--chat-max-tokens", type=int, default=512, help="W-chat max_tokens")
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU index for nvidia-smi power/VRAM telemetry")
    ap.add_argument("--server-pid", type=int, default=None, help="Optional server PID for /proc RSS tracking")
    ap.add_argument("--out-json", default=None, help="Optional path to write full JSON results")
    ap.add_argument("--out-md", default=None, help="Optional path to write Markdown summary table")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.print_fair_commands:
        print(format_fair_commands(args.model_path))
        return 0

    parsed_url = urllib.parse.urlparse(args.url)
    model = args.model or discover_model(parsed_url)
    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    fixed_cells = parse_fixed_cells(args.fixed_cells)

    print(f"[parity-bench] engine={args.engine_label} url={args.url} model={model} workloads={workloads} C={concurrencies}")
    all_cells: list[dict[str, Any]] = []

    cal_cache: dict[int, int] = {}

    def get_filler_words(target_in: int) -> int:
        if target_in not in cal_cache:
            cal_cache[target_in] = calibrate_filler_words(parsed_url, model, target_in)
        return cal_cache[target_in]

    for wl in workloads:
        if wl == "W-fixed":
            for n_in, n_out in fixed_cells:
                cell_name = f"{n_in}/{n_out}"
                filler_words = get_filler_words(n_in)
                for c in concurrencies:
                    n_warm = args.warmup if args.warmup is not None else max(10, c)
                    n_req = args.requests if args.requests is not None else max(min(8 * c, 256), 64)
                    if n_warm > 0:
                        run_closed_loop(
                            c,
                            n_warm,
                            lambda i, cn=cell_name, fw=filler_words, no=n_out: (
                                "/v1/completions",
                                {
                                    "model": model,
                                    "prompt": build_fixed_prompt(cn, -1, i, fw),
                                    "max_tokens": no,
                                    "min_tokens": no,
                                    "ignore_eos": True,
                                    "temperature": 0.0,
                                    "stream": True,
                                    "stream_options": {"include_usage": True},
                                },
                            ),
                            parsed_url,
                        )
                    rep_rows = []
                    for r in range(args.repeats):
                        mon = TelemetryMonitor(args.gpu_index, args.server_pid)
                        mon.start()
                        res, wall_s = run_closed_loop(
                            c,
                            n_req,
                            lambda i, rr=r, cn=cell_name, fw=filler_words, no=n_out: (
                                "/v1/completions",
                                {
                                    "model": model,
                                    "prompt": build_fixed_prompt(cn, rr, i, fw),
                                    "max_tokens": no,
                                    "min_tokens": no,
                                    "ignore_eos": True,
                                    "temperature": 0.0,
                                    "stream": True,
                                    "stream_options": {"include_usage": True},
                                },
                            ),
                            parsed_url,
                        )
                        hw = mon.stop()
                        rep_rows.append(summarize_repeat(res, wall_s, hw, expected_out_tokens=n_out))
                    agg = aggregate_repeats(rep_rows)
                    all_cells.append({"workload": wl, "cell": cell_name, "concurrency": c, "summary": agg})
                    print(
                        f"  [{wl} {cell_name} C={c}] agg={agg['agg_out_tps']['mean']:.1f}±{agg['agg_out_tps']['ci95']:.1f} tok/s "
                        f"tpot={agg['tpot_p50_ms']['mean']:.2f}ms exact={agg['exact_len_matches_total']}/{agg['ok_total']}",
                        flush=True,
                    )

        elif wl == "W-chat":
            cell_name = f"T={args.temperature},p={args.top_p},k={args.top_k}"
            for c in concurrencies:
                n_warm = args.warmup if args.warmup is not None else max(10, c)
                n_req = args.requests if args.requests is not None else max(min(8 * c, 256), 64)
                if n_warm > 0:
                    run_closed_loop(
                        c,
                        n_warm,
                        lambda i: (
                            "/v1/chat/completions",
                            {
                                "model": model,
                                "messages": build_chat_messages(-1, i),
                                "max_tokens": args.chat_max_tokens,
                                "temperature": args.temperature,
                                "top_p": args.top_p,
                                "top_k": args.top_k,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            },
                        ),
                        parsed_url,
                    )
                rep_rows = []
                for r in range(args.repeats):
                    mon = TelemetryMonitor(args.gpu_index, args.server_pid)
                    mon.start()
                    res, wall_s = run_closed_loop(
                        c,
                        n_req,
                        lambda i, rr=r: (
                            "/v1/chat/completions",
                            {
                                "model": model,
                                "messages": build_chat_messages(rr, i),
                                "max_tokens": args.chat_max_tokens,
                                "temperature": args.temperature,
                                "top_p": args.top_p,
                                "top_k": args.top_k,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            },
                        ),
                        parsed_url,
                    )
                    hw = mon.stop()
                    rep_rows.append(summarize_repeat(res, wall_s, hw, expected_out_tokens=None))
                agg = aggregate_repeats(rep_rows)
                all_cells.append({"workload": wl, "cell": cell_name, "concurrency": c, "summary": agg})
                print(
                    f"  [{wl} {cell_name} C={c}] agg={agg['agg_out_tps']['mean']:.1f}±{agg['agg_out_tps']['ci95']:.1f} tok/s "
                    f"tpot={agg['tpot_p50_ms']['mean']:.2f}ms ttft={agg['ttft_p50_ms']['mean']:.1f}ms",
                    flush=True,
                )

        elif wl == "W-prefix":
            cell_name = "8192+256/256"
            shared_words = get_filler_words(8192)
            unique_words = max(16, int(round(shared_words * (256.0 / 8192.0))))
            shared_prefix = build_shared_prefix_chunk(shared_words)
            for c in concurrencies:
                n_warm = args.warmup if args.warmup is not None else max(10, c)
                n_req = args.requests if args.requests is not None else max(min(8 * c, 256), 64)
                if n_warm > 0:
                    run_closed_loop(
                        c,
                        n_warm,
                        lambda i: (
                            "/v1/completions",
                            {
                                "model": model,
                                "prompt": build_prefix_prompt(shared_prefix, -1, i, unique_words),
                                "max_tokens": 256,
                                "min_tokens": 256,
                                "ignore_eos": True,
                                "temperature": 0.0,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            },
                        ),
                        parsed_url,
                    )
                rep_rows = []
                for r in range(args.repeats):
                    mon = TelemetryMonitor(args.gpu_index, args.server_pid)
                    mon.start()
                    res, wall_s = run_closed_loop(
                        c,
                        n_req,
                        lambda i, rr=r: (
                            "/v1/completions",
                            {
                                "model": model,
                                "prompt": build_prefix_prompt(shared_prefix, rr, i, unique_words),
                                "max_tokens": 256,
                                "min_tokens": 256,
                                "ignore_eos": True,
                                "temperature": 0.0,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            },
                        ),
                        parsed_url,
                    )
                    hw = mon.stop()
                    rep_rows.append(summarize_repeat(res, wall_s, hw, expected_out_tokens=256))
                agg = aggregate_repeats(rep_rows)
                all_cells.append({"workload": wl, "cell": cell_name, "concurrency": c, "summary": agg})
                print(
                    f"  [{wl} {cell_name} C={c}] agg={agg['agg_out_tps']['mean']:.1f}±{agg['agg_out_tps']['ci95']:.1f} tok/s "
                    f"tpot={agg['tpot_p50_ms']['mean']:.2f}ms exact={agg['exact_len_matches_total']}/{agg['ok_total']}",
                    flush=True,
                )
        else:
            raise ValueError(f"Unknown workload {wl!r}; expected W-fixed, W-chat, W-prefix")

    md = render_markdown_table(all_cells, args.engine_label)
    print("\n" + md)

    if args.out_json:
        payload = {
            "engine_label": args.engine_label,
            "url": args.url,
            "model": model,
            "config": vars(args),
            "results": all_cells,
        }
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
