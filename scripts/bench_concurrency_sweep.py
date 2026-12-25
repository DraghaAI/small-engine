#!/usr/bin/env python3
"""Concurrency sweep / capacity benchmark (stdlib-only, Python 3.10+).

Engine-agnostic OpenAI-compatible SSE harness that complements
scripts/bench_paper_parity.py. Where that harness reports per-cell
aggregates only, this script records one JSONL row per request with
per-chunk timestamps, so TTFT / chunk-ITL / TPOT percentiles can be
computed honestly at each (cell, concurrency).

Definitions
-----------
- chunk_t_ms: timestamps (ms since request start) of each non-empty
  content chunk, in arrival order. chunk_itl values are the successive
  differences of chunk_t_ms.
- CAVEAT: pooled chunk ITL is *client-visible chunk* ITL, not per-token
  ITL under speculative decoding / multi-token chunks. When a server
  emits several tokens per SSE chunk, one chunk interval covers many
  tokens.
- chunk_tokens: per-chunk token delta when every content chunk carries
  a cumulative usage.completion_tokens value (token_count_source=
  "per_chunk_usage"); otherwise 1 per non-empty content chunk
  (token_count_source="chunk_count"). completion_tokens still prefers
  the final cumulative usage value when the engine reports one.
- mean_tpot_ms: (last_chunk_t - first_chunk_t) / (completion_tokens - 1)
  when completion_tokens > 1 and at least two chunks arrived, else 0.
- requests per repeat = waves * C, raised to a minimum of 16
  (effective_waves = max(waves, ceil(16 / C))).

Reuse note: helpers (build_fixed_prompt, calibrate_filler_words,
TelemetryMonitor, percentile, discover_model, parse_sse_line,
make_nonce_tag, make_filler_text) are imported from bench_paper_parity
when available (same directory). Minimal local copies are kept as
fallbacks so this file stays stdlib-only and runnable standalone.
TelemetryMonitor is only instantiated on Linux (nvidia-smi / /proc
polling, guarded there); on other platforms peak_vram_mib is null.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import statistics
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Optional

CHUNK_ITL_CAVEAT = (
    "CAVEAT: chunk ITL is client-visible SSE chunk inter-arrival time, "
    "not per-token ITL under speculative decoding or multi-token chunks."
)

# ---------------------------------------------------------------------------
# Reusable helpers from bench_paper_parity (preferred), with local fallbacks.
# ---------------------------------------------------------------------------
try:
    from bench_paper_parity import (  # type: ignore
        TelemetryMonitor as _PaperTelemetryMonitor,
        build_fixed_prompt as _paper_build_fixed_prompt,
        calibrate_filler_words as _paper_calibrate_filler_words,
        discover_model as _paper_discover_model,
        make_filler_text as _paper_make_filler_text,
        make_nonce_tag as _paper_make_nonce_tag,
        parse_sse_line as _paper_parse_sse_line,
        percentile as _paper_percentile,
    )
except Exception:  # pragma: no cover - exercised only if sibling missing
    _PaperTelemetryMonitor = None  # type: ignore
    _paper_build_fixed_prompt = None  # type: ignore
    _paper_calibrate_filler_words = None  # type: ignore
    _paper_discover_model = None  # type: ignore
    _paper_make_filler_text = None  # type: ignore
    _paper_make_nonce_tag = None  # type: ignore
    _paper_parse_sse_line = None  # type: ignore
    _paper_percentile = None  # type: ignore

_FILLER_VOCAB = (
    "system", "kernel", "memory", "cache", "attention", "router", "expert",
    "tensor", "vector", "matrix", "stream", "buffer", "token", "layer",
    "block", "graph", "batch", "queue", "device", "host", "scale", "weight",
    "state", "index", "query", "value", "output", "prefix", "decode",
    "prefill", "worker", "metric",
)


def _local_make_nonce_tag(cell_id: str, repeat_idx: int, req_idx: int) -> str:
    seed = f"{cell_id}|{repeat_idx}|{req_idx}".encode("utf-8")
    digest = hashlib.sha256(seed).hexdigest()[:16]
    return f"[id:{cell_id}:r{repeat_idx}:q{req_idx}:{digest}] "


def _local_make_filler_text(word_count: int, seed_offset: int = 0) -> str:
    if word_count <= 0:
        return ""
    n = len(_FILLER_VOCAB)
    return " ".join(_FILLER_VOCAB[(i + seed_offset) % n] for i in range(word_count))


def _local_build_fixed_prompt(
    cell_id: str, repeat_idx: int, req_idx: int, filler_words: int
) -> str:
    nonce = _local_make_nonce_tag(cell_id, repeat_idx, req_idx)
    body = _local_make_filler_text(max(0, filler_words - 12), seed_offset=req_idx % 31)
    return f"{nonce}{body}\nContinue sequentially with technical prose:\n"


def _local_parse_sse_line(raw_line: str) -> Optional[dict[str, Any]]:
    line = raw_line.strip()
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return {"_done": True}
    return json.loads(payload)


def _local_percentile_sorted(sorted_vals: list[float], pct: float) -> float:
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


def _endpoint_path(parsed_url: urllib.parse.ParseResult, endpoint: str) -> str:
    base = (parsed_url.path or "").rstrip("/")
    suffix = "chat/completions" if endpoint == "chat" else "completions"
    if base.endswith("/v1"):
        return f"{base}/{suffix}"
    return f"{base}/v1/{suffix}" if base else f"/v1/{suffix}"


def _local_discover_model(
    parsed_url: urllib.parse.ParseResult, timeout_s: float = 15.0
) -> str:
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    conn_cls = (
        http.client.HTTPSConnection
        if parsed_url.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("GET", _endpoint_path(parsed_url, "completions").rsplit("/", 1)[0] + "/models")
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        data = body.get("data") or []
        if not data:
            raise RuntimeError(f"/v1/models returned no models: {body}")
        return str(data[0]["id"])
    finally:
        conn.close()


def percentile_sorted(sorted_vals: list[float], pct: float) -> float:
    """Percentile of pre-sorted values (paper-parity semantics: 0.0 if empty)."""
    if _paper_percentile is not None:
        return float(_paper_percentile(list(sorted_vals), pct))
    return _local_percentile_sorted(list(sorted_vals), pct)


def percentile_of(values: list[float], pct: float) -> Optional[float]:
    if not values:
        return None
    return percentile_sorted(sorted(values), pct)


def median_of(values: list[float]) -> Optional[float]:
    return percentile_of(values, 50.0)


def parse_sse_line(raw_line: str) -> Optional[dict[str, Any]]:
    if _paper_parse_sse_line is not None:
        return _paper_parse_sse_line(raw_line)
    return _local_parse_sse_line(raw_line)


def make_nonce_tag(cell_id: str, repeat_idx: int, req_idx: int) -> str:
    if _paper_make_nonce_tag is not None:
        return _paper_make_nonce_tag(cell_id, repeat_idx, req_idx)
    return _local_make_nonce_tag(cell_id, repeat_idx, req_idx)


def make_filler_text(word_count: int, seed_offset: int = 0) -> str:
    if _paper_make_filler_text is not None:
        return _paper_make_filler_text(word_count, seed_offset)
    return _local_make_filler_text(word_count, seed_offset)


def build_fixed_prompt(
    cell_id: str, repeat_idx: int, req_idx: int, filler_words: int
) -> str:
    if _paper_build_fixed_prompt is not None:
        return _paper_build_fixed_prompt(cell_id, repeat_idx, req_idx, filler_words)
    return _local_build_fixed_prompt(cell_id, repeat_idx, req_idx, filler_words)


def discover_model_any(parsed_url: urllib.parse.ParseResult, timeout_s: float = 15.0) -> str:
    if _paper_discover_model is not None:
        try:
            return str(_paper_discover_model(parsed_url, timeout_s=timeout_s))
        except Exception:
            pass  # fall through to the base-path-aware local version
    return _local_discover_model(parsed_url, timeout_s=timeout_s)


def calibrate_filler_words_any(
    parsed_url: urllib.parse.ParseResult, model: str, target_tokens: int
) -> int:
    if _paper_calibrate_filler_words is not None:
        try:
            return int(_paper_calibrate_filler_words(parsed_url, model, target_tokens))
        except Exception:
            pass
    return max(16, int(target_tokens))


class _NullTelemetry:
    """No-GPU/no-/proc telemetry: peak_vram_mib stays null."""

    def start(self) -> None:
        pass

    def stop(self) -> dict[str, Optional[float]]:
        return {"mean_power_w": None, "peak_vram_mib": None, "peak_rss_mib": None}


def make_telemetry(gpu_index: int, server_pid: Optional[int]) -> Any:
    # Spec: poll nvidia-smi only on Linux; elsewhere peak_vram_mib is null.
    # The imported monitor guards its own nvidia-smi and /proc sampling.
    if sys.platform.startswith("linux") and _PaperTelemetryMonitor is not None:
        return _PaperTelemetryMonitor(gpu_index, server_pid)
    return _NullTelemetry()


# ---------------------------------------------------------------------------
# Parsing / planning helpers
# ---------------------------------------------------------------------------

def parse_cells(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        sep = "/" if "/" in item else "x"
        parts = item.split(sep, 1)
        if len(parts) != 2:
            raise ValueError(f"invalid cell {item!r}; expected ISL/OSL, e.g. 1024/256")
        try:
            a, b = int(parts[0]), int(parts[1])
        except ValueError:
            raise ValueError(f"invalid cell {item!r}; ISL and OSL must be integers") from None
        if a <= 0 or b <= 0:
            raise ValueError(f"invalid cell {item!r}; ISL and OSL must be positive")
        out.append((a, b))
    if not out:
        raise ValueError("no cells parsed from --cells")
    return out


def parse_int_list(spec: str, name: str) -> list[int]:
    out: list[int] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            v = int(item)
        except ValueError:
            raise ValueError(f"invalid {name} value {item!r}; integers expected") from None
        if v <= 0:
            raise ValueError(f"invalid {name} value {item!r}; values must be positive")
        out.append(v)
    if not out:
        raise ValueError(f"no values parsed from --{name}")
    return out


def _parse_bool(value: str) -> bool:
    v = value.strip().lower()
    if v in ("true", "1", "yes", "on"):
        return True
    if v in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean {value!r}; use true/false")


def effective_waves(concurrency: int, waves: int) -> int:
    """Requests per repeat = waves*C, minimum 16."""
    if concurrency <= 0 or waves <= 0:
        raise ValueError("concurrency and waves must be positive")
    return max(waves, -(-16 // concurrency))


def chunk_itls(chunk_t_ms: list[float]) -> list[float]:
    return [float(chunk_t_ms[i + 1] - chunk_t_ms[i]) for i in range(len(chunk_t_ms) - 1)]


def compute_chunk_tokens(
    events: list[tuple[float, bool, Optional[int]]],
) -> tuple[list[float], list[int], str]:
    """Derive (chunk_t_ms, chunk_tokens, token_count_source) from SSE events.

    events: (t_ms_since_start, has_content, cumulative_completion_tokens|None)
    Per-chunk usage mode requires every content chunk to carry a cumulative
    completion_tokens value; deltas are then taken between content chunks.
    Otherwise each non-empty content chunk counts as one token.
    """
    content = [(t, cum) for (t, has, cum) in events if has]
    chunk_ts = [float(t) for (t, _cum) in content]
    if content and all(cum is not None for (_t, cum) in content) and float(content[-1][1]) > 0:  # type: ignore[arg-type]
        deltas: list[int] = []
        prev = 0
        for (_t, cum) in content:
            cur = int(cum)  # type: ignore[arg-type]
            deltas.append(max(0, cur - prev))
            prev = max(prev, cur)
        return chunk_ts, deltas, "per_chunk_usage"
    return chunk_ts, [1] * len(content), "chunk_count"


def mean_tpot_ms(first_ms: float, last_ms: float, completion_tokens: int) -> float:
    if completion_tokens > 1 and last_ms >= first_ms:
        return (last_ms - first_ms) / float(completion_tokens - 1)
    return 0.0


def prefill_tok_s(prompt_tokens: int, cached_tokens: int, ttft_ms: float) -> float:
    usable = int(prompt_tokens) - int(cached_tokens)
    if usable > 0 and ttft_ms > 0:
        return usable / (ttft_ms / 1000.0)
    return 0.0


def build_prompt_for_target(
    namespace: str,
    engine_label: str,
    cell_in: int,
    cell_out: int,
    concurrency: int,
    wave: int,
    repeat_idx: int,
    req_idx: int,
    filler_words: int,
) -> str:
    """Nonce at prompt position 0, unique per (engine, cell, wave, C, repeat, req)."""
    composite = f"{namespace}|{engine_label}|{cell_in}/{cell_out}|w{wave}|C{concurrency}"
    return build_fixed_prompt(composite, repeat_idx, req_idx, filler_words)


def build_chat_messages_for(
    namespace: str,
    engine_label: str,
    cell_in: int,
    cell_out: int,
    concurrency: int,
    wave: int,
    repeat_idx: int,
    req_idx: int,
    filler_words: int,
) -> list[dict[str, str]]:
    composite = f"{namespace}|{engine_label}|{cell_in}/{cell_out}|w{wave}|C{concurrency}"
    tag = make_nonce_tag(composite, repeat_idx, req_idx)
    body = make_filler_text(max(0, filler_words - 12), seed_offset=req_idx % 31)
    system = f"{tag}{body}\nYou are a systems performance engineer. Continue sequentially with technical prose:\n"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "Continue sequentially with technical prose about distributed inference performance."},
    ]


def build_payload(
    endpoint: str,
    model: str,
    cell_out: int,
    prompt: Optional[str],
    messages: Optional[list[dict[str, str]]],
    temperature: float,
    top_p: float,
    ignore_eos: bool,
    omit_min_tokens: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": int(cell_out),
        "ignore_eos": bool(ignore_eos),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not omit_min_tokens:
        payload["min_tokens"] = int(cell_out)
    if endpoint == "chat":
        payload["messages"] = messages
    else:
        payload["prompt"] = prompt
    return payload


# ---------------------------------------------------------------------------
# Single streaming request (never raises)
# ---------------------------------------------------------------------------

def _minimal_error_row(meta: dict[str, Any], error: str, t_start_s: float) -> dict[str, Any]:
    return {
        "engine": meta.get("engine", ""),
        "cell_in": int(meta.get("cell_in", 0)),
        "cell_out": int(meta.get("cell_out", 0)),
        "C": int(meta.get("C", 0)),
        "repeat": int(meta.get("repeat", 0)),
        "req_idx": int(meta.get("req_idx", 0)),
        "wave": int(meta.get("wave", 0)),
        "ok": False,
        "http_status": 0,
        "error": error,
        "prompt_tokens": int(meta.get("cell_in", 0)),
        "prompt_tokens_source": "target_cell_in",
        "cached_tokens": 0,
        "completion_tokens": 0,
        "completion_tokens_source": "chunk_count",
        "token_count_source": "chunk_count",
        "finish_reason": "error",
        "t_start_s": float(t_start_s),
        "ttft_ms": 0.0,
        "total_ms": 0.0,
        "chunk_t_ms": [],
        "chunk_tokens": [],
        "mean_tpot_ms": 0.0,
        "per_stream_tok_s": 0.0,
        "prefill_tok_s_inst": 0.0,
    }


def _choice_has_content(choice: Any) -> bool:
    if not isinstance(choice, dict):
        return False
    text = choice.get("text")
    if isinstance(text, str) and text != "":
        return True
    delta = choice.get("delta")
    if isinstance(delta, dict):
        for key in ("content", "reasoning_content", "reasoning"):
            val = delta.get(key)
            if isinstance(val, str) and val != "":
                return True
        if delta.get("tool_calls"):
            return True
    return False


def send_one_request(
    parsed_url: urllib.parse.ParseResult,
    endpoint_path: str,
    payload: dict[str, Any],
    meta: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    """One streaming POST; always returns a per-request row dict."""
    body_bytes = json.dumps(payload).encode("utf-8")
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    conn_cls = (
        http.client.HTTPSConnection
        if parsed_url.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    t_start_perf = time.perf_counter()
    t_start_s = time.time()
    events: list[tuple[float, bool, Optional[int]]] = []
    http_status = 0
    ok = True
    error = ""
    finish_reason = ""
    prompt_usage: Optional[int] = None
    final_cum: Optional[int] = None
    cached_tokens = 0
    try:
        conn.request(
            "POST",
            endpoint_path,
            body=body_bytes,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        http_status = int(resp.status)
        if resp.status != 200:
            err_body = resp.read(4096).decode("utf-8", errors="replace")
            ok = False
            error = f"HTTP {resp.status}: {err_body[:500]}"
        else:
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace")
                try:
                    evt = parse_sse_line(line)
                except Exception:
                    continue
                if evt is None:
                    continue
                if evt.get("_done"):
                    break
                if evt.get("error"):
                    ok = False
                    error = str(evt["error"])
                    break
                now_ms = (time.perf_counter() - t_start_perf) * 1000.0
                cum_for_event: Optional[int] = None
                usage = evt.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        try:
                            prompt_usage = int(usage["prompt_tokens"])
                        except (TypeError, ValueError):
                            pass
                    if usage.get("completion_tokens") is not None:
                        try:
                            cum_for_event = int(usage["completion_tokens"])
                            final_cum = cum_for_event
                        except (TypeError, ValueError):
                            pass
                    ptd = usage.get("prompt_tokens_details")
                    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                        try:
                            cached_tokens = int(ptd["cached_tokens"])
                        except (TypeError, ValueError):
                            pass
                    elif usage.get("cached_tokens") is not None:
                        try:
                            cached_tokens = int(usage["cached_tokens"])
                        except (TypeError, ValueError):
                            pass
                has_content = False
                choices = evt.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if isinstance(c0, dict) and c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    has_content = _choice_has_content(c0)
                events.append((now_ms, has_content, cum_for_event))
    except Exception as exc:  # connection / timeout / protocol: record, never abort run
        ok = False
        if not error:
            error = str(exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass

    total_ms = (time.perf_counter() - t_start_perf) * 1000.0
    chunk_ts_raw, chunk_tokens, token_source = compute_chunk_tokens(events)
    chunk_t_ms = [round(float(x), 3) for x in chunk_ts_raw]

    if final_cum is not None and final_cum > 0:
        completion_tokens = int(final_cum)
        completion_source = "usage"
    elif token_source == "per_chunk_usage" and sum(chunk_tokens) > 0:
        completion_tokens = int(sum(chunk_tokens))
        completion_source = "per_chunk_usage_sum"
    else:
        completion_tokens = len(chunk_tokens)
        completion_source = "chunk_count"

    if prompt_usage is not None:
        prompt_tokens = int(prompt_usage)
        prompt_source = "usage"
    else:
        prompt_tokens = int(meta.get("cell_in", 0))
        prompt_source = "target_cell_in"

    ttft_ms = float(chunk_t_ms[0]) if chunk_t_ms else 0.0
    if ok and not chunk_t_ms:
        ok = False
        error = error or "empty stream: no content chunks"
    mtpot = 0.0
    if completion_tokens > 1 and len(chunk_t_ms) >= 2:
        mtpot = mean_tpot_ms(chunk_t_ms[0], chunk_t_ms[-1], completion_tokens)
    if completion_tokens > 1 and len(chunk_t_ms) >= 2 and (chunk_t_ms[-1] - chunk_t_ms[0]) > 0:
        per_stream = (completion_tokens - 1) / ((chunk_t_ms[-1] - chunk_t_ms[0]) / 1000.0)
    elif completion_tokens > 0 and total_ms > 0:
        per_stream = completion_tokens / (total_ms / 1000.0)
    else:
        per_stream = 0.0

    return {
        "engine": meta.get("engine", ""),
        "cell_in": int(meta.get("cell_in", 0)),
        "cell_out": int(meta.get("cell_out", 0)),
        "C": int(meta.get("C", 0)),
        "repeat": int(meta.get("repeat", 0)),
        "req_idx": int(meta.get("req_idx", 0)),
        "wave": int(meta.get("wave", 0)),
        "ok": bool(ok),
        "http_status": int(http_status),
        "error": error,
        "prompt_tokens": int(prompt_tokens),
        "prompt_tokens_source": prompt_source,
        "cached_tokens": int(cached_tokens),
        "completion_tokens": int(completion_tokens),
        "completion_tokens_source": completion_source,
        "token_count_source": token_source,
        "finish_reason": finish_reason or ("stop" if ok else "error"),
        "t_start_s": float(t_start_s),
        "ttft_ms": round(float(ttft_ms), 3),
        "total_ms": round(float(total_ms), 3),
        "chunk_t_ms": chunk_t_ms,
        "chunk_tokens": [int(x) for x in chunk_tokens],
        "mean_tpot_ms": round(float(mtpot), 3),
        "per_stream_tok_s": round(float(per_stream), 3),
        "prefill_tok_s_inst": round(
            float(prefill_tok_s(int(prompt_tokens), int(cached_tokens), float(ttft_ms))), 3
        ),
    }


# ---------------------------------------------------------------------------
# Wave execution and summaries
# ---------------------------------------------------------------------------

def run_wave(
    tasks: list[tuple[dict[str, Any], dict[str, Any]]],
    parsed_url: urllib.parse.ParseResult,
    endpoint_path: str,
    concurrency: int,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], float]:
    """Closed loop: ThreadPoolExecutor(max_workers=C) for one wave of C requests."""
    def _task(item: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        meta, payload = item
        try:
            return send_one_request(parsed_url, endpoint_path, payload, meta, timeout_s)
        except Exception as exc:  # send_one_request should not raise; belt and braces
            return _minimal_error_row(meta, str(exc), time.time())

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = [pool.submit(_task, item) for item in tasks]
        rows = [f.result() for f in futs]
    return rows, (time.perf_counter() - t0)


def summarize_rows(
    rows: list[dict[str, Any]],
    wall_s: float,
    expected_out: Optional[int],
    peak_vram_mib: Optional[float],
) -> dict[str, Any]:
    ok_rows = [r for r in rows if r.get("ok")]
    n_ok = len(ok_rows)
    n_total = len(rows)
    ttfts = [float(r.get("ttft_ms", 0.0)) for r in ok_rows]
    pooled_itl: list[float] = []
    multi_token_chunks = 0
    total_chunks = 0
    for r in ok_rows:
        cts = [float(x) for x in (r.get("chunk_t_ms") or [])]
        pooled_itl.extend(chunk_itls(cts))
        toks = r.get("chunk_tokens") or []
        total_chunks += len(toks)
        multi_token_chunks += sum(1 for t in toks if int(t) > 1)
    tpots = [
        float(r.get("mean_tpot_ms", 0.0))
        for r in ok_rows
        if int(r.get("completion_tokens", 0)) > 1 and len(r.get("chunk_t_ms") or []) >= 2
    ]
    prefill_vals = [float(r.get("prefill_tok_s_inst", 0.0)) for r in ok_rows if float(r.get("prefill_tok_s_inst", 0.0)) > 0]
    per_stream_vals = [float(r.get("per_stream_tok_s", 0.0)) for r in ok_rows if float(r.get("per_stream_tok_s", 0.0)) > 0]
    total_out = sum(int(r.get("completion_tokens", 0)) for r in ok_rows)
    total_prompt = sum(int(r.get("prompt_tokens", 0)) for r in ok_rows)
    total_cached = sum(int(r.get("cached_tokens", 0)) for r in ok_rows)
    exact_matches = (
        sum(1 for r in ok_rows if int(r.get("completion_tokens", 0)) == int(expected_out))
        if expected_out is not None
        else n_ok
    )
    cached_frac = (float(total_cached) / float(total_prompt)) if total_prompt > 0 else 0.0
    warnings: list[str] = []
    if any(r.get("token_count_source") == "chunk_count" for r in ok_rows):
        warnings.append("chunk_tokens fell back to non-empty content chunk counts for some rows (per-chunk usage absent)")
    if any(r.get("prompt_tokens_source") != "usage" for r in ok_rows):
        warnings.append("prompt_tokens estimated from target ISL for some rows (engine omitted usage prompt_tokens)")
    if cached_frac > 0:
        warnings.append(f"cached_frac={cached_frac:.3f} > 0: prefix cache may be active despite nonce prefixes")
    if multi_token_chunks > 0:
        warnings.append(f"{multi_token_chunks}/{total_chunks} chunks carried >1 token; chunk ITL is not token ITL")
    if n_ok == 0:
        warnings.append("no successful requests")
    return {
        "n_ok": n_ok,
        "n_err": n_total - n_ok,
        "n_total": n_total,
        "error_rate": ((n_total - n_ok) / float(n_total)) if n_total else 0.0,
        "exact_len_matches": int(exact_matches),
        "exact_len_frac": (float(exact_matches) / float(n_ok)) if n_ok else 0.0,
        "ttft_p50_ms": percentile_of(ttfts, 50.0),
        "ttft_p95_ms": percentile_of(ttfts, 95.0),
        "ttft_p99_ms": percentile_of(ttfts, 99.0),
        "prefill_tok_s_median": median_of(prefill_vals),
        "chunk_itl_p50_ms": percentile_of(pooled_itl, 50.0),
        "chunk_itl_p95_ms": percentile_of(pooled_itl, 95.0),
        "chunk_itl_p99_ms": percentile_of(pooled_itl, 99.0),
        "chunk_itl_n": len(pooled_itl),
        "chunk_itl_definition": CHUNK_ITL_CAVEAT,
        "mean_tpot_p50_ms": percentile_of(tpots, 50.0),
        "mean_tpot_p95_ms": percentile_of(tpots, 95.0),
        "per_stream_tok_s_median": median_of(per_stream_vals),
        "agg_out_tok_s": (float(total_out) / float(wall_s)) if wall_s > 0 else 0.0,
        "agg_prompt_tok_s": (float(total_prompt) / float(wall_s)) if wall_s > 0 else 0.0,
        "peak_vram_mib": peak_vram_mib,
        "cached_frac": float(cached_frac),
        "total_completion_tokens": int(total_out),
        "total_prompt_tokens": int(total_prompt),
        "total_cached_tokens": int(total_cached),
        "wall_s": float(wall_s),
        "warnings": warnings,
    }


def evaluate_capacity(
    summary: dict[str, Any],
    slo_ttft_p95_ms: Optional[float],
    slo_tpot_p95_ms: Optional[float],
    max_error_rate: float,
) -> tuple[bool, list[str]]:
    """Pass iff error_rate <= max and every set SLO p95 is met (equality passes)."""
    reasons: list[str] = []
    err = float(summary.get("error_rate", 0.0))
    if err > float(max_error_rate):
        reasons.append(f"error_rate {err:.4f} > max {float(max_error_rate):.4f}")
    if slo_ttft_p95_ms is not None:
        v = summary.get("ttft_p95_ms")
        if v is None:
            reasons.append("ttft_p95_ms unavailable (no successful requests)")
        elif float(v) > float(slo_ttft_p95_ms):
            reasons.append(f"ttft_p95_ms {float(v):.3f} > SLO {float(slo_ttft_p95_ms):.3f}")
    if slo_tpot_p95_ms is not None:
        v = summary.get("mean_tpot_p95_ms")
        if v is None:
            reasons.append("mean_tpot_p95_ms unavailable (no multi-token successful requests)")
        elif float(v) > float(slo_tpot_p95_ms):
            reasons.append(f"mean_tpot_p95_ms {float(v):.3f} > SLO {float(slo_tpot_p95_ms):.3f}")
    return (len(reasons) == 0, reasons)


def run_cell_concurrency(
    *,
    parsed_url: urllib.parse.ParseResult,
    endpoint_path: str,
    model: str,
    endpoint: str,
    engine_label: str,
    nonce_namespace: str,
    cell_in: int,
    cell_out: int,
    concurrency: int,
    filler_words: int,
    waves: int,
    repeats: int,
    warmup_waves: int,
    temperature: float,
    top_p: float,
    ignore_eos: bool,
    omit_min_tokens: bool = False,
    timeout_s: float,
    gpu_index: int,
    server_pid: Optional[int],
    jsonl_fh: Any,
) -> dict[str, Any]:
    eff_waves = effective_waves(concurrency, waves)
    monitor = make_telemetry(gpu_index, server_pid)
    monitor.start()
    try:
        # Warmup (not recorded): one closed-loop wave at a time.
        for w in range(max(0, int(warmup_waves))):
            tasks = []
            for local in range(concurrency):
                req_idx = w * concurrency + local
                tasks.append((
                    {"engine": engine_label, "cell_in": cell_in, "cell_out": cell_out,
                     "C": concurrency, "repeat": -1, "req_idx": req_idx, "wave": w},
                    _payload_for(endpoint, model, cell_out, namespace=nonce_namespace,
                                 engine_label=engine_label, cell_in=cell_in,
                                 concurrency=concurrency, wave=w, repeat_idx=-1,
                                 req_idx=req_idx, filler_words=filler_words,
                                 temperature=temperature, top_p=top_p, ignore_eos=ignore_eos, omit_min_tokens=omit_min_tokens),
                ))
            run_wave(tasks, parsed_url, endpoint_path, concurrency, timeout_s)

        rows: list[dict[str, Any]] = []
        total_wall = 0.0
        for repeat in range(int(repeats)):
            for wave in range(eff_waves):
                tasks = []
                for local in range(concurrency):
                    req_idx = wave * concurrency + local
                    tasks.append((
                        {"engine": engine_label, "cell_in": cell_in, "cell_out": cell_out,
                         "C": concurrency, "repeat": repeat, "req_idx": req_idx, "wave": wave},
                        _payload_for(endpoint, model, cell_out, namespace=nonce_namespace,
                                     engine_label=engine_label, cell_in=cell_in,
                                     concurrency=concurrency, wave=wave, repeat_idx=repeat,
                                     req_idx=req_idx, filler_words=filler_words,
                                     temperature=temperature, top_p=top_p, ignore_eos=ignore_eos, omit_min_tokens=omit_min_tokens),
                    ))
                wave_rows, wall = run_wave(tasks, parsed_url, endpoint_path, concurrency, timeout_s)
                total_wall += float(wall)
                rows.extend(wave_rows)
                if jsonl_fh is not None:
                    for r in wave_rows:
                        jsonl_fh.write(json.dumps(r) + "\n")
                    jsonl_fh.flush()
    finally:
        hw = monitor.stop()
    summary = summarize_rows(rows, total_wall, expected_out=cell_out, peak_vram_mib=hw.get("peak_vram_mib"))
    summary.update({
        "cell": f"{cell_in}/{cell_out}",
        "cell_in": int(cell_in),
        "cell_out": int(cell_out),
        "C": int(concurrency),
        "effective_waves": int(eff_waves),
        "requests_per_repeat": int(eff_waves * concurrency),
    })
    return summary


def _payload_for(
    endpoint: str,
    model: str,
    cell_out: int,
    *,
    namespace: str,
    engine_label: str,
    cell_in: int,
    concurrency: int,
    wave: int,
    repeat_idx: int,
    req_idx: int,
    filler_words: int,
    temperature: float,
    top_p: float,
    ignore_eos: bool,
    omit_min_tokens: bool = False,
) -> dict[str, Any]:
    if endpoint == "chat":
        messages = build_chat_messages_for(
            namespace, engine_label, cell_in, cell_out, concurrency, wave, repeat_idx, req_idx, filler_words
        )
        return build_payload(endpoint, model, cell_out, None, messages, temperature, top_p, ignore_eos, omit_min_tokens=omit_min_tokens)
    prompt = build_prompt_for_target(
        namespace, engine_label, cell_in, cell_out, concurrency, wave, repeat_idx, req_idx, filler_words
    )
    return build_payload(endpoint, model, cell_out, prompt, None, temperature, top_p, ignore_eos, omit_min_tokens=omit_min_tokens)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _fmt(v: Any, digits: int = 1) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def render_markdown(results: list[dict[str, Any]], engine_label: str) -> str:
    lines = [
        f"## Concurrency Sweep ({engine_label})",
        "",
        CHUNK_ITL_CAVEAT,
        "",
        "| Cell | C | ok/err | TTFT p50/p95 (ms) | Chunk-ITL p50/p95 (ms) | Mean TPOT p50/p95 (ms) | Prefill tok/s med | Per-stream tok/s med | Agg out tok/s | Agg prompt tok/s | Exact | Cached frac | Peak VRAM (MiB) | SLO pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        slo = "-" if r.get("slo_pass") is None else ("pass" if r.get("slo_pass") else "FAIL")
        lines.append(
            f"| {r.get('cell')} | {r.get('C')} | {r.get('n_ok')}/{r.get('n_err')} | "
            f"{_fmt(r.get('ttft_p50_ms'))}/{_fmt(r.get('ttft_p95_ms'))} | "
            f"{_fmt(r.get('chunk_itl_p50_ms'))}/{_fmt(r.get('chunk_itl_p95_ms'))} | "
            f"{_fmt(r.get('mean_tpot_p50_ms'), 2)}/{_fmt(r.get('mean_tpot_p95_ms'), 2)} | "
            f"{_fmt(r.get('prefill_tok_s_median'))} | {_fmt(r.get('per_stream_tok_s_median'))} | "
            f"{_fmt(r.get('agg_out_tok_s'))} | {_fmt(r.get('agg_prompt_tok_s'))} | "
            f"{_fmt(r.get('exact_len_frac'), 2)} | {_fmt(r.get('cached_frac'), 3)} | "
            f"{_fmt(r.get('peak_vram_mib'), 0)} | {slo} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test (offline; no network, no GPU)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    try:
        # Percentile math (linear interpolation, paper-parity definition)
        assert percentile_of([], 50.0) is None
        assert percentile_sorted([], 95.0) == 0.0
        assert abs(percentile_sorted([10.0, 20.0, 30.0], 95.0) - 29.0) < 1e-9
        assert percentile_of([5.0], 99.0) == 5.0
        assert abs(percentile_of([100.0, 200.0], 95.0) - 195.0) < 1e-9
        assert abs((median_of([20.0, 30.0]) or -1) - 25.0) < 1e-9

        # ITL math from synthetic chunk timestamps
        assert chunk_itls([100.0, 110.0, 130.0, 160.0]) == [10.0, 20.0, 30.0]
        assert abs(mean_tpot_ms(100.0, 160.0, 7) - 10.0) < 1e-9
        assert abs(prefill_tok_s(1024, 24, 500.0) - 2000.0) < 1e-9

        # Chunk-token derivation: per-chunk usage vs chunk-count fallback
        ts, toks, src = compute_chunk_tokens(
            [(10.0, True, 2), (25.0, True, 5), (45.0, True, 9)]
        )
        assert ts == [10.0, 25.0, 45.0] and toks == [2, 3, 4] and src == "per_chunk_usage", (ts, toks, src)
        ts, toks, src = compute_chunk_tokens(
            [(10.0, True, None), (20.0, True, None), (30.0, False, 8)]
        )
        assert ts == [10.0, 20.0] and toks == [1, 1] and src == "chunk_count", (ts, toks, src)
        ts, toks, src = compute_chunk_tokens([(10.0, False, 3)])
        assert ts == [] and toks == [] and src == "chunk_count"

        # Effective waves: waves*C requests per repeat, minimum 16
        assert effective_waves(1, 2) == 16
        assert effective_waves(8, 2) == 2
        assert effective_waves(128, 2) == 2
        assert effective_waves(4, 1) == 4

        # Parsers
        assert parse_cells("1024/256,16384/8") == [(1024, 256), (16384, 8)]
        assert parse_int_list("1,2,4", "concurrencies") == [1, 2, 4]
        for bad in ("abc", "0/10", "10/0", "10"):
            try:
                parse_cells(bad)
                raise AssertionError(f"parse_cells({bad!r}) should have raised")
            except ValueError:
                pass

        # Nonce uniqueness across (engine, cell, wave, C, repeat, req)
        seen: set[str] = set()
        for wave in (0, 1):
            for rep in (0, 1):
                for req in range(8):
                    p = build_prompt_for_target("ns-test", "eng", 1024, 256, 4, wave, rep, req, 128)
                    assert p.startswith("[id:")
                    nonce = p.split("] ", 1)[0]
                    assert nonce not in seen, f"duplicate nonce {nonce}"
                    seen.add(nonce)

        # Payloads: completions and chat
        pl = build_payload("completions", "m", 8, "hello", None, 0.0, 1.0, True)
        assert pl["prompt"] == "hello" and pl["max_tokens"] == 8 and pl["min_tokens"] == 8
        assert pl["ignore_eos"] is True and pl["stream"] is True
        assert pl["stream_options"]["include_usage"] is True
        msgs = build_chat_messages_for("ns", "eng", 64, 8, 2, 0, 0, 0, 64)
        assert msgs[0]["content"].startswith("[id:")
        pl2 = build_payload("chat", "m", 8, None, msgs, 0.0, 1.0, False)
        assert pl2["messages"][0]["role"] == "system" and pl2["ignore_eos"] is False

        # SSE parsing
        assert parse_sse_line("data: [DONE]") == {"_done": True}
        assert parse_sse_line(": keep-alive") is None

        # Summary aggregation on synthetic rows
        def srow(**kw: Any) -> dict[str, Any]:
            base = {
                "ok": True, "ttft_ms": 0.0, "chunk_t_ms": [], "chunk_tokens": [],
                "completion_tokens": 0, "prompt_tokens": 0, "cached_tokens": 0,
                "mean_tpot_ms": 0.0, "per_stream_tok_s": 0.0, "prefill_tok_s_inst": 0.0,
                "token_count_source": "chunk_count", "prompt_tokens_source": "usage",
            }
            base.update(kw)
            return base

        rows = [
            srow(ttft_ms=100.0, chunk_t_ms=[100.0, 110.0, 130.0, 160.0],
                 chunk_tokens=[1, 1, 1, 1], completion_tokens=4, prompt_tokens=1000,
                 mean_tpot_ms=20.0, per_stream_tok_s=50.0, prefill_tok_s_inst=10000.0),
            srow(ttft_ms=200.0, chunk_t_ms=[200.0, 220.0, 260.0],
                 chunk_tokens=[1, 1, 1], completion_tokens=3, prompt_tokens=1000,
                 cached_tokens=100, mean_tpot_ms=30.0, per_stream_tok_s=33.333,
                 prefill_tok_s_inst=4500.0),
            srow(ok=False),
        ]
        s = summarize_rows(rows, wall_s=2.0, expected_out=4, peak_vram_mib=None)
        assert s["n_ok"] == 2 and s["n_err"] == 1
        assert abs(float(s["ttft_p95_ms"]) - 195.0) < 1e-9
        assert abs(float(s["chunk_itl_p50_ms"]) - 20.0) < 1e-9
        assert abs(float(s["chunk_itl_p95_ms"]) - 38.0) < 1e-9, s["chunk_itl_p95_ms"]
        assert abs(float(s["mean_tpot_p50_ms"]) - 25.0) < 1e-9
        assert abs(float(s["prefill_tok_s_median"]) - 7250.0) < 1e-9
        assert abs(float(s["exact_len_frac"]) - 0.5) < 1e-9
        assert abs(float(s["cached_frac"]) - 0.05) < 1e-9
        assert abs(float(s["agg_out_tok_s"]) - 3.5) < 1e-9
        assert any("cached_frac" in w for w in s["warnings"])

        # Capacity evaluation: equality passes, any breach fails
        base_sum = {"error_rate": 0.02, "ttft_p95_ms": 100.0, "mean_tpot_p95_ms": 10.0}
        passed, reasons = evaluate_capacity(base_sum, 100.0, 10.0, 0.02)
        assert passed and reasons == []
        bad = dict(base_sum, error_rate=0.021)
        passed, reasons = evaluate_capacity(bad, 100.0, 10.0, 0.02)
        assert not passed and any("error_rate" in r for r in reasons)
        passed, _ = evaluate_capacity(dict(base_sum, ttft_p95_ms=100.1), 100.0, 10.0, 0.02)
        assert not passed
        passed, _ = evaluate_capacity(dict(base_sum, mean_tpot_p95_ms=10.1), 100.0, 10.0, 0.02)
        assert not passed
        # No SLOs set: only the error-rate gate applies
        passed, _ = evaluate_capacity(dict(base_sum, ttft_p95_ms=1e9), None, None, 0.02)
        assert passed

        # Markdown renders without error and carries the caveat
        md = render_markdown([dict(s, cell="1000/4", C=4, slo_pass=True)], "eng")
        assert CHUNK_ITL_CAVEAT in md and "1000/4" in md

        print("[self-test] ALL CHECKS PASSED")
        return 0
    except AssertionError as exc:
        print(f"[self-test] FAIL: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # unexpected errors also fail the self-test
        print(f"[self-test] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def print_header(args: argparse.Namespace, model_display: str = "") -> None:
    print(
        f"[bench_concurrency_sweep] engine={args.engine_label} mode={args.mode} "
        f"url={args.url} model={model_display or '<auto-discover>'} endpoint={args.endpoint} "
        f"cells={args.cells} C={args.concurrencies} waves={args.waves} repeats={args.repeats}"
    )
    print(f"[bench_concurrency_sweep] {CHUNK_ITL_CAVEAT}")


def print_plan(
    args: argparse.Namespace,
    cells: list[tuple[int, int]],
    concurrencies: list[int],
    namespace: str,
) -> None:
    print_header(args)
    print(f"[dry-run] nonce_namespace={namespace} temperature={args.temperature} top_p={args.top_p} ignore_eos={args.ignore_eos} timeout_s={args.timeout_s}")
    if args.mode == "capacity":
        print(f"[dry-run] capacity mode: ascending C, slo_ttft_p95_ms={args.slo_ttft_p95_ms} slo_tpot_p95_ms={args.slo_tpot_p95_ms} max_error_rate={args.max_error_rate}")
    total = 0
    for (isl, osl) in cells:
        for c in concurrencies:
            eff = effective_waves(c, args.waves)
            per_repeat = eff * c
            combo = per_repeat * int(args.repeats)
            total += combo
            warm = max(0, int(args.warmup_waves)) * c
            print(
                f"[dry-run] cell={isl}/{osl} C={c}: effective_waves={eff} requests/repeat={per_repeat} "
                f"repeats={args.repeats} measured={combo} warmup_requests={warm}"
            )
    print(f"[dry-run] total measured requests (sweep; capacity may stop early per cell) = {total}")
    if args.out_jsonl:
        print(f"[dry-run] would write JSONL rows to {args.out_jsonl}")
    if args.out_json:
        print(f"[dry-run] would write JSON summary to {args.out_json}")
    if args.out_md:
        print(f"[dry-run] would write Markdown summary to {args.out_md}")
    print("[dry-run] no requests sent")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Concurrency sweep / capacity benchmark (per-request chunk telemetry)"
    )
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default=None, help="Served model name (auto-discovered from /v1/models if omitted)")
    ap.add_argument("--engine-label", default="engine", help="Display label recorded as 'engine' in rows (never alters requests beyond the nonce)")
    ap.add_argument("--endpoint", choices=["completions", "chat"], default="completions", help="Use /v1/completions or /v1/chat/completions")
    ap.add_argument("--cells", default="1024/256,16384/8", help="Comma-separated ISL/OSL cells, e.g. 1024/256,16384/8")
    ap.add_argument("--concurrencies", default="1,2,4,8,16,32,64,128", help="Comma-separated closed-loop concurrencies")
    ap.add_argument("--waves", type=int, default=2, help="Waves per repeat (requests/repeat = waves*C, min 16)")
    ap.add_argument("--repeats", type=int, default=2, help="Measured repeats per (cell, C)")
    ap.add_argument("--warmup-waves", type=int, default=1, help="Warmup waves per (cell, C), not recorded")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus top_p")
    ap.add_argument("--ignore-eos", nargs="?", const=True, default=True, type=_parse_bool, metavar="BOOL", help="Send ignore_eos (default true); accepts --ignore-eos, --ignore-eos false, or --no-ignore-eos")
    ap.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false", help="Do not send ignore_eos=true")
    ap.add_argument("--omit-min-tokens", action="store_true", help="Do not send min_tokens (e.g. TRT-LLM one-model speculative decoding rejects min_tokens; exact length then relies on ignore_eos)")
    ap.add_argument("--timeout-s", type=float, default=600.0, help="Per-request timeout in seconds")
    ap.add_argument("--nonce-namespace", default=None, help="Run id folded into every prompt nonce (default: generated)")
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU index for nvidia-smi telemetry (Linux only)")
    ap.add_argument("--server-pid", type=int, default=None, help="Optional server PID for /proc RSS tracking (Linux only)")
    ap.add_argument("--mode", choices=["sweep", "capacity"], default="sweep", help="sweep: run all concurrencies; capacity: stop each cell at first SLO/error-rate failure")
    ap.add_argument("--slo-ttft-p95-ms", type=float, default=None, help="Capacity mode: fail a concurrency when TTFT p95 exceeds this")
    ap.add_argument("--slo-tpot-p95-ms", type=float, default=None, help="Capacity mode: fail a concurrency when mean-TPOT p95 exceeds this")
    ap.add_argument("--max-error-rate", type=float, default=0.02, help="Capacity mode: fail a concurrency when error rate exceeds this")
    ap.add_argument("--out-jsonl", default=None, help="Optional path for per-request JSONL rows")
    ap.add_argument("--out-json", default=None, help="Optional path for the JSON summary")
    ap.add_argument("--out-md", default=None, help="Optional path for a Markdown summary table")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit self-tests and exit (non-zero on failure)")
    ap.add_argument("--dry-run", action="store_true", help="Print the run plan and exit without sending requests")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        cells = parse_cells(args.cells)
        conc_raw = parse_int_list(args.concurrencies, "concurrencies")
    except ValueError as exc:
        ap.error(str(exc))
        return 2  # unreachable; ap.error exits
    if args.mode == "capacity":
        concurrencies = sorted(set(conc_raw))
    else:
        concurrencies = list(dict.fromkeys(conc_raw))
    # de-duplicate cells preserving order
    cells = list(dict.fromkeys(cells))

    if int(args.waves) < 1:
        ap.error("--waves must be >= 1")
    if int(args.repeats) < 1:
        ap.error("--repeats must be >= 1")
    if int(args.warmup_waves) < 0:
        ap.error("--warmup-waves must be >= 0")
    if float(args.timeout_s) <= 0:
        ap.error("--timeout-s must be > 0")
    if not (0.0 <= float(args.max_error_rate) <= 1.0):
        ap.error("--max-error-rate must be in [0, 1]")
    if args.slo_ttft_p95_ms is not None and float(args.slo_ttft_p95_ms) < 0:
        ap.error("--slo-ttft-p95-ms must be >= 0")
    if args.slo_tpot_p95_ms is not None and float(args.slo_tpot_p95_ms) < 0:
        ap.error("--slo-tpot-p95-ms must be >= 0")
    if float(args.temperature) < 0:
        ap.error("--temperature must be >= 0")
    if not (0.0 < float(args.top_p) <= 1.0):
        ap.error("--top-p must be in (0, 1]")

    namespace = (args.nonce_namespace or "").strip()
    if not namespace:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        namespace = f"run-{stamp}-{os.getpid()}"

    if args.dry_run:
        print_plan(args, cells, concurrencies, namespace)
        return 0

    parsed_url = urllib.parse.urlparse(args.url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        ap.error(f"invalid --url {args.url!r}")
        return 2
    endpoint_path = _endpoint_path(parsed_url, args.endpoint)

    try:
        model = args.model or discover_model_any(parsed_url)
    except Exception as exc:
        print(f"[bench_concurrency_sweep] ERROR: model discovery failed: {exc}", file=sys.stderr)
        return 2

    print_header(args, model_display=model)
    print(f"[bench_concurrency_sweep] nonce_namespace={namespace} (unique nonce per engine/cell/wave/C/repeat/req)")

    filler_cache: dict[int, int] = {}
    for isl in sorted({c[0] for c in cells}):
        filler_cache[isl] = calibrate_filler_words_any(parsed_url, model, isl)
        print(f"[bench_concurrency_sweep] calibrated ISL={isl}: filler_words={filler_cache[isl]}")

    jsonl_fh = None
    if args.out_jsonl:
        _ensure_parent(args.out_jsonl)
        jsonl_fh = open(args.out_jsonl, "w", encoding="utf-8")

    started_unix = time.time()
    results: list[dict[str, Any]] = []
    capacity: dict[str, Any] = {}
    try:
        for (isl, osl) in cells:
            cell_name = f"{isl}/{osl}"
            evaluated: list[int] = []
            last_pass: Optional[int] = None
            first_fail: Optional[int] = None
            for c in concurrencies:
                summary = run_cell_concurrency(
                    parsed_url=parsed_url,
                    endpoint_path=endpoint_path,
                    model=model,
                    endpoint=args.endpoint,
                    engine_label=args.engine_label,
                    nonce_namespace=namespace,
                    cell_in=isl,
                    cell_out=osl,
                    concurrency=c,
                    filler_words=filler_cache[isl],
                    waves=int(args.waves),
                    repeats=int(args.repeats),
                    warmup_waves=int(args.warmup_waves),
                    temperature=float(args.temperature),
                    top_p=float(args.top_p),
                    ignore_eos=bool(args.ignore_eos),
                    omit_min_tokens=bool(args.omit_min_tokens),
                    timeout_s=float(args.timeout_s),
                    gpu_index=int(args.gpu_index),
                    server_pid=args.server_pid,
                    jsonl_fh=jsonl_fh,
                )
                if args.mode == "capacity":
                    passed, reasons = evaluate_capacity(
                        summary, args.slo_ttft_p95_ms, args.slo_tpot_p95_ms, float(args.max_error_rate)
                    )
                    summary["slo_pass"] = bool(passed)
                    summary["slo_fail_reasons"] = reasons
                    evaluated.append(int(c))
                    if passed:
                        last_pass = int(c)
                    else:
                        first_fail = int(c)
                        results.append(summary)
                        print(
                            f"  [cell {cell_name} C={c}] FAIL ok={summary['n_ok']} err={summary['n_err']} "
                            f"ttft_p95={_fmt(summary.get('ttft_p95_ms'))} tpot_p95={_fmt(summary.get('mean_tpot_p95_ms'), 2)} "
                            f"({'; '.join(reasons)}) -- stopping this cell"
                        )
                        break
                else:
                    summary.setdefault("slo_pass", None)
                    summary.setdefault("slo_fail_reasons", [])
                results.append(summary)
                print(
                    f"  [cell {cell_name} C={c}] ok={summary['n_ok']} err={summary['n_err']} "
                    f"ttft_p50={_fmt(summary.get('ttft_p50_ms'))} ttft_p95={_fmt(summary.get('ttft_p95_ms'))} "
                    f"chunk_itl_p50={_fmt(summary.get('chunk_itl_p50_ms'))} chunk_itl_p95={_fmt(summary.get('chunk_itl_p95_ms'))} "
                    f"tpot_p50={_fmt(summary.get('mean_tpot_p50_ms'), 2)} agg_out={_fmt(summary.get('agg_out_tok_s'))} tok/s "
                    f"exact={summary['exact_len_matches']}/{summary['n_ok']}",
                    flush=True,
                )
                for wmsg in summary.get("warnings", []):
                    print(f"    warning: {wmsg}")
            if args.mode == "capacity":
                capacity[cell_name] = {
                    "last_pass_C": last_pass,
                    "first_fail_C": first_fail,
                    "evaluated_C": evaluated,
                    "stopped_early": bool(first_fail is not None and len(evaluated) < len(concurrencies)),
                    "slo_ttft_p95_ms": args.slo_ttft_p95_ms,
                    "slo_tpot_p95_ms": args.slo_tpot_p95_ms,
                    "max_error_rate": float(args.max_error_rate),
                }
    finally:
        if jsonl_fh is not None:
            jsonl_fh.close()

    finished_unix = time.time()
    md = render_markdown(results, args.engine_label)
    print("\n" + md)

    config = {
        "engine_label": args.engine_label,
        "url": args.url,
        "model": model,
        "endpoint": args.endpoint,
        "endpoint_path": endpoint_path,
        "cells": [{"cell_in": a, "cell_out": b, "cell": f"{a}/{b}"} for (a, b) in cells],
        "concurrencies": concurrencies,
        "waves": int(args.waves),
        "repeats": int(args.repeats),
        "warmup_waves": int(args.warmup_waves),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "ignore_eos": bool(args.ignore_eos),
        "omit_min_tokens": bool(args.omit_min_tokens),
        "timeout_s": float(args.timeout_s),
        "nonce_namespace": namespace,
        "gpu_index": int(args.gpu_index),
        "server_pid": args.server_pid,
        "mode": args.mode,
        "slo_ttft_p95_ms": args.slo_ttft_p95_ms,
        "slo_tpot_p95_ms": args.slo_tpot_p95_ms,
        "max_error_rate": float(args.max_error_rate),
        "out_jsonl": args.out_jsonl,
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
    }
    payload_out: dict[str, Any] = {
        "config": config,
        "caveats": [CHUNK_ITL_CAVEAT],
        "started_at_unix_s": started_unix,
        "finished_at_unix_s": finished_unix,
        "results": results,
    }
    if args.mode == "capacity":
        payload_out["capacity"] = capacity
    if args.out_json:
        _ensure_parent(args.out_json)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(payload_out, fh, indent=2)
    if args.out_md:
        _ensure_parent(args.out_md)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())