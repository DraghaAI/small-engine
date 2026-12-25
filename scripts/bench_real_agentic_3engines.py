#!/usr/bin/env python3
"""Unified real-world coding agentic benchmark runner for dragha_engine, Basalt, and Strata.

Runs an API compatibility probe plus 4 workloads from `agentic_suite.jsonl.gz`:
  - W1_multiturn_18k_52k   (20 sequential turns)
  - W2_deepctx_108k_121k   (12 sequential turns)
  - W3a_real_burst_c2      (29 turns across 2 concurrent threads)
  - W3b_burst_c4           (4-way concurrent burst x 2 rounds: cold + warm follow-up)
  - W4_ultralong_420k_425k (8 sequential turns)

Standard library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import gzip
import json
import math
import pathlib
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any


WORKLOAD_ALIASES = {
    "W1": "W1_multiturn_18k_52k",
    "W2": "W2_deepctx_108k_121k",
    "W3a": "W3a_real_burst_c2",
    "W3b": "W3b_burst_c4",
    "W4": "W4_ultralong_420k_425k",
}


def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def percentile(vals: list[float], p: float) -> float | None:
    s = sorted(float(v) for v in vals if v is not None)
    if not s:
        return None
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def stats_block(vals: list[float]) -> dict[str, Any] | None:
    s = sorted(float(v) for v in vals if v is not None)
    if not s:
        return None
    return {
        "count": len(s),
        "min": round(s[0], 3),
        "p10": round(percentile(s, 0.10), 3),
        "p50": round(percentile(s, 0.50), 3),
        "p90": round(percentile(s, 0.90), 3),
        "p95": round(percentile(s, 0.95), 3),
        "max": round(s[-1], 3),
        "mean": round(sum(s) / len(s), 3),
    }


def read_host_ram_used_mib() -> float | None:
    try:
        meminfo = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8")
        vals: dict[str, float] = {}
        for line in meminfo.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = float(parts[1])
        if "MemTotal" in vals and "MemAvailable" in vals:
            return (vals["MemTotal"] - vals["MemAvailable"]) / 1024.0
    except Exception:
        pass
    return None


class SystemMonitor:
    """Samples GPU VRAM/util/power/temp and host RAM every `interval_s`."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def start(self) -> None:
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
                ram_mib = read_host_ram_used_mib()
                for line in p.stdout.splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) >= 6:
                        try:
                            row = {
                                "t": time.time(),
                                "vram_used_mib": float(parts[0]),
                                "vram_total_mib": float(parts[1]),
                                "gpu_util_pct": float(parts[2]),
                                "mem_util_pct": float(parts[3]),
                                "power_w": float(parts[4]) if parts[4] not in ("[N/A]", "N/A", "") else 0.0,
                                "temp_c": float(parts[5]) if parts[5] not in ("[N/A]", "N/A", "") else 0.0,
                            }
                            if ram_mib is not None:
                                row["ram_used_mib"] = round(ram_mib, 1)
                            self.samples.append(row)
                        except ValueError:
                            pass
                    break
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if not self.samples:
            return {"count": 0}
        vrams = [s["vram_used_mib"] for s in self.samples]
        utils = [s["gpu_util_pct"] for s in self.samples]
        powers = [s["power_w"] for s in self.samples if s.get("power_w", 0) > 0]
        temps = [s["temp_c"] for s in self.samples if s.get("temp_c", 0) > 0]
        rams = [s["ram_used_mib"] for s in self.samples if "ram_used_mib" in s]
        out: dict[str, Any] = {
            "count": len(self.samples),
            "vram_total_mib": self.samples[-1]["vram_total_mib"],
            "vram_min_mib": round(min(vrams), 1),
            "vram_median_mib": round(statistics.median(vrams), 1),
            "vram_peak_mib": round(max(vrams), 1),
            "gpu_util_median_pct": round(statistics.median(utils), 1),
            "gpu_util_max_pct": round(max(utils), 1),
        }
        if powers:
            out["power_mean_w"] = round(sum(powers) / len(powers), 1)
            out["power_max_w"] = round(max(powers), 1)
        if temps:
            out["temp_max_c"] = round(max(temps), 1)
        if rams:
            out["ram_min_mib"] = round(min(rams), 1)
            out["ram_median_mib"] = round(statistics.median(rams), 1)
            out["ram_peak_mib"] = round(max(rams), 1)
        return out


def fetch_models(base_url: str, timeout: float = 15.0) -> list[str]:
    url = base_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    return [m.get("id") for m in (obj.get("data") or []) if m.get("id")]


def send_stream_request(
    base_url: str,
    path: str,
    body_obj: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    payload = json.dumps(body_obj).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": "DraghaEngine-AgenticBench/1.0",
    }

    t0 = time.perf_counter()
    first_token_t: float | None = None
    http_status: int | None = None
    err_msg: str | None = None

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    sse_chunks = 0

    try:
        req = urllib.request.Request(url, data=payload, method="POST", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http_status = resp.status
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                now = time.perf_counter()
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                sse_chunks += 1
                if obj.get("usage") is not None:
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    c_piece = delta.get("content") or ch.get("text") or ""
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tc_list = delta.get("tool_calls") or []

                    has_nonempty_tc = False
                    for tc in tc_list:
                        fn = tc.get("function") or {}
                        if tc.get("id") or fn.get("name") or fn.get("arguments"):
                            has_nonempty_tc = True
                        idx = int(tc.get("index", 0))
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": None,
                                "type": tc.get("type", "function"),
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]

                    if c_piece:
                        content_parts.append(c_piece)
                    if r_piece:
                        reasoning_parts.append(r_piece)

                    if first_token_t is None and (c_piece or r_piece or has_nonempty_tc):
                        first_token_t = now

            t_end = time.perf_counter()
            duration_ms = (t_end - t0) * 1000.0
            ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else duration_ms
    except urllib.error.HTTPError as exc:
        t_end = time.perf_counter()
        duration_ms = (t_end - t0) * 1000.0
        ttft_ms = duration_ms
        http_status = exc.code
        err_msg = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:600]}"
    except Exception as exc:
        t_end = time.perf_counter()
        duration_ms = (t_end - t0) * 1000.0
        ttft_ms = duration_ms
        http_status = 0
        err_msg = repr(exc)

    tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)

    usage = usage or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    pt_det = usage.get("prompt_tokens_details") or {}
    cached_tokens_raw = pt_det.get("cached_tokens")
    cached_tokens = int(cached_tokens_raw or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    comp_det = usage.get("completion_tokens_details") or {}
    reasoning_tokens_raw = comp_det.get("reasoning_tokens")
    reasoning_tokens = int(reasoning_tokens_raw) if reasoning_tokens_raw is not None else None

    new_prompt_tokens = max(0, prompt_tokens - cached_tokens)
    hit_ratio = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
    decode_ms = max(0.0, duration_ms - ttft_ms)
    itl_ms = (decode_ms / (completion_tokens - 1)) if completion_tokens > 1 and decode_ms > 0.0 else None
    decode_tok_s = (
        (completion_tokens - 1) / (decode_ms / 1000.0)
        if completion_tokens > 1 and decode_ms > 0.0
        else None
    )
    eff_prefill_tok_s = (prompt_tokens / (ttft_ms / 1000.0)) if ttft_ms > 0.0 and prompt_tokens > 0 else None
    new_prefill_tok_s = (new_prompt_tokens / (ttft_ms / 1000.0)) if ttft_ms > 0.0 and new_prompt_tokens > 0 else None

    # Validate tool-call JSON arguments
    tc_names = [tc.get("function", {}).get("name") for tc in tool_calls]
    tool_args_valid_json: bool | None = None
    if tool_calls:
        valid_all = True
        for tc in tool_calls:
            raw_args = tc.get("function", {}).get("arguments", "")
            try:
                parsed = json.loads(raw_args)
                if not isinstance(parsed, dict):
                    valid_all = False
            except Exception:
                valid_all = False
        tool_args_valid_json = valid_all

    leaked_think_tag = ("<think>" in content) or ("</think>" in content)

    return {
        "http_status": http_status,
        "ok": err_msg is None and http_status == 200,
        "error": err_msg,
        "sse_chunks": sse_chunks,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cached_tokens_reported": cached_tokens_raw is not None,
        "new_prompt_tokens": new_prompt_tokens,
        "cache_hit_ratio": round(hit_ratio, 6),
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "ttft_ms": round(ttft_ms, 3),
        "duration_ms": round(duration_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "itl_ms": round(itl_ms, 3) if itl_ms is not None else None,
        "decode_tok_s": round(decode_tok_s, 3) if decode_tok_s is not None else None,
        "eff_prefill_tok_s": round(eff_prefill_tok_s, 3) if eff_prefill_tok_s is not None else None,
        "new_prefill_tok_s": round(new_prefill_tok_s, 3) if new_prefill_tok_s is not None else None,
        "finish_reason": finish_reason,
        "tool_calls_count": len(tool_calls),
        "tool_call_names": tc_names,
        "tool_args_valid_json": tool_args_valid_json,
        "leaked_think_tag": leaked_think_tag,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "content_preview": content[:160],
        "reasoning_preview": reasoning[:160],
    }


def normalize_request_body(
    raw_body: dict[str, Any],
    model_id: str,
    reasoning_effort: str,
    max_tokens: int,
    drop_max_completion_tokens: bool = False,
    drop_reasoning_effort: bool = False,
) -> dict[str, Any]:
    body = copy.deepcopy(raw_body)
    body["model"] = model_id
    body["temperature"] = 0.0
    body["seed"] = 42
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}

    if drop_max_completion_tokens:
        body.pop("max_completion_tokens", None)
        body["max_tokens"] = max_tokens
    else:
        body["max_tokens"] = max_tokens
        body["max_completion_tokens"] = max_tokens

    if drop_reasoning_effort:
        body.pop("reasoning_effort", None)
    elif reasoning_effort != "preserve":
        body["reasoning_effort"] = reasoning_effort

    return body


def run_api_compat_probe(
    base_url: str,
    model_id: str,
    sample_entry: dict[str, Any],
    timeout: float,
    requested_effort: str,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Probe API schema & streaming behavior before running timed workloads."""
    # Build a small self-contained probe using the real tools & system prompt + 1 short user turn
    raw_tools = sample_entry["request_body"].get("tools") or []
    probe_base = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": "You are a coding assistant. Use tools when asked to inspect files.",
            },
            {
                "role": "user",
                "content": "Call the `view` tool on path `src/lib.rs` (lines 1 to 20). Do not explain.",
            },
        ],
        "tools": raw_tools[:6],
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": 256,
        "reasoning_effort": "max",
    }

    compat: dict[str, Any] = {
        "model_id": model_id,
        "raw_reasoning_effort_max": None,
        "normalized_high_with_mct": None,
        "drop_max_completion_tokens": False,
        "drop_reasoning_effort": False,
        "cached_tokens_field_present": None,
        "reasoning_separated": None,
        "leaked_think_tag": None,
        "tool_calls_structured": None,
        "tool_args_valid_json": None,
    }

    # Probe A: raw trace style (reasoning_effort="max", max_completion_tokens=256)
    res_max = send_stream_request(base_url, "/v1/chat/completions", probe_base, timeout=min(timeout, 90.0))
    compat["raw_reasoning_effort_max"] = {
        "ok": res_max["ok"],
        "http_status": res_max["http_status"],
        "error": res_max["error"],
        "tool_calls_count": res_max["tool_calls_count"],
        "tool_call_names": res_max["tool_call_names"],
        "reasoning_chars": res_max["reasoning_chars"],
        "content_chars": res_max["content_chars"],
        "leaked_think_tag": res_max["leaked_think_tag"],
        "cached_tokens_reported": res_max["cached_tokens_reported"],
    }

    # Probe B: normalized style (reasoning_effort=requested_effort, max_tokens=256, max_completion_tokens=256)
    probe_norm = copy.deepcopy(probe_base)
    probe_norm["max_tokens"] = 256
    probe_norm["max_completion_tokens"] = 256
    if requested_effort != "preserve":
        probe_norm["reasoning_effort"] = requested_effort

    res_norm = send_stream_request(base_url, "/v1/chat/completions", probe_norm, timeout=min(timeout, 90.0))
    if not res_norm["ok"] and res_norm["http_status"] == 400:
        # Try dropping max_completion_tokens
        probe_no_mct = copy.deepcopy(probe_norm)
        probe_no_mct.pop("max_completion_tokens", None)
        res_no_mct = send_stream_request(base_url, "/v1/chat/completions", probe_no_mct, timeout=min(timeout, 90.0))
        if res_no_mct["ok"]:
            compat["drop_max_completion_tokens"] = True
            res_norm = res_no_mct
        else:
            # Try dropping reasoning_effort as well
            probe_min = copy.deepcopy(probe_no_mct)
            probe_min.pop("reasoning_effort", None)
            res_min = send_stream_request(base_url, "/v1/chat/completions", probe_min, timeout=min(timeout, 90.0))
            if res_min["ok"]:
                compat["drop_max_completion_tokens"] = True
                compat["drop_reasoning_effort"] = True
                res_norm = res_min

    # Probe C: repeat Probe B immediately to verify prefix-cache reporting on cached_tokens
    probe_repeat = copy.deepcopy(probe_norm)
    if compat["drop_max_completion_tokens"]:
        probe_repeat.pop("max_completion_tokens", None)
    if compat["drop_reasoning_effort"]:
        probe_repeat.pop("reasoning_effort", None)
    res_rep = send_stream_request(base_url, "/v1/chat/completions", probe_repeat, timeout=min(timeout, 90.0))

    compat["normalized_high_with_mct"] = {
        "ok": res_norm["ok"],
        "http_status": res_norm["http_status"],
        "error": res_norm["error"],
        "tool_calls_count": res_norm["tool_calls_count"],
        "tool_call_names": res_norm["tool_call_names"],
        "tool_args_valid_json": res_norm["tool_args_valid_json"],
        "reasoning_chars": res_norm["reasoning_chars"],
        "content_chars": res_norm["content_chars"],
        "leaked_think_tag": res_norm["leaked_think_tag"],
        "repeat_prompt_tokens": res_rep["prompt_tokens"],
        "repeat_cached_tokens": res_rep["cached_tokens"],
        "repeat_cached_tokens_reported": res_rep["cached_tokens_reported"],
    }

    compat["cached_tokens_field_present"] = bool(res_rep["cached_tokens_reported"])
    compat["leaked_think_tag"] = bool(res_norm["leaked_think_tag"] or res_rep["leaked_think_tag"])
    compat["reasoning_separated"] = bool(
        (res_norm["reasoning_chars"] > 0 or res_rep["reasoning_chars"] > 0)
        and not compat["leaked_think_tag"]
    )
    compat["tool_calls_structured"] = bool(res_norm["tool_calls_count"] > 0 or res_rep["tool_calls_count"] > 0)
    compat["tool_args_valid_json"] = res_norm["tool_args_valid_json"]

    adapt_flags = {
        "drop_max_completion_tokens": bool(compat["drop_max_completion_tokens"]),
        "drop_reasoning_effort": bool(compat["drop_reasoning_effort"]),
    }
    return compat, adapt_flags


def execute_entry(
    entry: dict[str, Any],
    base_url: str,
    model_id: str,
    reasoning_effort: str,
    max_tokens: int,
    adapt_flags: dict[str, bool],
    timeout: float,
) -> dict[str, Any]:
    body = normalize_request_body(
        entry["request_body"],
        model_id=model_id,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        drop_max_completion_tokens=adapt_flags["drop_max_completion_tokens"],
        drop_reasoning_effort=adapt_flags["drop_reasoning_effort"],
    )
    t_start = time.perf_counter()
    meas = send_stream_request(base_url, entry["path"], body, timeout=timeout)
    t_end = time.perf_counter()

    orig_tcs = entry.get("orig_tool_call_names") or []
    got_tcs = meas["tool_call_names"] or []
    exact_match = (got_tcs == orig_tcs) if orig_tcs else None
    any_overlap = (bool(set(got_tcs) & set(orig_tcs))) if orig_tcs else None

    return {
        "workload": entry["workload"],
        "sub_thread": entry["sub_thread"],
        "step": entry["step"],
        "orig_idx": entry["orig_idx"],
        "orig_prompt_tokens": entry["orig_prompt_tokens"],
        "orig_cached_tokens": entry["orig_cached_tokens"],
        "orig_completion_tokens": entry["orig_completion_tokens"],
        "orig_finish_reason": entry["orig_finish_reason"],
        "orig_tool_call_names": orig_tcs,
        "tool_name_exact_match": exact_match,
        "tool_name_any_overlap": any_overlap,
        "req_wall_start_s": round(t_start, 4),
        "req_wall_end_s": round(t_end, 4),
        **meas,
    }


def summarize_workload(rows: list[dict[str, Any]], wall_clock_s: float, sys_stats: dict[str, Any]) -> dict[str, Any]:
    ok_rows = [r for r in rows if r["ok"]]
    tot_pt = sum(r["prompt_tokens"] for r in ok_rows)
    tot_ct = sum(r["cached_tokens"] for r in ok_rows)
    tot_new = sum(r["new_prompt_tokens"] for r in ok_rows)
    tot_comp = sum(r["completion_tokens"] for r in ok_rows)
    tot_reas = sum(r["reasoning_tokens"] for r in ok_rows if r["reasoning_tokens"] is not None)

    # Identify cold vs warm turns:
    # For sequential workloads (W1, W2, W4): step 1 is cold; steps > 1 are warm.
    # For W3a (2 threads): step 1 of each sub_thread is cold (first turn of thread); steps > 1 are warm.
    # For W3b (c=4 x 2 rounds): step 1 is Round 1 (cold), step 2 is Round 2 (warm).
    cold_rows = [r for r in ok_rows if r["step"] == 1]
    warm_rows = [r for r in ok_rows if r["step"] > 1]

    cold_ttft = stats_block([r["ttft_ms"] for r in cold_rows])
    warm_ttft = stats_block([r["ttft_ms"] for r in warm_rows])
    cache_speedup = None
    if cold_ttft and warm_ttft and warm_ttft["p50"] and warm_ttft["p50"] > 0:
        cache_speedup = round(cold_ttft["p50"] / warm_ttft["p50"], 2)

    tc_emitted = [r for r in ok_rows if r["tool_calls_count"] > 0]
    tc_valid = [r for r in tc_emitted if r["tool_args_valid_json"] is True]
    tc_orig = [r for r in ok_rows if r["orig_tool_call_names"]]
    tc_exact = [r for r in tc_orig if r["tool_name_exact_match"]]
    tc_overlap = [r for r in tc_orig if r["tool_name_any_overlap"]]
    think_leaks = sum(1 for r in ok_rows if r["leaked_think_tag"])

    return {
        "total_requests": len(rows),
        "ok_requests": len(ok_rows),
        "failed_requests": len(rows) - len(ok_rows),
        "wall_clock_s": round(wall_clock_s, 3),
        "prompt_tokens": tot_pt,
        "cached_tokens": tot_ct,
        "new_prompt_tokens": tot_new,
        "reported_cache_hit_pct": round((tot_ct / tot_pt) * 100.0, 2) if tot_pt > 0 else 0.0,
        "completion_tokens": tot_comp,
        "reasoning_tokens": tot_reas,
        "agg_output_tok_s": round(tot_comp / wall_clock_s, 2) if wall_clock_s > 0 else None,
        "ttft_ms_all": stats_block([r["ttft_ms"] for r in ok_rows]),
        "ttft_ms_cold": cold_ttft,
        "ttft_ms_warm": warm_ttft,
        "cold_to_warm_ttft_speedup": cache_speedup,
        "duration_ms": stats_block([r["duration_ms"] for r in ok_rows]),
        "itl_ms": stats_block([r["itl_ms"] for r in ok_rows if r["itl_ms"] is not None]),
        "decode_tok_s": stats_block([r["decode_tok_s"] for r in ok_rows if r["decode_tok_s"] is not None]),
        "cold_prefill_tok_s": stats_block([r["eff_prefill_tok_s"] for r in cold_rows if r["eff_prefill_tok_s"] is not None]),
        "tool_call_emission_pct": round((len(tc_emitted) / len(ok_rows)) * 100.0, 1) if ok_rows else 0.0,
        "tool_args_valid_pct": round((len(tc_valid) / len(tc_emitted)) * 100.0, 1) if tc_emitted else None,
        "tool_name_exact_match": f"{len(tc_exact)}/{len(tc_orig)}" if tc_orig else "-",
        "tool_name_any_overlap": f"{len(tc_overlap)}/{len(tc_orig)}" if tc_orig else "-",
        "leaked_think_tag_count": think_leaks,
        "system": sys_stats,
    }


def log_row(tag: str, row: dict[str, Any], idx: int, total: int) -> None:
    dec = f"{row['decode_tok_s']:.1f}" if row["decode_tok_s"] is not None else "-"
    print(
        f"[{tag}] {row['workload']} ({row['sub_thread']}#{row['step']}) [{idx}/{total}] "
        f"status={row['http_status']} pt={row['prompt_tokens']} cached={row['cached_tokens']} "
        f"comp={row['completion_tokens']} ttft={row['ttft_ms']:.1f}ms dur={row['duration_ms']:.1f}ms "
        f"dec={dec}t/s tc={row['tool_call_names']} finish={row['finish_reason']}"
        + (f" ERR={row['error'][:100]}" if not row["ok"] else ""),
        flush=True,
    )


def run_workload(
    wl_name: str,
    items: list[dict[str, Any]],
    args: argparse.Namespace,
    model_id: str,
    adapt_flags: dict[str, bool],
    jf: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print(f"\n=== Running {wl_name} ({len(items)} requests) on {args.engine} ({args.tag}) ===", flush=True)
    mon = SystemMonitor(interval_s=0.5)
    mon.start()
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    lock = threading.Lock()
    done_count = 0

    def record_row(r: dict[str, Any]) -> None:
        nonlocal done_count
        with lock:
            done_count += 1
            rows.append(r)
            jf.write(json.dumps(r) + "\n")
            jf.flush()
            log_row(args.tag, r, done_count, len(items))

    if wl_name == "W3a_real_burst_c2":
        # Partition into thread_A and thread_B, run both threads concurrently
        threads: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            threads.setdefault(it["sub_thread"], []).append(it)
        for tlist in threads.values():
            tlist.sort(key=lambda x: x["step"])

        def run_thread(tlist: list[dict[str, Any]]) -> None:
            for it in tlist:
                r = execute_entry(it, args.url, model_id, args.reasoning_effort, args.max_tokens, adapt_flags, args.timeout)
                record_row(r)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(threads)) as ex:
            futs = [ex.submit(run_thread, tlist) for tlist in threads.values()]
            for f in futs:
                f.result()

    elif wl_name == "W3b_burst_c4":
        # Round 1 (step==1) concurrent c=4, then Round 2 (step==2) concurrent c=4
        for step_num in (1, 2):
            round_items = sorted([it for it in items if it["step"] == step_num], key=lambda x: x["sub_thread"])
            if not round_items:
                continue
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(round_items)) as ex:
                futs = [
                    ex.submit(
                        execute_entry,
                        it,
                        args.url,
                        model_id,
                        args.reasoning_effort,
                        args.max_tokens,
                        adapt_flags,
                        args.timeout,
                    )
                    for it in round_items
                ]
                for f in concurrent.futures.as_completed(futs):
                    record_row(f.result())
    else:
        # Sequential multi-turn (W1, W2, W4)
        for it in sorted(items, key=lambda x: x["step"]):
            r = execute_entry(it, args.url, model_id, args.reasoning_effort, args.max_tokens, adapt_flags, args.timeout)
            record_row(r)

    wall_s = time.perf_counter() - t0
    sys_stats = mon.stop()
    # Keep rows sorted deterministically
    rows.sort(key=lambda r: (r["sub_thread"], r["step"], r["orig_idx"]))
    summary = summarize_workload(rows, wall_s, sys_stats)
    print(
        f"--- {wl_name} DONE in {wall_s:.1f}s | ok={summary['ok_requests']}/{summary['total_requests']} "
        f"| agg_out={summary['agg_output_tok_s']} t/s | dec_p50={ (summary['decode_tok_s'] or {}).get('p50') } t/s "
        f"| cold_ttft={(summary['ttft_ms_cold'] or {}).get('p50')}ms warm_ttft_p50={(summary['ttft_ms_warm'] or {}).get('p50')}ms "
        f"| vram_peak={sys_stats.get('vram_peak_mib')} MiB ---",
        flush=True,
    )
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-world agentic 3-engine benchmark runner")
    parser.add_argument("--suite", required=True, help="Path to agentic_suite.jsonl.gz")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Engine base URL")
    parser.add_argument("--engine", required=True, help="Engine name (dragha_engine, basalt, strata)")
    parser.add_argument("--tag", required=True, help="Run tag (e.g. dragha_engine_nvfp4, basalt_dflash2)")
    parser.add_argument(
        "--workloads",
        default="W1,W2,W3a,W3b,W4",
        help="Comma-separated workloads (W1,W2,W3a,W3b,W4 or full names)",
    )
    parser.add_argument("--reasoning-effort", default="high", choices=["preserve", "high", "medium", "low", "none"])
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", required=True, help="Output JSON report path")
    args = parser.parse_args()

    suite_path = pathlib.Path(args.suite)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.with_suffix(".requests.jsonl")

    all_entries: list[dict[str, Any]] = []
    opener = gzip.open if suite_path.suffix == ".gz" else open
    with opener(suite_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_entries.append(json.loads(line))

    selected_wls: list[str] = []
    for token in [x.strip() for x in args.workloads.split(",") if x.strip()]:
        if token == "W3":
            selected_wls.extend(["W3a_real_burst_c2", "W3b_burst_c4"])
        else:
            selected_wls.append(WORKLOAD_ALIASES.get(token, token))

    models = fetch_models(args.url)
    if not models:
        raise RuntimeError(f"No models returned from {args.url}/v1/models")
    model_id = models[0]
    print(f"Connected to {args.url} | engine={args.engine} | tag={args.tag} | model={model_id}", flush=True)

    compat, adapt_flags = run_api_compat_probe(args.url, model_id, all_entries[0], args.timeout, args.reasoning_effort)
    print(f"API Compat Probe: {json.dumps(compat)}", flush=True)

    by_wl: dict[str, list[dict[str, Any]]] = {}
    for e in all_entries:
        by_wl.setdefault(e["workload"], []).append(e)

    workload_summaries: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []

    t_bench0 = time.perf_counter()
    with jsonl_path.open("w", encoding="utf-8") as jf:
        for wl in selected_wls:
            items = by_wl.get(wl)
            if not items:
                print(f"WARNING: workload {wl} not found in suite, skipping", flush=True)
                continue
            rows, summary = run_workload(wl, items, args, model_id, adapt_flags, jf)
            workload_summaries[wl] = summary
            all_rows.extend(rows)
    total_wall_s = time.perf_counter() - t_bench0

    overall_summary = summarize_workload(
        all_rows,
        total_wall_s,
        {
            "vram_peak_mib": max(
                (s.get("system", {}).get("vram_peak_mib") or 0.0) for s in workload_summaries.values()
            ) if workload_summaries else None,
            "ram_peak_mib": max(
                (s.get("system", {}).get("ram_peak_mib") or 0.0) for s in workload_summaries.values()
            ) if workload_summaries else None,
        },
    )

    report = {
        "engine": args.engine,
        "tag": args.tag,
        "url": args.url,
        "model_id": model_id,
        "generated_at_utc": utc_iso(),
        "config": {
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
            "timeout": args.timeout,
            "workloads": selected_wls,
            "adapt_flags": adapt_flags,
        },
        "api_compat": compat,
        "overall_summary": overall_summary,
        "workload_summaries": workload_summaries,
        "requests": all_rows,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full report to {out_path} ({total_wall_s:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
