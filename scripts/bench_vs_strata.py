#!/usr/bin/env python3
"""Unified OpenAI-compatible SSE benchmark client for comparing dragha_engine vs Strata.

Standard-library only. Measures client-side TTFT, ITL/TPOT, decode tok/s,
prefill tok/s, concurrent serving throughput, and samples GPU VRAM/utilization
via nvidia-smi in the background.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SANITY_CHECKS = [
    {
        "name": "capital_australia",
        "prompt": "What is the capital of Australia? Answer in one short sentence.",
        "expect_any": ["canberra"],
    },
    {
        "name": "math_17x23",
        "prompt": "What is 17 * 23? Reply with the number and one brief sentence.",
        "expect_any": ["391"],
    },
    {
        "name": "reverse_strata",
        "prompt": "Spell the word 'strata' backwards. Reply clearly.",
        "expect_any": ["atarts"],
    },
]

DECODE_PROMPT_BODY = (
    "Explain how TCP congestion control works in full technical detail. "
    "Cover slow start, congestion avoidance, fast retransmit, fast recovery, "
    "AIMD, cwnd, ssthresh, CUBIC, and BBR in a numbered step-by-step list "
    "with at least 12 detailed bullet points."
)

FILLER_PARAGRAPH = (
    "The deterministic pipeline processes quantized weight blocks alongside "
    "key-value cache segments across streaming multiprocessors while tracking "
    "memory bandwidth, scheduler slot occupancy, and batch decode latency. "
)


def make_token_target_prompt(target_tokens: int, nonce: str) -> str:
    # Rough ~1.35 chars/word, ~4 chars/token -> target ~3.6 chars per token.
    header = (
        f"[run-id={nonce}] Read the following technical specification carefully "
        "and then output a concise 3-bullet summary of the main mechanisms:\n\n"
    )
    # Build deterministic filler of ~target_tokens * 5.5 characters (Qwen4 tokenizer ~5.5 chars/tok on prose).
    target_chars = max(64, int(target_tokens * 5.5))
    chunks: list[str] = [header]
    total = len(header)
    idx = 0
    while total < target_chars:
        line = f"[{idx:04d}] {FILLER_PARAGRAPH}\n"
        chunks.append(line)
        total += len(line)
        idx += 1
    chunks.append("\nProvide the 3-bullet summary now.")
    return "".join(chunks)


def run_cmd(cmd: list[str], timeout: int = 10) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.stdout.strip()
    except Exception as exc:
        return f"error: {exc}"


def collect_system_info() -> dict[str, Any]:
    gpu_csv = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version,pci.bus_id,compute_cap",
            "--format=csv,noheader",
        ]
    )
    nvcc_out = run_cmd(["nvcc", "--version"])
    mem_info = run_cmd(["free", "-m"])
    cpu_model = ""
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_model": cpu_model or platform.processor(),
        "cpu_count": os.cpu_count(),
        "free_m": mem_info,
        "nvidia_smi": gpu_csv,
        "nvcc": nvcc_out,
    }


class GpuMonitor:
    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            out = run_cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory",
                    "--format=csv,noheader,nounits",
                ],
                timeout=5,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    try:
                        self.samples.append(
                            {
                                "t": time.time(),
                                "mem_used_mib": float(parts[0]),
                                "mem_total_mib": float(parts[1]),
                                "gpu_util_pct": float(parts[2]),
                                "mem_util_pct": float(parts[3]),
                            }
                        )
                    except ValueError:
                        pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if not self.samples:
            return {"count": 0}
        mems = [s["mem_used_mib"] for s in self.samples]
        utils = [s["gpu_util_pct"] for s in self.samples]
        return {
            "count": len(self.samples),
            "mem_total_mib": self.samples[-1]["mem_total_mib"],
            "mem_used_min_mib": min(mems),
            "mem_used_median_mib": statistics.median(mems),
            "mem_used_peak_mib": max(mems),
            "gpu_util_median_pct": statistics.median(utils),
            "gpu_util_max_pct": max(utils),
        }


def http_get_json(url: str, timeout: int = 10) -> tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except Exception as e:
        return 0, str(e)


def chat_stream_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    chunks = 0
    non_empty_chunks = 0
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]

            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0.get("finish_reason")
                delta = c0.get("delta") or {}
                content = delta.get("content")
                rc = delta.get("reasoning_content")
                if content:
                    if t_first is None:
                        t_first = now
                    t_last = now
                    non_empty_chunks += 1
                    text_parts.append(content)
                elif rc:
                    if t_first is None:
                        t_first = now
                    t_last = now
                    non_empty_chunks += 1
                    reasoning_parts.append(rc)
                chunks += 1

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end

    text = "".join(text_parts)
    reasoning_text = "".join(reasoning_parts)
    completion_tokens = (
        int(usage["completion_tokens"])
        if usage and isinstance(usage.get("completion_tokens"), (int, float))
        else non_empty_chunks
    )
    prompt_tokens = (
        int(usage["prompt_tokens"])
        if usage and isinstance(usage.get("prompt_tokens"), (int, float))
        else None
    )

    ttft_s = max(t_first - t_start, 1e-6)
    total_s = max(t_end - t_start, 1e-6)
    decode_span_s = max(t_last - t_first, 0.0)
    gen_tokens_after_first = max(completion_tokens - 1, 0)

    itl_ms = (decode_span_s * 1000.0 / gen_tokens_after_first) if gen_tokens_after_first > 0 else 0.0
    decode_tok_s = (
        (gen_tokens_after_first / decode_span_s)
        if gen_tokens_after_first > 0 and decode_span_s > 1e-6
        else (completion_tokens / total_s)
    )
    e2e_tok_s = completion_tokens / total_s
    prefill_tok_s = (prompt_tokens / ttft_s) if prompt_tokens else None

    return {
        "ttft_ms": ttft_s * 1000.0,
        "total_ms": total_s * 1000.0,
        "decode_span_ms": decode_span_s * 1000.0,
        "itl_ms": itl_ms,
        "decode_tok_s": decode_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "non_empty_chunks": non_empty_chunks,
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": timings,
        "text_preview": (text or reasoning_text)[:240],
        "text_full": text,
        "reasoning_preview": reasoning_text[:160],
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def med(key: str) -> float | None:
        vals = [r[key] for r in runs if r.get(key) is not None]
        return float(statistics.median(vals)) if vals else None

    server_decode = []
    server_prompt = []
    for r in runs:
        t = r.get("timings")
        if isinstance(t, dict):
            if t.get("predicted_per_second") is not None:
                server_decode.append(float(t["predicted_per_second"]))
            if t.get("prompt_per_second") is not None:
                server_prompt.append(float(t["prompt_per_second"]))

    return {
        "count": len(runs),
        "prompt_tokens_median": med("prompt_tokens"),
        "completion_tokens_median": med("completion_tokens"),
        "ttft_ms_median": med("ttft_ms"),
        "itl_ms_median": med("itl_ms"),
        "decode_tok_s_median": med("decode_tok_s"),
        "e2e_tok_s_median": med("e2e_tok_s"),
        "prefill_tok_s_median": med("prefill_tok_s"),
        "server_timings_decode_tok_s_median": (
            float(statistics.median(server_decode)) if server_decode else None
        ),
        "server_timings_prompt_tok_s_median": (
            float(statistics.median(server_prompt)) if server_prompt else None
        ),
    }


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_concurrent_batch(
    base_url: str,
    model: str,
    concurrency: int,
    prompt_tokens_target: int,
    max_tokens: int,
    batch_idx: int,
) -> dict[str, Any]:
    prompts = [
        make_token_target_prompt(
            prompt_tokens_target, f"conc-c{concurrency}-b{batch_idx}-s{i}-{time.time_ns()}"
        )
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(chat_stream_request, base_url, model, p, max_tokens, 0.0, 600.0)
            for p in prompts
        ]
        for f in futs:
            results.append(f.result())
    t1 = time.perf_counter()
    wall_s = max(t1 - t0, 1e-6)
    total_out = sum(r["completion_tokens"] for r in results)
    total_in = sum(r["prompt_tokens"] or 0 for r in results)
    ttfts = [r["ttft_ms"] for r in results]
    itls = [r["itl_ms"] for r in results]
    per_stream_tok_s = [r["decode_tok_s"] for r in results]
    return {
        "concurrency": concurrency,
        "wall_s": wall_s,
        "total_prompt_tokens": total_in,
        "total_completion_tokens": total_out,
        "agg_output_tok_s": total_out / wall_s,
        "per_stream_decode_tok_s_median": statistics.median(per_stream_tok_s),
        "ttft_ms_p50": percentile(ttfts, 0.50),
        "ttft_ms_p95": percentile(ttfts, 0.95),
        "itl_ms_p50": percentile(itls, 0.50),
        "itl_ms_p95": percentile(itls, 0.95),
        "requests": [
            {k: v for k, v in r.items() if k != "text_full"} for r in results
        ],
    }


REASONING_EFFORT = "none"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--concurrency", default="4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-16k", action="store_true")
    ap.add_argument("--reasoning-effort", default="none", help="reasoning_effort sent per request; pass empty string to omit it (vLLM 0.35 thinking-off: omit effort + chat_template_kwargs enable_thinking=False; 'none'/'off'/'max' are rejected by one of its two validators)")
    args = ap.parse_args()
    global REASONING_EFFORT
    REASONING_EFFORT = args.reasoning_effort

    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]

    st_health, health_body = http_get_json(args.url.rstrip("/") + "/health")
    st_models, models_body = http_get_json(args.url.rstrip("/") + "/v1/models")
    print(f"[{args.tag}] GET /health -> {st_health}, GET /v1/models -> {st_models}", flush=True)

    sys_info = collect_system_info()

    # 1. Sanity Gate
    sanity_results = []
    all_ok = True
    for item in SANITY_CHECKS:
        res = chat_stream_request(args.url, args.model, item["prompt"], max_tokens=64, temperature=0.0)
        combined = (res["text_full"] + " " + res["reasoning_preview"]).lower()
        passed = bool(combined.strip()) and any(tok in combined for tok in item["expect_any"])
        if not passed:
            all_ok = False
        sanity_results.append(
            {
                "name": item["name"],
                "passed": passed,
                "completion_tokens": res["completion_tokens"],
                "text": res["text_full"][:300],
                "reasoning": res["reasoning_preview"][:200],
            }
        )
        print(
            f"[sanity] {item['name']}: passed={passed} out_tok={res['completion_tokens']} "
            f"reply={res['text_full'].strip()[:100]!r}",
            flush=True,
        )

    if not all_ok:
        print("ERROR: Sanity gate failed! Writing diagnostic report and aborting.", file=sys.stderr)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "tag": args.tag,
                    "engine": args.engine,
                    "model": args.model,
                    "system": sys_info,
                    "sanity_passed": False,
                    "sanity": sanity_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return 2

    # 2. Warmup
    print("[warmup] Running 2 warmup requests...", flush=True)
    for i in range(2):
        _ = chat_stream_request(
            args.url,
            args.model,
            f"[warmup-{i}-{time.time_ns()}] List 5 prime numbers and stop.",
            max_tokens=32,
            temperature=0.0,
        )

    gpu_mon = GpuMonitor(interval_s=0.5)
    gpu_mon.start()

    try:
        # 3. Suite A: Single-stream decode (c=1, 128 in -> 128 out)
        print("[suite A] c=1 decode (3 repeats, max_tokens=128)...", flush=True)
        decode_runs = []
        for i in range(3):
            prompt = f"[decode-r{i}-{time.time_ns()}] " + DECODE_PROMPT_BODY
            r = chat_stream_request(args.url, args.model, prompt, max_tokens=128, temperature=0.0)
            r_clean = {k: v for k, v in r.items() if k != "text_full"}
            decode_runs.append(r_clean)
            print(
                f"  repeat {i+1}/3: in={r['prompt_tokens']} out={r['completion_tokens']} "
                f"TTFT={r['ttft_ms']:.1f}ms ITL={r['itl_ms']:.2f}ms decode={r['decode_tok_s']:.2f} tok/s",
                flush=True,
            )

        # 4. Suite B: Prefill scaling (1K, 4K, 16K)
        prefill_suites: dict[str, Any] = {}
        prefill_targets = [("1k", 1024, 3), ("4k", 4096, 3)]
        if not args.skip_16k and args.max_context >= 18000:
            prefill_targets.append(("16k", 16384, 2))
        for label, target_toks, reps in prefill_targets:
            print(f"[suite B] prefill {label} ({reps} repeats, max_tokens=32)...", flush=True)
            runs = []
            for i in range(reps):
                prompt = make_token_target_prompt(target_toks, f"{label}-r{i}-{time.time_ns()}")
                r = chat_stream_request(args.url, args.model, prompt, max_tokens=32, temperature=0.0)
                r_clean = {k: v for k, v in r.items() if k != "text_full"}
                runs.append(r_clean)
                print(
                    f"  {label} repeat {i+1}/{reps}: in={r['prompt_tokens']} out={r['completion_tokens']} "
                    f"TTFT={r['ttft_ms']:.1f}ms prefill={r['prefill_tok_s'] or 0:.1f} tok/s",
                    flush=True,
                )
            prefill_suites[label] = {
                "target_tokens": target_toks,
                "summary": summarize_runs(runs),
                "runs": runs,
            }

        # 5. Suite C: Concurrent serving
        conc_suites: dict[str, Any] = {}
        for c in concurrencies:
            print(f"[suite C] concurrency c={c} (2 repeats, ~512 in, 128 out)...", flush=True)
            batches = []
            for b in range(2):
                res = run_concurrent_batch(args.url, args.model, c, 512, 128, b)
                batches.append(res)
                print(
                    f"  c={c} batch {b+1}/2: agg={res['agg_output_tok_s']:.2f} tok/s "
                    f"per_stream={res['per_stream_decode_tok_s_median']:.2f} tok/s "
                    f"TTFT_p50={res['ttft_ms_p50']:.1f}ms ITL_p50={res['itl_ms_p50']:.2f}ms",
                    flush=True,
                )
            conc_suites[f"c{c}"] = {
                "concurrency": c,
                "agg_output_tok_s_median": statistics.median(b["agg_output_tok_s"] for b in batches),
                "per_stream_decode_tok_s_median": statistics.median(
                    b["per_stream_decode_tok_s_median"] for b in batches
                ),
                "ttft_ms_p50_median": statistics.median(b["ttft_ms_p50"] for b in batches),
                "ttft_ms_p95_max": max(b["ttft_ms_p95"] for b in batches),
                "itl_ms_p50_median": statistics.median(b["itl_ms_p50"] for b in batches),
                "batches": batches,
            }
    finally:
        gpu_stats = gpu_mon.stop()

    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tag": args.tag,
        "engine": args.engine,
        "model": args.model,
        "max_context": args.max_context,
        "health_status": st_health,
        "models_response": models_body,
        "system": sys_info,
        "gpu_monitor": gpu_stats,
        "sanity_passed": True,
        "sanity": sanity_results,
        "decode_c1": {
            "summary": summarize_runs(decode_runs),
            "runs": decode_runs,
        },
        "prefill": prefill_suites,
        "concurrent": conc_suites,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_path}", flush=True)
    print(
        f"Peak VRAM: {gpu_stats.get('mem_used_peak_mib')} / {gpu_stats.get('mem_total_mib')} MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
