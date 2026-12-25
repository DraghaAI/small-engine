import argparse
import datetime as dt
import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.request


CONTEXT_BUCKETS = [
    ("<4K", 0, 4096),
    ("4K-16K", 4096, 16384),
    ("16K-32K", 16384, 32768),
    ("32K-64K", 32768, 65536),
    ("64K-128K", 65536, 131072),
    ("128K-256K", 131072, 262144),
    ("256K+", 262144, float("inf")),
]

CACHE_REGIMES = [
    "cold (<10%)",
    "warm (10-80%)",
    "hot (>=80%)",
]


def utc_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def context_bucket(prompt_tokens: int) -> str:
    for label, lo, hi in CONTEXT_BUCKETS:
        if lo <= prompt_tokens < hi:
            return label
    return "256K+"


def cache_regime(hit_ratio: float) -> str:
    if hit_ratio < 0.10:
        return "cold (<10%)"
    if hit_ratio < 0.80:
        return "warm (10-80%)"
    return "hot (>=80%)"


def percentile(vals, p: float):
    s = sorted(float(v) for v in vals if v is not None)
    if not s:
        return None
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def stats_block(vals):
    s = sorted(float(v) for v in vals if v is not None)
    if not s:
        return None
    return {
        "count": len(s),
        "min": round(s[0], 3),
        "p50": round(percentile(s, 0.50), 3),
        "p90": round(percentile(s, 0.90), 3),
        "p95": round(percentile(s, 0.95), 3),
        "max": round(s[-1], 3),
        "mean": round(sum(s) / len(s), 3),
    }


def fmt(val, dec=1, suffix=""):
    if val is None:
        return "-"
    if dec == 0:
        return f"{int(round(val)):,}{suffix}"
    return f"{val:,.{dec}f}{suffix}"


def send_and_measure(base_url: str, path: str, body_obj: dict, timeout: float, user_agent: str):
    url = base_url.rstrip("/") + path
    payload = json.dumps(body_obj).encode("utf-8")
    stream = bool(body_obj.get("stream"))
    headers = {
        "Content-Type": "application/json",
        "User-Agent": user_agent,
    }
    if stream:
        headers["Accept"] = "text/event-stream"

    t0 = time.perf_counter()
    first_token_t = None
    http_status = None
    err_msg = None

    content_parts = []
    reasoning_parts = []
    tool_calls_by_idx = {}
    finish_reason = None
    usage = None

    try:
        req = urllib.request.Request(url, data=payload, method="POST", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http_status = resp.status
            if not stream:
                raw = resp.read().decode("utf-8", errors="replace")
                t_end = time.perf_counter()
                obj = json.loads(raw)
                choice = (obj.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                finish_reason = choice.get("finish_reason")
                usage = obj.get("usage")
                tool_calls = msg.get("tool_calls") or []
                content = msg.get("content") if msg.get("content") is not None else choice.get("text")
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                duration_ms = (t_end - t0) * 1000.0
                ttft_ms = duration_ms
            else:
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    now = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("usage") is not None:
                        usage = obj["usage"]
                    for ch in obj.get("choices") or []:
                        if ch.get("finish_reason") is not None:
                            finish_reason = ch["finish_reason"]
                        if ch.get("text"):
                            content_parts.append(ch["text"])
                        delta = ch.get("delta") or {}
                        if delta.get("reasoning_content"):
                            reasoning_parts.append(delta["reasoning_content"])
                        elif delta.get("reasoning"):
                            reasoning_parts.append(delta["reasoning"])
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", 0)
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
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]
                t_end = time.perf_counter()
                duration_ms = (t_end - t0) * 1000.0
                ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else duration_ms
                tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
                content = "".join(content_parts)
                reasoning = "".join(reasoning_parts)
    except urllib.error.HTTPError as exc:
        t_end = time.perf_counter()
        duration_ms = (t_end - t0) * 1000.0
        ttft_ms = duration_ms
        http_status = exc.code
        err_msg = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:500]}"
        tool_calls = []
        content = None
        reasoning = ""
    except Exception as exc:
        t_end = time.perf_counter()
        duration_ms = (t_end - t0) * 1000.0
        ttft_ms = duration_ms
        http_status = 0
        err_msg = repr(exc)
        tool_calls = []
        content = None
        reasoning = ""

    usage = usage or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    new_prompt_tokens = max(0, prompt_tokens - cached_tokens)
    hit_ratio = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
    decode_ms = max(0.0, duration_ms - ttft_ms)
    decode_tok_s = (
        (completion_tokens - 1) / (decode_ms / 1000.0)
        if completion_tokens > 1 and decode_ms > 0.0
        else None
    )
    prefill_new_tok_s = (
        new_prompt_tokens / (ttft_ms / 1000.0)
        if ttft_ms > 0.0 and new_prompt_tokens > 0
        else None
    )

    return {
        "http_status": http_status,
        "ok": err_msg is None and http_status == 200,
        "error": err_msg,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "new_prompt_tokens": new_prompt_tokens,
        "cache_hit_ratio": round(hit_ratio, 6),
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "ttft_ms": round(ttft_ms, 3),
        "duration_ms": round(duration_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "decode_tok_s": round(decode_tok_s, 3) if decode_tok_s is not None else None,
        "prefill_new_tok_s": round(prefill_new_tok_s, 3) if prefill_new_tok_s is not None else None,
        "finish_reason": finish_reason,
        "tool_calls_count": len(tool_calls),
        "tool_call_names": [tc.get("function", {}).get("name") for tc in tool_calls],
        "context_bucket": context_bucket(prompt_tokens),
        "cache_regime": cache_regime(hit_ratio),
        "content_len": len(content or ""),
        "reasoning_len": len(reasoning or ""),
    }


def build_summary(records):
    ok_recs = [r for r in records if r["ok"]]
    pt = sum(r["prompt_tokens"] for r in ok_recs)
    ct = sum(r["cached_tokens"] for r in ok_recs)
    comp = sum(r["completion_tokens"] for r in ok_recs)
    reas = sum(r["reasoning_tokens"] for r in ok_recs)
    dur_s = sum(r["duration_ms"] for r in ok_recs) / 1000.0

    by_bucket = {}
    for label, _, _ in CONTEXT_BUCKETS:
        sub = [r for r in ok_recs if r["context_bucket"] == label]
        if not sub:
            continue
        bpt = sum(x["prompt_tokens"] for x in sub)
        bct = sum(x["cached_tokens"] for x in sub)
        by_bucket[label] = {
            "count": len(sub),
            "avg_prompt": round(bpt / len(sub), 1),
            "cache_hit_pct": round((bct / bpt) * 100.0, 2) if bpt > 0 else 0.0,
            "ttft_ms": stats_block([x["ttft_ms"] for x in sub]),
            "duration_ms": stats_block([x["duration_ms"] for x in sub]),
            "decode_tok_s": stats_block([x["decode_tok_s"] for x in sub if x["decode_tok_s"] is not None]),
        }

    by_cache = {}
    for reg in CACHE_REGIMES:
        sub = [r for r in ok_recs if r["cache_regime"] == reg]
        if not sub:
            continue
        bpt = sum(x["prompt_tokens"] for x in sub)
        bct = sum(x["cached_tokens"] for x in sub)
        by_cache[reg] = {
            "count": len(sub),
            "avg_prompt": round(bpt / len(sub), 1),
            "cache_hit_pct": round((bct / bpt) * 100.0, 2) if bpt > 0 else 0.0,
            "ttft_ms": stats_block([x["ttft_ms"] for x in sub]),
            "decode_tok_s": stats_block([x["decode_tok_s"] for x in sub if x["decode_tok_s"] is not None]),
            "prefill_new_tok_s": stats_block([x["prefill_new_tok_s"] for x in sub if x["prefill_new_tok_s"] is not None]),
        }

    tool_matches = [r["tool_match"] for r in ok_recs if r.get("expected_tool_calls") is not None]
    return {
        "total_requests": len(records),
        "ok_requests": len(ok_recs),
        "failed_requests": len(records) - len(ok_recs),
        "tool_match_count": sum(1 for m in tool_matches if m),
        "tool_match_total": len(tool_matches),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "cache_hit_pct": round((ct / pt) * 100.0, 2) if pt > 0 else 0.0,
        "completion_tokens": comp,
        "reasoning_tokens": reas,
        "sum_duration_s": round(dur_s, 3),
        "agg_completion_tok_s": round(comp / dur_s, 2) if dur_s > 0 else None,
        "ttft_ms": stats_block([r["ttft_ms"] for r in ok_recs]),
        "duration_ms": stats_block([r["duration_ms"] for r in ok_recs]),
        "decode_tok_s": stats_block([r["decode_tok_s"] for r in ok_recs if r["decode_tok_s"] is not None]),
        "prefill_new_tok_s": stats_block([r["prefill_new_tok_s"] for r in ok_recs if r["prefill_new_tok_s"] is not None]),
        "by_context_bucket": by_bucket,
        "by_cache_regime": by_cache,
    }


def run_replay(args):
    trace_path = pathlib.Path(args.trace)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.parent / f"{args.engine}_replay_requests.jsonl"

    raw_records = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        body = obj.get("request_body")
        if not isinstance(body, dict):
            continue
        if args.max_prompt_chars and len(json.dumps(body)) > args.max_prompt_chars:
            continue
        raw_records.append(obj)
        if args.limit and len(raw_records) >= args.limit:
            break

    if not raw_records:
        raise RuntimeError(f"No replayable JSON requests found in {trace_path}")

    results = []
    prev_epoch = None
    with jsonl_path.open("w", encoding="utf-8") as jf:
        for i, rec in enumerate(raw_records, 1):
            if args.mode == "paced" and prev_epoch is not None and isinstance(rec.get("epoch_s"), (int, float)):
                gap = max(0.0, float(rec["epoch_s"]) - prev_epoch)
                if args.speedup > 0:
                    time.sleep(min(gap / args.speedup, 30.0))
            if isinstance(rec.get("epoch_s"), (int, float)):
                prev_epoch = float(rec["epoch_s"])

            body = dict(rec["request_body"])
            if args.model_override:
                body["model"] = args.model_override

            path = rec.get("path") or "/v1/chat/completions"
            meas = send_and_measure(args.url, path, body, args.timeout, args.user_agent)

            orig_resp = rec.get("response") or {}
            orig_tc_names = [
                tc.get("function", {}).get("name")
                for tc in (orig_resp.get("tool_calls") or [])
            ]
            expected_tc = orig_tc_names if orig_tc_names else None
            tool_match = (meas["tool_call_names"] == orig_tc_names) if expected_tc is not None else None

            row = {
                "seq": rec.get("seq", i),
                "path": path,
                "expected_finish_reason": orig_resp.get("finish_reason"),
                "expected_tool_calls": expected_tc,
                "tool_match": tool_match,
                **meas,
            }
            results.append(row)
            jf.write(json.dumps(row) + "\n")
            jf.flush()
            print(
                f"[{args.engine}] [{i}/{len(raw_records)}] status={row['http_status']} "
                f"prompt={row['prompt_tokens']} cached={row['cached_tokens']} compl={row['completion_tokens']} "
                f"ttft={row['ttft_ms']:.1f}ms dur={row['duration_ms']:.1f}ms dec={fmt(row['decode_tok_s'])} tok/s "
                f"finish={row['finish_reason']}",
                flush=True,
            )

    summary = build_summary(results)
    report = {
        "engine": args.engine,
        "url": args.url,
        "trace": str(trace_path),
        "generated_at_utc": utc_iso(),
        "mode": args.mode,
        "summary": summary,
        "requests": results,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved replay report to {out_path} and {jsonl_path}")


def run_compare(args):
    reports = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in args.compare]
    lines = [
        "# Real-World Agentic Replay Comparison",
        "",
        f"- **Generated (UTC):** `{utc_iso()}`",
        "",
        "## Overall Summary",
        "",
        "| Engine | OK / Total | Tool Match | Prompt Tok | Cached (Hit %) | Compl Tok | TTFT p50 / p95 (ms) | Duration p50 / p95 (ms) | Decode p50 / Mean (tok/s) | Prefill p50 (tok/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for rep in reports:
        eng = rep.get("engine", "unknown")
        s = rep.get("summary") or {}
        ttft = s.get("ttft_ms") or {}
        dur = s.get("duration_ms") or {}
        dec = s.get("decode_tok_s") or {}
        pf = s.get("prefill_new_tok_s") or {}
        t_match = (
            f"{s.get('tool_match_count', 0)}/{s.get('tool_match_total', 0)}"
            if s.get("tool_match_total", 0) > 0
            else "-"
        )
        lines.append(
            f"| **{eng}** | {s.get('ok_requests', 0)}/{s.get('total_requests', 0)} | {t_match} | "
            f"{fmt(s.get('prompt_tokens'), 0)} | {fmt(s.get('cached_tokens'), 0)} ({fmt(s.get('cache_hit_pct'), 1, '%')}) | "
            f"{fmt(s.get('completion_tokens'), 0)} | {fmt(ttft.get('p50'))} / {fmt(ttft.get('p95'))} | "
            f"{fmt(dur.get('p50'))} / {fmt(dur.get('p95'))} | {fmt(dec.get('p50'))} / {fmt(dec.get('mean'))} | "
            f"{fmt(pf.get('p50'))} |"
        )

    lines.extend([
        "",
        "## Breakdown by Context Length Bucket",
        "",
        "| Bucket | Engine | Reqs | Cache Hit % | TTFT p50 / p95 (ms) | Decode p50 / Mean (tok/s) | Duration p50 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, _, _ in CONTEXT_BUCKETS:
        for rep in reports:
            b = (rep.get("summary") or {}).get("by_context_bucket", {}).get(label)
            if not b:
                continue
            ttft = b.get("ttft_ms") or {}
            dec = b.get("decode_tok_s") or {}
            dur = b.get("duration_ms") or {}
            lines.append(
                f"| {label} | {rep.get('engine')} | {b['count']} | {fmt(b['cache_hit_pct'], 1, '%')} | "
                f"{fmt(ttft.get('p50'))} / {fmt(ttft.get('p95'))} | {fmt(dec.get('p50'))} / {fmt(dec.get('mean'))} | {fmt(dur.get('p50'))} |"
            )

    lines.extend([
        "",
        "## Breakdown by Prefix Cache Regime",
        "",
        "| Cache Regime | Engine | Reqs | Cache Hit % | TTFT p50 / p95 (ms) | Decode p50 / Mean (tok/s) | Prefill p50 (tok/s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for reg in CACHE_REGIMES:
        for rep in reports:
            b = (rep.get("summary") or {}).get("by_cache_regime", {}).get(reg)
            if not b:
                continue
            ttft = b.get("ttft_ms") or {}
            dec = b.get("decode_tok_s") or {}
            pf = b.get("prefill_new_tok_s") or {}
            lines.append(
                f"| {reg} | {rep.get('engine')} | {b['count']} | {fmt(b['cache_hit_pct'], 1, '%')} | "
                f"{fmt(ttft.get('p50'))} / {fmt(ttft.get('p95'))} | {fmt(dec.get('p50'))} / {fmt(dec.get('mean'))} | {fmt(pf.get('p50'))} |"
            )

    md_text = "\n".join(lines) + "\n"
    out_md = pathlib.Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    print(f"Wrote comparison report to {out_md}")


def main():
    parser = argparse.ArgumentParser(description="Replay captured OpenAI agentic traces and compare engines")
    parser.add_argument("--trace", help="Path to captured JSONL trace")
    parser.add_argument("--url", help="Target engine base URL")
    parser.add_argument("--engine", help="Engine label for replay output")
    parser.add_argument("--out", help="Output replay JSON report path")
    parser.add_argument("--model-override", help="Optional model name override in replayed request body")
    parser.add_argument("--mode", choices=["back-to-back", "paced"], default="back-to-back")
    parser.add_argument("--speedup", type=float, default=1.0, help="Speedup divisor for paced mode")
    parser.add_argument("--max-prompt-chars", type=int, default=0, help="Optional filter on JSON request size")
    parser.add_argument("--limit", type=int, default=0, help="Replay at most N requests")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout (seconds)")
    parser.add_argument("--user-agent", default="DraghaEngine-Replay/1.0")
    parser.add_argument("--compare", nargs="+", help="Compare two or more replay JSON files")
    parser.add_argument("--out-md", help="Output Markdown path for --compare")
    args = parser.parse_args()

    if args.compare:
        if not args.out_md:
            parser.error("--compare requires --out-md")
        run_compare(args)
        return

    if not (args.trace and args.url and args.engine and args.out):
        parser.error("Replay mode requires --trace, --url, --engine, and --out")
    run_replay(args)


if __name__ == "__main__":
    main()
