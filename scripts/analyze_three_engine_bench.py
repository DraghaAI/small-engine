#!/usr/bin/env python3
"""Analyze and cross-check all 3-engine real-world agentic benchmark artifacts."""
from __future__ import annotations

import json
import math
import pathlib
import re
from collections import Counter


ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "reports" / "real_world_agentic" / "three_engine_bench"
SESSION_SUMMARY = ROOT / "reports" / "real_world_agentic" / "session_20261210_dragha_engine_g4_1m" / "summary.json"
OUT_JSON = BENCH_DIR / "three_engine_analysis.json"


def pct(vals: list[float], p: float) -> float | None:
    s = sorted(float(v) for v in vals if v is not None)
    if not s:
        return None
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def sblock(vals: list[float]) -> dict | None:
    s = sorted(float(v) for v in vals if v is not None)
    if not s:
        return None
    return {
        "count": len(s),
        "min": round(s[0], 2),
        "p10": round(pct(s, 0.10), 2),
        "p50": round(pct(s, 0.50), 2),
        "p90": round(pct(s, 0.90), 2),
        "p95": round(pct(s, 0.95), 2),
        "max": round(s[-1], 2),
        "mean": round(sum(s) / len(s), 2),
    }


def analyze_rows(rows: list[dict], wall_override: float | None = None, vram_override: float | None = None, sys_info: dict | None = None) -> dict:
    ok = [r for r in rows if r.get("ok")]
    pt = sum(r["prompt_tokens"] for r in ok)
    ct = sum(r["cached_tokens"] for r in ok)
    new_pt = sum(r["new_prompt_tokens"] for r in ok)
    comp = sum(r["completion_tokens"] for r in ok)
    reas = sum((r.get("reasoning_tokens") or 0) for r in ok)
    reas_chars = sum((r.get("reasoning_chars") or 0) for r in ok)
    cont_chars = sum((r.get("content_chars") or 0) for r in ok)

    if wall_override is not None:
        wall_s = wall_override
    elif ok:
        starts = [r["req_wall_start_s"] for r in ok if "req_wall_start_s" in r]
        ends = [r["req_wall_end_s"] for r in ok if "req_wall_end_s" in r]
        wall_s = (max(ends) - min(starts)) if (starts and ends) else sum(r["duration_ms"] for r in ok) / 1000.0
    else:
        wall_s = 0.0

    cold = [r for r in ok if r["step"] == 1]
    warm = [r for r in ok if r["step"] > 1]

    # Raw decode vs unbuffered decode (excludes SSE tool-call-buffered bursts where sse_chunks <= 5 and decode_ms < 50ms)
    raw_dec = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s") is not None]
    unbuf_rows = [
        r for r in ok
        if r.get("decode_tok_s") is not None and not (r.get("sse_chunks", 999) <= 5 and r.get("decode_ms", 999) < 50.0)
    ]
    unbuf_dec = [r["decode_tok_s"] for r in unbuf_rows]
    unbuf_itl = [r["itl_ms"] for r in unbuf_rows if r.get("itl_ms") is not None]
    buffered_count = len(raw_dec) - len(unbuf_dec)

    tc_emitted = [r for r in ok if r.get("tool_calls_count", 0) > 0]
    tc_valid = [r for r in tc_emitted if r.get("tool_args_valid_json") is True]
    tc_orig = [r for r in ok if r.get("orig_tool_call_names")]
    tc_exact = [r for r in tc_orig if r.get("tool_name_exact_match")]
    tc_overlap = [r for r in tc_orig if r.get("tool_name_any_overlap")]
    fin_counts = dict(Counter(r.get("finish_reason") for r in ok))
    think_leaks = sum(1 for r in ok if r.get("leaked_think_tag"))

    cold_ttft = sblock([r["ttft_ms"] for r in cold])
    warm_ttft = sblock([r["ttft_ms"] for r in warm])
    speedup = round(cold_ttft["p50"] / warm_ttft["p50"], 2) if (cold_ttft and warm_ttft and warm_ttft["p50"]) else None

    return {
        "total_requests": len(rows),
        "ok_requests": len(ok),
        "wall_clock_s": round(wall_s, 2),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "new_prompt_tokens": new_pt,
        "cache_hit_pct": round((ct / pt) * 100.0, 2) if pt else 0.0,
        "completion_tokens": comp,
        "reasoning_tokens": reas,
        "reasoning_chars": reas_chars,
        "content_chars": cont_chars,
        "agg_output_tok_s": round(comp / wall_s, 2) if wall_s > 0 else None,
        "ttft_ms_all": sblock([r["ttft_ms"] for r in ok]),
        "ttft_ms_cold": cold_ttft,
        "ttft_ms_warm": warm_ttft,
        "cold_to_warm_speedup": speedup,
        "duration_ms": sblock([r["duration_ms"] for r in ok]),
        "decode_tok_s_raw": sblock(raw_dec),
        "decode_tok_s_unbuffered": sblock(unbuf_dec),
        "itl_ms_unbuffered": sblock(unbuf_itl),
        "buffered_sse_bursts": buffered_count,
        "cold_prefill_tok_s": sblock([r["eff_prefill_tok_s"] for r in cold if r.get("eff_prefill_tok_s") is not None]),
        "tool_call_emission_pct": round((len(tc_emitted) / len(ok)) * 100.0, 1) if ok else 0.0,
        "tool_args_valid_pct": round((len(tc_valid) / len(tc_emitted)) * 100.0, 1) if tc_emitted else None,
        "tool_exact_match": f"{len(tc_exact)}/{len(tc_orig)}" if tc_orig else "-",
        "tool_overlap_match": f"{len(tc_overlap)}/{len(tc_orig)}" if tc_orig else "-",
        "tool_exact_pct": round((len(tc_exact) / len(tc_orig)) * 100.0, 1) if tc_orig else None,
        "tool_overlap_pct": round((len(tc_overlap) / len(tc_orig)) * 100.0, 1) if tc_orig else None,
        "finish_reasons": fin_counts,
        "think_leaks": think_leaks,
        "vram_peak_mib": vram_override if vram_override is not None else (sys_info or {}).get("vram_peak_mib"),
        "system": sys_info,
    }


def parse_run_log_meta(log_path: pathlib.Path) -> dict[str, dict]:
    """Parse DONE summary lines from run_*.log for wall_clock_s and vram_peak."""
    meta = {}
    pat = re.compile(
        r"^--- (\S+) DONE in ([0-9.]+)s .*?vram_peak=([0-9.]+) MiB ---$"
    )
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            meta[m.group(1)] = {"wall_clock_s": float(m.group(2)), "vram_peak_mib": float(m.group(3))}
    return meta


def parse_basalt_dflash2_log(log_path: pathlib.Path) -> dict:
    accs, dls = [], []
    wrap_ups = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if "thinking budget reached" in line:
            wrap_ups += 1
        m_acc = re.search(r"acc=(\d+)%\s+dl=([0-9.]+)", line)
        if m_acc:
            accs.append(float(m_acc.group(1)))
            dls.append(float(m_acc.group(2)))
    return {
        "done_lines": len(accs),
        "acc_pct": sblock(accs),
        "draft_len_dl": sblock(dls),
        "thinking_budget_wrap_ups": wrap_ups,
    }


def parse_basalt_nospec_log(log_path: pathlib.Path) -> dict:
    wrap_ups = sum(1 for l in log_path.read_text(encoding="utf-8").splitlines() if "thinking budget reached" in l)
    return {"thinking_budget_wrap_ups": wrap_ups}


def main() -> None:
    analysis: dict = {"runs": {}}

    # 1. dragha_engine_nvfp4 (reconstructed from w123 jsonl + w4 json + log meta)
    qi_log_meta = parse_run_log_meta(BENCH_DIR / "run_dragha_engine_nvfp4.log")
    qi_w123_rows = [
        json.loads(l) for l in (BENCH_DIR / "res_dragha_engine_nvfp4_w123.requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    qi_w4_rep = json.loads((BENCH_DIR / "res_dragha_engine_nvfp4_w4.json").read_text(encoding="utf-8"))
    qi_rows = qi_w123_rows + qi_w4_rep["requests"]
    qi_wls = {}
    for wl in ["W1_multiturn_18k_52k", "W2_deepctx_108k_121k", "W3a_real_burst_c2", "W3b_burst_c4", "W4_ultralong_420k_425k"]:
        sub = [r for r in qi_rows if r["workload"] == wl]
        if wl == "W4_ultralong_420k_425k":
            s_info = qi_w4_rep["workload_summaries"][wl]["system"]
            w_s = qi_w4_rep["workload_summaries"][wl]["wall_clock_s"]
            v_p = s_info.get("vram_peak_mib")
        else:
            s_info = None
            w_s = qi_log_meta.get(wl, {}).get("wall_clock_s")
            v_p = qi_log_meta.get(wl, {}).get("vram_peak_mib")
        qi_wls[wl] = analyze_rows(sub, wall_override=w_s, vram_override=v_p, sys_info=s_info)

    analysis["runs"]["dragha_engine_nvfp4"] = {
        "api_compat": qi_w4_rep["api_compat"],
        "workloads": qi_wls,
        "overall": analyze_rows(
            qi_rows,
            wall_override=sum(w["wall_clock_s"] for w in qi_wls.values()),
            vram_override=max(w["vram_peak_mib"] for w in qi_wls.values() if w["vram_peak_mib"]),
        ),
    }

    # 2. Other full/partial JSON reports
    report_files = {
        "dragha_engine_fp8_w1": "res_dragha_engine_fp8_w1.json",
        "basalt_nospec": "res_basalt_nospec.json",
        "basalt_dflash2": "res_basalt_dflash2.json",
        "strata_256k_nospec": "res_strata_256k_nospec.json",
        "strata_512k_w4": "res_strata_512k_w4.json",
        "strata_128k_mtp_w1": "res_strata_128k_mtp_w1.json",
        "vllm_nospec": "res_vllm.json",
    }
    for key, fname in report_files.items():
        report_path = BENCH_DIR / fname
        if not report_path.exists():
            continue
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        wls = {}
        for wl, ws in rep["workload_summaries"].items():
            sub = [r for r in rep["requests"] if r["workload"] == wl]
            wls[wl] = analyze_rows(
                sub,
                wall_override=ws["wall_clock_s"],
                vram_override=(ws.get("system") or {}).get("vram_peak_mib"),
                sys_info=ws.get("system"),
            )
        analysis["runs"][key] = {
            "api_compat": rep["api_compat"],
            "workloads": wls,
            "overall": analyze_rows(
                rep["requests"],
                wall_override=sum(w["wall_clock_s"] for w in wls.values()),
                vram_override=max((w["vram_peak_mib"] or 0) for w in wls.values()) if wls else None,
            ),
        }

    analysis["basalt_nospec_server_stats"] = parse_basalt_nospec_log(BENCH_DIR / "basalt_nospec_server.log")
    analysis["basalt_dflash2_server_stats"] = parse_basalt_dflash2_log(BENCH_DIR / "basalt_dflash2_server.log")

    if SESSION_SUMMARY.exists():
        analysis["live_session_summary"] = json.loads(SESSION_SUMMARY.read_text(encoding="utf-8"))

    OUT_JSON.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    four_engine_json = BENCH_DIR / "four_engine_analysis.json"
    four_engine_json.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {four_engine_json}")

    # Pretty print key comparison table
    for wl in ["W1_multiturn_18k_52k", "W2_deepctx_108k_121k", "W3a_real_burst_c2", "W3b_burst_c4", "W4_ultralong_420k_425k"]:
        print(f"\n=== {wl} ===")
        for eng_key in ["dragha_engine_nvfp4", "dragha_engine_fp8_w1", "basalt_nospec", "basalt_dflash2", "strata_256k_nospec", "strata_512k_w4", "strata_128k_mtp_w1", "vllm_nospec"]:
            w = analysis["runs"].get(eng_key, {}).get("workloads", {}).get(wl)
            if not w:
                continue
            dec_unbuf = (w["decode_tok_s_unbuffered"] or {}).get("p50")
            dec_raw = (w["decode_tok_s_raw"] or {}).get("p50")
            ttft_c = (w["ttft_ms_cold"] or {}).get("p50")
            ttft_w = (w["ttft_ms_warm"] or {}).get("p50")
            print(
                f"  {eng_key:20s} | ok={w['ok_requests']:2d}/{w['total_requests']:2d} | wall={w['wall_clock_s']:6.1f}s "
                f"| agg={str(w['agg_output_tok_s']):>6s} t/s | dec_unbuf={str(dec_unbuf):>6s} (raw={str(dec_raw):>6s}) "
                f"| cold_ttft={str(ttft_c):>7s}ms warm_ttft={str(ttft_w):>7s}ms | hit={w['cache_hit_pct']:5.1f}% "
                f"| tc_emit={w['tool_call_emission_pct']:5.1f}% tc_valid={str(w['tool_args_valid_pct']):>5s}% "
                f"exact={w['tool_exact_match']:>5s} ovlp={w['tool_overlap_match']:>5s} | vram={w['vram_peak_mib']}"
            )
    print("\nBasalt DFlash2 server stats:", json.dumps(analysis["basalt_dflash2_server_stats"], indent=2))
    print("Basalt nospec server stats:", json.dumps(analysis["basalt_nospec_server_stats"], indent=2))


if __name__ == "__main__":
    main()
