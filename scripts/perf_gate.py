#!/usr/bin/env python3
"""WS6 ablation perf gate: knob-on vs baseline, stdlib only.

For each case in the JSON config: start the server (subprocess, per-case
env), wait for GET /health 200, run scripts/bench_vs_strata.py, stop the
server, extract metrics, and compare against the baseline case
(name == "baseline", else the first case). Prints a PASS/REGRESS/FAIL
table; exits 1 if any case regresses beyond --threshold-pct (default
3.0) on decode tok/s, prefill 4k/16k, or TTFT, or on case errors.
Peak VRAM is reported for every case and gated only outside the perf profile.

Example config (gate.json):
{
  "threshold_pct": 3.0,
  "health_timeout_s": 600, "bench_timeout_s": 1800, "stop_timeout_s": 30,
  "server": {
    "cmd": ["/content/qwen4-engine/target/release/examples/genai_perf_server",
            "--model", "Qwen4-35B-A3B-FP8", "--model-path", "/content/models/Qwen4-35B-A3B-FP8",
            "--load-format", "cuda", "--host", "127.0.0.1", "--port", "{port}",
            "--max-model-len", "32768", "--chunked-prefill",
            "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.94",
            "--max-num-seqs", "16"],
    "env": {}, "port": 8100, "model": "Qwen4-35B-A3B-FP8"
  },
  "bench": {"script": "scripts/bench_vs_strata.py", "max_context": 32768,
            "concurrency": "4", "skip_16k": false},
  "cases": [
    {"name": "baseline", "env": {}},
    {"name": "elastic-kv", "env": {"DRAGHAENGINE_KV_ELASTIC_GROWTH": "1"}},
    {"name": "profile-perf", "env": {"DRAGHAENGINE_PROFILE": "perf"}}
  ]
}
Run from the repo root on the GPU box: python3 scripts/perf_gate.py --config gate.json
Cases run sequentially (one GPU). Prefer the built server binary in "cmd";
a `cargo run` wrapper would orphan the server child on kill.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ORDER = ["decode_tok_s", "prefill_4k_tok_s", "prefill_16k_tok_s", "ttft_ms", "peak_vram_mib"]
HIGHER_IS_BETTER = {"decode_tok_s", "prefill_4k_tok_s", "prefill_16k_tok_s"}
LABELS = {
    "decode_tok_s": "decode",
    "prefill_4k_tok_s": "prefill4k",
    "prefill_16k_tok_s": "prefill16k",
    "ttft_ms": "TTFT",
    "peak_vram_mib": "peakVRAM",
}


def dig(d: Any, *keys: str) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def extract_metrics(report: dict[str, Any]) -> dict[str, Any]:
    summ = dig(report, "decode_c1", "summary") or {}
    pre = report.get("prefill") or {}

    def p(label: str) -> dict[str, Any]:
        return dig(pre, label, "summary") or {}

    return {
        "decode_tok_s": summ.get("decode_tok_s_median"),
        "ttft_ms": summ.get("ttft_ms_median"),
        "prefill_4k_tok_s": p("4k").get("prefill_tok_s_median"),
        "prefill_16k_tok_s": p("16k").get("prefill_tok_s_median"),
        "peak_vram_mib": dig(report, "gpu_monitor", "mem_used_peak_mib"),
    }


def pick_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_get_json(url: str, timeout: float = 5.0) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8", "replace") or "{}")
            return r.status, body if isinstance(body, dict) else {}
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8", "replace") or "{}")
        except Exception:
            body = {}
        return e.code, body if isinstance(body, dict) else {}
    except Exception:
        return 0, {}


def wait_health(base_url: str, proc: subprocess.Popen, timeout_s: float) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, f"server exited rc={proc.returncode} (see server log tail)"
        st, body = http_get_json(base_url + "/health")
        if st == 200 and body.get("engine_ready", True) is not False:
            return True, ""
        time.sleep(2.0)
    return False, f"health timeout after {timeout_s:.0f}s"


def stop_proc(proc: subprocess.Popen, timeout_s: float) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=timeout_s)
        return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def log_tail(path: Path, limit: int = 2000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except Exception:
        return ""


def run_case(case: dict[str, Any], cfg: dict[str, Any], workdir: Path) -> dict[str, Any]:
    name = str(case["name"])
    server_cfg = cfg["server"]
    host = str(server_cfg.get("host") or "127.0.0.1")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = int(server_cfg.get("port") or pick_port())
    base_url = f"http://{host}:{port}"
    cmd = [str(a).replace("{port}", str(port)) for a in server_cfg["cmd"]]
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (server_cfg.get("env") or {}).items()})
    env.update({k: str(v) for k, v in (case.get("env") or {}).items()})

    log_path = workdir / f"server-{name}.log"
    result: dict[str, Any] = {
        "name": name, "env": case.get("env") or {}, "metrics": None,
        "profile": env.get("DRAGHAENGINE_PROFILE", "").strip().lower(),
        "error": None, "sanity_passed": None, "bench_json": None, "bench_rc": None,
    }
    proc: subprocess.Popen | None = None
    logf = open(log_path, "wb")
    try:
        print(f"[gate:{name}] starting server on {base_url} env={case.get('env') or {}}", flush=True)
        proc = subprocess.Popen(
            cmd, env=env,
            cwd=str(server_cfg["cwd"]) if server_cfg.get("cwd") else None,
            stdout=logf, stderr=subprocess.STDOUT,
        )
        ok, msg = wait_health(base_url, proc, float(cfg.get("health_timeout_s", 600)))
        if not ok:
            result["error"] = msg
            return result
        bench_cfg = cfg.get("bench") or {}
        out_json = workdir / f"bench-{name}.json"
        bench_cmd = [
            sys.executable, str(bench_cfg.get("script", "scripts/bench_vs_strata.py")),
            "--url", base_url,
            "--model", str(server_cfg.get("model") or case.get("model") or "qwen4"),
            "--engine", "dragha_engine", "--tag", f"gate-{name}",
            "--max-context", str(bench_cfg.get("max_context", 32768)),
            "--concurrency", str(bench_cfg.get("concurrency", "4")),
            "--out", str(out_json),
        ]
        if bench_cfg.get("skip_16k"):
            bench_cmd.append("--skip-16k")
        p = subprocess.run(bench_cmd, timeout=float(cfg.get("bench_timeout_s", 1800)))
        result["bench_rc"] = p.returncode
        result["bench_json"] = str(out_json)
        if p.returncode != 0 or not out_json.exists():
            result["error"] = f"bench rc={p.returncode}"
            return result
        report = json.loads(out_json.read_text(encoding="utf-8"))
        result["sanity_passed"] = bool(report.get("sanity_passed"))
        result["metrics"] = extract_metrics(report)
        if not result["sanity_passed"]:
            result["error"] = "sanity gate failed (see bench json)"
    except subprocess.TimeoutExpired:
        result["error"] = "bench timeout"
    except FileNotFoundError as e:
        result["error"] = f"launch failed: {e}"
    finally:
        if proc is not None:
            stop_proc(proc, float(cfg.get("stop_timeout_s", 30)))
        logf.close()
        result["server_log_tail"] = log_tail(log_path)
    return result


def pct_delta(base: Any, val: Any) -> float | None:
    if base is None or val is None or base == 0:
        return None
    return (float(val) - float(base)) / float(base) * 100.0


def evaluate(results: list[dict[str, Any]], threshold_pct: float) -> list[dict[str, Any]]:
    base = results[0]
    base_metrics = base.get("metrics") or {}
    rank = {"PASS": 0, "REGRESS": 1, "FAIL": 2}
    for r in results:
        deltas: dict[str, Any] = {}
        verdict = "FAIL" if r.get("error") else "PASS"
        if r is not base:
            metrics = r.get("metrics") or {}
            for k in ORDER:
                d = pct_delta(base_metrics.get(k), metrics.get(k))
                deltas[k] = d
                if k == "peak_vram_mib" and r.get("profile") == "perf":
                    continue
                if base_metrics.get(k) is not None and metrics.get(k) is None:
                    if rank[verdict] < rank["FAIL"]:
                        verdict = "FAIL"
                elif d is not None:
                    regressed = d < -threshold_pct if k in HIGHER_IS_BETTER else d > threshold_pct
                    if regressed and rank[verdict] < rank["REGRESS"]:
                        verdict = "REGRESS"
        r["deltas_pct"] = deltas
        r["verdict"] = verdict
    return results


def fmt_delta(d: float | None) -> str:
    return "n/a" if d is None else f"{d:+.1f}%"


def print_table(results: list[dict[str, Any]]) -> None:
    widths = [max(len(str(r["name"])), 8) for r in results]
    name_w = max(widths + [4])
    hdr = f"{'case':<{name_w}} " + " ".join(f"{LABELS[k]:>11}" for k in ORDER) + "  verdict"
    print("\n" + hdr)
    print("-" * len(hdr))
    for i, r in enumerate(results):
        cells = []
        for k in ORDER:
            cells.append("       —" if i == 0 else f"{fmt_delta(r['deltas_pct'].get(k)):>11}")
        print(f"{str(r['name']):<{name_w}} " + " ".join(cells) + f"  {r['verdict']}"
              + (f"  ({r['error']})" if r.get("error") else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description="WS6 ablation perf gate (baseline vs knob cases)")
    ap.add_argument("--config", required=True, help="JSON config (see module docstring)")
    ap.add_argument("--threshold-pct", type=float, default=None,
                    help="Regression threshold %% (default: config threshold_pct or 3.0)")
    ap.add_argument("--cases", default="", help="Comma-separated case names to run (baseline always runs)")
    ap.add_argument("--out", default="", help="Write gate report JSON here")
    ap.add_argument("--workdir", default="", help="Dir for bench JSON + server logs (default: temp dir)")
    args = ap.parse_args()

    try:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    except Exception as e:
        print(f"ERROR: cannot load config {args.config}: {e}", file=sys.stderr)
        return 2
    cases = cfg.get("cases") or []
    if not (cfg.get("server") or {}).get("cmd") or not cases:
        print("ERROR: config needs server.cmd and at least one case", file=sys.stderr)
        return 2
    threshold = args.threshold_pct if args.threshold_pct is not None else float(cfg.get("threshold_pct", 3.0))

    baseline = next((c for c in cases if c.get("name") == "baseline"), cases[0])
    ordered = [baseline] + [c for c in cases if c is not baseline]
    if args.cases:
        wanted = {x.strip() for x in args.cases.split(",") if x.strip()}
        ordered = [baseline] + [c for c in ordered[1:] if str(c.get("name")) in wanted]

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="perf-gate-"))
    workdir.mkdir(parents=True, exist_ok=True)
    print(f"[gate] workdir={workdir} threshold={threshold}% cases={[c.get('name') for c in ordered]}", flush=True)

    results: list[dict[str, Any]] = []
    try:
        for case in ordered:
            results.append(run_case(case, cfg, workdir))
    except KeyboardInterrupt:
        print("\n[gate] interrupted; current server stopped by run_case cleanup", file=sys.stderr)
        return 130

    evaluate(results, threshold)
    print_table(results)
    passed = all(r["verdict"] == "PASS" for r in results)
    print(f"\n[gate] {'PASS' if passed else 'FAIL/REGRESS'} (threshold {threshold}%, baseline={results[0]['name']}, artifacts in {workdir})")
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"threshold_pct": threshold, "baseline": results[0]["name"], "passed": passed,
             "cases": results}, indent=2), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
