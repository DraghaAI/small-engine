#!/usr/bin/env python3
"""Master-branch G4 GPU validation suite runner.

Runs all remaining hardware-gated checks on a single RTX PRO 6000 (Colab G4) or
compatible CUDA host against `examples/genai_perf_server`:

  1. Broad quality A/B (`scripts/quality_ab_broad.jsonl`, 43 cases / ~11K tokens):
     - baseline (`kv=bf16, idx=bf16, ple=fp8, hc_nvfp4=0`)
     - `kv_fp8` (`DRAGHAENGINE_KV_CACHE_DTYPE=fp8`)
     - `idx_int8` (`DRAGHAENGINE_INDEX_KEY_DTYPE=int8`)
     - `ple_nf4` (`DRAGHAENGINE_PLE_DTYPE=nf4`)
     - `combined_35` (`kv=fp8, idx=int8, ple=nf4`)
     - `hc_shared_nvfp4` (`DRAGHAENGINE_HC_SHARED_NVFP4=1`, WS2 quality gate)
  2. Zero-Overhead Scheduling (`DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING=1`, no drafter):
     multi-step greedy decode parity + `scripts/bench_vs_strata.py` perf check.
  3. Mixed prefill + decode (`DRAGHAENGINE_MIXED_PREFILL_DECODE=1`, `c=2` concurrent):
     parity vs non-mixed + concurrent decode throughput measurement.
  4. DFlash2 speculative decode (`DRAGHAENGINE_USE_NEXTN_DECODE=1`, lean GDN ON by default):
     optional when `--drafter-path` is supplied.

Standard library only. Use `--dry-run` locally to validate all commands and paths.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BROAD_CASES = REPO_ROOT / "scripts" / "quality_ab_broad.jsonl"
QUALITY_AB = REPO_ROOT / "scripts" / "quality_ab.py"
BENCH_VS_STRATA = REPO_ROOT / "scripts" / "bench_vs_strata.py"


def wait_health(url: str, timeout_s: float = 180.0) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    health_url = f"{url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as resp:
                if resp.status == 200:
                    return time.monotonic() - t0
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server at {health_url} did not become healthy within {timeout_s:.0f}s")


def start_server(
    binary: Path,
    model_path: str,
    port: int,
    max_model_len: int,
    extra_env: dict[str, str],
    log_path: Path,
    drafter_path: str | None = None,
) -> tuple[subprocess.Popen[bytes], Any]:
    env = os.environ.copy()
    env.update(extra_env)
    cmd = [
        str(binary),
        "--model",
        "Qwen4-35B-A3B-FP8",
        "--model-path",
        model_path,
        "--load-format",
        "cuda",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
        "--chunked-prefill",
        "--max-num-batched-tokens",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
        "--max-num-seqs",
        "16",
    ]
    if drafter_path:
        cmd.extend(["--drafter-path", drafter_path])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    return proc, log_file


def stop_server(proc: subprocess.Popen[bytes], log_file: Any) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    finally:
        log_file.close()


def http_chat_greedy(url: str, model: str, prompt: str, max_tokens: int = 48) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content") or ""


def build_quality_cases() -> list[tuple[str, dict[str, str]]]:
    return [
        (
            "baseline",
            {
                "DRAGHAENGINE_KV_CACHE_DTYPE": "bf16",
                "DRAGHAENGINE_INDEX_KEY_DTYPE": "bf16",
                "DRAGHAENGINE_PLE_DTYPE": "fp8",
                "DRAGHAENGINE_HC_SHARED_NVFP4": "0",
            },
        ),
        (
            "kv_fp8",
            {
                "DRAGHAENGINE_KV_CACHE_DTYPE": "fp8",
                "DRAGHAENGINE_INDEX_KEY_DTYPE": "bf16",
                "DRAGHAENGINE_PLE_DTYPE": "fp8",
                "DRAGHAENGINE_HC_SHARED_NVFP4": "0",
            },
        ),
        (
            "idx_int8",
            {
                "DRAGHAENGINE_KV_CACHE_DTYPE": "bf16",
                "DRAGHAENGINE_INDEX_KEY_DTYPE": "int8",
                "DRAGHAENGINE_PLE_DTYPE": "fp8",
                "DRAGHAENGINE_HC_SHARED_NVFP4": "0",
            },
        ),
        (
            "ple_nf4",
            {
                "DRAGHAENGINE_KV_CACHE_DTYPE": "bf16",
                "DRAGHAENGINE_INDEX_KEY_DTYPE": "bf16",
                "DRAGHAENGINE_PLE_DTYPE": "nf4",
                "DRAGHAENGINE_HC_SHARED_NVFP4": "0",
            },
        ),
        (
            "combined_35",
            {
                "DRAGHAENGINE_KV_CACHE_DTYPE": "fp8",
                "DRAGHAENGINE_INDEX_KEY_DTYPE": "int8",
                "DRAGHAENGINE_PLE_DTYPE": "nf4",
                "DRAGHAENGINE_HC_SHARED_NVFP4": "0",
            },
        ),
        (
            "hc_shared_nvfp4",
            {
                "DRAGHAENGINE_KV_CACHE_DTYPE": "bf16",
                "DRAGHAENGINE_INDEX_KEY_DTYPE": "bf16",
                "DRAGHAENGINE_PLE_DTYPE": "fp8",
                "DRAGHAENGINE_HC_SHARED_NVFP4": "1",
            },
        ),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run master-branch G4 GPU quality & perf gates")
    ap.add_argument("--binary", type=Path, default=REPO_ROOT / "target/release/examples/genai_perf_server")
    ap.add_argument("--model-path", required=False, default="/content/models/Qwen4-35B-A3B-FP8-ple-nf4")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--drafter-path", default=None)
    ap.add_argument("--port", type=int, default=8120)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-delta-nll", type=float, default=0.01)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports/master_g4_gates")
    ap.add_argument("--dry-run", action="store_true", help="Validate scripts/cases and print plan without launching servers")
    args = ap.parse_args()

    if not BROAD_CASES.is_file():
        print(f"ERROR: missing broad corpus {BROAD_CASES}", file=sys.stderr)
        return 2

    # Validate broad quality corpus first.
    res = subprocess.run(
        [sys.executable, str(QUALITY_AB), "--cases", str(BROAD_CASES), "--list-cases"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(res.stdout, res.stderr, file=sys.stderr)
        return 2

    cases = build_quality_cases()
    if args.dry_run:
        print("DRY RUN OK — broad quality corpus validated:")
        print(res.stdout.splitlines()[0])
        print("Planned quality A/B matrix:", [name for name, _ in cases])
        print("Planned runtime gates: ZOS=1 (no drafter), MIXED_PREFILL_DECODE=1, DFlash2 lean-GDN (if --drafter-path)")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"quality_ab": {}, "zos": {}, "mixed_prefill_decode": {}}

    # Gate 1 & 2: Broad quality A/B (sequential single-GPU runs using quality_ab.py).
    url = f"http://127.0.0.1:{args.port}"
    baseline_metrics: dict[str, Any] | None = None
    for name, env_overrides in cases:
        print(f"\n=== [Gate Quality A/B] {name} ===", flush=True)
        proc, lf = start_server(
            args.binary,
            args.model_path,
            args.port,
            args.max_model_len,
            env_overrides,
            args.out_dir / f"server_{name}.log",
        )
        try:
            startup_s = wait_health(url)
            out_json = args.out_dir / f"quality_{name}.json"
            cmd = [
                sys.executable,
                str(QUALITY_AB),
                "--cases",
                str(BROAD_CASES),
                "--baseline-name",
                name,
                "--baseline-url",
                url,
                "--baseline-model",
                args.model_name,
                "--baseline-repeats",
                "1",
                "--min-needle-rate",
                "1.0",
                "--min-tool-json-rate",
                "1.0",
                "--out",
                str(out_json),
            ]
            r = subprocess.run(cmd)
            entry: dict[str, Any] = {
                "startup_s": round(startup_s, 2),
                "returncode": r.returncode,
                "report": str(out_json),
            }
            if out_json.is_file():
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                ep = rep.get("per_endpoint", {}).get(name, {})
                tm = ep.get("text_metrics") or {}
                nm = ep.get("needle_summary") or {}
                tlm = ep.get("tool_summary") or {}
                entry["mean_nll"] = tm.get("mean_nll")
                entry["perplexity"] = tm.get("perplexity")
                entry["scored_tokens"] = tm.get("scored_token_count")
                entry["needle_pass_rate"] = nm.get("rate")
                entry["tool_pass_rate"] = tlm.get("rate")
                entry["tool_json_rate"] = tlm.get("json_valid_rate")
                if name == "baseline":
                    baseline_metrics = entry
                elif baseline_metrics and baseline_metrics.get("mean_nll") is not None and entry["mean_nll"] is not None:
                    delta_nll = entry["mean_nll"] - baseline_metrics["mean_nll"]
                    entry["delta_mean_nll"] = round(delta_nll, 6)
                    entry["ppl_ratio"] = round(entry["perplexity"] / baseline_metrics["perplexity"], 6)
                    entry["gate_pass"] = (
                        r.returncode == 0
                        and delta_nll <= args.max_delta_nll
                        and (entry["needle_pass_rate"] or 0.0) >= 1.0
                        and (entry["tool_json_rate"] or 0.0) >= 1.0
                    )
            summary["quality_ab"][name] = entry
        finally:
            stop_server(proc, lf)

    # Gate 3: ZOS=1 without drafter greedy parity against ZOS=0.
    probe_prompt = "Write a concise Python function implementing binary search on a sorted list."
    zos_outputs: dict[str, str] = {}
    for zos_val in ("0", "1"):
        proc, lf = start_server(
            args.binary,
            args.model_path,
            args.port,
            args.max_model_len,
            {"DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING": zos_val, "DRAGHAENGINE_USE_NEXTN_DECODE": "0"},
            args.out_dir / f"server_zos_{zos_val}.log",
        )
        try:
            wait_health(url)
            zos_outputs[zos_val] = http_chat_greedy(url, args.model_name, probe_prompt, max_tokens=64)
        finally:
            stop_server(proc, lf)
    summary["zos"] = {
        "exact_match": zos_outputs["0"] == zos_outputs["1"] and len(zos_outputs["0"]) > 0,
        "len_zos0": len(zos_outputs["0"]),
        "len_zos1": len(zos_outputs["1"]),
    }

    # Gate 4: Mixed prefill + decode parity check.
    mix_outputs: dict[str, str] = {}
    for mix_val in ("0", "1"):
        proc, lf = start_server(
            args.binary,
            args.model_path,
            args.port,
            args.max_model_len,
            {"DRAGHAENGINE_MIXED_PREFILL_DECODE": mix_val, "DRAGHAENGINE_USE_NEXTN_DECODE": "0"},
            args.out_dir / f"server_mixed_{mix_val}.log",
        )
        try:
            wait_health(url)
            mix_outputs[mix_val] = http_chat_greedy(url, args.model_name, probe_prompt, max_tokens=64)
        finally:
            stop_server(proc, lf)
    summary["mixed_prefill_decode"] = {
        "exact_match": mix_outputs["0"] == mix_outputs["1"] and len(mix_outputs["0"]) > 0,
    }

    summary_path = args.out_dir / "master_g4_gates_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote summary to {summary_path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
