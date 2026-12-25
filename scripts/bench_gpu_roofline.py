#!/usr/bin/env python3
"""Screen one change at a time against DraghaEngine's single-GPU perf profile.

On Linux, wrap the command in the site's GPU lock (e.g. flock). Uses the
existing parity client and the frozen first W4 turn; no prompt data is stored
in the result files. Nsight runs, if any, should use a different output folder.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
from urllib.parse import urlparse


PREFILL_CASES = {
    "baseline": {},
    "moe-bm64": {"DRAGHAENGINE_PREFILL_MOE_TILE": "64"},
    "moe-prefill-bm64": {"DRAGHAENGINE_MOE_FP8_PREFILL_BM64": "1"},
    "qsa-skip": {"DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH": "1e-4"},
    "qsa-qblk4": {"DRAGHAENGINE_QSA_FP4_QBLK": "1"},
    "moe-tile32": {"DRAGHAENGINE_PREFILL_MOE_TILE": "32"},
    "fp4-opt": {"DRAGHAENGINE_QSA_FP4_OPT": "1"},
    "bm64-off": {"DRAGHAENGINE_MOE_FP8_PREFILL_BM64": "0"},
    "scatter-f4": {"DRAGHAENGINE_MOE_SCATTER_F4": "1"},
    "moe-bk128": {"DRAGHAENGINE_MOE_FP8_PREFILL_BK128": "all"},
    "moe-bk128-fc1": {"DRAGHAENGINE_MOE_FP8_PREFILL_BK128": "fc1"},
    "moe-bk128-fc2": {"DRAGHAENGINE_MOE_FP8_PREFILL_BK128": "fc2"},
    "f32x2-packed": {"DRAGHAENGINE_MOE_F32X2_PACKED": "1"},
    "scatter-f4-packed": {
        "DRAGHAENGINE_MOE_SCATTER_F4": "1",
        "DRAGHAENGINE_MOE_F32X2_PACKED": "1",
    },
}
DECODE_CASES = {
    "baseline": {},
    "adaptive-k": {"DRAGHAENGINE_MTP_ADAPTIVE_K": "1"},
}


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def artifact_hashes(args: argparse.Namespace) -> dict[str, str]:
    paths = [
        args.binary,
        *sorted(args.shim_dir.glob("libdragha_engine_*.so")),
        args.model_path / "config.json",
        args.model_path / "model.safetensors.index.json",
        args.model_path / "tokenizer_config.json",
        Path(__file__).resolve(),
        args.repo / "scripts" / "bench_paper_parity.py",
        args.repo / "scripts" / "bench_real_agentic_3engines.py",
    ]
    paths.extend(path for path in (args.suite, args.draft_vocab) if path is not None)
    checksums = {}
    for path in paths:
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    digest.update(chunk)
            checksums[str(path)] = digest.hexdigest()
    return checksums


def read_w4_turn(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["workload"].startswith("W4_") and row["step"] == 1:
                return row
    raise ValueError(f"{path} does not contain the first W4 turn")


@contextmanager
def perf_server(args: argparse.Namespace, overrides: dict, output: Path):
    from perf_gate import pick_port, stop_proc, wait_health

    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if active:
        raise RuntimeError(f"GPU compute processes already running: {active}")
    port = pick_port()
    url = f"http://127.0.0.1:{port}"
    cmd = [
        str(args.binary), "--model", args.model, "--model-path", str(args.model_path),
        "--load-format", "cuda", "--host", "127.0.0.1", "--port", str(port),
        "--chunked-prefill", "--max-num-batched-tokens", str(args.prefill_chunk),
        "--max-model-len", "524288" if args.phase == "prefill" else "40960",
        "--max-num-seqs", "64" if args.guard_decode or args.phase == "decode" else "16",
        "--gpu-memory-utilization", "0.85", "--mtp-spec-steps", "2",
        "--answer-room", "off", "--disable-prefix-cache",
    ]
    config = {"DRAGHAENGINE_PROFILE": "perf", "DRAGHAENGINE_CUDA_SHIM_DIR": str(args.shim_dir), **overrides}
    env = {k: v for k, v in os.environ.items() if not k.startswith("DRAGHAENGINE_")}
    env.update(config)
    write_json(output / "server-config.json", {"command": cmd, "env": config})
    with (output / "server.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            ready, reason = wait_health(url, proc, timeout_s=240)
            if not ready:
                raise RuntimeError(f"server {reason}; see {output / 'server.log'}")
            yield url, proc.pid
        finally:
            stop_proc(proc, 15)


def parity(args, output, url, pid, label, workloads, cells, concurrency, warmup, requests, repeats):
    report = output / f"{label}.json"
    cmd = [
        sys.executable, str(args.repo / "scripts" / "bench_paper_parity.py"),
        "--model", args.model, "--url", url, "--server-pid", str(pid),
        "--engine-label", label, "--workloads", workloads, "--fixed-cells", cells,
        "--concurrency", str(concurrency), "--warmup", str(warmup), "--requests", str(requests),
        "--repeats", str(repeats), "--chat-max-tokens", "512", "--out-json", str(report),
    ]
    with (output / f"{label}.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=420)
    results = json.loads(report.read_text(encoding="utf-8"))["results"]
    expected = set()
    requested = workloads.split(",")
    if "W-fixed" in requested:
        expected.update(("W-fixed", cell) for cell in cells.split(","))
    if "W-chat" in requested:
        expected.add(("W-chat", None))
    actual = {
        (row["workload"], row["cell"] if row["workload"] == "W-fixed" else None)
        for row in results
    }
    if (
        actual != expected or len(results) != len(expected)
        or any(row["concurrency"] != concurrency for row in results)
    ):
        raise RuntimeError(f"unexpected workload cells in {report}")
    for cell in results:
        stats = cell["summary"]
        if stats["err_total"] or stats["ok_total"] != requests * repeats:
            raise RuntimeError(f"incomplete result in {report}: {cell['workload']} {cell['cell']}")
        if cell["workload"] == "W-fixed" and stats["exact_len_matches_total"] != requests * repeats:
            raise RuntimeError(f"incorrect completion length in {report}: {cell['cell']}")
        if len(stats["per_repeat"]) != repeats:
            raise RuntimeError(f"missing repeats in {report}: {cell['workload']} {cell['cell']}")
        for row in stats["per_repeat"]:
            if row["total_cached_tokens"] or min(row["total_prompt_tokens"], row["total_output_tokens"]) <= 0:
                raise RuntimeError(f"unexpected token counts in {report}")
    return results


def prefill_screen(args, output, url, pid, turn):
    from bench_paper_parity import send_streaming_request
    from bench_real_agentic_3engines import normalize_request_body

    medium = parity(args, output, url, pid, "medium", "W-fixed", "8192/1,16384/1", 1, 1, 2, 3)
    w4 = []
    payload = normalize_request_body(turn["request_body"], args.model, "high", 8)
    for _ in range(args.w4_repeats):
        result = send_streaming_request(urlparse(url), turn["path"], payload, timeout_s=120)
        if (
            not result.ok or result.cached_tokens != 0 or result.prompt_tokens != args.w4_tokens
            or result.completion_tokens != 8 or result.ttft_ms <= 0
        ):
            raise RuntimeError(f"W4 workload mismatch: {result}")
        w4.append(asdict(result))
        write_json(output / "w4.json", w4)
    metrics = {"w4_ttft_ms": [r["ttft_ms"] for r in w4]}
    for cell in medium:
        rows = cell["summary"]["per_repeat"]
        metrics[f"prefill_{cell['cell']}_input_tok_s"] = [
            r["total_prompt_tokens"] / r["wall_s"] for r in rows
        ]
    return metrics


def decode_screen(args, output, url, pid):
    metrics = {}
    for c, warmup, requests in [(1, 3, 6), (64, 32, 64)]:
        cells = parity(args, output, url, pid, f"decode-c{c}", "W-fixed,W-chat", "1024/256",
                       c, warmup, requests, args.decode_repeats)
        for cell in cells:
            rows = cell["summary"]["per_repeat"]
            key = f"{cell['workload']}_c{c}"
            metrics[f"{key}_output_tok_s"] = [r["agg_out_tps"] for r in rows]
            metrics[f"{key}_tpot_ms"] = [r["tpot_p50_ms"] for r in rows]
            metrics[f"{key}_ttft_ms"] = [r["ttft_p50_ms"] for r in rows]
    return metrics


def evaluate_prefill_abba(results: list[dict], threshold_pct: float = 3.0) -> dict:
    """Gate a matched baseline/candidate/candidate/baseline prefill run."""
    first, candidate1, candidate2, last = results

    def median_metric(arms: tuple[dict, dict], key: str) -> float:
        return statistics.median(sample for arm in arms for sample in arm["samples"][key])

    keys = first["samples"].keys()
    if "w4_ttft_ms" not in keys or any(arm["samples"].keys() != keys for arm in results):
        raise ValueError("unmatched metric sets in ABBA results")
    deltas = {}
    for key in keys:
        baseline = median_metric((first, last), key)
        candidate = median_metric((candidate1, candidate2), key)
        if not all(math.isfinite(v) and v > 0 for v in (baseline, candidate)):
            raise ValueError(f"invalid samples for {key}")
        deltas[key] = (candidate - baseline) * 100 / baseline
    pairs = [
        (after["medians"]["w4_ttft_ms"] - before["medians"]["w4_ttft_ms"])
        * 100 / before["medians"]["w4_ttft_ms"]
        for before, after in ((first, candidate1), (last, candidate2))
    ]
    regressions = [
        key for key, value in deltas.items()
        if (value if key.endswith("_ms") else -value) > threshold_pct
    ]
    return {
        "threshold_pct": threshold_pct, "delta_pct": deltas,
        "w4_pair_delta_pct": pairs, "regressions": regressions,
        "passed": deltas["w4_ttft_ms"] < -threshold_pct and max(pairs) < 0 and not regressions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--shim-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--phase", choices=("prefill", "decode"), required=True)
    parser.add_argument("--cases", help="Comma-separated case order. Repeat names to bracket a candidate.")
    parser.add_argument("--suite", type=Path, help="Frozen agentic_suite.jsonl.gz fixture, required for prefill")
    parser.add_argument("--w4-tokens", type=int, default=420668, help="Expected uncached W4 prompt tokens")
    parser.add_argument("--w4-repeats", type=int, default=3)
    parser.add_argument("--decode-repeats", type=int, default=3)
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--draft-vocab", type=Path)
    parser.add_argument("--guard-decode", action="store_true", help="Also benchmark decode in each prefill arm")
    parser.add_argument("--gate", action="store_true", help="Apply the performance gate to a prefill ABBA run")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Collect MTP acceptance and phase timings at C=1 instead of comparing throughput")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for path_arg in ("repo", "binary", "model_path", "shim_dir", "out"):
        setattr(args, path_arg, getattr(args, path_arg).resolve())
    if min(args.w4_repeats, args.decode_repeats, args.w4_tokens, args.prefill_chunk) < 1:
        parser.error("repeat counts, W4 token count and prefill chunk must be positive")
    if args.diagnostics and args.phase != "decode":
        parser.error("diagnostics require --phase decode")
    if args.phase == "prefill" and args.suite is None:
        parser.error("prefill requires --suite")
    sys.path.insert(0, str(args.repo / "scripts"))
    cases = dict(PREFILL_CASES if args.phase == "prefill" else DECODE_CASES)
    if args.phase == "decode" and args.draft_vocab is not None:
        if not args.draft_vocab.is_file():
            parser.error(f"draft vocabulary not found: {args.draft_vocab}")
        cases["draft-vocab"] = {"DRAGHAENGINE_DRAFT_VOCAB_PATH": str(args.draft_vocab.resolve())}
    order = [name.strip() for name in args.cases.split(",")] if args.cases else list(cases)
    if set(order) - cases.keys():
        parser.error(f"unknown case; available for {args.phase}: {', '.join(cases)}")
    if args.gate and (
        args.phase != "prefill" or not args.guard_decode or len(order) != 4
        or order[0] != "baseline" or order[3] != "baseline"
        or order[1] != order[2] or order[1] == "baseline"
    ):
        parser.error("--gate requires --phase prefill --guard-decode --cases baseline,X,X,baseline")
    turn = read_w4_turn(args.suite) if args.phase == "prefill" else None
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"RESULTS={args.out}", flush=True)
    write_json(args.out / "sha256.json", artifact_hashes(args))
    with (args.out / "gpu.txt").open("w", encoding="utf-8") as hardware:
        subprocess.run(["nvidia-smi", "-q"], stdout=hardware, check=True, text=True)
    results = []
    for index, name in enumerate(order, 1):
        output = args.out / f"{index:02d}-{name}"
        output.mkdir()
        overrides = dict(cases[name])
        if args.diagnostics:
            overrides.update(DRAGHAENGINE_MTP_LOG_STATS="1", DRAGHAENGINE_MTP_TIMING="1")
        print(f"[{output.name}] {overrides}", flush=True)
        with perf_server(args, overrides, output) as (url, pid):
            metrics = prefill_screen(args, output, url, pid, turn) if turn is not None else {}
            if args.diagnostics:
                # Phase timings include synchronization and are diagnostic only.
                parity(args, output, url, pid, "mtp-diagnostics", "W-chat", "1024/256", 1, 0, 6, 1)
            elif args.phase == "decode" or args.guard_decode:
                metrics.update(decode_screen(args, output, url, pid))
        if args.diagnostics:
            log = (output / "server.log").read_text(encoding="utf-8", errors="replace").splitlines()
            acceptance = [line for line in log if line.startswith("[qwen4-mtp] steps=")]
            timing = [line for line in log if line.startswith("[qwen4-mtp-timing] steps=")]
            if not acceptance or not timing:
                raise RuntimeError(f"missing MTP diagnostics in {output / 'server.log'}")
            results.append({"case": name, "acceptance": acceptance[-1], "timing": timing[-1]})
            write_json(args.out / "summary.json", results)
            print(acceptance[-1], timing[-1], sep="\n", flush=True)
            continue
        medians = {key: statistics.median(samples) for key, samples in metrics.items()}
        results.append({"case": name, "samples": metrics, "medians": medians})
        write_json(args.out / "summary.json", results)
        print(f"[{output.name}] {json.dumps(medians)}", flush=True)
    if args.gate:
        verdict = evaluate_prefill_abba(results)
        write_json(args.out / "perf-gate.json", verdict)
        print(f"[perf gate] {json.dumps(verdict)}", flush=True)
        return 0 if verdict["passed"] else 1
    return 0


def terminate(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
