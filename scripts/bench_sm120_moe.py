#!/usr/bin/env python3
"""SM120 FP8/MXFP8 MoE ABBA benchmark orchestration and reduction helper.

Purpose
-------
Standalone gate helper for evaluating an SM120 FP8/MXFP8 MoE shim/kernel
candidate against a prebuilt baseline. It deliberately reuses the existing
scripts/bench_gpu_roofline.py server harness and metric semantics instead of
reimplementing the server/parity workloads:

  * launches baseline and candidate servers with the exact
    bench_gpu_roofline.perf_server() command line and prefix cache disabled;
  * runs ABBA order: baseline, candidate, candidate, baseline;
  * each arm runs the bench_gpu_roofline prefill screen (medium W-fixed
    8192/16384 prefill cells + W4 repeats) and the C=1/C=64 decode guard
    cells (decode_screen), identical to --gate --guard-decode;
  * validates every W4 response: ok, prompt_tokens == --w4-tokens,
    cached_tokens == 0, completion_tokens == 8, ttft_ms finite and positive;
  * hashes both binaries, both shim dirs, model metadata, suite and harness
    scripts into manifest.json (and verifies they did not change mid-run);
  * evaluates the resulting ABBA results with
    bench_gpu_roofline.evaluate_prefill_abba() at --threshold-pct (default 3):
    pooled candidate W4 TTFT improvement > 3%, both adjacent pairs improving,
    and no guard metric regressing by more than 3%;
  * writes manifest.json, arms.json and verdict.json into --out and exits 0
    only when the gate passes, 1 when it fails.

Assumptions / interface
-----------------------
- Prebuilt baseline and candidate server binaries and CUDA shim directories
  already exist. The candidate shim/binary may be passed with arbitrary
  env switches via repeated --candidate-env KEY=VALUE (baseline via
  --baseline-env). DRAGHAENGINE_CUDA_SHIM_DIR and DRAGHAENGINE_PROFILE cannot be
  overridden: the shim directory is applied from --*-shim-dir.
- --suite is any bench_gpu_roofline-compatible gzip JSONL fixture with a
  W4_* row at step 1 (for example the synthetic fixture from
  scripts/build_synthetic_w4.py, or the frozen captured agentic suite when
  present). Verify the row has a /v1/completions or /v1/chat/completions
  body whose prompt token count matches --w4-tokens on the configured server.
- GPU exclusivity (flock) is the caller's responsibility, as with
  bench_gpu_roofline.py. Run under a GPU lock on the shared VM.
- No GPU is needed for the pure reduction helpers or the
  'reduce' subcommand, which recomputes verdict.json from an existing run's
  arms.json/manifest.json.

Examples
--------
  python scripts/bench_sm120_moe.py run \
    --baseline-binary /path/base/genai_perf_server \
    --baseline-shim-dir /path/base/cuda_shims \
    --candidate-binary /path/cand/genai_perf_server \
    --candidate-shim-dir /path/cand/cuda_shims \
    --model-path /models/Qwen4-35B-A3B-FP8 \
    --suite reports/synthetic_w4/w4_synthetic_420668_suite.jsonl.gz \
    --candidate-env DRAGHAENGINE_MOE_FP8_PREFILL_BM64=1 \
    --out reports/sm120_moe_gate/run1

  python scripts/bench_sm120_moe.py reduce --run-out reports/sm120_moe_gate/run1
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any


DEFAULT_THRESHOLD_PCT = 3.0
DEFAULT_W4_TOKENS = 420668
DEFAULT_W4_REPEATS = 2
DEFAULT_DECODE_REPEATS = 3
DEFAULT_PREFILL_CHUNK = 8192
EXPECTED_W4_COMPLETION_TOKENS = 8
RESERVED_ENV_KEYS = frozenset({"DRAGHAENGINE_CUDA_SHIM_DIR", "DRAGHAENGINE_PROFILE"})
HARNESS_SCRIPTS = (
    "bench_gpu_roofline.py",
    "bench_paper_parity.py",
    "bench_real_agentic_3engines.py",
    "perf_gate.py",
    "build_synthetic_w4.py",
    "bench_sm120_moe.py",
)
MODEL_METADATA_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer_config.json",
    "tiktoken.model",
)


class GateError(RuntimeError):
    """Fatal gate configuration or execution error."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"required file not found: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def shim_dir_record(shim_dir: Path) -> dict[str, Any]:
    resolved = Path(shim_dir).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"shim directory not found: {resolved}")
    libraries = {}
    for candidate in sorted(resolved.iterdir()):
        if candidate.is_file():
            libraries[candidate.name] = file_record(candidate)
    return {
        "path": str(resolved),
        "libraries": libraries,
        "library_count": len(libraries),
    }


def build_manifest(
    *,
    baseline_binary: Path,
    baseline_shim_dir: Path,
    candidate_binary: Path,
    candidate_shim_dir: Path,
    model_path: Path,
    suite: Path,
    repo: Path,
    extra_files: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Hash all benchmark inputs; pure filesystem function, no GPU needed."""
    model_dir = Path(model_path).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_dir}")
    repo_dir = Path(repo).resolve()
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"repo directory not found: {repo_dir}")
    scripts = {}
    for name in HARNESS_SCRIPTS:
        candidate = repo_dir / "scripts" / name
        if candidate.is_file():
            scripts[name] = file_record(candidate)
    model_files = {}
    for name in MODEL_METADATA_FILES:
        candidate = model_dir / name
        if candidate.is_file():
            model_files[name] = file_record(candidate)
    extras = {}
    for label, path in (extra_files or {}).items():
        extras[str(label)] = file_record(Path(path))
    return {
        "schema": 1,
        "generated_at_utc": utc_now(),
        "baseline_binary": file_record(baseline_binary),
        "candidate_binary": file_record(candidate_binary),
        "baseline_shim_dir": shim_dir_record(baseline_shim_dir),
        "candidate_shim_dir": shim_dir_record(candidate_shim_dir),
        "model_path": str(model_dir),
        "model_files": model_files,
        "suite": file_record(suite),
        "scripts": scripts,
        "extra_files": extras,
    }


def artifact_fingerprint(manifest: dict[str, Any]) -> str:
    """Stable fingerprint of artifact hashes, ignoring wall-clock timestamps."""
    stable = {k: v for k, v in manifest.items() if k not in ("generated_at_utc", "artifact_fingerprint")}
    return sha256_json(stable)


def parse_env_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in items or []:
        if not isinstance(raw, str) or "=" not in raw:
            raise ValueError(f"env override must be KEY=VALUE, got {raw!r}")
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key or any(ch.isspace() for ch in key) or "=" in key:
            raise ValueError(f"invalid env key in override {raw!r}")
        if key in RESERVED_ENV_KEYS:
            raise ValueError(
                f"{key} is controlled by --*-shim-dir/profile and cannot be overridden"
            )
        out[key] = value
    return out


def validate_w4_rows(
    rows: Any,
    expected_prompt_tokens: int = DEFAULT_W4_TOKENS,
    expected_completion_tokens: int = EXPECTED_W4_COMPLETION_TOKENS,
    expected_repeats: int | None = None,
) -> dict[str, Any]:
    """Validate W4 response rows for exact lengths and zero prefix-cache hits."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("W4 rows must be a non-empty list")
    if expected_repeats is not None and len(rows) != expected_repeats:
        raise ValueError(
            f"expected {expected_repeats} W4 repeats, found {len(rows)}"
        )
    ttfts: list[float] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"W4 row {index} is not an object")
        if row.get("ok") is not True:
            raise ValueError(
                f"W4 row {index} failed: ok={row.get('ok')!r} error={row.get('error')!r}"
            )
        prompt_tokens = row.get("prompt_tokens")
        if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
            raise ValueError(f"W4 row {index} has invalid prompt_tokens={prompt_tokens!r}")
        if prompt_tokens != expected_prompt_tokens:
            raise ValueError(
                f"W4 row {index} prompt_tokens={prompt_tokens}, expected {expected_prompt_tokens}"
            )
        cached_tokens = row.get("cached_tokens")
        if isinstance(cached_tokens, bool) or not isinstance(cached_tokens, int):
            raise ValueError(f"W4 row {index} has invalid cached_tokens={cached_tokens!r}")
        if cached_tokens != 0:
            raise ValueError(f"W4 row {index} reported cached_tokens={cached_tokens}, expected 0")
        completion_tokens = row.get("completion_tokens")
        if isinstance(completion_tokens, bool) or not isinstance(completion_tokens, int):
            raise ValueError(f"W4 row {index} has invalid completion_tokens={completion_tokens!r}")
        if completion_tokens != expected_completion_tokens:
            raise ValueError(
                f"W4 row {index} completion_tokens={completion_tokens}, "
                f"expected {expected_completion_tokens}"
            )
        ttft = row.get("ttft_ms")
        if isinstance(ttft, bool) or not isinstance(ttft, (int, float)):
            raise ValueError(f"W4 row {index} has invalid ttft_ms={ttft!r}")
        ttft_f = float(ttft)
        if not math.isfinite(ttft_f) or ttft_f <= 0.0:
            raise ValueError(f"W4 row {index} has non-positive/non-finite ttft_ms={ttft!r}")
        ttfts.append(ttft_f)
    return {
        "rows_validated": len(rows),
        "prompt_tokens": expected_prompt_tokens,
        "completion_tokens": expected_completion_tokens,
        "cached_tokens": 0,
        "ttft_ms": ttfts,
        "ttft_ms_median": statistics.median(ttfts),
    }


def validate_arm_samples(
    samples: Any,
    expected_w4_repeats: int | None = None,
) -> None:
    """Validate that a per-arm metric map contains positive finite sample lists."""
    if not isinstance(samples, dict) or not samples:
        raise ValueError("arm samples must be a non-empty object")
    if "w4_ttft_ms" not in samples:
        raise ValueError("arm samples missing w4_ttft_ms")
    for key, values in samples.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"invalid metric name {key!r}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"metric {key} has no samples")
        if key == "w4_ttft_ms" and expected_w4_repeats is not None and len(values) != expected_w4_repeats:
            raise ValueError(
                f"w4_ttft_ms has {len(values)} samples, expected {expected_w4_repeats}"
            )
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"metric {key}[{index}] is not numeric: {value!r}")
            f = float(value)
            if not math.isfinite(f) or f <= 0.0:
                raise ValueError(f"metric {key}[{index}] must be finite and positive, got {value!r}")


def make_arm_result(case: str, samples: dict[str, list[float]]) -> dict[str, Any]:
    """Build the bench_gpu_roofline-compatible arm result (samples + medians)."""
    if not isinstance(case, str) or not case:
        raise ValueError("case name must be non-empty")
    validate_arm_samples(samples)
    normalized = {key: [float(v) for v in values] for key, values in samples.items()}
    medians = {key: statistics.median(values) for key, values in normalized.items()}
    return {"case": case, "samples": normalized, "medians": medians}


def load_roofline():
    """Import scripts/bench_gpu_roofline.py from this repo without touching cwd."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import bench_gpu_roofline  # noqa: PLC0415

    return bench_gpu_roofline


def evaluate_abba_results(
    arm_results: list[dict[str, Any]],
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Pure ABBA reduction using bench_gpu_roofline.evaluate_prefill_abba semantics.

    Expects four arm objects [baseline_1, candidate_1, candidate_2,
    baseline_2] each with 'case', 'samples' (metric -> list) and 'medians'
    (metric -> median). Returns the existing evaluator dict augmented with
    arm_cases/gate_impl. No GPU or filesystem access is required.
    """
    if not isinstance(arm_results, list) or len(arm_results) != 4:
        raise ValueError("ABBA reduction requires exactly 4 arm results")
    if isinstance(threshold_pct, bool) or not isinstance(threshold_pct, (int, float)):
        raise ValueError(f"threshold_pct must be numeric, got {threshold_pct!r}")
    threshold_pct = float(threshold_pct)
    if not math.isfinite(threshold_pct) or threshold_pct <= 0.0:
        raise ValueError(f"threshold_pct must be finite and positive, got {threshold_pct!r}")
    cases = []
    for index, arm in enumerate(arm_results):
        if not isinstance(arm, dict):
            raise ValueError(f"arm {index} is not an object")
        if "samples" not in arm:
            raise ValueError(f"arm {index} missing samples")
        validate_arm_samples(arm["samples"])
        medians = arm.get("medians")
        if not isinstance(medians, dict):
            raise ValueError(f"arm {index} missing medians")
        for key, values in arm["samples"].items():
            if key not in medians:
                raise ValueError(f"arm {index} medians missing {key}")
            median = medians[key]
            if isinstance(median, bool) or not isinstance(median, (int, float)):
                raise ValueError(f"arm {index} median {key} is invalid: {median!r}")
            if not math.isfinite(float(median)) or float(median) <= 0.0:
                raise ValueError(f"arm {index} median {key} must be finite positive")
        cases.append(arm.get("case"))
    if all(isinstance(c, str) and c for c in cases):
        if cases[0] != cases[3] or cases[1] != cases[2] or cases[0] == cases[1]:
            raise ValueError(
                f"ABBA order requires baseline,candidate,candidate,baseline; got {cases}"
            )
    roofline = load_roofline()
    evaluation = dict(roofline.evaluate_prefill_abba(arm_results, threshold_pct))
    evaluation["arm_cases"] = cases
    evaluation["gate_impl"] = "bench_gpu_roofline.evaluate_prefill_abba"
    return evaluation


def read_fixture_metadata(suite: Path) -> dict[str, Any] | None:
    suite = Path(suite)
    name = suite.name
    if name.endswith(".jsonl.gz"):
        metadata_path = suite.with_name(name[: -len(".jsonl.gz")] + ".metadata.json")
    elif name.endswith(".jsonl"):
        metadata_path = suite.with_name(name[: -len(".jsonl")] + ".metadata.json")
    else:
        metadata_path = suite.with_name(suite.stem + ".metadata.json")
    if not metadata_path.is_file():
        return None
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"metadata_path": str(metadata_path.resolve()), "parse_error": str(exc)}
    if not isinstance(data, dict):
        return {"metadata_path": str(metadata_path.resolve()), "parse_error": "not an object"}
    return {
        "metadata_path": str(metadata_path.resolve()),
        "synthetic": data.get("synthetic"),
        "is_historical_agentic_suite": data.get("is_historical_agentic_suite"),
        "provenance": data.get("provenance"),
        "expected_prompt_tokens": data.get("expected_prompt_tokens"),
        "expected_completion_tokens": data.get("expected_completion_tokens"),
        "prompt_token_pattern": data.get("prompt_token_pattern"),
        "server_verification": data.get("server_verification"),
        "fixture_sha256": data.get("fixture_sha256"),
    }


def _arm_namespace(
    args: argparse.Namespace,
    *,
    binary: Path,
    shim_dir: Path,
    arm_dir: Path,
) -> argparse.Namespace:
    return argparse.Namespace(
        repo=Path(args.repo).resolve(),
        binary=Path(binary).resolve(),
        model_path=Path(args.model_path).resolve(),
        shim_dir=Path(shim_dir).resolve(),
        model=args.model,
        phase="prefill",
        suite=Path(args.suite).resolve(),
        w4_tokens=args.w4_tokens,
        w4_repeats=args.w4_repeats,
        decode_repeats=args.decode_repeats,
        prefill_chunk=args.prefill_chunk,
        draft_vocab=None,
        guard_decode=True,
        gate=False,
        diagnostics=False,
        out=arm_dir.resolve(),
    )


def run_arm(
    roofline_mod,
    *,
    arm_index: int,
    case_name: str,
    binary: Path,
    shim_dir: Path,
    overrides: dict[str, str],
    args: argparse.Namespace,
    out_dir: Path,
    turn: dict[str, Any],
) -> dict[str, Any]:
    """Run one server arm via bench_gpu_roofline helpers and validate its W4 rows."""
    arm_dir = out_dir / f"{arm_index:02d}-{case_name}"
    arm_dir.mkdir(parents=True, exist_ok=False)
    arm_args = _arm_namespace(args, binary=binary, shim_dir=shim_dir, arm_dir=arm_dir)
    write_json(arm_dir / "sha256.json", roofline_mod.artifact_hashes(arm_args))
    with (arm_dir / "gpu.txt").open("w", encoding="utf-8") as hardware:
        subprocess.run(["nvidia-smi", "-q"], stdout=hardware, check=True, text=True)
    metrics: dict[str, list[float]] = {}
    with roofline_mod.perf_server(arm_args, dict(overrides), arm_dir) as (url, pid):
        metrics.update(roofline_mod.prefill_screen(arm_args, arm_dir, url, pid, turn))
        metrics.update(roofline_mod.decode_screen(arm_args, arm_dir, url, pid))
    rows = json.loads((arm_dir / "w4.json").read_text(encoding="utf-8"))
    w4_validation = validate_w4_rows(
        rows,
        args.w4_tokens,
        EXPECTED_W4_COMPLETION_TOKENS,
        args.w4_repeats,
    )
    validate_arm_samples(metrics, args.w4_repeats)
    arm_result = make_arm_result(case_name, metrics)
    payload = {
        "index": arm_index,
        "case": case_name,
        "binary": str(arm_args.binary),
        "shim_dir": str(arm_args.shim_dir),
        "env_overrides": dict(overrides),
        "w4_validation": w4_validation,
        "result": arm_result,
        "arm_dir": str(arm_dir.resolve()),
    }
    write_json(arm_dir / "arm-result.json", payload)
    return payload


def _validate_run_args(args: argparse.Namespace) -> None:
    if args.w4_tokens < 1:
        raise GateError("--w4-tokens must be positive")
    if args.w4_repeats < 1:
        raise GateError("--w4-repeats must be positive")
    if args.decode_repeats < 1:
        raise GateError("--decode-repeats must be positive")
    if args.prefill_chunk < 1:
        raise GateError("--prefill-chunk must be positive")
    if not math.isfinite(args.threshold_pct) or args.threshold_pct <= 0.0:
        raise GateError("--threshold-pct must be finite and positive")
    name = args.candidate_name
    if not isinstance(name, str) or not name or not all(ch.isalnum() or ch in "-_" for ch in name):
        raise GateError("--candidate-name must contain only letters, digits, '-' or '_'")
    if name == "baseline":
        raise GateError("--candidate-name must differ from 'baseline'")
    for label, path in (
        ("--baseline-binary", args.baseline_binary),
        ("--candidate-binary", args.candidate_binary),
    ):
        if not Path(path).is_file():
            raise GateError(f"{label} not found: {path}")
    for label, path in (
        ("--baseline-shim-dir", args.baseline_shim_dir),
        ("--candidate-shim-dir", args.candidate_shim_dir),
        ("--model-path", args.model_path),
    ):
        if not Path(path).is_dir():
            raise GateError(f"{label} not found: {path}")
    if not Path(args.suite).is_file():
        raise GateError(f"--suite not found: {args.suite}")
    if not Path(args.repo).is_dir():
        raise GateError(f"--repo not found: {args.repo}")
    if Path(args.out).exists():
        raise GateError(f"--out must be a new directory: {args.out}")


def _config_record(args: argparse.Namespace, baseline_env: dict[str, str], candidate_env: dict[str, str]) -> dict[str, Any]:
    return {
        "baseline_binary": str(Path(args.baseline_binary).resolve()),
        "baseline_shim_dir": str(Path(args.baseline_shim_dir).resolve()),
        "candidate_binary": str(Path(args.candidate_binary).resolve()),
        "candidate_shim_dir": str(Path(args.candidate_shim_dir).resolve()),
        "candidate_name": args.candidate_name,
        "baseline_env": baseline_env,
        "candidate_env": candidate_env,
        "model_path": str(Path(args.model_path).resolve()),
        "model": args.model,
        "suite": str(Path(args.suite).resolve()),
        "w4_tokens": args.w4_tokens,
        "w4_repeats": args.w4_repeats,
        "decode_repeats": args.decode_repeats,
        "prefill_chunk": args.prefill_chunk,
        "threshold_pct": args.threshold_pct,
        "abba_order": ["baseline", args.candidate_name, args.candidate_name, "baseline"],
        "threshold_semantics": (
            "bench_gpu_roofline.evaluate_prefill_abba: candidate W4 TTFT median "
            "delta < -threshold_pct, both adjacent pair deltas < 0, no metric "
            "adverse delta > threshold_pct"
        ),
    }


def make_verdict_document(
    evaluation: dict[str, Any],
    arm_payloads: list[dict[str, Any]],
    *,
    config: dict[str, Any],
    suite_info: dict[str, Any] | None = None,
    manifest_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    arms_view = []
    for payload in arm_payloads:
        result = payload.get("result", payload)
        arms_view.append(
            {
                "index": payload.get("index"),
                "case": payload.get("case", result.get("case")),
                "binary": payload.get("binary"),
                "shim_dir": payload.get("shim_dir"),
                "env_overrides": payload.get("env_overrides"),
                "w4_validation": payload.get("w4_validation"),
                "medians": result.get("medians") if isinstance(result, dict) else None,
            }
        )
    doc: dict[str, Any] = {
        "schema": 1,
        "gate": "sm120-moe-abba",
        "generated_at_utc": utc_now(),
        "passed": bool(evaluation.get("passed")),
        "threshold_pct": evaluation.get("threshold_pct"),
        "w4_ttft_delta_pct": (evaluation.get("delta_pct") or {}).get("w4_ttft_ms"),
        "w4_adjacent_pair_delta_pct": evaluation.get("w4_pair_delta_pct"),
        "regressions": evaluation.get("regressions"),
        "evaluation": evaluation,
        "config": config,
        "suite": suite_info,
        "arms": arms_view,
    }
    if manifest_summary is not None:
        doc["manifest"] = manifest_summary
    return doc


def _manifest_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "generated_at_utc": manifest.get("generated_at_utc"),
        "artifact_fingerprint": manifest.get("artifact_fingerprint"),
        "artifacts_unchanged_during_run": manifest.get("artifacts_unchanged_during_run"),
        "baseline_binary": manifest.get("baseline_binary"),
        "candidate_binary": manifest.get("candidate_binary"),
        "baseline_shim_dir": manifest.get("baseline_shim_dir"),
        "candidate_shim_dir": manifest.get("candidate_shim_dir"),
        "model_path": manifest.get("model_path"),
        "model_files": manifest.get("model_files"),
        "suite": manifest.get("suite"),
        "scripts": manifest.get("scripts"),
    }


def run_gate(args: argparse.Namespace) -> int:
    _validate_run_args(args)
    baseline_env = parse_env_overrides(args.baseline_env)
    candidate_env = parse_env_overrides(args.candidate_env)
    roofline_mod = load_roofline()
    out_dir = Path(args.out).resolve()
    # Validate fixture first so we do not create --out on a bad suite.
    turn = roofline_mod.read_w4_turn(Path(args.suite).resolve())
    manifest_before = build_manifest(
        baseline_binary=Path(args.baseline_binary),
        baseline_shim_dir=Path(args.baseline_shim_dir),
        candidate_binary=Path(args.candidate_binary),
        candidate_shim_dir=Path(args.candidate_shim_dir),
        model_path=Path(args.model_path),
        suite=Path(args.suite),
        repo=Path(args.repo),
    )
    manifest_before["artifact_fingerprint"] = artifact_fingerprint(manifest_before)
    out_dir.mkdir(parents=True, exist_ok=False)
    suite_info = {
        "workload": turn.get("workload"),
        "path": turn.get("path"),
        "step": turn.get("step"),
        "synthetic_marker": turn.get("synthetic"),
        "provenance": turn.get("provenance"),
        "metadata": read_fixture_metadata(Path(args.suite)),
    }
    config = _config_record(args, baseline_env, candidate_env)
    write_json(out_dir / "suite.json", suite_info)
    arm_specs = [
        ("baseline", Path(args.baseline_binary), Path(args.baseline_shim_dir), baseline_env),
        (args.candidate_name, Path(args.candidate_binary), Path(args.candidate_shim_dir), candidate_env),
        (args.candidate_name, Path(args.candidate_binary), Path(args.candidate_shim_dir), candidate_env),
        ("baseline", Path(args.baseline_binary), Path(args.baseline_shim_dir), baseline_env),
    ]
    payloads: list[dict[str, Any]] = []
    for index, (case_name, binary, shim_dir, overrides) in enumerate(arm_specs, 1):
        print(
            f"[sm120-moe arm {index}/4 {case_name}] binary={binary} shim_dir={shim_dir} env={overrides}",
            flush=True,
        )
        payload = run_arm(
            roofline_mod,
            arm_index=index,
            case_name=case_name,
            binary=binary,
            shim_dir=shim_dir,
            overrides=overrides,
            args=args,
            out_dir=out_dir,
            turn=turn,
        )
        payloads.append(payload)
        write_json(out_dir / "arms.json", {"schema": 1, "arms": payloads})
        print(
            f"[sm120-moe arm {index}/4 {case_name}] W4 TTFT median="
            f"{payload['result']['medians']['w4_ttft_ms']:.3f}ms rows_validated={payload['w4_validation']['rows_validated']}",
            flush=True,
        )
    arm_results = [payload["result"] for payload in payloads]
    evaluation = evaluate_abba_results(arm_results, args.threshold_pct)
    manifest_after = build_manifest(
        baseline_binary=Path(args.baseline_binary),
        baseline_shim_dir=Path(args.baseline_shim_dir),
        candidate_binary=Path(args.candidate_binary),
        candidate_shim_dir=Path(args.candidate_shim_dir),
        model_path=Path(args.model_path),
        suite=Path(args.suite),
        repo=Path(args.repo),
    )
    manifest_after["artifact_fingerprint"] = artifact_fingerprint(manifest_after)
    if manifest_before["artifact_fingerprint"] != manifest_after["artifact_fingerprint"]:
        raise GateError(
            "input artifacts changed while the benchmark was running; manifest fingerprints differ"
        )
    manifest_doc = {
        "schema": 1,
        "generated_at_utc": manifest_after["generated_at_utc"],
        "artifact_fingerprint": manifest_after["artifact_fingerprint"],
        "artifacts_unchanged_during_run": True,
        "config": config,
        "suite": suite_info,
        "artifacts": {k: v for k, v in manifest_after.items() if k not in ("schema", "generated_at_utc", "artifact_fingerprint")},
    }
    write_json(out_dir / "manifest.json", manifest_doc)
    verdict = make_verdict_document(
        evaluation,
        payloads,
        config=config,
        suite_info=suite_info,
        manifest_summary=_manifest_summary(
            manifest_after | {"artifacts_unchanged_during_run": True}
        ),
    )
    write_json(out_dir / "verdict.json", verdict)
    print(
        f"[sm120-moe gate] passed={verdict['passed']} "
        f"w4_ttft_delta_pct={verdict['w4_ttft_delta_pct']} "
        f"w4_pair_deltas_pct={verdict['w4_adjacent_pair_delta_pct']} "
        f"regressions={verdict['regressions']}",
        flush=True,
    )
    print(f"[sm120-moe gate] verdict={out_dir / 'verdict.json'}", flush=True)
    return 0 if evaluation["passed"] else 1


def reduce_from_run_dir(
    run_out: Path,
    *,
    threshold_pct: float | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Recompute verdict from an existing run's arms.json (pure CPU, no GPU)."""
    run_out = Path(run_out)
    arms_path = run_out / "arms.json"
    if not arms_path.is_file():
        raise FileNotFoundError(f"arms.json not found: {arms_path}")
    arms_doc = json.loads(arms_path.read_text(encoding="utf-8"))
    arms = arms_doc.get("arms") if isinstance(arms_doc, dict) else arms_doc
    if not isinstance(arms, list):
        raise ValueError(f"arms.json has unexpected shape: {arms_path}")
    payloads: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for item in arms:
        if isinstance(item, dict) and isinstance(item.get("result"), dict):
            payloads.append(item)
            results.append(item["result"])
        elif isinstance(item, dict) and "samples" in item:
            payload = {"case": item.get("case"), "result": item}
            payloads.append(payload)
            results.append(item)
        else:
            raise ValueError("arms.json entries must be arm payloads or arm result objects")
    manifest_path = run_out / "manifest.json"
    manifest_doc = None
    suite_info = None
    if manifest_path.is_file():
        manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(manifest_doc, dict):
            suite_info = manifest_doc.get("suite")
            if threshold_pct is None:
                cfg = manifest_doc.get("config")
                if isinstance(cfg, dict) and isinstance(cfg.get("threshold_pct"), (int, float)):
                    threshold_pct = float(cfg["threshold_pct"])
    if threshold_pct is None:
        threshold_pct = DEFAULT_THRESHOLD_PCT
    evaluation = evaluate_abba_results(results, float(threshold_pct))
    manifest_summary = None
    if isinstance(manifest_doc, dict):
        artifacts = manifest_doc.get("artifacts")
        if isinstance(artifacts, dict):
            manifest_summary = {
                "artifact_fingerprint": manifest_doc.get("artifact_fingerprint"),
                "artifacts_unchanged_during_run": manifest_doc.get("artifacts_unchanged_during_run"),
                "baseline_binary": artifacts.get("baseline_binary"),
                "candidate_binary": artifacts.get("candidate_binary"),
                "baseline_shim_dir": artifacts.get("baseline_shim_dir"),
                "candidate_shim_dir": artifacts.get("candidate_shim_dir"),
                "suite": artifacts.get("suite"),
                "model_files": artifacts.get("model_files"),
                "scripts": artifacts.get("scripts"),
            }
    doc = make_verdict_document(
        evaluation,
        payloads,
        config={"mode": "reduce", "threshold_pct": float(threshold_pct), "run_out": str(run_out.resolve())},
        suite_info=suite_info,
        manifest_summary=manifest_summary,
    )
    target = Path(out_path) if out_path is not None else run_out / "verdict.json"
    write_json(target, doc)
    return doc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run GPU ABBA gate with baseline/candidate binaries and shim dirs")
    run_p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    run_p.add_argument("--baseline-binary", type=Path, required=True)
    run_p.add_argument("--baseline-shim-dir", type=Path, required=True)
    run_p.add_argument("--candidate-binary", type=Path, required=True)
    run_p.add_argument("--candidate-shim-dir", type=Path, required=True)
    run_p.add_argument("--model-path", type=Path, required=True)
    run_p.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    run_p.add_argument("--suite", type=Path, required=True, help="bench_gpu_roofline-compatible gzip JSONL fixture")
    run_p.add_argument("--w4-tokens", type=int, default=DEFAULT_W4_TOKENS)
    run_p.add_argument("--w4-repeats", type=int, default=DEFAULT_W4_REPEATS)
    run_p.add_argument("--decode-repeats", type=int, default=DEFAULT_DECODE_REPEATS)
    run_p.add_argument("--prefill-chunk", type=int, default=DEFAULT_PREFILL_CHUNK)
    run_p.add_argument("--candidate-name", default="candidate")
    run_p.add_argument("--candidate-env", action="append", default=[], help="KEY=VALUE override applied only to candidate arms")
    run_p.add_argument("--baseline-env", action="append", default=[], help="KEY=VALUE override applied only to baseline arms")
    run_p.add_argument("--threshold-pct", type=float, default=DEFAULT_THRESHOLD_PCT)
    run_p.add_argument("--out", type=Path, required=True, help="New output directory for manifest/arms/verdict JSON")
    reduce_p = sub.add_parser("reduce", help="Recompute verdict from an existing run output directory (CPU only)")
    reduce_p.add_argument("--run-out", type=Path, required=True)
    reduce_p.add_argument("--threshold-pct", type=float, default=None)
    reduce_p.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run_gate(args)
        doc = reduce_from_run_dir(args.run_out, threshold_pct=args.threshold_pct, out_path=args.out)
        print(
            f"[sm120-moe reduce] passed={doc['passed']} "
            f"w4_ttft_delta_pct={doc['w4_ttft_delta_pct']} "
            f"w4_pair_deltas_pct={doc['w4_adjacent_pair_delta_pct']} "
            f"regressions={doc['regressions']}",
            flush=True,
        )
        return 0 if doc["passed"] else 1
    except (GateError, ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
