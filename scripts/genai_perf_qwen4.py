#!/usr/bin/env python3
"""Run NVIDIA GenAI-Perf against a Qwen4 endpoint and summarise the results.

GenAI-Perf (NVIDIA) is the load generator shipped with Triton / TensorRT-LLM.
It drives an OpenAI-compatible endpoint, streams responses, and reports the
metrics that matter for LLM serving:

  * TTFT  - time to first token (prefill latency)
  * ITL   - inter-token latency (decode latency)
  * output token throughput, request throughput, end-to-end request latency

This harness adds Qwen4-appropriate presets (ISL/OSL/concurrency), writes
every raw GenAI-Perf artifact, and renders a Markdown report.

Two ways to use it:

  1. Against the Rust engine (CPU-portable V4 topology) exposed by
     `examples/genai_perf_server.rs`:

         cargo run --offline --release --example genai_perf_server -- --port 8000
         python scripts/genai_perf_qwen4.py --preset smoke

  2. Against any production Qwen4 deployment (vLLM / SGLang / TRT-LLM /
     a hosted API) that speaks OpenAI:

         python scripts/genai_perf_qwen4.py \
             --url 10.0.0.5:8000 --model qwen4-ai/Qwen4-V4-Flash \
             --preset standard --header "Authorization: Bearer $TOKEN"

Prerequisites: GenAI-Perf runs on Linux (native, WSL2, or Docker). On this
Windows dev host, install it in WSL2 or use the NVIDIA Triton SDK container:

    pip install genai-perf --extra-index-url https://pypi.ngc.nvidia.com

    docker run --rm --net=host -v "$PWD:/work" -w /work \\
        nvcr.io/nvidia/tritonserver:25.01-py3-sdk \\
        genai-perf profile --help

`--dry-run` prints the exact commands without requiring GenAI-Perf, so the
preset matrix can be inspected anywhere.

Exit codes: 0 all selected cases completed, 1 at least one case failed,
2 GenAI-Perf is missing or a configuration error was detected.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = ROOT / "reports" / "genai_perf"
DEFAULT_REPORT = ROOT / "reports" / "GENAI_PERF_REPORT.md"

# Qwen4 serving profiles. ISL=in-prompt tokens, OSL=out-prompt tokens.
PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "description": "Fast sanity sweep for the Rust server / a new endpoint.",
        "isl": [128],
        "osl": [32],
        "concurrency": [1, 2, 4],
        "prompts_per_concurrency": 10,
        "measurement_interval_ms": 5_000,
    },
    "standard": {
        "description": "Balanced chat/RAG profile: 1K-2K in, 256-512 out.",
        "isl": [1024, 2048],
        "osl": [256, 512],
        "concurrency": [1, 8, 32, 64],
        "prompts_per_concurrency": 10,
        "measurement_interval_ms": 10_000,
    },
    "long": {
        "description": "Long-context Qwen4 profile: 4K-8K in, 512-1K out.",
        "isl": [4096, 8192],
        "osl": [512, 1024],
        "concurrency": [1, 4, 16],
        "prompts_per_concurrency": 8,
        "measurement_interval_ms": 15_000,
    },
    "full": {
        "description": "Wide matrix for a capacity report (48 cases).",
        "isl": [128, 1024, 2048, 4096],
        "osl": [128, 512],
        "concurrency": [1, 4, 16, 32, 64, 128],
        "prompts_per_concurrency": 8,
        "measurement_interval_ms": 10_000,
    },
}


@dataclass
class Case:
    isl: int
    osl: int
    concurrency: int
    num_dataset_entries: int
    measurement_interval_ms: int
    tag: str = field(init=False)

    def __post_init__(self) -> None:
        self.tag = f"isl{self.isl}_osl{self.osl}_c{self.concurrency}"


@dataclass
class Result:
    case: Case
    command: list[str]
    artifact_dir: Path
    returncode: int | None = None
    metrics: dict[str, float | None] = field(default_factory=dict)
    error: str | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""


# ---------------------------------------------------------------------------
# CLI / environment helpers
# ---------------------------------------------------------------------------


def split_int_list(raw: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"expected an integer list, got {raw!r}") from exc
    return values


def normalize_url(raw: str) -> tuple[str, str]:
    """Return (host:port, protocol) from `host:port` or a full URL."""
    value = raw.strip()
    protocol = "http"
    if value.startswith("https://"):
        protocol = "https"
        value = value[len("https://") :]
    elif value.startswith("http://"):
        value = value[len("http://") :]
    value = value.rstrip("/")
    if "/" in value:
        value = value.split("/", 1)[0]
    if ":" not in value:
        value = f"{value}:8000"
    return value, protocol


def find_genai_perf(command: str) -> list[str]:
    """Resolve the GenAI-Perf command (allows `python -m genai_perf`)."""
    parts = shlex.split(command)
    if not parts:
        raise SystemExit("error: --genai-perf must not be empty")
    resolved = shutil.which(parts[0])
    if resolved is None and len(parts) == 1:
        raise SystemExit(
            "error: genai-perf was not found on PATH.\n"
            "Install it in a Linux environment (WSL2/Docker):\n"
            "  pip install genai-perf --extra-index-url https://pypi.ngc.nvidia.com\n"
            "or run inside an NVIDIA Triton SDK container, for example:\n"
            "  docker run --rm --net=host -v \"$PWD:/work\" -w /work \\\n"
            "    nvcr.io/nvidia/tritonserver:25.01-py3-sdk genai-perf profile --help\n"
            "Use --dry-run to print the commands without GenAI-Perf."
        )
    return [resolved or parts[0], *parts[1:]]


def genai_perf_help(command: list[str]) -> str:
    for args in (["profile", "--help"], ["--help"]):
        try:
            proc = subprocess.run(
                [*command, *args],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode == 0 or "usage" in text.lower():
            return text
    return ""


def genai_perf_version(command: list[str]) -> str:
    for args in (["--version"], ["version"]):
        try:
            proc = subprocess.run(
                [*command, *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        printed = (proc.stdout or proc.stderr).strip().splitlines()
        if printed:
            return printed[0]
    return "unknown"


def check_reachable(url: str, protocol: str, headers: list[str]) -> bool:
    """Best-effort health probe: any HTTP status means the socket answered."""
    request = urllib.request.Request(f"{protocol}://{url}/health")
    for header in headers:
        if ":" in header:
            name, value = header.split(":", 1)
            request.add_header(name.strip(), value.strip())
    try:
        with urllib.request.urlopen(request, timeout=5):
            return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Case matrix and command construction
# ---------------------------------------------------------------------------


def build_cases(
    preset: dict[str, Any],
    isl: Iterable[int] | None = None,
    osl: Iterable[int] | None = None,
    concurrency: Iterable[int] | None = None,
    prompts_per_concurrency: int | None = None,
    measurement_interval_ms: int | None = None,
) -> list[Case]:
    isls = list(isl or preset["isl"])
    osls = list(osl or preset["osl"])
    concs = list(concurrency or preset["concurrency"])
    per_conc = prompts_per_concurrency or preset["prompts_per_concurrency"]
    interval = measurement_interval_ms or preset["measurement_interval_ms"]

    cases: list[Case] = []
    for input_len in isls:
        for output_len in osls:
            for conc in concs:
                # Unique synthetic payloads; GenAI-Perf reuses them for the
                # duration of the measurement interval.
                entries = max(conc * per_conc, conc, 20)
                cases.append(
                    Case(
                        isl=input_len,
                        osl=output_len,
                        concurrency=conc,
                        num_dataset_entries=entries,
                        measurement_interval_ms=interval,
                    )
                )
    return cases


def build_command(
    genai_perf: list[str],
    *,
    model: str,
    url: str,
    protocol: str,
    endpoint_type: str,
    endpoint_path: str | None,
    case: Case,
    artifact_dir: Path,
    headers: list[str],
    extra_inputs: list[str],
    warmup_requests: int,
    use_server_token_count: bool,
    verbose: bool,
    extra_args: list[str],
) -> list[str]:
    # `--endpoint-type` makes GenAI-Perf infer service_kind=openai and the
    # default v1/chat/completions or v1/completions path. Do not pass
    # `--service-kind` or `--protocol`: neither is a GenAI-Perf CLI option
    # (they are Perf Analyzer passthrough flags).
    default_endpoint = (
        "/v1/chat/completions" if endpoint_type == "chat" else "/v1/completions"
    )
    full_url = f"{protocol}://{url}"
    cmd = [
        *genai_perf,
        "profile",
        "-m",
        model,
        "--endpoint-type",
        endpoint_type,
        "--url",
        full_url,
        "--streaming",
        "--synthetic-input-tokens-mean",
        str(case.isl),
        "--synthetic-input-tokens-stddev",
        "0",
        "--output-tokens-mean",
        str(case.osl),
        "--output-tokens-stddev",
        "0",
        "--concurrency",
        str(case.concurrency),
        "--num-dataset-entries",
        str(case.num_dataset_entries),
        "--measurement-interval",
        str(case.measurement_interval_ms),
        "--random-seed",
        "0",
        "--artifact-dir",
        str(artifact_dir),
    ]
    if endpoint_path and endpoint_path != default_endpoint:
        cmd.extend(["--endpoint", endpoint_path])
    if warmup_requests > 0:
        cmd.extend(["--warmup-request-count", str(warmup_requests)])
    if use_server_token_count:
        cmd.append("--use-server-token-count")
    for header in headers:
        cmd.extend(["--header", header])
    for item in extra_inputs:
        cmd.extend(["--extra-inputs", item])
    if verbose:
        cmd.append("--verbose")
    cmd.extend(extra_args)
    return cmd


# ---------------------------------------------------------------------------
# Artifact parsing
# ---------------------------------------------------------------------------


def _as_number(node: Any) -> float | None:
    if isinstance(node, bool):
        return None
    if isinstance(node, (int, float)):
        return float(node)
    if isinstance(node, str):
        try:
            return float(node.replace(",", ""))
        except ValueError:
            return None
    if isinstance(node, dict):
        for key in ("value", "avg", "mean", "p50"):
            if key in node:
                number = _as_number(node[key])
                if number is not None:
                    return number
    return None


def _deep_find(node: Any, name: str) -> Any:
    if isinstance(node, dict):
        if name in node:
            return node[name]
        for value in node.values():
            found = _deep_find(value, name)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _deep_find(value, name)
            if found is not None:
                return found
    return None


def _to_ms(block: Any, value: float | None) -> float | None:
    if value is None:
        return None
    unit = ""
    if isinstance(block, dict):
        unit = str(block.get("unit", "")).lower()
    if unit in ("s", "sec", "secs", "seconds"):
        return value * 1000.0
    if unit in ("us", "µs", "microseconds"):
        return value / 1000.0
    if unit in ("ns", "nanoseconds"):
        return value / 1_000_000.0
    # GenAI-Perf's latency exports are milliseconds by default.
    return value


def load_metrics(artifact_dir: Path) -> dict[str, float | None]:
    """Extract TTFT / ITL / throughput from a GenAI-Perf artifact directory."""
    documents: list[Any] = []
    for name in (
        "profile_export_genai_perf.json",
        "profile_export.json",
        "profile_export_genai_perf.json",
    ):
        path = artifact_dir / name
        if path.is_file():
            try:
                documents.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    if not documents:
        for path in sorted(artifact_dir.glob("*.json")):
            try:
                documents.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue

    metrics: dict[str, float | None] = {}
    if not documents:
        return metrics
    document = documents[0]

    ttft = _deep_find(document, "time_to_first_token")
    itl = _deep_find(document, "inter_token_latency")
    latency = _deep_find(document, "request_latency")
    out_tput = _deep_find(document, "output_token_throughput")
    req_tput = _deep_find(document, "request_throughput")

    def stat(block: Any, key: str) -> float | None:
        if not isinstance(block, dict):
            return None
        return _as_number(block.get(key))

    metrics["ttft_p50_ms"] = _to_ms(ttft, stat(ttft, "p50"))
    metrics["ttft_p99_ms"] = _to_ms(ttft, stat(ttft, "p99"))
    metrics["itl_p50_ms"] = _to_ms(itl, stat(itl, "p50"))
    metrics["itl_p99_ms"] = _to_ms(itl, stat(itl, "p99"))
    metrics["request_p50_ms"] = _to_ms(latency, stat(latency, "p50"))
    metrics["request_p99_ms"] = _to_ms(latency, stat(latency, "p99"))
    metrics["output_tokens_per_s"] = stat(out_tput, "avg") or stat(out_tput, "mean")
    metrics["requests_per_s"] = stat(req_tput, "avg") or stat(req_tput, "mean")
    return metrics


# ---------------------------------------------------------------------------
# Execution / reporting
# ---------------------------------------------------------------------------


def tail(text: str, lines: int = 20) -> str:
    if not text:
        return ""
    return "\n".join(text.strip().splitlines()[-lines:])


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def run_case(
    case: Case,
    command: list[str],
    artifact_dir: Path,
    timeout_s: int,
    dry_run: bool,
) -> Result:
    result = Result(case=case, command=command, artifact_dir=artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        return result

    print(f"[genai-perf] {case.tag}: {' '.join(shlex.quote(part) for part in command)}")
    started = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        result.returncode = proc.returncode
        result.stdout_tail = tail(proc.stdout)
        result.stderr_tail = tail(proc.stderr)
        (artifact_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (artifact_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    except subprocess.TimeoutExpired as exc:
        result.returncode = -1
        result.error = f"timed out after {timeout_s}s"
        result.stdout_tail = tail(_as_text(exc.stdout))
        result.stderr_tail = tail(_as_text(exc.stderr))
    except OSError as exc:
        result.returncode = -1
        result.error = f"could not execute genai-perf: {exc}"

    elapsed = time.monotonic() - started
    if result.returncode == 0:
        result.metrics = load_metrics(artifact_dir)
        if not result.metrics:
            result.error = "genai-perf exited 0 but no JSON export was found"
    elif result.error is None:
        result.error = f"genai-perf exited {result.returncode}"
    status = "ok" if result.returncode == 0 and not result.error else "FAILED"
    print(f"[genai-perf] {case.tag}: {status} in {elapsed:.1f}s -> {artifact_dir}")
    if status != "ok":
        print(f"[genai-perf]   {result.error}")
        if result.stderr_tail:
            print(result.stderr_tail)
    return result


def _fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def write_report(
    path: Path,
    *,
    results: list[Result],
    url: str,
    model: str,
    endpoint_type: str,
    preset_name: str,
    command: list[str],
    version: str,
    dry_run: bool,
) -> None:
    lines: list[str] = []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append("# GenAI-Perf (NVIDIA) — Qwen4 engine report")
    lines.append("")
    lines.append(f"- **Generated:** {stamp}")
    lines.append(f"- **Endpoint:** `{url}` ({endpoint_type})")
    lines.append(f"- **Model:** `{model}`")
    lines.append(f"- **Preset:** `{preset_name}`")
    lines.append(f"- **GenAI-Perf:** `{version}`")
    if dry_run:
        lines.append("- **Mode:** dry run (no measurements)")
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append(
        "- **TTFT** = prefill latency (time from request to first streamed token)."
    )
    lines.append(
        "- **ITL** = inter-token latency (mean/min gap between streamed tokens); "
        "decode speed is roughly `1000 / ITL p50` tokens/s per request."
    )
    lines.append(
        "- **Out tok/s** is aggregate output-token throughput at the given concurrency."
    )
    lines.append(
        "- p50/p99 are per-request distributions from GenAI-Perf's JSON export."
    )
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| Case | ISL | OSL | Conc | Payloads | TTFT p50 (ms) | TTFT p99 (ms) | "
        "ITL p50 (ms) | ITL p99 (ms) | Out tok/s | Req/s | Lat p50 (ms) | Status |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for result in results:
        case = result.case
        metrics = result.metrics
        status = "ok" if result.returncode == 0 and not result.error else "failed"
        lines.append(
            "| {tag} | {isl} | {osl} | {conc} | {prompts} | {ttft50} | {ttft99} | "
            "{itl50} | {itl99} | {tput} | {rps} | {lat50} | {status} |".format(
                tag=case.tag,
                isl=case.isl,
                osl=case.osl,
                conc=case.concurrency,
                prompts=case.num_dataset_entries,
                ttft50=_fmt(metrics.get("ttft_p50_ms")),
                ttft99=_fmt(metrics.get("ttft_p99_ms")),
                itl50=_fmt(metrics.get("itl_p50_ms")),
                itl99=_fmt(metrics.get("itl_p99_ms")),
                tput=_fmt(metrics.get("output_tokens_per_s"), 1),
                rps=_fmt(metrics.get("requests_per_s"), 2),
                lat50=_fmt(metrics.get("request_p50_ms")),
                status=status,
            )
        )
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append(" ".join(shlex.quote(part) for part in command))
    lines.append("```")
    lines.append("")
    lines.append("Artifacts: one subdirectory per case under the run's artifact root,")
    lines.append("containing GenAI-Perf's JSON/CSV exports plus captured stdout/stderr.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- GenAI-Perf measures the *server*, including queueing at the chosen "
        "concurrency. Compare runs only at the same ISL/OSL/concurrency."
    )
    lines.append(
        "- `examples/genai_perf_server.rs` runs the CPU-portable V4 topology with "
        "dummy weights and a byte tokenizer. Use it for engine-path regressions; "
        "point `--url` at a GPU server with real Qwen4 weights for production "
        "numbers and tokenizer-accurate `usage`."
    )
    if any(result.error for result in results):
        lines.append("")
        lines.append("## Failures")
        lines.append("")
        for result in results:
            if result.error:
                lines.append(f"- `{result.case.tag}`: {result.error}")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NVIDIA GenAI-Perf against a Qwen4 OpenAI-compatible endpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("DEEPINFER_GENAI_PERF_URL", "127.0.0.1:8000"),
        help="Endpoint host:port or full URL (default 127.0.0.1:8000)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DEEPINFER_GENAI_PERF_MODEL", "qwen4-v4-flash-rust"),
        help="Model name sent to the endpoint",
    )
    parser.add_argument(
        "--endpoint-type",
        choices=("chat", "completions"),
        default="chat",
        help="OpenAI endpoint style (default chat)",
    )
    parser.add_argument(
        "--endpoint-path",
        help="Override the endpoint path (default /v1/chat/completions or /v1/completions)",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="standard",
        help="ISL/OSL/concurrency matrix (default standard)",
    )
    parser.add_argument("--isl", type=split_int_list, help="Override input token lengths (comma list)")
    parser.add_argument("--osl", type=split_int_list, help="Override output token lengths (comma list)")
    parser.add_argument(
        "--concurrency",
        type=split_int_list,
        help="Override concurrency levels (comma list)",
    )
    parser.add_argument(
        "--prompts-per-concurrency",
        type=int,
        help="Unique synthetic payloads per concurrency level (default from preset)",
    )
    parser.add_argument(
        "--measurement-interval",
        type=int,
        help="GenAI-Perf measurement interval in milliseconds",
    )
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        help="Extra HTTP header for GenAI-Perf (repeatable)",
    )
    parser.add_argument(
        "--extra-input",
        action="append",
        default=[],
        help="Extra request field passed as --extra-inputs (repeatable), e.g. ignore_eos:true",
    )
    parser.add_argument(
        "--no-ignore-eos",
        action="store_true",
        help="Do not force ignore_eos:true (not recommended when measuring fixed OSL)",
    )
    parser.add_argument("--warmup-requests", type=int, default=5)
    parser.add_argument(
        "--no-server-token-count",
        action="store_true",
        help="Never pass --use-server-token-count even when GenAI-Perf supports it",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--genai-perf", default="genai-perf", help="GenAI-Perf command")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--case-timeout", type=int, default=900, help="Seconds per case")
    parser.add_argument("--skip-health-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print commands, run nothing")
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Verbatim extra argument for `genai-perf profile` (repeatable)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    preset = PRESETS[args.preset]
    url, protocol = normalize_url(args.url)

    cases = build_cases(
        preset,
        isl=args.isl,
        osl=args.osl,
        concurrency=args.concurrency,
        prompts_per_concurrency=args.prompts_per_concurrency,
        measurement_interval_ms=args.measurement_interval,
    )
    if args.list_cases:
        print(f"preset={args.preset}: {preset['description']}")
        for case in cases:
            print(
                f"  {case.tag}  payloads={case.num_dataset_entries}  "
                f"interval={case.measurement_interval_ms}ms"
            )
        return 0

    extra_inputs = list(args.extra_input)
    if not args.no_ignore_eos:
        extra_inputs.append("ignore_eos:true")
    # de-duplicate while preserving order
    extra_inputs = list(dict.fromkeys(extra_inputs))

    if args.dry_run:
        genai_perf = shlex.split(args.genai_perf)
        version = "unknown (dry run)"
        # Capability detection needs the real binary; the flag is added
        # automatically at run time when this GenAI-Perf build supports it.
        use_server_token_count = False
    else:
        if not args.skip_health_check and not check_reachable(url, protocol, args.header):
            print(
                f"error: {protocol}://{url}/health did not answer. Start the server first "
                "(cargo run --offline --release --example genai_perf_server) or pass "
                "--skip-health-check for endpoints without /health.",
                file=sys.stderr,
            )
            return 2
        genai_perf = find_genai_perf(args.genai_perf)
        help_text = genai_perf_help(genai_perf)
        use_server_token_count = (
            not args.no_server_token_count and "use-server-token-count" in help_text
        )
        version = genai_perf_version(genai_perf)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = args.artifact_root / stamp
    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[genai-perf] endpoint={protocol}://{url} model={args.model} "
        f"preset={args.preset} cases={len(cases)} genai-perf={version}"
    )
    if not args.dry_run and not use_server_token_count:
        print(
            "[genai-perf] note: this GenAI-Perf build lacks --use-server-token-count; "
            "output-token counts come from client-side tokenization."
        )

    results: list[Result] = []
    report_command: list[str] = []
    failures = 0
    for index, case in enumerate(cases, start=1):
        artifact_dir = run_root / case.tag
        command = build_command(
            genai_perf,
            model=args.model,
            url=url,
            protocol=protocol,
            endpoint_type=args.endpoint_type,
            endpoint_path=args.endpoint_path,
            case=case,
            artifact_dir=artifact_dir,
            headers=args.header,
            extra_inputs=extra_inputs,
            warmup_requests=args.warmup_requests,
            use_server_token_count=use_server_token_count,
            verbose=args.verbose,
            extra_args=args.extra_arg,
        )
        if not report_command:
            report_command = command
        if args.dry_run:
            print(f"[{index}/{len(cases)}] {' '.join(shlex.quote(part) for part in command)}")
            results.append(Result(case=case, command=command, artifact_dir=artifact_dir))
            continue

        result = run_case(
            case,
            command,
            artifact_dir,
            timeout_s=args.case_timeout,
            dry_run=False,
        )
        results.append(result)
        if result.error:
            failures += 1
            if args.fail_fast:
                break

    if args.dry_run:
        print(
            f"[genai-perf] dry run: {len(results)} case(s). Install GenAI-Perf (Linux/WSL2/Docker) "
            "and re-run without --dry-run to produce reports."
        )
        return 0

    write_report(
        args.report,
        results=results,
        url=f"{protocol}://{url}",
        model=args.model,
        endpoint_type=args.endpoint_type,
        preset_name=args.preset,
        command=report_command,
        version=version,
        dry_run=False,
    )

    # Machine-readable copy next to the artifacts.
    machine = run_root / "summary.json"
    machine.write_text(
        json.dumps(
            [
                {
                    "case": result.case.tag,
                    "isl": result.case.isl,
                    "osl": result.case.osl,
                    "concurrency": result.case.concurrency,
                    "num_dataset_entries": result.case.num_dataset_entries,
                    "returncode": result.returncode,
                    "error": result.error,
                    "metrics": result.metrics,
                    "artifact_dir": str(result.artifact_dir),
                }
                for result in results
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[genai-perf] report: {args.report}")
    print(f"[genai-perf] artifacts: {run_root}")
    if failures:
        print(f"[genai-perf] {failures} of {len(results)} case(s) failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
