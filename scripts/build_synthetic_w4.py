#!/usr/bin/env python3
"""Build a deterministic, clearly labeled synthetic W4-style request fixture.

This script intentionally does NOT reproduce or impersonate the historical
captured agentic suite (agentic_suite.jsonl.gz / the Colab agentic trace). It
generates a synthetic prompt pattern that is useful for repeated prefill
screening when the captured suite is unavailable or under transfer constraints.
Generated rows and metadata always carry synthetic labels, and historical
output names/locations are refused.

Output interface (compatible with scripts/bench_gpu_roofline.py)
---------------------------------------------------------------
--out receives a gzip-compressed JSONL file with ONE compatible W4 row:

    {
      "workload": "W4_synthetic_special_pattern_<tokens>",
      "sub_thread": "synthetic",
      "step": 1,
      "path": "/v1/completions",
      "request_body": {
        "model": "...",
        "prompt": "<pattern>",
        "max_tokens": 8,
        "ignore_eos": true,
        "temperature": 0.0,
        "seed": <seed>,
        "stream": true,
        "stream_options": {"include_usage": true}
      },
      ... synthetic/provenance/hash fields ...
    }

scripts/bench_gpu_roofline.py read_w4_turn() selects the first row whose
workload starts with "W4_" and step == 1. Its prefill_screen() then calls
normalize_request_body() and sends the row's path/request_body to the server,
asserting prompt_tokens == --w4-tokens (default 420668), cached_tokens == 0,
and completion_tokens == 8. The row therefore uses /v1/completions with a
string prompt and ignore_eos=true so the 8-token output length is deterministic.
The same row also carries the orig_* compatibility fields needed by
scripts/bench_real_agentic_3engines.py.

Why the prompt has exactly N tokens
-----------------------------------
The pattern is a repetition of one Qwen4 added special token (default close
think tag). In src/hugging_face/tokenizer.rs, BasicTokenizer::encode() scans
for special tokens greedily before byte-level BPE and emits exactly one token id
per exact special-token occurrence; adjacent repetitions contain no normal
bytes between matches, so encode(pattern) has exactly --tokens ids. Arbitrary
text is refused because it could merge differently across tokenizers. This is
the prevalidated deterministic text-pattern generator: metadata records the
token count, token pattern, token count method, byte length, and prompt hash.

Because the server tokenizer ultimately decides the count, --verify-url
optionally sends one non-streaming /v1/completions request (max_tokens=1) to a
running server and checks usage.prompt_tokens == expected. Verification runs
one full prefill and records the observed count/cached_tokens in metadata.

Metadata
--------
A metadata JSON is written next to --out by default (or to --metadata). It
contains synthetic/provenance flags, seed, expected token counts, pattern
details, SHA-256 hashes of the prompt, request body, fixture file, artifact
hashes, and optional server verification result. Gzip output is deterministic
(mtime=0, empty filename, canonical JSON) so unchanged inputs produce identical
bytes/hashes.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


GENERATOR_VERSION = "1"
DEFAULT_TOKENS = 420668
DEFAULT_SEED = 42
DEFAULT_MODEL = "Qwen4-35B-A3B-FP8"
DEFAULT_MAX_TOKENS = 8
DEFAULT_PATTERN_TOKEN = "</think>"
COMPLETION_PATH = "/v1/completions"

# Qwen4 special tokens from src/hugging_face/tokenizer.rs constants /
# added_tokens_decoder. Each exact occurrence encodes to one token id.
SUPPORTED_PATTERN_TOKENS = (
    "</think>",
    " thinking",
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
)

FORBIDDEN_HISTORICAL_NAMES = {
    "agentic_suite.jsonl.gz",
    "agentic_suite.jsonl",
    "agentic_suite.json",
    "agentic_bench.jsonl.gz",
}
FORBIDDEN_HISTORICAL_DIR_PARTS = {
    "real_world_agentic",
    "agentic_bench",
    "three_engine_bench",
}


class FixtureError(ValueError):
    """Raised for unsafe output paths or non-prevalidated pattern input."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_output_path(path: Path) -> Path:
    """Refuse paths that could pass the synthetic fixture off as historical data."""
    path = Path(path)
    name = path.name.lower()
    if name in FORBIDDEN_HISTORICAL_NAMES:
        raise FixtureError(
            f"refusing historical agentic-suite filename {path.name!r}; "
            "use a clearly named synthetic output file"
        )
    lowered_parts = {part.lower() for part in path.resolve().parts}
    bad_parts = sorted(lowered_parts & FORBIDDEN_HISTORICAL_DIR_PARTS)
    if bad_parts:
        raise FixtureError(
            f"refusing output under historical capture directory ({', '.join(bad_parts)}): {path}"
        )
    if "synthetic" not in str(path.resolve()).lower():
        raise FixtureError(
            "refusing to write an unlabeled fixture: output path must contain 'synthetic' "
            f"(got {path})"
        )
    return path


def validate_metadata_path(path: Path) -> Path:
    path = Path(path)
    name = path.name.lower()
    if name in FORBIDDEN_HISTORICAL_NAMES:
        raise FixtureError(f"refusing historical metadata filename {path.name!r}")
    lowered_parts = {part.lower() for part in path.resolve().parts}
    bad_parts = sorted(lowered_parts & FORBIDDEN_HISTORICAL_DIR_PARTS)
    if bad_parts:
        raise FixtureError(
            f"refusing metadata under historical capture directory ({', '.join(bad_parts)}): {path}"
        )
    return path


def generate_pattern(token_text: str = DEFAULT_PATTERN_TOKEN, tokens: int = DEFAULT_TOKENS) -> str:
    """Return the prevalidated deterministic prompt pattern with exactly tokens special tokens.

    Prevalidation: only Qwen4 added special token strings are accepted, and the
    tokenizer's special-token scan emits one token id per exact occurrence with
    no normal bytes between repetitions. Thus token count == tokens.
    """
    if not isinstance(token_text, str) or token_text not in SUPPORTED_PATTERN_TOKENS:
        raise FixtureError(
            f"unsupported pattern token {token_text!r}; expected one of {SUPPORTED_PATTERN_TOKENS}"
        )
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise FixtureError(f"tokens must be a positive integer, got {tokens!r}")
    return token_text * tokens


def build_request_body(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise FixtureError(f"max_tokens must be a positive integer, got {max_tokens!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise FixtureError(f"seed must be an integer, got {seed!r}")
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def build_fixture(
    *,
    tokens: int = DEFAULT_TOKENS,
    seed: int = DEFAULT_SEED,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    pattern_token: str = DEFAULT_PATTERN_TOKEN,
    verification: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the single synthetic W4 row and its metadata (without file hashes)."""
    prompt = generate_pattern(pattern_token, tokens)
    request_body = build_request_body(prompt, model=model, seed=seed, max_tokens=max_tokens)
    workload = f"W4_synthetic_special_pattern_{tokens}"
    prompt_sha = sha256_text(prompt)
    request_sha = sha256_json(request_body)
    row: dict[str, Any] = {
        "workload": workload,
        "sub_thread": "synthetic",
        "step": 1,
        "orig_idx": -1,
        "orig_seq": None,
        "orig_prompt_tokens": tokens,
        "orig_cached_tokens": 0,
        "orig_completion_tokens": max_tokens,
        "orig_reasoning_tokens": 0,
        "orig_finish_reason": "length",
        "orig_tool_call_names": [],
        "path": COMPLETION_PATH,
        "request_body": request_body,
        "synthetic": True,
        "fixture_kind": "synthetic_w4_special_token_pattern",
        "provenance": "synthetic-pattern-generator; NOT a captured historical agentic trace",
        "seed": seed,
        "prompt_tokens_expected": tokens,
        "completion_tokens_expected": max_tokens,
        "prompt_token_pattern": pattern_token,
        "prompt_sha256": prompt_sha,
        "request_body_sha256": request_sha,
    }
    metadata: dict[str, Any] = {
        "schema": 1,
        "synthetic": True,
        "is_historical_agentic_suite": False,
        "fixture_kind": "synthetic_w4_special_token_pattern",
        "provenance": "synthetic-pattern-generator; NOT a captured historical agentic trace",
        "warning": (
            "SYNTHETIC W4 FIXTURE: this is not the historical captured agentic suite "
            "and must not be presented as captured agentic data"
        ),
        "generator": "scripts/build_synthetic_w4.py",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "model": model,
        "workload": workload,
        "path": COMPLETION_PATH,
        "row_count": 1,
        "expected_prompt_tokens": tokens,
        "expected_completion_tokens": max_tokens,
        "prompt_token_pattern": pattern_token,
        "prompt_token_repeats": tokens,
        "prompt_token_count_method": "prevalidated_special_token_repeat",
        "prompt_token_count_basis": (
            "src/hugging_face/tokenizer.rs BasicTokenizer::encode scans Qwen4 added "
            "special tokens greedily before byte-level BPE and emits one id per exact "
            "occurrence; adjacent repetitions have no normal bytes between matches, "
            "so encode(pattern) has exactly prompt_token_repeats ids"
        ),
        "supported_pattern_tokens": list(SUPPORTED_PATTERN_TOKENS),
        "prompt_text_chars": len(prompt),
        "prompt_text_bytes": len(prompt.encode("utf-8")),
        "prompt_text_sha256": prompt_sha,
        "request_body_sha256": request_sha,
        "bench_gpu_roofline_compatible": True,
        "bench_gpu_roofline_contract": (
            "gzip JSONL row with workload.startswith('W4_') and step==1, path, "
            "request_body; read_w4_turn() selects it and prefill_screen() expects "
            "prompt_tokens==--w4-tokens, cached_tokens==0, completion_tokens==8"
        ),
        "request_defaults": {
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "seed": seed,
        },
        "notes": [
            "Default prompt pattern is one Qwen4 special token repeated tokens times.",
            "Default path is /v1/completions with a string prompt; no chat wrapper tokens apply.",
            "ignore_eos=true keeps completion_tokens exactly max_tokens (8 for bench_gpu_roofline).",
            "Use --verify-url against a fresh server with chunked prefill and max-model-len > tokens",
            "to confirm usage.prompt_tokens on the real server tokenizer.",
        ],
    }
    if verification is not None:
        metadata["server_verification"] = verification
        metadata["server_verified_prompt_tokens"] = verification.get("observed_prompt_tokens")
        metadata["prompt_token_count_method"] = "prevalidated_special_token_repeat+server_verified"
    return [row], metadata


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write deterministic gzip JSONL (mtime=0, no filename, canonical lines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for row in rows:
                line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                gz.write((line + "\n").encode("utf-8"))
    os.replace(tmp, path)


def default_metadata_path(out_path: Path) -> Path:
    name = out_path.name
    if name.endswith(".jsonl.gz"):
        stem = name[: -len(".jsonl.gz")]
    elif name.endswith(".jsonl"):
        stem = name[: -len(".jsonl")]
    else:
        stem = out_path.stem
    return out_path.with_name(stem + ".metadata.json")


def write_fixture(
    out_path: Path,
    *,
    tokens: int = DEFAULT_TOKENS,
    seed: int = DEFAULT_SEED,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    pattern_token: str = DEFAULT_PATTERN_TOKEN,
    metadata_path: Path | None = None,
    request_out: Path | None = None,
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build, validate path safety, and write fixture + metadata (+ optional request body)."""
    out_path = validate_output_path(Path(out_path))
    meta_path = Path(metadata_path) if metadata_path is not None else default_metadata_path(out_path)
    meta_path = validate_metadata_path(meta_path)
    rows, metadata = build_fixture(
        tokens=tokens,
        seed=seed,
        model=model,
        max_tokens=max_tokens,
        pattern_token=pattern_token,
        verification=verification,
    )
    write_jsonl_gz(out_path, rows)
    fixture_sha = sha256_file(out_path)
    fixture_size = out_path.stat().st_size
    metadata = dict(metadata)
    metadata.update(
        {
            "fixture_file": str(out_path.resolve()),
            "fixture_sha256": fixture_sha,
            "fixture_size_bytes": fixture_size,
            "metadata_file": str(meta_path.resolve()),
        }
    )
    metadata["metadata_content_sha256"] = sha256_json(metadata)
    write_json(meta_path, metadata)
    if request_out is not None:
        req_path = validate_output_path(Path(request_out))
        write_json(req_path, rows[0]["request_body"])
    return metadata


def verify_prompt_tokens(
    url: str,
    *,
    model: str,
    prompt: str,
    expected_tokens: int,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Ask a running OpenAI-compatible server for its token count of the prompt.

    Sends one non-streaming POST /v1/completions with max_tokens=1. This runs a
    full prefill server-side, so use a dedicated/fresh server with chunked
    prefill enabled and max-model-len above expected_tokens.
    """
    if not url or not (url.startswith("http://") or url.startswith("https://")):
        raise FixtureError(f"invalid --verify-url {url!r}; expected http(s)://host:port")
    endpoint = url.rstrip("/") + COMPLETION_PATH
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": False,
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            status = getattr(response, "status", 200)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"server verification failed: HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"server verification failed: {exc}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"server verification failed: non-JSON response ({raw[:200]!r})") from exc
    if status != 200:
        raise RuntimeError(f"server verification failed: HTTP {status}")
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict) or "prompt_tokens" not in usage:
        raise RuntimeError(f"server verification failed: response missing usage.prompt_tokens: {data!r}")
    observed = usage.get("prompt_tokens")
    if isinstance(observed, bool) or not isinstance(observed, int):
        raise RuntimeError(f"server verification failed: invalid prompt_tokens {observed!r}")
    if observed != expected_tokens:
        raise RuntimeError(
            f"server token count mismatch: expected {expected_tokens}, server reported {observed}"
        )
    details = usage.get("prompt_tokens_details")
    cached = None
    if isinstance(details, dict) and "cached_tokens" in details:
        cached_raw = details.get("cached_tokens")
        if isinstance(cached_raw, int) and not isinstance(cached_raw, bool):
            cached = cached_raw
    return {
        "ok": True,
        "url": endpoint,
        "model": model,
        "expected_prompt_tokens": expected_tokens,
        "observed_prompt_tokens": observed,
        "completion_tokens": (
            usage.get("completion_tokens")
            if isinstance(usage.get("completion_tokens"), int)
            else None
        ),
        "cached_tokens": cached,
        "cached_tokens_reported": cached is not None,
        "server_response_id": data.get("id") if isinstance(data, dict) else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", type=Path, required=True, help="Synthetic gzip JSONL fixture path (must contain 'synthetic')")
    parser.add_argument("--metadata", type=Path, default=None, help="Metadata JSON path (default: next to --out)")
    parser.add_argument("--request-out", type=Path, default=None, help="Optional path to write just the exact request_body JSON")
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help="Exact prompt token count (default: 420668)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed recorded in fixture/metadata (default: 42)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model field for the request body")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Synthetic completion length (must be 8 for bench_gpu_roofline)")
    parser.add_argument(
        "--pattern-token",
        default=DEFAULT_PATTERN_TOKEN,
        choices=SUPPORTED_PATTERN_TOKENS,
        help="Qwen4 single special token repeated for the prompt pattern",
    )
    parser.add_argument("--verify-url", default=None, help="Optional running server URL to verify server token count")
    parser.add_argument("--verify-model", default=None, help="Model name for verification request (default: --model)")
    parser.add_argument("--verify-timeout", type=float, default=300.0, help="Verification HTTP timeout seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        # Validate output names before any expensive work or server prefill.
        out_path = validate_output_path(args.out)
        metadata_path = (
            validate_metadata_path(args.metadata)
            if args.metadata is not None
            else validate_metadata_path(default_metadata_path(out_path))
        )
        if args.request_out is not None:
            validate_output_path(args.request_out)
        verification = None
        if args.verify_url:
            prompt = generate_pattern(args.pattern_token, args.tokens)
            verification = verify_prompt_tokens(
                args.verify_url,
                model=args.verify_model or args.model,
                prompt=prompt,
                expected_tokens=args.tokens,
                timeout=args.verify_timeout,
            )
        metadata = write_fixture(
            out_path,
            tokens=args.tokens,
            seed=args.seed,
            model=args.model,
            max_tokens=args.max_tokens,
            pattern_token=args.pattern_token,
            metadata_path=metadata_path,
            request_out=args.request_out,
            verification=verification,
        )
    except (FixtureError, RuntimeError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        "synthetic W4 fixture written: "
        f"file={metadata['fixture_file']} metadata={metadata['metadata_file']} "
        f"expected_prompt_tokens={metadata['expected_prompt_tokens']} "
        f"completion_tokens={metadata['expected_completion_tokens']} "
        f"prompt_bytes={metadata['prompt_text_bytes']} "
        f"seed={metadata['seed']} "
        f"fixture_sha256={metadata['fixture_sha256']} "
        f"server_verified={bool(metadata.get('server_verification'))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
