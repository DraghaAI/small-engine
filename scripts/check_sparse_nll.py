#!/usr/bin/env python3
"""Paired >2K-token (sparse QSA regime, >dense_bypass_len=2048) NLL check.

Fixes the Wave 9 long_baseline.json schema mismatch by supporting:
  1) quality_ab.py output JSON (text[case_id].token_logprobs),
  2) raw OpenAI /v1/completions JSON (choices[0].logprobs.token_logprobs), or
  3) synthesizing a deterministic ~7.5K-token prompt directly against --url.

Usage:
  # Save baseline:
  python3 scripts/check_sparse_nll.py --url http://127.0.0.1:8060 --out base_7k.json
  # Compare candidate against saved baseline (gate: Delta-NLL <= +0.001):
  python3 scripts/check_sparse_nll.py --url http://127.0.0.1:8061 --baseline base_7k.json --out cand_7k.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import urllib.request


def build_deterministic_prompt(target_words: int = 4000, seed: int = 20261219) -> str:
    vocab = [
        "kernel", "memory", "warp", "tensor", "matrix", "stream", "block", "thread",
        "cache", "shared", "global", "stride", "offset", "buffer", "layer", "router",
        "expert", "weight", "scale", "token", "index", "score", "query", "value",
        "state", "graph", "batch", "chunk", "stage", "async", "flush", "fence",
        "vector", "scalar", "layout", "format", "header", "packet", "signal", "branch",
    ]
    x = seed & 0xFFFFFFFF
    words = ["Technical specification for sparse attention benchmarking:"]
    for i in range(target_words):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        w = vocab[(x >> 16) % len(vocab)]
        if i % 24 == 23:
            words.append(f"{w}.")
        elif i % 12 == 11:
            words.append(f"{w},")
        else:
            words.append(w)
    return " ".join(words)


def extract_logprobs(data: dict) -> list[float | None]:
    # Format 1: raw /v1/completions JSON
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0]
        if isinstance(c0.get("prompt_logprobs"), list):
            return [float(x) if isinstance(x, (int, float)) else None for x in c0["prompt_logprobs"]]
        lp = (c0.get("logprobs") or {}).get("token_logprobs")
        if isinstance(lp, list):
            return lp
    # Format 2: direct saved token_logprobs
    if isinstance(data.get("token_logprobs"), list):
        return data["token_logprobs"]
    # Format 3: quality_ab.py output JSON (pick longest text case)
    text_map = data.get("text")
    if isinstance(text_map, dict) and text_map:
        best = max(
            text_map.values(),
            key=lambda v: len(v.get("token_logprobs") or v.get("logprobs") or []),
        )
        lp = best.get("token_logprobs") or best.get("logprobs")
        if isinstance(lp, list):
            return lp
    raise ValueError(f"Unsupported JSON schema; top-level keys={sorted(data.keys())}")


def fetch_completion_logprobs(url: str, model: str, prompt: str, timeout: float) -> dict:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "prompt_logprobs": True,
        "max_tokens": 1,
        "stream": False,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--baseline", default=None, help="Optional saved baseline JSON")
    ap.add_argument("--target-words", type=int, default=4000, help="~7.5K tokens if sentence-style")
    ap.add_argument("--max-delta-nll", type=float, default=0.001)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prompt = None
    base_lp: list[float | None] | None = None
    if args.baseline:
        base_data = json.loads(pathlib.Path(args.baseline).read_text(encoding="utf-8"))
        prompt = base_data.get("prompt")
        base_lp = extract_logprobs(base_data)
    if not prompt:
        prompt = build_deterministic_prompt(target_words=args.target_words)

    cand_data = fetch_completion_logprobs(args.url, args.model, prompt, args.timeout)
    cand_lp = extract_logprobs(cand_data)
    prompt_tokens = (cand_data.get("usage") or {}).get("prompt_tokens", len(cand_lp))
    valid_c = [float(x) for x in cand_lp if x is not None]
    mean_nll = -sum(valid_c) / max(1, len(valid_c))

    record = {
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "scored_tokens": len(valid_c),
        "mean_nll": mean_nll,
        "token_logprobs": cand_lp,
        "usage": cand_data.get("usage"),
    }

    if base_lp is not None:
        pairs = [
            (float(b), float(c))
            for b, c in zip(base_lp, cand_lp)
            if b is not None and c is not None
        ]
        if not pairs:
            print("ERROR: zero paired non-null tokens!", file=sys.stderr)
            return 2
        dnll = sum((b - c) for b, c in pairs) / len(pairs)
        frac_exact = sum(1 for b, c in pairs if b == c) / len(pairs)
        ppl_pct = (math.exp(dnll) - 1.0) * 100.0
        gate = "PASS" if dnll <= args.max_delta_nll else "FAIL"
        record.update({
            "paired_tokens": len(pairs),
            "delta_nll": dnll,
            "ppl_delta_pct": ppl_pct,
            "frac_exact": frac_exact,
            "gate": gate,
        })
        print(
            f"SPARSE_NLL prompt_tokens={prompt_tokens} paired={len(pairs)} "
            f"mean_nll={mean_nll:.6f} delta_nll={dnll:+.6f} (PPL {ppl_pct:+.3f}%) "
            f"frac_exact={frac_exact:.4f} gate={gate}"
        )
        rc = 0 if gate == "PASS" else 1
    else:
        print(f"SPARSE_NLL_BASE prompt_tokens={prompt_tokens} scored={len(valid_c)} mean_nll={mean_nll:.6f}")
        rc = 0

    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(record), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())