#!/usr/bin/env python3
"""Build a frequency-calibrated hot-vocabulary mapping (`d2t.bin` / `d2t.json`) for dragha_engine.

Implements ModelOpt's draft-vocabulary pruning workflow
(`examples/speculative_decoding/scripts/calibrate_draft_vocab.py`) tailored for
`Qwen4-35B-A3B` (`vocab_size = 248,320`), where `lm_head` is ~970 MiB in BF16 and
accounts for ~35% of per-token decode weight traffic.

During speculative drafting (native MTP `mtp.layers.0.*` or DFlash 2), projecting
onto a hot `draft_vocab_size` subset (e.g., 32,768 or 65,536 tokens) cuts draft
`lm_head` HBM bandwidth by 4-7x while remaining **100% mathematically lossless**
because target verification always evaluates the full 248,320 vocabulary.

Binary wire format (`d2t.bin`, little-endian):
    offset  0..4  : magic   = b"QD2T" (4 bytes)
    offset  4..8  : version = uint32(1)
    offset  8..12 : draft_vocab_size  = uint32 (multiple of 256, <= target_vocab_size)
    offset 12..16 : target_vocab_size = uint32 (e.g. 248320)
    offset 16..   : int32[draft_vocab_size] strictly increasing unique target token IDs
                    in [0, target_vocab_size)

Examples:
    # Self-test (no torch / transformers / model files required):
    python3 scripts/calibrate_draft_vocab.py --self-test

    # Tokenizer-rank mode (no corpus required; leverages BPE merge-rank ordering):
    python3 scripts/calibrate_draft_vocab.py \
        --tokenizer /models/Qwen4-35B-A3B-FP8/tokenizer.json \
        --draft-vocab-size 32768 \
        --out d2t_32k.bin

    # Corpus-calibrated mode (JSONL with "messages", "conversations", "text", or "prompt"):
    python3 scripts/calibrate_draft_vocab.py \
        --tokenizer /models/Qwen4-35B-A3B-FP8 \
        --corpus coding_agent_traces.jsonl \
        --draft-vocab-size 32768 \
        --out d2t_32k.bin --json-out d2t_32k.json
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

MAGIC = b"QD2T"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sIII")
DEFAULT_TARGET_VOCAB_SIZE = 248_320
DEFAULT_DRAFT_VOCAB_SIZE = 32_768
ALIGN_MULTIPLE = 256


def _extract_texts_from_jsonl(path: Path, max_samples: int | None) -> Iterable[str]:
    """Yield text strings from common chat/completion JSONL schemas."""
    with path.open("r", encoding="utf-8") as fh:
        lines = itertools.islice(fh, max_samples) if max_samples else fh
        for line_no, raw in enumerate(lines, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if isinstance(obj, str):
                yield obj
                continue
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object or string")
            if "messages" in obj or "conversations" in obj:
                turns = obj.get("messages") or obj.get("conversations") or []
                for turn in turns:
                    if isinstance(turn, dict):
                        content = turn.get("content") or turn.get("value") or ""
                        if isinstance(content, str) and content:
                            yield content
                        elif isinstance(content, list):
                            for part in content:
                                if isinstance(part, dict) and isinstance(part.get("text"), str):
                                    yield part["text"]
            for field in ("text", "prompt", "completion", "response", "code"):
                val = obj.get(field)
                if isinstance(val, str) and val:
                    yield val


def _load_tokenizer_info(tokenizer_path: Path) -> tuple[int, list[int], object | None]:
    """Return `(vocab_size, special_token_ids, hf_tokenizer_or_none)`."""
    tok_json = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    cfg_json = (
        tokenizer_path / "tokenizer_config.json"
        if tokenizer_path.is_dir()
        else tokenizer_path.parent / "tokenizer_config.json"
    )
    model_cfg = (
        tokenizer_path / "config.json"
        if tokenizer_path.is_dir()
        else tokenizer_path.parent / "config.json"
    )

    vocab_size = 0
    special_ids: set[int] = set()

    if model_cfg.is_file():
        cfg = json.loads(model_cfg.read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        if isinstance(tc.get("vocab_size"), int):
            vocab_size = max(vocab_size, tc["vocab_size"])
        for k in ("eos_token_id", "bos_token_id", "pad_token_id"):
            v = tc.get(k, cfg.get(k))
            if isinstance(v, int) and v >= 0:
                special_ids.add(v)
            elif isinstance(v, list):
                special_ids.update(x for x in v if isinstance(x, int) and x >= 0)

    if tok_json.is_file() and tok_json.suffix == ".json":
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        model_vocab = data.get("model", {}).get("vocab", {})
        if isinstance(model_vocab, dict) and model_vocab:
            vocab_size = max(vocab_size, max(model_vocab.values()) + 1)
        for added in data.get("added_tokens", []):
            if isinstance(added, dict) and isinstance(added.get("id"), int):
                tid = added["id"]
                vocab_size = max(vocab_size, tid + 1)
                if added.get("special", False) or str(added.get("content", "")).startswith("<|"):
                    special_ids.add(tid)

    if cfg_json.is_file():
        tcfg = json.loads(cfg_json.read_text(encoding="utf-8"))
        added_dec = tcfg.get("added_tokens_decoder", {})
        if isinstance(added_dec, dict):
            for k, v in added_dec.items():
                if k.isdigit():
                    tid = int(k)
                    vocab_size = max(vocab_size, tid + 1)
                    if isinstance(v, dict) and (
                        v.get("special", False) or str(v.get("content", "")).startswith("<|")
                    ):
                        special_ids.add(tid)

    hf_tok = None
    try:
        from transformers import AutoTokenizer  # type: ignore

        load_target = tokenizer_path if tokenizer_path.is_dir() else tokenizer_path.parent
        hf_tok = AutoTokenizer.from_pretrained(str(load_target), trust_remote_code=False)
        vocab_size = max(vocab_size, len(hf_tok))
        special_ids.update(
            tid for tid in getattr(hf_tok, "all_special_ids", []) if isinstance(tid, int) and tid >= 0
        )
    except Exception:
        hf_tok = None

    if vocab_size <= 0:
        vocab_size = DEFAULT_TARGET_VOCAB_SIZE

    valid_special = sorted(tid for tid in special_ids if 0 <= tid < vocab_size)
    return vocab_size, valid_special, hf_tok


def build_d2t_mapping(
    token_counts: collections.Counter[int],
    draft_vocab_size: int,
    target_vocab_size: int,
    pinned_ids: Sequence[int] = (),
) -> tuple[list[int], dict[str, float | int]]:
    """Select `draft_vocab_size` unique sorted target token IDs.

    Priority order:
      1. `pinned_ids` (special/control tokens: EOS, thinking tags, tool tags).
      2. Corpus tokens ordered by descending frequency (ties broken by lower ID).
      3. Backfill remaining slots with lowest unseen token IDs (BPE merge-rank
         order — in Qwen BPE, lower token IDs correspond to higher pretraining
         merge frequency).
    """
    if draft_vocab_size <= 0 or draft_vocab_size > target_vocab_size:
        raise ValueError(
            f"draft_vocab_size ({draft_vocab_size}) must be in [1, target_vocab_size={target_vocab_size}]"
        )
    if draft_vocab_size % ALIGN_MULTIPLE != 0:
        raise ValueError(
            f"draft_vocab_size ({draft_vocab_size}) must be a multiple of {ALIGN_MULTIPLE} "
            "for aligned GPU lm_head GEMM tiles"
        )

    selected: list[int] = []
    seen: set[int] = set()

    for tid in pinned_ids:
        if 0 <= tid < target_vocab_size and tid not in seen:
            selected.append(tid)
            seen.add(tid)
            if len(selected) == draft_vocab_size:
                break

    if len(selected) < draft_vocab_size and token_counts:
        ranked = sorted(
            ((tid, cnt) for tid, cnt in token_counts.items() if 0 <= tid < target_vocab_size and cnt > 0),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for tid, _ in ranked:
            if tid not in seen:
                selected.append(tid)
                seen.add(tid)
                if len(selected) == draft_vocab_size:
                    break

    if len(selected) < draft_vocab_size:
        for tid in range(target_vocab_size):
            if tid not in seen:
                selected.append(tid)
                seen.add(tid)
                if len(selected) == draft_vocab_size:
                    break

    assert len(selected) == draft_vocab_size
    selected.sort()

    total_tokens = sum(cnt for tid, cnt in token_counts.items() if 0 <= tid < target_vocab_size)
    covered_tokens = sum(token_counts[tid] for tid in selected if tid in token_counts)
    coverage = (covered_tokens / total_tokens) if total_tokens > 0 else 0.0
    stats = {
        "draft_vocab_size": draft_vocab_size,
        "target_vocab_size": target_vocab_size,
        "pinned_count": sum(1 for tid in pinned_ids if 0 <= tid < target_vocab_size),
        "corpus_total_tokens": total_tokens,
        "corpus_unique_tokens": sum(1 for c in token_counts.values() if c > 0),
        "corpus_covered_tokens": covered_tokens,
        "corpus_coverage_pct": round(100.0 * coverage, 4),
    }
    return selected, stats


def write_d2t_bin(path: Path, d2t: Sequence[int], target_vocab_size: int) -> None:
    """Write `d2t.bin` matching the dragha_engine C4 binary contract."""
    draft_vocab_size = len(d2t)
    if draft_vocab_size == 0 or draft_vocab_size > target_vocab_size:
        raise ValueError(f"invalid draft_vocab_size={draft_vocab_size} for target={target_vocab_size}")
    prev = -1
    for tid in d2t:
        if tid <= prev or tid >= target_vocab_size:
            raise ValueError(f"d2t must be strictly increasing in [0, {target_vocab_size}), saw {tid} after {prev}")
        prev = tid
    path.parent.mkdir(parents=True, exist_ok=True)
    header = HEADER_STRUCT.pack(MAGIC, FORMAT_VERSION, draft_vocab_size, target_vocab_size)
    payload = struct.pack(f"<{draft_vocab_size}i", *d2t)
    path.write_bytes(header + payload)


def read_d2t_bin(path: Path) -> tuple[list[int], int]:
    """Read and validate a `d2t.bin` file, returning `(d2t_ids, target_vocab_size)`."""
    raw = path.read_bytes()
    if len(raw) < HEADER_STRUCT.size:
        raise ValueError(f"{path}: truncated header ({len(raw)} bytes)")
    magic, version, draft_v, target_v = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}, expected {MAGIC!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported version {version}, expected {FORMAT_VERSION}")
    expected_bytes = HEADER_STRUCT.size + draft_v * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"{path}: size mismatch ({len(raw)} != {expected_bytes})")
    ids = list(struct.unpack_from(f"<{draft_v}i", raw, HEADER_STRUCT.size))
    if any(i < 0 or i >= target_v for i in ids):
        raise ValueError(f"{path}: token id out of range [0, {target_v})")
    if any(ids[i] >= ids[i + 1] for i in range(len(ids) - 1)):
        raise ValueError(f"{path}: token ids are not strictly increasing")
    return ids, target_v


def run_self_test() -> int:
    """Stdlib-only verification of binary format, frequency ranking, and pinning."""
    counts = collections.Counter({5000: 120, 12345: 80, 99999: 40, 248077: 15, 7: 3})
    pinned = [248044, 248045, 248077]
    d2t, stats = build_d2t_mapping(
        token_counts=counts,
        draft_vocab_size=256,
        target_vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
        pinned_ids=pinned,
    )
    assert len(d2t) == 256
    assert all(p in d2t for p in pinned), "pinned special tokens missing"
    assert all(t in d2t for t in counts), "all frequent corpus tokens should be selected"
    assert stats["corpus_coverage_pct"] == 100.0
    assert d2t == sorted(set(d2t)), "d2t must be sorted and unique"

    with tempfile.TemporaryDirectory() as tmp:
        bin_path = Path(tmp) / "d2t.bin"
        write_d2t_bin(bin_path, d2t, DEFAULT_TARGET_VOCAB_SIZE)
        assert bin_path.stat().st_size == 16 + 256 * 4
        loaded, loaded_target_v = read_d2t_bin(bin_path)
        assert loaded == d2t
        assert loaded_target_v == DEFAULT_TARGET_VOCAB_SIZE

        # Verify JSONL extractor on both chat and plain-text records.
        corpus_path = Path(tmp) / "sample.jsonl"
        corpus_path.write_text(
            json.dumps({"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]})
            + "\n"
            + json.dumps({"text": "fn main() {}"})
            + "\n",
            encoding="utf-8",
        )
        texts = list(_extract_texts_from_jsonl(corpus_path, max_samples=None))
        assert texts == ["hello", "world", "fn main() {}"]

    print(
        f"[calibrate_draft_vocab] self-test PASS: header=16B magic={MAGIC.decode()} "
        f"draft_V=256 target_V={DEFAULT_TARGET_VOCAB_SIZE} coverage={stats['corpus_coverage_pct']}%"
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build frequency-calibrated hot-vocab d2t.bin for dragha_engine MTP / DFlash 2."
    )
    p.add_argument("--self-test", action="store_true", help="Run stdlib-only self-test and exit.")
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="HF checkpoint directory or tokenizer.json path.",
    )
    p.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional JSONL corpus for frequency calibration (falls back to BPE rank order if omitted).",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on JSONL lines read from --corpus.",
    )
    p.add_argument(
        "--draft-vocab-size",
        type=int,
        default=DEFAULT_DRAFT_VOCAB_SIZE,
        help=f"Hot draft vocabulary size (multiple of {ALIGN_MULTIPLE}; default {DEFAULT_DRAFT_VOCAB_SIZE}).",
    )
    p.add_argument(
        "--target-vocab-size",
        type=int,
        default=None,
        help=f"Override target vocab size (inferred from tokenizer/config, default {DEFAULT_TARGET_VOCAB_SIZE}).",
    )
    p.add_argument(
        "--pin-token-id",
        type=int,
        action="append",
        default=[],
        help="Extra target token IDs to always pin in the draft vocabulary (repeatable).",
    )
    p.add_argument("--out", type=Path, default=None, help="Output path for d2t.bin.")
    p.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON metadata sidecar path (stats + optional token list).",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.out is None:
        raise SystemExit("--out <path/to/d2t.bin> is required (or pass --self-test)")

    inferred_vocab = DEFAULT_TARGET_VOCAB_SIZE
    pinned: list[int] = list(args.pin_token_id)
    hf_tok = None
    if args.tokenizer is not None:
        inferred_vocab, special_ids, hf_tok = _load_tokenizer_info(args.tokenizer)
        pinned.extend(special_ids)

    target_vocab_size = args.target_vocab_size or inferred_vocab
    counts: collections.Counter[int] = collections.Counter()

    if args.corpus is not None:
        if hf_tok is None:
            raise SystemExit(
                "--corpus requires `transformers` + `--tokenizer <model_dir>` to tokenize text."
            )
        for text in _extract_texts_from_jsonl(args.corpus, args.max_samples):
            ids = hf_tok.encode(text, add_special_tokens=False)
            counts.update(ids)

    d2t, stats = build_d2t_mapping(
        token_counts=counts,
        draft_vocab_size=args.draft_vocab_size,
        target_vocab_size=target_vocab_size,
        pinned_ids=pinned,
    )
    write_d2t_bin(args.out, d2t, target_vocab_size)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "format": "dragha_engine_d2t_v1",
                    "bin_path": str(args.out),
                    "stats": stats,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"[calibrate_draft_vocab] wrote {args.out} ({json.dumps(stats)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
