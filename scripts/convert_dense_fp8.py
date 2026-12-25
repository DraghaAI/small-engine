#!/usr/bin/env python3
"""Sprint 35.1.1: persist calibrated dense FP8 E4M3 block-128 sidecars.

One safetensors file per in-scope dense runtime matrix (lm_head, GDN
in_proj_qkvzab/out_proj, full-attention qkv_idx_proj/o_proj) under
dragha_engine_dense_fp8/ in a converted checkpoint copy; originals
hardlinked unchanged for fallback. MTP tensors are out of scope for the
v1 CUDA loader: they are neither planned nor converted, MTP
config/index agreement is not required, and the original MTP tensors
are retained unchanged in the copied shards. Checkpoints relying on
tied embeddings (no explicit lm_head.weight) are rejected: v1 has no
tied lm_head fallback. Keys: dragha_engine_dense_fp8.
prefix + canonical logical key; scale companion .weight ->
.weight_scale_inv. FP8 row-major [N,K], native block-major F32 scales
[ceil(N/128),ceil(K/128)] indexed [N/128,K/128].

Per [128,128] block: base=max(amax/448,1e-12); scale = least-SSE choice
among base and base*exp2(linspace(-0.25,0.97,25)) (E4M3 RN+saturation).
Manifest: calibrated/plain/rowwise-amax metrics + per-tensor gate
(calibrated SSE <= rowwise SSE). Config root marker
dragha_engine_dense_fp8_pack={version:1, format:fp8_e4m3_block128,
scale_layout:nblock_kblock}.

Staging beside output; per-matrix temp file atomically replaced;
completed matrices carry source/output SHA-256 for resume; publish by
atomic rename; existing output never overwritten; source untouched.

Usage: convert_dense_fp8.py SRC OUT --device {cpu,cuda} [--require-gate-pass]
       convert_dense_fp8.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PREFIX = "dragha_engine_dense_fp8."
PACK_KEY = "dragha_engine_dense_fp8_pack"
PACK_MARKER = {"version": 1, "format": "fp8_e4m3_block128", "scale_layout": "nblock_kblock"}
MANIFEST = "dragha_engine_dense_fp8_manifest.json"
INDEX = "model.safetensors.index.json"
SIDECAR_DIR = "dragha_engine_dense_fp8"
STAGING_SUFFIX = ".dragha_engine_dense_fp8_staging"
BLOCK = 128
FP8_MAX = 448.0
SCALE_MIN = 1e-12
BATCH_ELEMENTS = 1 << 20
EXP_START, EXP_END, EXP_N = -0.25, 0.97, 25

def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]

FACTORS = [1.0] + [_f32(2.0 ** (EXP_START + i * (EXP_END - EXP_START) / (EXP_N - 1)))
                   for i in range(EXP_N)]
DTYPE_SIZES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4,
               "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
               "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1}
GDN_FUSED, GDN_OUT = "linear_attn.in_proj_qkvzab.weight", "linear_attn.out_proj.weight"
GDN_PARTS = ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
             "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight")
QSA_FUSED, QSA_OUT = "self_attn.qkv_idx_proj.weight", "self_attn.o_proj.weight"
QSA_PARTS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
             "self_attn.v_proj.weight", "self_attn.indexer.index_qk_proj.weight")

class ConversionError(Exception): pass
class GateFailure(Exception): pass

def _ceil(a, b):
    return -(-a // b)


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False

def _sha256_range(path: Path, start: int, end: int) -> str:
    h = hashlib.sha256()
    left = end - start
    with open(path, "rb") as fh:
        fh.seek(start)
        while left > 0:
            chunk = fh.read(min(1 << 20, left))
            if not chunk:
                raise ConversionError(f"short read hashing {path}")
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()

def _load_json(path: Path, what: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"cannot read {what} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"{what} {path} must be a JSON object")
    return value

def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / ("." + path.name + f".tmp-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)

def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass

def _build_lut() -> list:
    lut = []
    for byte in range(256):
        exp, mant = (byte >> 3) & 0x0F, byte & 0x07
        v = (mant / 8.0) * 2.0 ** -6 if exp == 0 else math.nan if (exp, mant) == (15, 7) else (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
        lut.append(-v if byte & 0x80 else v)
    return lut

LUT = _build_lut()

# Safetensors headers + source checkpoint

@dataclass
class Entry:
    dtype: str
    shape: tuple
    start: int
    end: int

@dataclass
class Shard:
    rel: str
    path: Path
    entries: dict
    header_sha256: str

def parse_shard(path: Path, rel: str) -> Shard:
    size = path.stat().st_size
    with open(path, "rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise ConversionError(f"shard {rel} too short for safetensors header")
        (hlen,) = struct.unpack("<Q", prefix)
        if hlen <= 0 or 8 + hlen > size:
            raise ConversionError(f"shard {rel} invalid header length {hlen}")
        hbytes = fh.read(hlen)
    try:
        header = json.loads(hbytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConversionError(f"shard {rel} invalid header: {exc}") from exc
    if not isinstance(header, dict):
        raise ConversionError(f"shard {rel} header must be an object")
    data_start = 8 + hlen
    entries = {}
    for name, raw in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(raw, dict):
            raise ConversionError(f"shard {rel} tensor {name!r} header must be an object")
        dtype, shape, offs = raw.get("dtype"), raw.get("shape"), raw.get("data_offsets")
        if dtype not in DTYPE_SIZES:
            raise ConversionError(f"shard {rel} tensor {name!r} unsupported dtype {dtype!r}")
        bad = lambda xs: not isinstance(xs, list) or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in xs)
        if bad(shape) or not isinstance(offs, list) or len(offs) != 2 or bad(offs):
            raise ConversionError(f"shard {rel} tensor {name!r} invalid shape/offsets {shape!r} {offs!r}")
        count = 1
        for d in shape:
            count *= d
        if offs[1] - offs[0] != count * DTYPE_SIZES[dtype] or offs[1] > size - data_start:
            raise ConversionError(f"shard {rel} tensor {name!r} byte range invalid for {dtype} {shape}")
        entries[name] = Entry(dtype, tuple(shape), data_start + offs[0], data_start + offs[1])
    return Shard(rel, path, entries, hashlib.sha256(prefix + hbytes).hexdigest())

class Source:
    def __init__(self, root: Path):
        self.root = root.resolve()
        if not self.root.is_dir():
            raise ConversionError(f"source {root} is not a directory")
        cfg_path = self.root / "config.json"
        if not cfg_path.is_file():
            raise ConversionError(f"source {self.root} missing config.json")
        self.config = _load_json(cfg_path, "config")
        nested = self.config.get("text_config")
        # Match Rust: a dict text_config always wins, even when the root
        # also carries (possibly stale) backbone fields.
        self.effective = nested if isinstance(nested, dict) else self.config
        idx_path = self.root / INDEX
        if not idx_path.is_file():
            raise ConversionError(f"source {self.root} missing {INDEX} (indexed checkpoint required)")
        self.index_top = _load_json(idx_path, "index")
        wmap = self.index_top.get("weight_map")
        if not isinstance(wmap, dict) or not wmap or any(not isinstance(v, str) for v in wmap.values()):
            raise ConversionError(f"{idx_path} missing non-empty weight_map of shard strings")
        self.weight_map = dict(wmap)
        self.shards = {}
        for rel in sorted(set(wmap.values())):
            if os.path.isabs(rel):
                raise ConversionError(f"shard path {rel!r} must be relative")
            p = (self.root / rel).resolve()
            if not _inside(p, self.root):
                raise ConversionError(f"shard path {rel!r} escapes checkpoint")
            if not p.is_file():
                raise ConversionError(f"weight_map references missing shard {rel!r}")
            self.shards[rel] = parse_shard(p, rel)
        by_shard = {}
        for name, rel in self.weight_map.items():
            by_shard.setdefault(rel, set()).add(name)
        for rel, names in by_shard.items():
            if names != set(self.shards[rel].entries):
                raise ConversionError(f"shard {rel!r} weight_map/header tensor mismatch")
        self.available = set(self.weight_map)

    def resolve(self, canonical) -> Optional[str]:
        found = [v for v in dict.fromkeys((canonical, "model." + canonical,
                "language_model." + canonical, "model.language_model." + canonical)) if v in self.available]
        if len(found) > 1:
            raise ConversionError(f"ambiguous aliases for {canonical!r}: {found}")
        return found[0] if found else None

    def require(self, canonical, context):
        found = self.resolve(canonical)
        if found is None:
            raise ConversionError(f"incomplete checkpoint: missing {context} (canonical {canonical!r})")
        return found

    def entry(self, actual):
        return self.shards[self.weight_map[actual]].entries[actual]

def _pos_int(cfg, key):
    v = cfg.get(key)
    if v is None:
        return None
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        raise ConversionError(f"config.{key} must be a positive integer, got {v!r}")
    return v

# Scope planning (config layer_types + names.rs fusions/aliases)

@dataclass
class Segment:
    actual: str
    shard_rel: str
    row_start: int
    rows: int
    entry: Entry

@dataclass
class Planned:
    canonical: str
    segments: list
    kind: str
    shape: tuple

    @property
    def n(self): return self.shape[0]
    @property
    def k(self): return self.shape[1]
    @property
    def numel(self): return self.n * self.k

    @property
    def scale_shape(self): return (_ceil(self.n, BLOCK), _ceil(self.k, BLOCK))
    @property
    def sidecar_key(self): return PREFIX + self.canonical
    @property
    def scale_key(self):
        base = self.canonical[:-7] if self.canonical.endswith(".weight") else self.canonical
        return PREFIX + base + ".weight_scale_inv"
    @property
    def output_file(self): return f"{SIDECAR_DIR}/{self.canonical}.safetensors"

def _segments(src: Source, actuals, ctx):
    out, rows0, cols = [], 0, None
    for actual in actuals:
        e = src.entry(actual)
        if e.dtype != "BF16":
            raise ConversionError(f"{ctx}: source {actual!r} must be BF16, got {e.dtype}")
        if len(e.shape) != 2 or e.shape[0] <= 0 or e.shape[1] <= 0:
            raise ConversionError(f"{ctx}: source {actual!r} must be 2D non-empty, got {list(e.shape)}")
        if cols is None:
            cols = e.shape[1]
        elif e.shape[1] != cols:
            raise ConversionError(f"{ctx}: fused sources disagree on K at {actual!r}")
        out.append(Segment(actual, src.weight_map[actual], rows0, e.shape[0], e))
        rows0 += e.shape[0]
    return out

def _direct(src, canonical, hidden, check_k, kind="direct"):
    actual = src.require(canonical, canonical)
    segs = _segments(src, [actual], canonical)
    if check_k and hidden is not None and segs[0].entry.shape[1] != hidden:
        raise ConversionError(f"{canonical}: K={segs[0].entry.shape[1]} != config hidden_size={hidden}")
    return Planned(canonical, segs, kind, segs[0].entry.shape)

def _fused(src, prefix, fused_suffix, parts, hidden):
    ctx = f"{prefix}.{fused_suffix}"
    native = src.resolve(ctx)
    if native is not None:
        segs, kind = _segments(src, [native], ctx), "native_fused"
    else:
        actuals, missing = [], []
        for suffix in parts:
            found = src.resolve(f"{prefix}.{suffix}")
            (actuals if found else missing).append(found or f"{prefix}.{suffix}")
        if missing:
            raise ConversionError(f"incomplete checkpoint: cannot assemble {ctx!r}; missing part(s) {missing}")
        segs, kind = _segments(src, actuals, ctx), "fused_from_parts"
    if hidden is not None and segs[0].entry.shape[1] != hidden:
        raise ConversionError(f"{ctx}: input-projection K={segs[0].entry.shape[1]} != config hidden_size={hidden}")
    return Planned(ctx, segs, kind, (sum(s.rows for s in segs), segs[0].entry.shape[1]))

def _infer_kind(src, prefix):
    gdn = any(src.resolve(f"{prefix}.{s}") for s in (GDN_FUSED, GDN_PARTS[0], GDN_OUT))
    qsa = any(src.resolve(f"{prefix}.{s}") for s in (QSA_FUSED, QSA_PARTS[0], QSA_OUT))
    if gdn and not qsa:
        return "linear_attention"
    if qsa and not gdn:
        return "full_attention"
    raise ConversionError(f"cannot infer layer type for {prefix!r} (gdn={gdn}, qsa={qsa})")

def _plan_layer(src, prefix, kind, hidden):
    if kind == "linear_attention":
        return [_fused(src, prefix, GDN_FUSED, GDN_PARTS, hidden),
                _direct(src, f"{prefix}.{GDN_OUT}", hidden, False)]
    if kind == "full_attention":
        return [_fused(src, prefix, QSA_FUSED, QSA_PARTS, hidden),
                _direct(src, f"{prefix}.{QSA_OUT}", hidden, False)]
    raise ConversionError(f"{prefix}: unsupported layer kind {kind!r}")

def plan_scope(src: Source):
    cfg = src.effective
    n_layer = _pos_int(cfg, "num_hidden_layers")
    if n_layer is None:
        raise ConversionError("config missing num_hidden_layers")
    hidden, vocab = _pos_int(cfg, "hidden_size"), _pos_int(cfg, "vocab_size")
    types = cfg.get("layer_types")
    if types is None:
        kinds = [None] * n_layer
    else:
        if not isinstance(types, list) or len(types) != n_layer:
            raise ConversionError(f"config layer_types must have length {n_layer}")
        for i, t in enumerate(types):
            if t not in ("linear_attention", "full_attention"):
                raise ConversionError(f"config layer_types[{i}] unsupported: {t!r}")
        kinds = types
    # MTP is intentionally out of scope for the v1 CUDA loader: do not
    # plan/convert mtp.* and do not require config/index MTP counts to
    # agree. Source MTP tensors are retained unchanged via _materialize.
    planned = []
    for i in range(n_layer):
        planned.extend(_plan_layer(src, f"layers.{i}", kinds[i] or _infer_kind(src, f"layers.{i}"), hidden))
    if src.resolve("lm_head.weight") is not None:
        lm = _direct(src, "lm_head.weight", hidden, True)
    elif cfg.get("tie_word_embeddings") is True:
        raise ConversionError(
            "unsupported tied embeddings: checkpoint has no explicit lm_head.weight "
            "(tie_word_embeddings=true) and the v1 runtime has no tied lm_head FP8 "
            "fallback; provide an untied checkpoint with a separate lm_head.weight")
    else:
        raise ConversionError("incomplete checkpoint: missing lm_head.weight")
    if vocab is not None and lm.n != vocab:
        raise ConversionError(f"lm_head.weight N={lm.n} != config vocab_size={vocab}")
    planned.append(lm)
    if len({p.canonical for p in planned}) != len(planned):
        raise ConversionError("duplicate planned tensors")
    return planned

def matrix_header(item: Planned):
    """(header_bytes, scale_rel_offset, total_data_bytes) for one matrix file."""
    entries = {"__metadata__": {"format": PACK_MARKER["format"],
                                "scale_layout": PACK_MARKER["scale_layout"],
                                "version": str(PACK_MARKER["version"])}}
    entries[item.sidecar_key] = {"dtype": "F8_E4M3", "shape": [item.n, item.k],
                                 "data_offsets": [0, item.numel]}
    sbytes = item.scale_shape[0] * item.scale_shape[1] * 4
    entries[item.scale_key] = {"dtype": "F32", "shape": list(item.scale_shape),
                               "data_offsets": [item.numel, item.numel + sbytes]}
    hj = json.dumps(entries, separators=(",", ":")).encode()
    return struct.pack("<Q", len(hj)) + hj, item.numel, item.numel + sbytes

def plan_chunks(n, k):
    if k * BLOCK <= BATCH_ELEMENTS:
        rows_per = max(BLOCK, (BATCH_ELEMENTS // k // BLOCK) * BLOCK)
        cols_per = k
    else:
        rows_per = BLOCK
        cols_per = max(BLOCK, (BATCH_ELEMENTS // BLOCK // BLOCK) * BLOCK)
    return [(r0, min(n, r0 + rows_per), c0, min(k, c0 + cols_per))
            for r0 in range(0, n, rows_per) for c0 in range(0, k, cols_per)]

class Reader:
    """Reads fused BF16 chunks (segments concatenated along rows)."""

    def __init__(self, src: Source, item: Planned):
        self.item, self.k = item, item.k
        self.paths = {rel: s.path for rel, s in src.shards.items()}
        self.handles = {}

    def close(self):
        for fh in self.handles.values():
            fh.close()
        self.handles.clear()

    def _fh(self, rel):
        if rel not in self.handles:
            self.handles[rel] = open(self.paths[rel], "rb")
        return self.handles[rel]

    def read(self, r0, r1, c0, c1) -> bytes:
        out = bytearray()
        for seg in self.item.segments:
            lo, hi = max(r0, seg.row_start), min(r1, seg.row_start + seg.rows)
            if lo >= hi:
                continue
            fh = self._fh(seg.shard_rel)
            if c0 == 0 and c1 == self.k:
                fh.seek(seg.entry.start + (lo - seg.row_start) * self.k * 2)
                data = fh.read((hi - lo) * self.k * 2)
                if len(data) != (hi - lo) * self.k * 2:
                    raise ConversionError(f"short read from {seg.actual!r}")
                out += data
            else:
                for row in range(lo, hi):
                    fh.seek(seg.entry.start + ((row - seg.row_start) * self.k + c0) * 2)
                    data = fh.read((c1 - c0) * 2)
                    if len(data) != (c1 - c0) * 2:
                        raise ConversionError(f"short read from {seg.actual!r}")
                    out += data
        if len(out) != (r1 - r0) * (c1 - c0) * 2:
            raise ConversionError(f"read size mismatch for {self.item.canonical!r}")
        return bytes(out)

def build_metrics(item: Planned, block_sse, plain_sse, row_sse, sum_x2):
    def stats(sse):
        return {"sse": sse, "mse": sse / item.numel,
                "rel_mse": sse / sum_x2 if sum_x2 > 0 else 0.0}
    ratio = block_sse / row_sse if row_sse > 0 else (1.0 if block_sse == 0 else None)
    return {"calibrated_block128": stats(block_sse), "plain_block128_amax": stats(plain_sse),
            "rowwise_amax_baseline": stats(row_sse),
            "ratio_calibrated_over_rowwise": ratio, "gate_pass": block_sse <= row_sse}

# Backends: torch float8_e4m3fn, or numpy on CPU

class TorchBackend:

    def __init__(self, device):
        try:
            import torch
        except Exception as exc:
            raise ConversionError(f"--device {device} requires PyTorch float8_e4m3fn; import failed: {exc}") from exc
        self.torch = torch
        if not hasattr(torch, "float8_e4m3fn"):
            raise ConversionError("torch has no float8_e4m3fn dtype")
        if device == "cuda":
            if not torch.cuda.is_available():
                raise ConversionError("--device cuda but CUDA is unavailable in this torch install")
            self.dev = torch.device("cuda", 0)
            self.dev_name = torch.cuda.get_device_name(0)
        else:
            self.dev, self.dev_name = torch.device("cpu"), None
        self.requested = device
        try:
            q = torch.tensor([0.0, 1.0, 448.0, 1000.0], device=self.dev).to(torch.float8_e4m3fn)
            vals = q.float().cpu().tolist()
            raw = q.cpu().view(torch.uint8).tolist()
        except Exception as exc:
            raise ConversionError(f"torch float8_e4m3fn cast/view failed on {self.dev}: {exc}") from exc
        if vals[2:] != [448.0, 448.0] or raw[0] != 0:
            raise ConversionError(f"torch float8_e4m3fn saturating probe failed: {vals} {raw}")

    def describe(self):
        return {"kind": "torch", "torch_version": str(getattr(self.torch, "__version__", "?")), "device": str(self.dev),
                "device_requested": self.requested, "cuda_device_name": self.dev_name, "fp8_dtype": "float8_e4m3fn (torch cast)"}

    def _f32(self, data, rows, cols):
        t = self.torch
        return t.frombuffer(bytearray(data), dtype=t.uint16).view(t.bfloat16).reshape(rows, cols).to(self.dev).float()

    def _row_amax(self, reader):
        n, k = reader.item.shape
        per = max(1, BATCH_ELEMENTS // k)
        out = []
        for r0 in range(0, n, per):
            r1 = min(n, r0 + per)
            out.extend(float(v) for v in self._f32(reader.read(r0, r1, 0, k), r1 - r0, k).abs().amax(dim=1).cpu().tolist())
        return out

    def process(self, reader, write_chunk):
        t = self.torch
        item = reader.item
        n, k = item.shape
        nb_all, kb_all = item.scale_shape
        row_amax = self._row_amax(reader)
        scales = t.zeros((nb_all, kb_all), dtype=t.float32)
        block_sse = plain_sse = row_sse = sum_x2 = 0.0
        scale_lo, scale_hi, scale_sum = math.inf, -math.inf, 0.0
        factors = t.tensor(FACTORS, dtype=t.float32, device=self.dev)
        for r0, r1, c0, c1 in plan_chunks(n, k):
            x = self._f32(reader.read(r0, r1, c0, c1), r1 - r0, c1 - c0)
            if not bool(t.isfinite(x).all().item()):
                raise ConversionError(f"{item.canonical!r} contains non-finite BF16 values")
            sum_x2 += float((x.double() * x.double()).sum().item())
            rows_c, cols_c = r1 - r0, c1 - c0
            nb, kb = _ceil(rows_c, BLOCK), _ceil(cols_c, BLOCK)
            padded = x
            if nb * BLOCK != rows_c or kb * BLOCK != cols_c:
                padded = t.nn.functional.pad(x, (0, kb * BLOCK - cols_c, 0, nb * BLOCK - rows_c))
            xb = padded.reshape(nb, BLOCK, kb, BLOCK).permute(0, 2, 1, 3).contiguous()
            base = t.clamp(xb.abs().amax(dim=(2, 3)) / FP8_MAX, min=SCALE_MIN)
            best_sse = t.full_like(base, math.inf)
            best_scale, best_plain = base.clone(), None
            for f in factors:
                s4 = (base * f).reshape(nb, kb, 1, 1)
                sse = (((xb / s4).to(t.float8_e4m3fn).float() * s4 - xb) ** 2).sum(dim=(2, 3))
                if best_plain is None:
                    best_plain = sse.clone()
                better = sse < best_sse
                if bool(better.any().item()):
                    best_sse = t.where(better, sse, best_sse)
                    best_scale = t.where(better, base * f, best_scale)
            q = (xb / best_scale.reshape(nb, kb, 1, 1)).to(t.float8_e4m3fn)
            write_chunk(r0, c0, q.permute(0, 2, 1, 3).reshape(nb * BLOCK, kb * BLOCK)
                        [:rows_c, :cols_c].contiguous().cpu().view(t.uint8).numpy().tobytes(), rows_c, cols_c)
            # Match numpy/runtime: rs = max(row_amax / 448, 1e-12); q(x/rs) * rs.
            rs = t.clamp(t.tensor(row_amax[r0:r1], dtype=t.float32, device=self.dev).reshape(-1, 1) / FP8_MAX,
                         min=SCALE_MIN)
            row_sse += float((((x / rs).to(t.float8_e4m3fn).float() * rs - x) ** 2).double().sum().item())
            block_sse += float(best_sse.double().sum().item())
            plain_sse += float(best_plain.double().sum().item())
            scales[r0 // BLOCK:r0 // BLOCK + nb, c0 // BLOCK:c0 // BLOCK + kb] = best_scale.detach().cpu()
            bs = best_scale.detach().cpu()
            scale_lo, scale_hi = min(scale_lo, float(bs.min().item())), max(scale_hi, float(bs.max().item()))
            scale_sum += float(bs.double().sum().item())
        metrics = build_metrics(item, block_sse, plain_sse, row_sse, sum_x2)
        metrics.update(scale_min=scale_lo, scale_max=scale_hi,
                       scale_mean=scale_sum / (item.scale_shape[0] * item.scale_shape[1]))
        return metrics, scales.numpy().tobytes()

class NumpyBackend:

    def __init__(self):
        import numpy as np
        self.np = np
        self.lut = np.array(LUT, dtype=np.float32)
        self.pos_codes = np.arange(0x7F, dtype=np.uint8)
        self.pos_vals = self.lut[self.pos_codes]
        self.requested = "cpu"

    def describe(self):
        return {"kind": "numpy", "numpy_version": self.np.__version__, "device": "cpu", "device_requested": "cpu",
                "cuda_device_name": None, "fp8_dtype": "float8_e4m3fn (numpy nearest-grid RN-even saturating)"}

    def _encode(self, x):
        np = self.np
        a = np.minimum(np.abs(x), np.float32(FP8_MAX))
        idx = np.clip(np.searchsorted(self.pos_vals, a), 1, len(self.pos_vals) - 1)
        lo_c, hi_c = self.pos_codes[idx - 1], self.pos_codes[idx]
        dlo, dhi = a - self.pos_vals[idx - 1], self.pos_vals[idx] - a
        hi = (dhi < dlo) | ((dhi == dlo) & (hi_c % 2 == 0))
        sign = np.signbit(x).astype(np.uint8) << np.uint8(7)
        return np.where(hi, hi_c, lo_c) | sign

    def _f32(self, data, rows, cols):
        np = self.np
        words = np.frombuffer(data, dtype="<u2").astype(np.uint32) << np.uint32(16)
        return words.view(np.float32).reshape(rows, cols)

    def _row_amax(self, reader):
        np = self.np
        n, k = reader.item.shape
        per = max(1, BATCH_ELEMENTS // k)
        out = []
        for r0 in range(0, n, per):
            r1 = min(n, r0 + per)
            out.append(np.abs(self._f32(reader.read(r0, r1, 0, k), r1 - r0, k)).max(axis=1))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def process(self, reader, write_chunk):
        np = self.np
        item = reader.item
        n, k = item.shape
        nb_all, kb_all = item.scale_shape
        row_amax = self._row_amax(reader)
        scales = np.zeros((nb_all, kb_all), dtype=np.float32)
        block_sse = plain_sse = row_sse = sum_x2 = 0.0
        for r0, r1, c0, c1 in plan_chunks(n, k):
            x = self._f32(reader.read(r0, r1, c0, c1), r1 - r0, c1 - c0)
            if not bool(np.isfinite(x).all()):
                raise ConversionError(f"{item.canonical!r} contains non-finite BF16 values")
            sum_x2 += float((x.astype(np.float64) ** 2).sum())
            rows_c, cols_c = r1 - r0, c1 - c0
            nb, kb = _ceil(rows_c, BLOCK), _ceil(cols_c, BLOCK)
            padded = np.pad(x, ((0, nb * BLOCK - rows_c), (0, kb * BLOCK - cols_c)))
            xb = padded.reshape(nb, BLOCK, kb, BLOCK).transpose(0, 2, 1, 3)
            base = np.maximum(np.abs(xb).max(axis=(2, 3)) / np.float32(FP8_MAX), np.float32(SCALE_MIN)).astype(np.float32)
            best_sse = np.full(base.shape, np.inf, dtype=np.float64)
            best_scale, best_plain = base.copy(), None
            for f in FACTORS:
                s4 = (base * np.float32(f)).reshape(nb, kb, 1, 1)
                qf = self.lut[self._encode(xb / s4)] * s4
                sse = ((qf - xb).astype(np.float64) ** 2).sum(axis=(2, 3))
                if best_plain is None:
                    best_plain = sse.copy()
                better = sse < best_sse
                if better.any():
                    best_sse[better] = sse[better]
                    best_scale[better] = (base * np.float32(f))[better]
            codes = self._encode(xb / best_scale.reshape(nb, kb, 1, 1))
            write_chunk(r0, c0, codes.transpose(0, 2, 1, 3).reshape(nb * BLOCK, kb * BLOCK)[:rows_c, :cols_c].tobytes(), rows_c, cols_c)
            rs = np.maximum(row_amax[r0:r1] / np.float32(FP8_MAX), np.float32(SCALE_MIN)).reshape(-1, 1).astype(np.float32)
            row_sse += float((((self.lut[self._encode(x / rs)] * rs) - x).astype(np.float64) ** 2).sum())
            block_sse += float(best_sse.sum())
            plain_sse += float(best_plain.sum())
            scales[r0 // BLOCK:r0 // BLOCK + nb, c0 // BLOCK:c0 // BLOCK + kb] = best_scale
        metrics = build_metrics(item, block_sse, plain_sse, row_sse, sum_x2)
        metrics.update(scale_min=float(scales.min()), scale_max=float(scales.max()),
                       scale_mean=float(scales.mean(dtype=np.float64)))
        return metrics, scales.astype("<f4").tobytes()

def create_backend(device):
    if device == "cuda":
        return TorchBackend("cuda")
    try:
        return TorchBackend("cpu")
    except Exception:
        print("warning: torch float8_e4m3fn unavailable on CPU; using numpy fallback", file=sys.stderr)
        try:
            return NumpyBackend()
        except Exception as exc:
            raise ConversionError(f"CPU conversion needs torch float8_e4m3fn or numpy; both unavailable: {exc}") from exc

def algorithm_description():
    return {"algorithm": "calibrated-block128-v1", "block_size": [BLOCK, BLOCK],
            "base_scale": "max(amax/448, 1e-12) float32 per [128,128] block", "candidate_factors": list(FACTORS),
            "candidate_factor_exponents": [EXP_START + i * (EXP_END - EXP_START) / (EXP_N - 1) for i in range(EXP_N)],
            "candidate_rule": "least SSE under E4M3 RN-even saturation; ties keep earliest candidate",
            "plain_block128_baseline": "factor 1.0", "rowwise_baseline": "per-row max(amax_row/448, 1e-12) E4M3 RN+saturation (runtime kernel scheme)"}

# Conversion / staging / publication

def _materialize(src: Source, staging: Path):
    for dirpath, dirnames, filenames in os.walk(src.root):
        dirnames.sort()
        for name in sorted(filenames):
            s = Path(dirpath, name)
            rel = s.relative_to(src.root).as_posix()
            if rel in ("config.json", INDEX, MANIFEST) or rel.startswith(SIDECAR_DIR + "/") \
                    or rel == SIDECAR_DIR + ".safetensors":
                continue
            d = staging / rel
            if d.exists() and d.is_file() and d.stat().st_size == s.stat().st_size:
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)

def _entry(item: Planned):
    return {"canonical_key": item.canonical, "sidecar_key": item.sidecar_key,
            "scale_key": item.scale_key, "source_kind": item.kind,
            "source_tensors": [s.actual for s in item.segments],
            "source_shards": [s.shard_rel for s in item.segments],
            "shape": [item.n, item.k], "scale_shape": list(item.scale_shape),
            "num_elements": item.numel, "output_file": item.output_file, "status": "pending"}

def _is_current(output: Path, src_fp: str, planned):
    try:
        man = _load_json(output / MANIFEST, "manifest")
        cfg = _load_json(output / "config.json", "config")
        idx = _load_json(output / INDEX, "index")
    except ConversionError:
        return False
    if man.get("status") != "complete" or man.get("source_fingerprint") != src_fp or cfg.get(PACK_KEY) != PACK_MARKER:
        return False
    scope = man.get("scope") if isinstance(man.get("scope"), dict) else {}
    tensors = scope.get("tensors")
    if not isinstance(tensors, list):
        return False
    by_canonical = {}
    for entry in tensors:
        if not isinstance(entry, dict) or entry.get("canonical_key") in by_canonical:
            return False
        by_canonical[entry.get("canonical_key")] = entry
    if set(by_canonical) != {p.canonical for p in planned}:
        return False
    wmap = idx.get("weight_map") or {}
    for p in planned:
        entry = by_canonical[p.canonical]
        path = output / p.output_file
        if entry.get("status") != "complete" or entry.get("output_file") != p.output_file \
                or p.sidecar_key not in wmap or p.scale_key not in wmap or not path.is_file():
            return False
        expected = entry.get("output_sha256")
        if not isinstance(expected, str) or not expected:
            return False
        try:
            actual = _sha256_range(path, 0, path.stat().st_size)
        except (ConversionError, OSError):
            return False
        if actual != expected:
            return False
    return True

def convert(source_dir, output_dir, device, require_gate_pass, ple_nf4=False, ple_codebook="nf4"):
    src = Source(Path(source_dir))
    planned = plan_scope(src)
    output = Path(output_dir).resolve()
    if output == src.root:
        raise ConversionError("output must differ from source (source is never modified)")
    if _inside(output, src.root):
        raise ConversionError("output must not be inside source")
    if _inside(src.root, output):
        raise ConversionError("source must not be inside output")
    staging = output.parent / (output.name + STAGING_SUFFIX)
    if _inside(staging.resolve(), src.root):
        raise ConversionError("staging would be inside source; refusing")

    # Fingerprint: config+index bytes, consumed shard headers, consumed tensor content (plan order).
    consumed = list({s.actual: s for item in planned for s in item.segments}.values())
    range_hash = {s.actual: _sha256_range(src.shards[s.shard_rel].path, s.entry.start, s.entry.end)
                  for s in consumed}
    h = hashlib.sha256()
    h.update(b"dragha_engine_dense_fp8/source/v2\0")
    for p in (src.root / "config.json", src.root / INDEX):
        b = p.read_bytes()
        h.update(struct.pack("<Q", len(b)) + b)
    for rel in sorted({s.shard_rel for s in consumed}):
        h.update(f"shard|{rel}|{src.shards[rel].header_sha256}\n".encode())
    for s in consumed:
        h.update(f"tensor|{s.actual}|{s.entry.dtype}|{list(s.entry.shape)}|{range_hash[s.actual]}\n".encode())
    src_fp = h.hexdigest()

    def source_hash(item):
        hh = hashlib.sha256()
        for s in item.segments:
            hh.update(f"{s.actual}|{list(s.entry.shape)}|{range_hash[s.actual]}\n".encode())
        return hh.hexdigest()

    backend = create_backend(device)
    if output.exists() and not output.is_dir():
        raise ConversionError(f"output {output} exists and is not a directory")
    if output.is_dir():
        if _is_current(output, src_fp, planned):
            print(f"already current: {output}")
            return {"status": "already_current"}
        raise ConversionError(f"output {output} already exists (not overwritten); remove it or choose another path")

    completed = {}
    if staging.is_dir():
        sm = staging / MANIFEST
        if sm.is_file():
            old = _load_json(sm, "staging manifest")
            if old.get("source_fingerprint") != src_fp:
                raise ConversionError(f"staging {staging} is for a different source; remove it manually")
            completed = {e.get("canonical_key"): e for e in old.get("scope", {}).get("tensors", []) if e.get("status") == "complete"}
        elif any(staging.iterdir()):
            raise ConversionError(f"staging {staging} exists without manifest; remove it manually")

    manifest = {"artifact": "dragha_engine_dense_fp8_pack", "version": 1, "format": PACK_MARKER["format"],
                "scale_layout": PACK_MARKER["scale_layout"], "block_size": [BLOCK, BLOCK],
                "sidecar_prefix": PREFIX, "config_marker_key": PACK_KEY, "config_marker": PACK_MARKER,
                "status": "in_progress", "source_fingerprint": src_fp,
                "source_fingerprint_algorithm": "sha256(config+index bytes, consumed shard header hashes, consumed tensor content hashes)",
                "algorithm": algorithm_description(),
                "conversion": {"backend": backend.describe(), "batch_elements": BATCH_ELEMENTS,
                               "device_requested": device, "require_gate_pass": bool(require_gate_pass)},
                "scope": {"tensor_count": len(planned), "total_elements": sum(p.numel for p in planned),
                          "tensors": [completed.get(p.canonical, _entry(p)) for p in planned],
                          "excluded": "MTP tensors (mtp.*) are out of scope for the v1 CUDA loader: not planned or "
                                      "converted, and MTP config/index agreement is not validated; original MTP "
                                      "tensors are retained unchanged in the copied checkpoint shards",
                          "source_copies_retained": True}, "gate": None}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)
    (staging / SIDECAR_DIR).mkdir(parents=True, exist_ok=True)
    _materialize(src, staging)
    _write_json(staging / MANIFEST, manifest)

    done = {}
    skipped = 0
    for item in planned:
        prev = completed.get(item.canonical)
        final = staging / item.output_file
        if prev and prev.get("source_sha256") == source_hash(item) and final.is_file() \
                and _sha256_range(final, 0, final.stat().st_size) == prev.get("output_sha256"):
            done[item.canonical] = prev
            skipped += 1
            continue
        header, scale_rel, total = matrix_header(item)
        tmp = final.parent / ("." + final.name + f".tmp-{os.getpid()}")
        reader = Reader(src, item)
        fh = open(tmp, "w+b")
        try:
            fh.write(header)
            fh.truncate(len(header) + total)
            fp8_abs = len(header)

            def write_chunk(r0, c0, data, rows, cols, _item=item, _fh=fh, _abs=fp8_abs):
                if len(data) != rows * cols:
                    raise ConversionError("backend chunk size mismatch")
                if c0 == 0 and cols == _item.k:
                    _fh.seek(_abs + r0 * _item.k)
                    _fh.write(data)
                else:
                    for i in range(rows):
                        _fh.seek(_abs + (r0 + i) * _item.k + c0)
                        _fh.write(data[i * cols:(i + 1) * cols])

            metrics, scales_bytes = backend.process(reader, write_chunk)
            if len(scales_bytes) != item.scale_shape[0] * item.scale_shape[1] * 4:
                raise ConversionError(f"scale byte count mismatch for {item.canonical!r}")
            fh.seek(fp8_abs + scale_rel)
            fh.write(scales_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            fh.close()
            tmp.unlink(missing_ok=True)
            reader.close()
            raise
        fh.close()
        reader.close()
        os.replace(tmp, final)
        _fsync_dir(final.parent)
        entry = _entry(item)
        entry.update({"status": "complete", "metrics": metrics,
                      "source_sha256": source_hash(item),
                      "output_sha256": _sha256_range(final, 0, final.stat().st_size)})
        done[item.canonical] = entry
        manifest["scope"]["tensors"] = [done.get(p.canonical, _entry(p)) for p in planned]
        _write_json(staging / MANIFEST, manifest)
        print(f"[{len(done)}/{len(planned)}] {item.canonical}: "
              f"ratio={metrics['ratio_calibrated_over_rowwise']} pass={metrics['gate_pass']}")
    if skipped:
        print(f"resume: {skipped}/{len(planned)} matrices already complete")
    entries = [done[p.canonical] for p in planned]

    total_sse = sum(e["metrics"]["calibrated_block128"]["sse"] for e in entries)
    total_row = sum(e["metrics"]["rowwise_amax_baseline"]["sse"] for e in entries)
    worst = max((e["metrics"]["ratio_calibrated_over_rowwise"] for e in entries
                 if e["metrics"]["ratio_calibrated_over_rowwise"] is not None), default=None)
    gate = {"name": "calibrated_block128_sse_le_rowwise_sse_per_tensor",
            "pass": all(e["metrics"]["gate_pass"] for e in entries),
            "tensors_passed": sum(e["metrics"]["gate_pass"] for e in entries), "tensors_total": len(entries),
            "worst_ratio_calibrated_over_rowwise": worst,
            "aggregate_sse_ratio_calibrated_over_rowwise": total_sse / total_row if total_row > 0 else (1.0 if total_sse == 0 else None),
            "require_gate_pass": bool(require_gate_pass)}
    manifest["scope"]["tensors"] = entries
    manifest["gate"] = gate
    manifest["status"] = "complete_gate_failed_unpublished" if (require_gate_pass and not gate["pass"]) else "complete"
    _write_json(staging / MANIFEST, manifest)
    if require_gate_pass and not gate["pass"]:
        raise GateFailure(f"gate failed {gate['tensors_passed']}/{gate['tensors_total']} "
                          f"(worst ratio {worst}); unpublished staging kept at {staging} with manifest metrics")

    new_config = dict(src.config)
    new_config[PACK_KEY] = dict(PACK_MARKER)
    _write_json(staging / "config.json", new_config)
    wmap, total_size = {}, 0
    for name, rel in src.weight_map.items():
        if name.startswith(PREFIX):
            continue
        wmap[name] = rel
        e = src.shards[rel].entries[name]
        total_size += e.end - e.start
    for item in planned:
        wmap[item.sidecar_key] = item.output_file
        wmap[item.scale_key] = item.output_file
        total_size += item.numel + item.scale_shape[0] * item.scale_shape[1] * 4
    if ple_nf4:
        import convert_ple_nf4
        ple_man = convert_ple_nf4.convert_ple_nf4_into_staging(
            src.root,
            staging,
            wmap,
            new_config,
            device=device,
            codebook_kind=ple_codebook,
        )
        total_size += int(ple_man["metrics"]["nf4_table_bytes"]) + int(ple_man["dim"]) * 2 + 64
        _write_json(staging / "config.json", new_config)
        manifest["ple_nf4"] = {
            "manifest": convert_ple_nf4.PLE_NF4_MANIFEST,
            "codebook_kind": ple_codebook,
            "metrics": ple_man["metrics"],
        }
    index = dict(src.index_top)
    meta = dict(index.get("metadata") or {})
    meta["total_size"] = total_size
    index["metadata"] = meta
    index["weight_map"] = wmap
    _write_json(staging / INDEX, index)
    _write_json(staging / MANIFEST, manifest)
    for pat in (staging.glob(".*.tmp-*"), (staging / SIDECAR_DIR).glob(".*.tmp-*")):
        for p in pat:
            p.unlink(missing_ok=True)
    if output.exists():
        raise ConversionError(f"output {output} appeared during conversion; refusing to overwrite")
    os.rename(staging, output)
    _fsync_dir(output.parent)
    print(f"published: {output} ({len(planned)} matrices, gate pass={gate['pass']}, worst_ratio={worst})")
    if not gate["pass"]:
        print("warning: gate failed on some tensor(s); published as experiment (see manifest)", file=sys.stderr)
    return {"status": "published", "gate": gate}

def _st_fused_fixture(base, write_checkpoint):
    """Fused-from-parts + one-file sidecar layout checks (numpy only).

    Interrupts a conversion after two matrices, corrupts one completed
    sidecar, then resumes: the corrupted matrix must be recomputed
    (output SHA restored) while the intact one is skipped untouched.
    Published sidecars are then parsed independently: exact F8/F32
    header entries + offsets, per-block scale shape/layout (scale/base
    must be a candidate factor for its own block), dequantized closeness
    to the assembled source, and the config pack marker.
    """
    try:
        import numpy as np
    except Exception:
        print("self-test: fused-layout fixture skipped (numpy unavailable)")
        return

    hidden = 136

    def matrix(rows, cols, seg=0, row0=0):
        idx = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
        pattern = ((idx % 5) - 2) / 2.0  # -1,-.5,0,.5,1 (BF16-exact)
        bi = (row0 + np.arange(rows))[:, None] // BLOCK
        bj = np.arange(cols)[None, :] // BLOCK
        amp = 2.0 ** (seg + bi + 2 * bj)  # dyadic per part/block: ordering observable, factor-1 quant exact
        return (((-amp) if seg % 2 else amp) * pattern).astype("<f4")

    def bf16_decoded(arr):
        bits = (arr.astype("<f4").view("<u4") >> np.uint32(16)).astype("<u2")
        return (bits.astype("<u4") << np.uint32(16)).view("<f4")

    def fp8_decode(codes):
        c = codes.astype(np.int32)
        exp, mant = (c >> 3) & 0x0F, (c & 0x07) / 8.0
        vals = (1.0 + mant) * 2.0 ** (exp - 7)
        vals = np.where(exp == 0, mant * 2.0 ** -6, vals)
        vals = np.where((exp == 15) & ((c & 7) == 7), np.nan, vals)
        return np.where(c & 0x80, -vals, vals)

    tensors, expected, parts_by_canonical, seg_names = {}, {}, {}, {}

    def add(name, arr):
        dec = bf16_decoded(arr)
        tensors[name] = (dec.shape, dec.ravel().tolist())
        return dec

    def fused(prefix, suffix_rows, canonical):
        parts, names, row0 = [], [], 0
        for seg, (suffix, rows) in enumerate(suffix_rows):
            name = f"{prefix}.{suffix}.weight"
            parts.append(add(name, matrix(rows, hidden, seg, row0)))
            names.append(name)
            row0 += rows
        expected[canonical] = np.concatenate(parts)
        parts_by_canonical[canonical] = parts
        seg_names[canonical] = names

    fused("layers.0.linear_attn",
          (("in_proj_qkv", 140), ("in_proj_z", 70), ("in_proj_a", 50), ("in_proj_b", 30)),
          "layers.0.linear_attn.in_proj_qkvzab.weight")
    expected["layers.0.linear_attn.out_proj.weight"] = add(
        "layers.0.linear_attn.out_proj.weight", matrix(136, 180))
    fused("layers.1.self_attn",
          (("q_proj", 130), ("k_proj", 66), ("v_proj", 66), ("indexer.index_qk_proj", 38)),
          "layers.1.self_attn.qkv_idx_proj.weight")
    expected["layers.1.self_attn.o_proj.weight"] = add(
        "layers.1.self_attn.o_proj.weight", matrix(136, 264))
    expected["lm_head.weight"] = add("lm_head.weight", matrix(200, hidden))

    config = {"num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
              "hidden_size": hidden, "vocab_size": 200, "tie_word_embeddings": False}
    src_dir, out_dir = base / "parts-src", base / "parts-out"
    write_checkpoint(src_dir, tensors, config)
    planned = plan_scope(Source(src_dir))
    assert [p.canonical for p in planned] == list(expected), [p.canonical for p in planned]
    assert all(p.kind == "fused_from_parts" for p in planned if p.canonical in parts_by_canonical)

    class Interrupt(NumpyBackend):
        def process(self, reader, write_chunk):
            if reader.item.canonical == planned[2].canonical:
                raise ConversionError("self-test: injected interrupt")
            return super().process(reader, write_chunk)

    staging = out_dir.parent / (out_dir.name + STAGING_SUFFIX)
    real_create_backend = create_backend
    try:
        globals()["create_backend"] = lambda device: Interrupt()
        try:
            convert(src_dir, out_dir, "cpu", False)
        except ConversionError as exc:
            assert "injected interrupt" in str(exc), exc
        else:
            raise AssertionError("injected interrupt did not abort conversion")
        sman = _load_json(staging / MANIFEST, "staging manifest")
        sent = {e["canonical_key"]: e for e in sman["scope"]["tensors"]}
        assert sman["status"] == "in_progress"
        assert sent[planned[0].canonical]["status"] == "complete"
        assert sent[planned[1].canonical]["status"] == "complete"
        assert sent[planned[2].canonical]["status"] != "complete"
        intact = staging / planned[1].output_file
        intact_bytes = intact.read_bytes()
        intact_stat = (intact.stat().st_ino, intact.stat().st_mtime_ns)
        victim = staging / planned[0].output_file
        victim_hash = hashlib.sha256(victim.read_bytes()).hexdigest()
        assert victim_hash == sent[planned[0].canonical]["output_sha256"]
        blob = bytearray(victim.read_bytes())
        blob[8 + struct.unpack("<Q", blob[:8])[0] + 3] ^= 0xFF  # corrupt one FP8 data byte
        victim.write_bytes(blob)
        assert hashlib.sha256(bytes(blob)).hexdigest() != victim_hash
        globals()["create_backend"] = lambda device: NumpyBackend()
        convert(src_dir, out_dir, "cpu", False)
    finally:
        globals()["create_backend"] = real_create_backend

    assert out_dir.is_dir() and not staging.exists()
    out_cfg = _load_json(out_dir / "config.json", "config")
    assert out_cfg.get(PACK_KEY) == PACK_MARKER, out_cfg.get(PACK_KEY)
    index = _load_json(out_dir / INDEX, "index")
    wmap = index["weight_map"]
    files = sorted(p.relative_to(out_dir).as_posix()
                   for p in (out_dir / SIDECAR_DIR).glob("*.safetensors"))
    assert files == sorted(p.output_file for p in planned), files  # one file per matrix
    man = _load_json(out_dir / MANIFEST, "manifest")
    assert man["status"] == "complete"
    entries = {e["canonical_key"]: e for e in man["scope"]["tensors"]}
    total = (sum(len(v[1]) * 2 for v in tensors.values())
             + sum(p.numel + p.scale_shape[0] * p.scale_shape[1] * 4 for p in planned))
    assert index["metadata"]["total_size"] == total, index["metadata"]
    # Resume: corrupted completed matrix recomputed (SHA restored), intact one skipped untouched.
    assert hashlib.sha256((out_dir / planned[0].output_file).read_bytes()).hexdigest() == victim_hash
    intact_after = out_dir / planned[1].output_file
    assert intact_after.read_bytes() == intact_bytes
    assert (intact_after.stat().st_ino, intact_after.stat().st_mtime_ns) == intact_stat

    factors = np.array(FACTORS, dtype=np.float64)
    for p in planned:
        entry = entries[p.canonical]
        assert entry["status"] == "complete" and entry["source_sha256"]
        assert entry["shape"] == [p.n, p.k] and entry["scale_shape"] == list(p.scale_shape)
        assert entry["output_file"] == p.output_file
        if p.canonical in seg_names:  # fused-from-parts ordering (manifest segment order)
            assert entry["source_tensors"] == seg_names[p.canonical], entry["source_tensors"]
            assert entry["source_kind"] == "fused_from_parts", entry
        assert wmap[p.sidecar_key] == p.output_file and wmap[p.scale_key] == p.output_file
        raw = (out_dir / p.output_file).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["output_sha256"], p.canonical
        (hlen,) = struct.unpack("<Q", raw[:8])
        hdr = json.loads(raw[8:8 + hlen].decode("utf-8"))
        nb, kb = p.scale_shape
        sbytes = nb * kb * 4
        assert len(raw) == 8 + hlen + p.numel + sbytes, (p.canonical, len(raw))
        assert set(hdr) == {"__metadata__", p.sidecar_key, p.scale_key}, sorted(hdr)
        assert hdr["__metadata__"] == {"format": PACK_MARKER["format"],
                                       "scale_layout": PACK_MARKER["scale_layout"],
                                       "version": str(PACK_MARKER["version"])}, hdr["__metadata__"]
        assert hdr[p.sidecar_key] == {"dtype": "F8_E4M3", "shape": [p.n, p.k],
                                      "data_offsets": [0, p.numel]}, hdr[p.sidecar_key]
        assert hdr[p.scale_key] == {"dtype": "F32", "shape": [nb, kb],
                                    "data_offsets": [p.numel, p.numel + sbytes]}, hdr[p.scale_key]
        data0 = 8 + hlen
        codes = np.frombuffer(raw[data0:data0 + p.numel], dtype=np.uint8).reshape(p.n, p.k)
        scales = np.frombuffer(raw[data0 + p.numel:data0 + p.numel + sbytes],
                               dtype="<f4").reshape(nb, kb)
        assert np.isfinite(scales).all() and (scales > 0).all(), p.canonical
        exp = expected[p.canonical]
        for bi in range(nb):  # scale layout: each scale belongs to its own [128,128] block
            for bj in range(kb):
                blk = exp[bi * BLOCK:(bi + 1) * BLOCK, bj * BLOCK:(bj + 1) * BLOCK]
                base = max(float(np.abs(blk).max()) / FP8_MAX, SCALE_MIN)
                ratio = float(scales[bi, bj]) / base
                assert np.min(np.abs(factors - ratio) / ratio) < 1e-4, \
                    (p.canonical, bi, bj, float(scales[bi, bj]), base)
        deq = (fp8_decode(codes)
               * np.repeat(np.repeat(scales, BLOCK, axis=0), BLOCK, axis=1)[:p.n, :p.k])
        assert np.allclose(deq, exp, rtol=0.12, atol=0.0), p.canonical
        if p.canonical in parts_by_canonical:  # per-segment RMS/correlation: part order/sign/scale
            r0 = 0
            for seg_i, part in enumerate(parts_by_canonical[p.canonical]):
                seg_deq = deq[r0:r0 + part.shape[0]]
                r0 += part.shape[0]
                rms = lambda a: float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
                assert abs(rms(seg_deq) / rms(part) - 1.0) < 0.15, (p.canonical, seg_i, "segment RMS")
                corr = float(np.corrcoef(seg_deq.ravel(), part.ravel())[0, 1])
                assert corr > 0.95, (p.canonical, seg_i, corr)

def _self_test():
    """Tiny CPU fixture: text_config preference, MTP exclusion, tied rejection,
    torch/numpy rowwise equality, and SHA-verified already-current checks."""
    import copy
    import tempfile

    def bf16_bytes(values):
        return b"".join(struct.pack("<H", struct.unpack("<I", struct.pack("<f", float(v)))[0] >> 16)
                        for v in values)

    def write_checkpoint(root, tensors, config):
        root.mkdir(parents=True)
        header, chunks, offset = {}, [], 0
        for name, (shape, values) in tensors.items():
            assert len(values) == shape[0] * shape[1], name
            data = bf16_bytes(values)
            header[name] = {"dtype": "BF16", "shape": list(shape),
                            "data_offsets": [offset, offset + len(data)]}
            chunks.append(data)
            offset += len(data)
        hj = json.dumps(header, separators=(",", ":")).encode()
        (root / "model.safetensors").write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(chunks))
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (root / INDEX).write_text(json.dumps(
            {"metadata": {}, "weight_map": {n: "model.safetensors" for n in tensors}}), encoding="utf-8")

    def series(count, seed):
        vals = [((i + seed) % 7 - 3) * 0.375 for i in range(count)]
        vals[0] = 100.0  # outlier row-max exercise; exact in BF16
        return vals

    tensors = {
        "layers.0.linear_attn.in_proj_qkvzab.weight": ((5, 4), series(20, 0)),
        "layers.0.linear_attn.out_proj.weight": ((4, 4), series(16, 2)),
        "lm_head.weight": ((3, 4), [0.0] * 4 + series(4, 1) + series(4, 3)),
        "embed_tokens.weight": ((3, 4), series(12, 4)),
        # No mtp.layers.0..2 exist although num_nextn_predict_layers=3 below:
        # this index/config mismatch must be ignored (v1 excludes MTP).
        "mtp.layers.7.linear_attn.in_proj_qkvzab.weight": ((2, 4), series(8, 5)),
    }
    text_config = {"num_hidden_layers": 1, "hidden_size": 4, "vocab_size": 3,
                   "layer_types": ["linear_attention"], "tie_word_embeddings": False,
                   "num_nextn_predict_layers": 3}
    # Root backbone fields deliberately disagree: a dict text_config must win.
    config = {"num_hidden_layers": 99, "hidden_size": 99, "vocab_size": 99,
              "layer_types": ["bogus"], "text_config": text_config}

    with tempfile.TemporaryDirectory(prefix="dragha_engine_conv_selftest_") as td:
        base = Path(td)
        src_dir, out_dir = base / "src", base / "out"
        write_checkpoint(src_dir, tensors, config)
        src = Source(src_dir)
        assert src.effective["num_hidden_layers"] == 1
        planned = plan_scope(src)
        assert [p.canonical for p in planned] == [
            "layers.0.linear_attn.in_proj_qkvzab.weight",
            "layers.0.linear_attn.out_proj.weight", "lm_head.weight"]

        try:
            backends = (TorchBackend("cpu"), NumpyBackend())
        except Exception:
            print("self-test: torch/numpy rowwise comparison skipped (backend unavailable)")
        else:
            runs = []
            for backend in backends:
                chunks, reader = {}, Reader(src, planned[0])
                try:
                    metrics, _ = backend.process(
                        reader, lambda r0, c0, data, rows, cols: chunks.__setitem__((r0, c0), data))
                finally:
                    reader.close()
                runs.append((metrics, chunks))
            assert runs[0][1] == runs[1][1]
            t_row = runs[0][0]["rowwise_amax_baseline"]["sse"]
            n_row = runs[1][0]["rowwise_amax_baseline"]["sse"]
            assert math.isclose(t_row, n_row, rel_tol=1e-6, abs_tol=1e-12), (t_row, n_row)

        convert(src_dir, out_dir, "cpu", False)
        man = _load_json(out_dir / MANIFEST, "manifest")
        assert [e["canonical_key"] for e in man["scope"]["tensors"]] == [p.canonical for p in planned]
        assert "MTP" in man["scope"]["excluded"]
        out_wmap = _load_json(out_dir / INDEX, "index")["weight_map"]
        assert "mtp.layers.7.linear_attn.in_proj_qkvzab.weight" in out_wmap
        assert not any(k.startswith(PREFIX + "mtp.") for k in out_wmap)
        out_shard = parse_shard(out_dir / "model.safetensors", "model.safetensors")
        assert "mtp.layers.7.linear_attn.in_proj_qkvzab.weight" in out_shard.entries

        # Already-current is SHA-verified, not existence-only.
        assert convert(src_dir, out_dir, "cpu", False) == {"status": "already_current"}
        sidecar = out_dir / planned[0].output_file
        blob = bytearray(sidecar.read_bytes())
        blob[-1] ^= 0xFF
        sidecar.write_bytes(blob)
        try:
            convert(src_dir, out_dir, "cpu", False)
        except ConversionError as exc:
            assert "already exists" in str(exc)
        else:
            raise AssertionError("corrupted sidecar accepted as current")

        # Tied embeddings without lm_head: clear rejection, nothing published/staged.
        tied_tensors = {k: v for k, v in tensors.items() if k != "lm_head.weight"}
        tied_config = copy.deepcopy(config)
        tied_config["text_config"]["tie_word_embeddings"] = True
        tied_src, tied_out = base / "tied-src", base / "tied-out"
        write_checkpoint(tied_src, tied_tensors, tied_config)
        try:
            convert(tied_src, tied_out, "cpu", False)
        except ConversionError as exc:
            assert "tied" in str(exc)
        else:
            raise AssertionError("tied checkpoint was not rejected")
        assert not tied_out.exists()
        assert not (base / (tied_out.name + STAGING_SUFFIX)).exists()
        _st_fused_fixture(base, write_checkpoint)
    print("self-test ok")

def main(argv=None):
    ap = argparse.ArgumentParser(description="Persist calibrated FP8 block-128 dense sidecars into a converted checkpoint copy.")
    ap.add_argument("source_dir", nargs="?")
    ap.add_argument("output_dir", nargs="?")
    ap.add_argument("--device", choices=("cpu", "cuda"),
                    help="explicit compute device (required unless --self-test)")
    ap.add_argument("--require-gate-pass", action="store_true",
                    help="do not publish unless calibrated SSE <= rowwise SSE on every tensor")
    ap.add_argument("--ple-nf4", action="store_true",
                    help="also emit Sprint 35.4 interleaved NF4 block-32 + channel-norm PLE sidecars")
    ap.add_argument("--ple-codebook", choices=("nf4", "kmeans16"), default="nf4",
                    help="codebook for --ple-nf4 (default: nf4)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the in-file tiny-fixture checks and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        if args.source_dir or args.output_dir or args.device or args.require_gate_pass or args.ple_nf4:
            ap.error("--self-test takes no source/output/device arguments")
        _self_test()
        return 0
    if not args.source_dir or not args.output_dir:
        ap.error("source_dir and output_dir are required (or use --self-test)")
    if not args.device:
        ap.error("--device is required")
    try:
        convert(
            args.source_dir,
            args.output_dir,
            args.device,
            args.require_gate_pass,
            ple_nf4=args.ple_nf4,
            ple_codebook=args.ple_codebook,
        )
    except GateFailure as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; staging preserved for resume", file=sys.stderr)
        return 130
    return 0

if __name__ == "__main__":
    sys.exit(main())
