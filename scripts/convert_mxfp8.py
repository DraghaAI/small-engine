#!/usr/bin/env python3
"""Offline research converter: FP8 block-128 routed experts -> MXFP8 sidecars.

STATUS: opt-in research prototype. It does not modify the source checkpoint and
does not wire any production runtime dispatch. The original FP8 weights and
scales stay in the output checkpoint unchanged (shards are copied/hardlinked);
MXFP8 weights + UE8M0 scales are emitted as additive sidecar tensors.

Input (existing Qwen4 FP8 checkpoint layout):
  * model.safetensors.index.json (+ shards), or a single model.safetensors.
  * Routed expert weights: F8_E4M3 [N, K] with F32 block-128 scale companion
    '<weight_key>_scale_inv' of shape [ceil(N/128), ceil(K/128)].
  * Scope 'routed-experts' (default): keys containing '.experts.' and not
    'shared_expert'. Scope 'all-block128': every F8_E4M3 .weight tensor with a
    matching F32 block-128 scale companion.

Output tensors per converted weight key W (shape [N, K]):
  * 'dragha_engine_mxfp8.<W>'            F8_E4M3  [N, K]      row-major MXFP8 data
  * 'dragha_engine_mxfp8.<W>_scale_ue8m0' F8_E8M0 [N, K/32]   row-major UE8M0 scales

Quantization:
  1. Dequantize source: f32 = e4m3(W[n,k]) * S[n//128, k//128] (FP32).
  2. Per row, per 32-element K block:
       amax  = max(|v|)
       scale = ceil_pow2(max(amax, 1e-4) / 448)  (float32, matches
               src/device/cuda/vendor/deep_gemm.rs::quantize_mxfp8_rows)
       sbyte = biased exponent (0..254), value = 2^(sbyte - 127)
       q     = E4M3 round-to-nearest-even of v / scale, finite range [-448, 448]
  Strict finite/overflow policy (ConversionError on any violation):
    - source weight bytes 0x7F/0xFF (E4M3 NaN) rejected;
    - source block scales must be F32, finite and non-negative;
    - FP32 dequantized values must be finite (catches scale overflow);
    - ratios must be finite and <= 448 in magnitude before encoding;
    - UE8M0 exponent must be <= 254 (255 never emitted);
    - emitted weight bytes must not contain 0x7F/0xFF, emitted scales != 255.

Streaming:
  * Shards are processed one at a time; within a shard, each tensor is streamed
    in row chunks (--chunk-rows, default 64) so peak host memory is bounded by
    a few chunk buffers regardless of checkpoint size (30+ GB checkpoints are
    never loaded whole). Output sidecars are written sequentially with
    precomputed headers; remaining checkpoint files are hardlinked/copied.

Output layout:
  * <out>/dragha_engine_mxfp8/<source shard rel> : sidecar safetensors per source shard
  * <out>/config.json : copy of source config + 'dragha_engine_mxfp8_pack' marker
  * <out>/model.safetensors.index.json : original weight_map entries preserved,
    plus sidecar weight/scale entries; metadata updated
  * <out>/dragha_engine_mxfp8_manifest.json : artifact/format/scale-layout metadata,
    per-tensor shapes, hashes, metrics and quantization policy.

Usage:
    python scripts/convert_mxfp8.py SRC OUT [--scope routed-experts|all-block128]
                                   [--chunk-rows 64]
    python scripts/convert_mxfp8.py --self-test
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
import tempfile
from pathlib import Path

import numpy as np

PREFIX = "dragha_engine_mxfp8."
SIDECAR_DIR = "dragha_engine_mxfp8"
MANIFEST = "dragha_engine_mxfp8_manifest.json"
INDEX = "model.safetensors.index.json"
CONFIG = "config.json"
ARTIFACT = "dragha_engine_mxfp8_research_sidecar"
FORMAT = "mxfp8_e4m3_ue8m0_b32"
CONFIG_MARKER_KEY = "dragha_engine_mxfp8_pack"
STAGING_SUFFIX = ".mxfp8_staging"
SOURCE_BLOCK = 128
SCALE_GRANULARITY = [1, 32]
FP8_MAX = 448.0
FP8_AMAX_MARGIN = 1e-4
DEFAULT_CHUNK_ROWS = 64

CONFIG_MARKER = {
    "version": 1,
    "format": FORMAT,
    "sidecar_dir": SIDECAR_DIR,
    "manifest": MANIFEST,
    "prefix": PREFIX,
    "weight_dtype": "F8_E4M3",
    "scale_dtype": "F8_E8M0",
    "scale_granularity": SCALE_GRANULARITY,
    "scale_layout": "row_major_n_kblock32",
    "opt_in": True,
    "research_prototype": True,
    "production_dispatch_wired": False,
}


class ConversionError(Exception):
    pass


# ---------------------------------------------------------------------------
# E4M3 / UE8M0 math (CPU-only, numpy)
# ---------------------------------------------------------------------------
def _decode_e4m3_scalar(code: int) -> float:
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0x0F
    man = code & 0x07
    if exp == 15 and man == 7:
        return math.nan
    if exp == 0:
        return sign * (man / 8.0) * (2.0 ** -6)
    return sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))


FP8_E4M3_LUT = np.array([_decode_e4m3_scalar(b) for b in range(256)], dtype=np.float32)
# Positive finite E4M3 codes 0x00..0x7E (0x7F is NaN) are monotonic.
E4M3_POS_VALUES = np.array([_decode_e4m3_scalar(b) for b in range(0x7F)], dtype=np.float32)
E4M3_MIDS = np.array(
    [0.5 * (float(E4M3_POS_VALUES[i]) + float(E4M3_POS_VALUES[i + 1])) for i in range(0x7E)],
    dtype=np.float32,
)
E4M3_MAX_CODE = 0x7E


def encode_e4m3_rn_sat(values: np.ndarray) -> np.ndarray:
    """Vectorized E4M3 round-to-nearest-even with finite saturation to +/-448.

    Non-finite inputs are rejected (callers must handle finiteness explicitly).
    """
    v = np.asarray(values, dtype=np.float32)
    if not np.isfinite(v).all():
        raise ConversionError("E4M3 encoder requires finite input")
    abs_v = np.abs(v)
    # Lower adjacent code index: idx in [0, 126]; ties at midpoint MIDS[idx]
    # choose the even code (round-to-nearest-even).
    idx = np.searchsorted(E4M3_MIDS, abs_v, side="left")
    safe_idx = np.minimum(idx, E4M3_MIDS.size - 1)
    tie = (idx < E4M3_MIDS.size) & (abs_v == E4M3_MIDS[safe_idx]) & ((idx & 1) == 1)
    idx = np.where(tie, idx + 1, idx)
    idx = np.minimum(idx, E4M3_MAX_CODE)
    neg = np.signbit(v).astype(np.uint8) << 7
    return idx.astype(np.uint8) | neg


def quantize_mxfp8_rows(deq: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Quantize finite FP32 rows [rows, K] (K % 32 == 0) to E4M3 + UE8M0 per-32.

    Returns (codes uint8 [rows,K], scales uint8 [rows,K//32], metrics dict).
    Matches the activation scale rule in deep_gemm.rs::quantize_mxfp8_rows.
    """
    a = np.asarray(deq, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] <= 0 or a.shape[1] <= 0 or (a.shape[1] % 32) != 0:
        raise ConversionError(f"MXFP8 quantize geometry must be [rows>0, K%32==0], got {a.shape}")
    if not np.isfinite(a).all():
        raise ConversionError("MXFP8 quantize input must be finite")
    rows, K = a.shape
    k_blocks = K // 32
    blocks = a.reshape(rows, k_blocks, 32)
    amax = np.max(np.abs(blocks), axis=2)
    if not np.isfinite(amax).all():
        raise ConversionError("MXFP8 block amax is non-finite")
    amax_clamped = np.maximum(amax, np.float32(FP8_AMAX_MARGIN))
    scale32 = (amax_clamped.astype(np.float64) / float(FP8_MAX)).astype(np.float32)
    bits = scale32.view(np.uint32)
    exponent = ((bits >> np.uint32(23)) & np.uint32(0xFF)) + (
        (bits & np.uint32(0x7FFFFF)) != 0
    ).astype(np.uint32)
    if int(np.max(exponent)) > 254:
        raise ConversionError(
            f"MXFP8 UE8M0 scale exponent overflow: {int(np.max(exponent))} > 254"
        )
    rounded_bits = np.left_shift(exponent, np.uint32(23)).astype(np.uint32)
    rounded_scale = rounded_bits.view(np.float32)
    if not np.isfinite(rounded_scale).all() or not (rounded_scale > 0).all():
        raise ConversionError("MXFP8 rounded scale must be finite and positive")
    ratio = blocks / rounded_scale[:, :, None]
    if not np.isfinite(ratio).all():
        raise ConversionError("MXFP8 scaled values are non-finite")
    max_ratio = float(np.max(np.abs(ratio)))
    if max_ratio > 448.0:
        raise ConversionError(
            f"MXFP8 scaled value overflow: max |v/scale| = {max_ratio} exceeds 448"
        )
    codes = encode_e4m3_rn_sat(ratio.reshape(rows, K))
    scales = exponent.astype(np.uint8)
    if np.any((codes & 0x7F) == 0x7F) or np.any(scales == 255):
        raise ConversionError("internal error: emitted invalid E4M3/UE8M0 code")

    recon = FP8_E4M3_LUT[codes].reshape(rows, k_blocks, 32) * rounded_scale[:, :, None]
    if not np.isfinite(recon).all():
        raise ConversionError("internal error: reconstructed MXFP8 values are non-finite")
    diff = recon - blocks
    sse = float(np.sum(diff.astype(np.float64) ** 2))
    max_abs = float(np.max(np.abs(diff)))
    metrics = {
        "elements": int(rows * K),
        "blocks": int(rows * k_blocks),
        "zero_blocks": int(np.sum(amax == 0.0)),
        "sse": sse,
        "max_abs_error": max_abs,
        "max_block_amax": float(np.max(amax)),
        "ue8m0_min": int(np.min(scales)),
        "ue8m0_max": int(np.max(scales)),
    }
    return codes, scales, metrics


# ---------------------------------------------------------------------------
# Small filesystem / safetensors helpers
# ---------------------------------------------------------------------------
def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _combine_hashes(h_weight: "hashlib._Hash", h_scale: "hashlib._Hash") -> str:
    return hashlib.sha256(h_weight.digest() + h_scale.digest()).hexdigest()


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / ("." + path.name + f".tmp-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_json(path: Path, what: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"cannot read {what} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"{what} {path} must be a JSON object")
    return value


def _read_range(path: Path, offset: int, length: int, what: str) -> bytes:
    if offset < 0 or length < 0:
        raise ConversionError(f"{what}: negative range")
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read(length)
    except OSError as exc:
        raise ConversionError(f"cannot read {what} from {path}: {exc}") from exc
    if len(data) != length:
        raise ConversionError(
            f"{what}: short read from {path} (got {len(data)} bytes, expected {length})"
        )
    return data


def _read_safetensors_header(path: Path, what: str) -> tuple[int, dict, str]:
    try:
        file_size = path.stat().st_size
        with open(path, "rb") as fh:
            prefix = fh.read(8)
            if len(prefix) != 8:
                raise ConversionError(f"{what}: truncated safetensors header in {path}")
            (hlen,) = struct.unpack("<Q", prefix)
            if hlen <= 0 or hlen > 100_000_000 or 8 + hlen > file_size:
                raise ConversionError(f"{what}: invalid safetensors header length {hlen} in {path}")
            raw = fh.read(hlen)
            if len(raw) != hlen:
                raise ConversionError(f"{what}: truncated safetensors header in {path}")
    except OSError as exc:
        raise ConversionError(f"cannot read {what} {path}: {exc}") from exc
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConversionError(f"{what}: invalid JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ConversionError(f"{what}: header in {path} must be a JSON object")
    data_start = 8 + hlen
    header_sha = hashlib.sha256(raw).hexdigest()
    max_end = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ConversionError(f"{what}: malformed tensor entry {name!r} in {path}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(isinstance(d, int) and d >= 0 for d in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and o >= 0 for o in offsets)
            or offsets[0] > offsets[1]
        ):
            raise ConversionError(f"{what}: malformed tensor entry {name!r} in {path}")
        if offsets[1] > max_end:
            max_end = offsets[1]
    if data_start + max_end > file_size:
        raise ConversionError(
            f"{what}: tensor data range exceeds file size in {path} "
            f"({data_start + max_end} > {file_size})"
        )
    return data_start, header, header_sha


def _entry_from_header(header: dict, name: str, what: str) -> dict:
    entry = header.get(name)
    if not isinstance(entry, dict):
        raise ConversionError(f"{what}: missing tensor {name!r}")
    return entry


def _check_tensor_payload(entry: dict, dtype: str, shape: list[int], what: str) -> int:
    if entry.get("dtype") != dtype:
        raise ConversionError(f"{what}: expected dtype {dtype}, got {entry.get('dtype')}")
    if entry.get("shape") != shape:
        raise ConversionError(f"{what}: expected shape {shape}, got {entry.get('shape')}")
    off0, off1 = entry["data_offsets"]
    size = off1 - off0
    count = 1
    for dim in shape:
        count *= dim
    itemsize = 1 if dtype in ("F8_E4M3", "F8_E8M0") else 4 if dtype == "F32" else 2
    if size != count * itemsize:
        raise ConversionError(f"{what}: payload bytes {size} != {count * itemsize}")
    return size


def _write_safetensors_full(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict = {}
    offset = 0
    payloads = []
    for name in sorted(tensors):
        dtype, shape, payload = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        payloads.append(payload)
    hbytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        for payload in payloads:
            fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# Discovery / source scan
# ---------------------------------------------------------------------------
class SourceInfo:
    def __init__(self, root: Path, config: dict, index_top: dict, index_present: bool):
        self.root = root
        self.config = config
        self.index_top = index_top
        self.index_present = index_present
        self.weight_map: dict[str, str] = {}
        self.shards: dict[str, dict] = {}


def _load_source(source_dir: Path) -> SourceInfo:
    root = Path(source_dir).resolve()
    if not root.is_dir():
        raise ConversionError(f"source directory does not exist: {root}")
    config = _load_json(root / CONFIG, "source config")
    index_path = root / INDEX
    index_present = index_path.is_file()
    if index_present:
        index_top = _load_json(index_path, "source index")
        weight_map = index_top.get("weight_map")
        if not isinstance(weight_map, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in weight_map.items()
        ):
            raise ConversionError(f"{index_path}: weight_map must map strings to shard paths")
    else:
        single = root / "model.safetensors"
        if not single.is_file():
            raise ConversionError(f"neither {INDEX} nor model.safetensors found in {root}")
        _, header, _ = _read_safetensors_header(single, "single shard")
        weight_map = {k: "model.safetensors" for k in header if k != "__metadata__"}
        index_top = {"metadata": {}, "weight_map": weight_map}
    info = SourceInfo(root, config, index_top, index_present)
    info.weight_map = dict(weight_map)
    return info


def _get_shard(info: SourceInfo, rel: str) -> dict:
    if rel not in info.shards:
        path = info.root / rel
        if not path.is_file():
            raise ConversionError(f"missing source shard: {path}")
        data_start, header, header_sha = _read_safetensors_header(path, f"shard {rel}")
        st = path.stat()
        info.shards[rel] = {
            "rel": rel,
            "path": path,
            "data_start": data_start,
            "header": header,
            "header_sha256": header_sha,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
    return info.shards[rel]


def _is_routed_expert_key(key: str) -> bool:
    return ".experts." in key and "shared_expert" not in key


def _discover_tensors(info: SourceInfo, scope: str) -> list[dict]:
    if scope not in ("routed-experts", "all-block128"):
        raise ConversionError(f"unsupported scope {scope!r}")
    weight_keys = sorted(
        k for k in info.weight_map
        if k.endswith(".weight") and not k.startswith("dragha_engine_")
    )
    selected: list[dict] = []
    for key in weight_keys:
        in_scope = _is_routed_expert_key(key) if scope == "routed-experts" else True
        if not in_scope:
            continue
        rel = info.weight_map[key]
        shard = _get_shard(info, rel)
        w_entry = _entry_from_header(shard["header"], key, f"shard {rel}")
        dtype = w_entry.get("dtype")
        if scope == "all-block128" and dtype != "F8_E4M3":
            continue
        if dtype != "F8_E4M3":
            raise ConversionError(f"{key}: routed expert weight must be F8_E4M3, got {dtype}")
        shape = w_entry.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(isinstance(d, int) and d > 0 for d in shape)
        ):
            raise ConversionError(f"{key}: expected 2D positive shape, got {shape}")
        n, k = shape
        if k % 32 != 0:
            raise ConversionError(
                f"{key}: MXFP8 requires K % 32 == 0, got shape [{n}, {k}]"
            )
        w_bytes = _check_tensor_payload(w_entry, "F8_E4M3", [n, k], key)

        scale_key = key + "_scale_inv"
        if scale_key not in info.weight_map:
            raise ConversionError(
                f"{key}: missing FP32 block-128 scale companion {scale_key!r}"
            )
        scale_rel = info.weight_map[scale_key]
        scale_shard = _get_shard(info, scale_rel)
        s_entry = _entry_from_header(scale_shard["header"], scale_key, f"shard {scale_rel}")
        expected_scale_shape = [_ceil_div(n, SOURCE_BLOCK), _ceil_div(k, SOURCE_BLOCK)]
        if s_entry.get("dtype") != "F32":
            raise ConversionError(
                f"{scale_key}: source block-128 scale must be F32, got {s_entry.get('dtype')}"
            )
        if s_entry.get("shape") != expected_scale_shape:
            raise ConversionError(
                f"{scale_key}: scale shape {s_entry.get('shape')} != expected "
                f"{expected_scale_shape} for weight {key} [{n}, {k}]"
            )
        s_bytes = _check_tensor_payload(s_entry, "F32", expected_scale_shape, scale_key)
        selected.append({
            "key": key,
            "scale_key": scale_key,
            "shape": [n, k],
            "scale_shape": expected_scale_shape,
            "source_shard": rel,
            "source_data_offset": shard["data_start"] + w_entry["data_offsets"][0],
            "source_bytes": w_bytes,
            "scale_shard": scale_rel,
            "scale_data_offset": scale_shard["data_start"] + s_entry["data_offsets"][0],
            "scale_bytes": s_bytes,
        })
    if not selected:
        raise ConversionError(f"no convertible FP8 block-128 tensors found for scope {scope!r}")
    selected.sort(key=lambda d: (d["source_shard"], d["key"]))
    return selected


def _source_fingerprint(info: SourceInfo, selected: list[dict]) -> str:
    h = hashlib.sha256()
    h.update(b"dragha_engine_mxfp8/source/v1\0")
    cfg_bytes = (info.root / CONFIG).read_bytes()
    h.update(struct.pack("<Q", len(cfg_bytes)) + cfg_bytes)
    index_path = info.root / INDEX
    if info.index_present:
        idx_bytes = index_path.read_bytes()
    else:
        idx_bytes = json.dumps(info.index_top, sort_keys=True).encode("utf-8")
    h.update(struct.pack("<Q", len(idx_bytes)) + idx_bytes)
    for rel in sorted(info.shards):
        sh = info.shards[rel]
        h.update(
            f"shard|{rel}|{sh['size']}|{sh['mtime_ns']}|{sh['header_sha256']}\n".encode()
        )
    return h.hexdigest()


def _sidecar_rel_for(source_shard_rel: str) -> str:
    return f"{SIDECAR_DIR}/{source_shard_rel}"


def _sidecar_keys(key: str) -> tuple[str, str]:
    return PREFIX + key, PREFIX + key + "_scale_ue8m0"


# ---------------------------------------------------------------------------
# Materialize unchanged checkpoint files (hardlink, fallback copy)
# ---------------------------------------------------------------------------
def _materialize(src_root: Path, staging: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(src_root):
        dirnames.sort()
        for name in sorted(filenames):
            s = Path(dirpath) / name
            rel = s.relative_to(src_root).as_posix()
            if rel in (CONFIG, INDEX, MANIFEST) or rel == SIDECAR_DIR or rel.startswith(SIDECAR_DIR + "/"):
                continue
            d = staging / rel
            if d.exists() and d.is_file() and d.stat().st_size == s.stat().st_size:
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)


# ---------------------------------------------------------------------------
# Streaming shard conversion
# ---------------------------------------------------------------------------

def _new_metrics() -> dict:
    return {
        "elements": 0,
        "blocks": 0,
        "zero_blocks": 0,
        "sse": 0.0,
        "max_abs_error": 0.0,
        "max_block_amax": 0.0,
        "ue8m0_min": 255,
        "ue8m0_max": 0,
    }


def _accum_metrics(dst: dict, src: dict) -> None:
    dst["elements"] += src["elements"]
    dst["blocks"] += src["blocks"]
    dst["zero_blocks"] += src["zero_blocks"]
    dst["sse"] += src["sse"]
    if src["max_abs_error"] > dst["max_abs_error"]:
        dst["max_abs_error"] = src["max_abs_error"]
    if src["max_block_amax"] > dst["max_block_amax"]:
        dst["max_block_amax"] = src["max_block_amax"]
    if src["ue8m0_min"] < dst["ue8m0_min"]:
        dst["ue8m0_min"] = src["ue8m0_min"]
    if src["ue8m0_max"] > dst["ue8m0_max"]:
        dst["ue8m0_max"] = src["ue8m0_max"]


def _convert_shard(
    src_root: Path,
    shard_rel: str,
    infos: list[dict],
    dst_path: Path,
    chunk_rows: int,
) -> tuple[list[dict], str]:
    if chunk_rows <= 0:
        raise ConversionError("chunk_rows must be > 0")
    header: dict = {
        "__metadata__": {
            "artifact": ARTIFACT,
            "format": FORMAT,
            "research_prototype": "true",
            "production_dispatch_wired": "false",
            "weight_dtype": "F8_E4M3",
            "scale_dtype": "F8_E8M0",
            "scale_granularity": "1x32",
            "scale_encoding": "UE8M0 biased exponent: value=2^(byte-127), byte 255 invalid",
            "scale_layout": "row_major_[N,K/32]",
            "source_shard": shard_rel,
            "source_config_marker": CONFIG_MARKER_KEY,
        }
    }
    layout: list[dict] = []
    offset = 0
    for item in infos:
        n, k = item["shape"]
        kb = k // 32
        w_key, s_key = _sidecar_keys(item["key"])
        w_off, w_len = offset, n * k
        offset += w_len
        s_off, s_len = offset, n * kb
        offset += s_len
        header[w_key] = {
            "dtype": "F8_E4M3", "shape": [n, k], "data_offsets": [w_off, w_off + w_len],
        }
        header[s_key] = {
            "dtype": "F8_E8M0", "shape": [n, kb], "data_offsets": [s_off, s_off + s_len],
        }
        layout.append({
            **item, "w_key": w_key, "s_key": s_key, "w_off": w_off, "s_off": s_off,
            "k_blocks": kb,
        })
    hbytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    data_start = 8 + len(hbytes)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.parent / ("." + dst_path.name + f".tmp-{os.getpid()}")
    tensor_entries: list[dict] = []
    try:
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<Q", len(hbytes)))
            fh.write(hbytes)
            fh.truncate(data_start + offset)

            for item in layout:
                n, k = item["shape"]
                kb = item["k_blocks"]
                scale_shape = item["scale_shape"]
                s_raw = _read_range(
                    src_root / item["scale_shard"], item["scale_data_offset"],
                    item["scale_bytes"], item["scale_key"],
                )
                scales = np.frombuffer(s_raw, dtype="<f4")
                if scales.size != scale_shape[0] * scale_shape[1]:
                    raise ConversionError(f"{item['scale_key']}: scale payload size mismatch")
                scales = scales.reshape(scale_shape[0], scale_shape[1])
                if not np.isfinite(scales).all():
                    raise ConversionError(f"{item['scale_key']}: non-finite source block scale")
                if np.any(scales < 0.0):
                    raise ConversionError(f"{item['scale_key']}: negative source block scale")

                src_w_hash = hashlib.sha256()
                src_s_hash = hashlib.sha256()
                src_s_hash.update(s_raw)
                out_w_hash = hashlib.sha256()
                out_s_hash = hashlib.sha256()
                metrics = _new_metrics()

                w_fh = open(src_root / item["source_shard"], "rb")
                try:
                    for r0 in range(0, n, chunk_rows):
                        rows = min(chunk_rows, n - r0)
                        w_fh.seek(item["source_data_offset"] + r0 * k)
                        raw = w_fh.read(rows * k)
                        if len(raw) != rows * k:
                            raise ConversionError(
                                f"{item['key']}: short read at row {r0} "
                                f"(got {len(raw)} bytes, expected {rows * k})"
                            )
                        src_w_hash.update(raw)
                        src_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(rows, k)
                        bad = (src_u8 == 0x7F) | (src_u8 == 0xFF)
                        if bad.any():
                            ri, ci = np.argwhere(bad)[0]
                            raise ConversionError(
                                f"{item['key']}: non-finite source E4M3 code "
                                f"0x{int(src_u8[ri, ci]):02X} at row {r0 + int(ri)}, "
                                f"col {int(ci)}"
                            )
                        row_scale_idx = (r0 + np.arange(rows)) // SOURCE_BLOCK
                        block_scales = scales[row_scale_idx, :]
                        expanded = np.repeat(block_scales, SOURCE_BLOCK, axis=1)[:, :k]
                        with np.errstate(over="ignore", invalid="ignore"):
                            deq = FP8_E4M3_LUT[src_u8] * expanded.astype(np.float32, copy=False)
                        if not np.isfinite(deq).all():
                            ri, ci = np.argwhere(~np.isfinite(deq))[0]
                            raise ConversionError(
                                f"{item['key']}: non-finite FP32 dequantized value at "
                                f"row {r0 + int(ri)}, col {int(ci)} (source block scale overflow)"
                            )
                        codes, sbytes, m = quantize_mxfp8_rows(deq)
                        if codes.shape != (rows, k) or sbytes.shape != (rows, kb):
                            raise ConversionError("internal error: quantized chunk shape mismatch")
                        if np.any((codes & 0x7F) == 0x7F) or np.any(sbytes == 255):
                            raise ConversionError("internal error: invalid emitted MXFP8 code")
                        codes_bytes = codes.tobytes(order="C")
                        scales_bytes = sbytes.tobytes(order="C")
                        fh.seek(data_start + item["w_off"] + r0 * k)
                        fh.write(codes_bytes)
                        fh.seek(data_start + item["s_off"] + r0 * kb)
                        fh.write(scales_bytes)
                        out_w_hash.update(codes_bytes)
                        out_s_hash.update(scales_bytes)
                        _accum_metrics(metrics, m)
                finally:
                    w_fh.close()

                n_elems = n * k
                tensor_entries.append({
                    "source_weight_key": item["key"],
                    "source_scale_key": item["scale_key"],
                    "source_shard": item["source_shard"],
                    "source_scale_shard": item["scale_shard"],
                    "sidecar_weight_key": item["w_key"],
                    "sidecar_scale_key": item["s_key"],
                    "output_file": _sidecar_rel_for(shard_rel),
                    "output_weight_offsets": [
                        item["w_off"], item["w_off"] + n_elems,
                    ],
                    "output_scale_offsets": [
                        item["s_off"], item["s_off"] + n * kb,
                    ],
                    "shape": [n, k],
                    "scale_shape": [n, kb],
                    "source_sha256": _combine_hashes(src_w_hash, src_s_hash),
                    "output_tensor_sha256": _combine_hashes(out_w_hash, out_s_hash),
                    "metrics": metrics,
                    "status": "complete",
                })
            fh.flush()
            os.fsync(fh.fileno())
        sidecar_sha = _sha256_file(tmp)
        os.replace(tmp, dst_path)
        _fsync_dir(dst_path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tensor_entries, sidecar_sha


# ---------------------------------------------------------------------------
# Manifest / index / publish
# ---------------------------------------------------------------------------
def _metadata_dict(chunk_rows: int, scope: str) -> dict:
    return {
        "artifact": ARTIFACT,
        "version": 1,
        "format": FORMAT,
        "research_prototype": True,
        "production_dispatch_wired": False,
        "hardware_target": (
            "SM120a native mma.sync.aligned.kind::mxf8f6f4.block_scale."
            "scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0"
        ),
        "prefix": PREFIX,
        "sidecar_dir": SIDECAR_DIR,
        "config_marker_key": CONFIG_MARKER_KEY,
        "config_marker": CONFIG_MARKER,
        "weight_dtype": "F8_E4M3",
        "weight_layout": "row_major_[N,K]",
        "scale_dtype": "F8_E8M0",
        "scale_encoding": "UE8M0 biased exponent: value = 2^(byte-127); byte 255 invalid and never emitted",
        "scale_granularity": SCALE_GRANULARITY,
        "scale_layout": "row_major_[N,K/32]",
        "quantization": (
            "dequantize source F8_E4M3 * F32 block-128 weight_scale_inv -> FP32; "
            "per row 32-K block: scale=ceil_pow2(max(amax,1e-4)/448) (DeepGEMM "
            "quantize_mxfp8_rows convention), E4M3 round-to-nearest-even finite"
        ),
        "chunk_rows": chunk_rows,
        "scope_mode": scope,
        "finite_overflow_policy": (
            "reject source E4M3 0x7F/0xFF NaN, non-finite or negative source scales, "
            "non-finite FP32 dequantization, non-finite quantize intermediates, "
            "UE8M0 exponent > 254, or |v/scale| > 448; never emit weight 0x7F/0xFF "
            "or scale byte 255"
        ),
        "tensor_sha256_definition": "sha256(sha256(raw_weight_bytes) || sha256(raw_scale_bytes))",
        "original_checkpoint_unchanged": True,
        "original_fp8_retained": True,
        "research_note": (
            "Additive sidecar only. Original FP8 shards are hardlinked/copied "
            "unchanged; production dispatch is NOT wired to these tensors."
        ),
    }


def _is_current(output: Path, fingerprint: str, selected: list[dict]) -> bool:
    try:
        man = _load_json(output / MANIFEST, "manifest")
        cfg = _load_json(output / CONFIG, "config")
        idx = _load_json(output / INDEX, "index")
    except ConversionError:
        return False
    if man.get("status") != "complete" or man.get("source_fingerprint") != fingerprint:
        return False
    if cfg.get(CONFIG_MARKER_KEY) != CONFIG_MARKER:
        return False
    wmap = idx.get("weight_map")
    if not isinstance(wmap, dict):
        return False
    shards_meta = man.get("shards")
    if not isinstance(shards_meta, dict):
        return False
    for item in selected:
        w_key, s_key = _sidecar_keys(item["key"])
        rel = _sidecar_rel_for(item["source_shard"])
        if wmap.get(w_key) != rel or wmap.get(s_key) != rel:
            return False
        sh = shards_meta.get(item["source_shard"])
        if not isinstance(sh, dict) or sh.get("output_file") != rel:
            return False
        path = output / rel
        if not path.is_file():
            return False
        expected = sh.get("sidecar_file_sha256")
        if not isinstance(expected, str) or not expected:
            return False
        try:
            if _sha256_file(path) != expected:
                return False
        except OSError:
            return False
    return True


def _plan_manifest(
    info: SourceInfo,
    selected: list[dict],
    fingerprint: str,
    scope: str,
    chunk_rows: int,
) -> dict:
    metadata = _metadata_dict(chunk_rows, scope)
    return {
        "artifact": ARTIFACT,
        "version": 1,
        "format": FORMAT,
        "status": "in_progress",
        "research_prototype": True,
        "production_dispatch_wired": False,
        "hardware_target": metadata["hardware_target"],
        "source_fingerprint": fingerprint,
        "source_fingerprint_algorithm": (
            "sha256(config bytes, index bytes, per-used-shard size+mtime+header sha256)"
        ),
        "metadata": metadata,
        "scope": {
            "mode": scope,
            "tensor_count": len(selected),
            "total_source_elements": sum(d["shape"][0] * d["shape"][1] for d in selected),
            "total_sidecar_weight_bytes": sum(d["shape"][0] * d["shape"][1] for d in selected),
            "total_sidecar_scale_bytes": sum(
                d["shape"][0] * (d["shape"][1] // 32) for d in selected
            ),
            "excluded": (
                "Non-selected tensors stay unchanged and are not converted. "
                "For scope routed-experts, dense/shared-expert/PLE tensors are excluded. "
                "MTP routed experts under mtp.* are included when matching '.experts.'."
            ),
            "original_shards_retained": True,
        },
        "tensors": [],
        "shards": {},
    }


def convert(
    source_dir,
    output_dir,
    scope: str = "routed-experts",
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict:
    src = Path(source_dir).resolve()
    output = Path(output_dir).resolve()
    if output == src:
        raise ConversionError("output must differ from source (source is never modified)")
    if _inside(output, src):
        raise ConversionError("output must not be inside source")
    if _inside(src, output):
        raise ConversionError("source must not be inside output")
    if chunk_rows <= 0:
        raise ConversionError("chunk_rows must be > 0")

    info = _load_source(src)
    selected = _discover_tensors(info, scope)
    fingerprint = _source_fingerprint(info, selected)
    staging = output.parent / (output.name + STAGING_SUFFIX)
    if _inside(staging.resolve(), src):
        raise ConversionError("staging would be inside source; refusing")
    if output.exists() and not output.is_dir():
        raise ConversionError(f"output {output} exists and is not a directory")
    if output.is_dir():
        if _is_current(output, fingerprint, selected):
            return {"status": "already_current", "output_dir": str(output),
                    "manifest": str(output / MANIFEST), "tensor_count": len(selected)}
        raise ConversionError(
            f"output {output} already exists and is not current; remove it or choose another path"
        )

    # Group selected tensors by their source weight shard so each sidecar is
    # written shard-wise.
    groups: dict[str, list[dict]] = {}
    for item in selected:
        groups.setdefault(item["source_shard"], []).append(item)
    for rel in groups:
        groups[rel].sort(key=lambda d: d["key"])

    manifest = _plan_manifest(info, selected, fingerprint, scope, chunk_rows)
    completed_tensors: dict[str, dict] = {}
    completed_shards: dict[str, dict] = {}
    if staging.exists():
        if not staging.is_dir():
            raise ConversionError(f"staging {staging} exists and is not a directory")
        sm = staging / MANIFEST
        if sm.is_file():
            old = _load_json(sm, "staging manifest")
            if old.get("source_fingerprint") != fingerprint or old.get("metadata", {}).get("scope_mode") != scope:
                raise ConversionError(
                    f"staging {staging} was created for a different source/scope; remove it manually"
                )
            old_tensors = {
                e.get("source_weight_key"): e for e in old.get("tensors", [])
                if isinstance(e, dict) and e.get("status") == "complete"
            }
            completed_tensors = old_tensors
            completed_shards = old.get("shards", {}) if isinstance(old.get("shards"), dict) else {}
        elif any(staging.iterdir()):
            raise ConversionError(f"staging {staging} exists without manifest; remove it manually")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)
    _materialize(src, staging)
    _write_json(staging / MANIFEST, manifest)

    for shard_rel in sorted(groups):
        infos = groups[shard_rel]
        rel_out = _sidecar_rel_for(shard_rel)
        final_sidecar = staging / rel_out
        prev_shard = completed_shards.get(shard_rel)
        prev_tensors_ok = all(
            item["key"] in completed_tensors and completed_tensors[item["key"]].get("status") == "complete"
            for item in infos
        )
        if (
            isinstance(prev_shard, dict)
            and prev_shard.get("tensor_count") == len(infos)
            and prev_shard.get("output_file") == rel_out
            and prev_tensors_ok
            and final_sidecar.is_file()
            and _sha256_file(final_sidecar) == prev_shard.get("sidecar_file_sha256")
        ):
            for item in infos:
                completed_tensors[item["key"]] = completed_tensors[item["key"]]
            completed_shards[shard_rel] = prev_shard
            print(f"[resume] {shard_rel}: {len(infos)} tensors already complete")
        else:
            entries, sidecar_sha = _convert_shard(src, shard_rel, infos, final_sidecar, chunk_rows)
            for entry in entries:
                completed_tensors[entry["source_weight_key"]] = entry
            completed_shards[shard_rel] = {
                "output_file": rel_out,
                "sidecar_file_sha256": sidecar_sha,
                "tensor_count": len(entries),
                "source_shard": shard_rel,
            }
            print(f"[convert] {shard_rel} -> {rel_out}: {len(entries)} tensors")
        # Persist progress after each shard for resumability.
        manifest["tensors"] = [
            completed_tensors[d["key"]] for d in selected if d["key"] in completed_tensors
        ]
        manifest["shards"] = dict(completed_shards)
        _write_json(staging / MANIFEST, manifest)

    missing = [d["key"] for d in selected if d["key"] not in completed_tensors]
    if missing:
        raise ConversionError(f"internal error: incomplete tensors: {missing[:3]}")

    manifest["tensors"] = [completed_tensors[d["key"]] for d in selected]
    manifest["shards"] = {
        rel: completed_shards[rel] for rel in sorted(groups)
    }
    manifest["status"] = "complete"
    manifest["metadata"]["source_fingerprint"] = fingerprint

    # Installed index preserves every original entry and adds sidecar keys.
    out_wmap = dict(info.weight_map)
    added_bytes = 0
    for item in selected:
        w_key, s_key = _sidecar_keys(item["key"])
        rel_out = _sidecar_rel_for(item["source_shard"])
        out_wmap[w_key] = rel_out
        out_wmap[s_key] = rel_out
        added_bytes += item["shape"][0] * item["shape"][1]
        added_bytes += item["shape"][0] * (item["shape"][1] // 32)
    out_index = dict(info.index_top)
    out_wmap_sorted = {k: out_wmap[k] for k in sorted(out_wmap)}
    out_index["weight_map"] = out_wmap_sorted
    meta = dict(out_index.get("metadata") or {})
    old_total = meta.get("total_size")
    if isinstance(old_total, int) and not isinstance(old_total, bool) and old_total >= 0:
        meta["total_size"] = old_total + added_bytes
    else:
        meta["dragha_engine_mxfp8_added_bytes"] = added_bytes
    meta["dragha_engine_mxfp8_sidecar"] = {
        "format": FORMAT,
        "prefix": PREFIX,
        "sidecar_dir": SIDECAR_DIR,
        "manifest": MANIFEST,
        "opt_in": True,
        "production_dispatch_wired": False,
    }
    out_index["metadata"] = meta
    _write_json(staging / INDEX, out_index)

    out_config = dict(info.config)
    out_config[CONFIG_MARKER_KEY] = dict(CONFIG_MARKER)
    _write_json(staging / CONFIG, out_config)
    _write_json(staging / MANIFEST, manifest)

    for pat in list(staging.glob(".*.tmp-*")) + list((staging / SIDECAR_DIR).glob(".*.tmp-*")):
        pat.unlink(missing_ok=True)
    if output.exists():
        raise ConversionError(f"output {output} appeared during conversion; refusing to overwrite")
    os.rename(staging, output)
    _fsync_dir(output.parent)
    return {
        "status": "converted",
        "output_dir": str(output),
        "manifest": str(output / MANIFEST),
        "tensor_count": len(selected),
        "shards": len(groups),
    }


# ---------------------------------------------------------------------------
# CPU-only synthetic self-test
# ---------------------------------------------------------------------------
def _fixture_fp8(shape, seed):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=shape, dtype=np.uint8)
    bad = (b & 0x7F) == 0x7F
    # Replace E4M3 NaN encodings with max finite magnitude preserving sign.
    b = np.where(bad, (b & 0x80) | 0x7E, b).astype(np.uint8)
    return b


def _write_fixture_checkpoint(root: Path, tensors: dict, config_extra: dict | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "hidden_size": 64,
        "num_experts": 4,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    if config_extra:
        config.update(config_extra)
    _write_json(root / CONFIG, config)
    shards: dict[str, dict[str, tuple[str, list[int], bytes]]] = {}
    weight_map: dict[str, str] = {}
    total = 0
    for name, (shard_rel, dtype, shape, payload) in tensors.items():
        shards.setdefault(shard_rel, {})[name] = (dtype, shape, payload)
        weight_map[name] = shard_rel
        total += len(payload)
    for shard_rel, contents in shards.items():
        _write_safetensors_full(root / shard_rel, contents)
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    _write_json(root / INDEX, index)


def _tensor_payload(path: Path, name: str) -> tuple[str, list[int], bytes]:
    data_start, header, _ = _read_safetensors_header(path, str(path))
    entry = _entry_from_header(header, name, str(path))
    off0, off1 = entry["data_offsets"]
    raw = _read_range(path, data_start + off0, off1 - off0, f"{path}:{name}")
    return entry["dtype"], entry["shape"], raw



def _reference_quantize_rows_scalar(deq: np.ndarray) -> tuple[bytes, bytes]:
    """Straightforward scalar/loop reference for tiny self-test fixtures."""
    a = np.asarray(deq, dtype=np.float32)
    rows, K = a.shape
    kb = K // 32
    codes = bytearray(rows * K)
    scales = bytearray(rows * kb)
    for r in range(rows):
        for b in range(kb):
            blk = a[r, b * 32:(b + 1) * 32]
            amax = float(np.max(np.abs(blk)))
            amax = max(amax, float(np.float32(FP8_AMAX_MARGIN)))
            scale_f32 = np.float32(amax / 448.0)
            bits = struct.unpack("<I", struct.pack("<f", float(scale_f32)))[0]
            exponent = ((bits >> 23) & 0xFF) + (1 if (bits & 0x7FFFFF) else 0)
            if exponent > 254:
                raise ConversionError("reference scale exponent overflow")
            rounded = struct.unpack("<f", struct.pack("<I", exponent << 23))[0]
            scales[r * kb + b] = exponent
            for j in range(32):
                v = np.float32(np.float32(blk[j]) / np.float32(rounded))
                x = float(v) if np.isfinite(v) else math.copysign(math.inf, float(blk[j]))
                sign = 0x80 if math.copysign(1.0, x) < 0 else 0
                ax = abs(x)
                if ax > 448.0:
                    ax = 448.0
                if ax == 0.0:
                    code = 0
                else:
                    # sequential nearest with ties to even
                    idx = 0
                    while idx < 0x7E and ax > float(E4M3_MIDS[idx]):
                        idx += 1
                    if idx < 0x7E and ax == float(E4M3_MIDS[idx]) and (idx & 1) == 1:
                        idx += 1
                    code = min(idx, 0x7E)
                codes[r * K + b * 32 + j] = sign | code
    return bytes(codes), bytes(scales)


def _self_test() -> None:
    # Exhaustive-ish encoder sanity checks (known E4M3 values and RN-even ties).
    codes = encode_e4m3_rn_sat(np.array([0.0, -0.0, 1.0, -1.0, 448.0, -448.0, 1000.0, 2.0 ** -9], dtype=np.float32))
    assert codes.tolist() == [0x00, 0x80, 0x38, 0xB8, 0x7E, 0xFE, 0x7E, 0x01], codes.tolist()
    # Midpoint between 1.0 (0x38, even) and 1.125 (0x39, odd) -> 1.0; between
    # 1.125 (odd) and 1.25 (even) -> 1.25.
    mid_lo = np.float32(0.5 * (1.0 + 1.125))
    mid_hi = np.float32(0.5 * (1.125 + 1.25))
    enc = encode_e4m3_rn_sat(np.array([mid_lo, mid_hi], dtype=np.float32))
    assert enc.tolist() == [0x38, 0x3A], enc.tolist()
    # All finite E4M3 codes round-trip exactly.
    all_codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    vals = FP8_E4M3_LUT[all_codes]
    assert encode_e4m3_rn_sat(vals).tolist() == all_codes.tolist()

    with tempfile.TemporaryDirectory(prefix="qwen_mxfp8_selftest_") as td:
        base = Path(td)
        src = base / "src"
        out = base / "out"
        s1 = "model-00001-of-00002.safetensors"
        s2 = "model-00002-of-00002.safetensors"
        prefix = "model.language_model.layers.0."
        w_gate = _fixture_fp8((135, 96), 11)
        gate_key = prefix + "mlp.experts.0.gate_proj.weight"
        gate_scale_key = gate_key + "_scale_inv"
        gate_scale = np.array([[0.5], [3.0]], dtype="<f4")
        w_up = np.zeros((64, 64), dtype=np.uint8)
        up_key = prefix + "mlp.experts.0.up_proj.weight"
        up_scale_key = up_key + "_scale_inv"
        up_scale = np.array([[0.0]], dtype="<f4")
        shared_w = _fixture_fp8((32, 64), 13)
        shared_key = prefix + "mlp.shared_expert.gate_proj.weight"
        shared_scale_key = shared_key + "_scale_inv"
        shared_scale = np.array([[0.25]], dtype="<f4")
        w_down = _fixture_fp8((128, 128), 17)
        down_key = "model.language_model.layers.1.mlp.experts.3.down_proj.weight"
        down_scale_key = down_key + "_scale_inv"
        down_scale = np.array([[0.25]], dtype="<f4")
        w_down2 = _fixture_fp8((32, 32), 19)
        down2_key = "model.language_model.layers.1.mlp.experts.4.down_proj.weight"
        down2_scale_key = down2_key + "_scale_inv"
        down2_scale = np.array([[1.0]], dtype="<f4")
        tensors = {
            gate_key: (s1, "F8_E4M3", [135, 96], w_gate.tobytes()),
            gate_scale_key: (s1, "F32", [2, 1], gate_scale.tobytes()),
            up_key: (s1, "F8_E4M3", [64, 64], w_up.tobytes()),
            up_scale_key: (s1, "F32", [1, 1], up_scale.tobytes()),
            shared_key: (s1, "F8_E4M3", [32, 64], shared_w.tobytes()),
            shared_scale_key: (s1, "F32", [1, 1], shared_scale.tobytes()),
            down_key: (s2, "F8_E4M3", [128, 128], w_down.tobytes()),
            down_scale_key: (s2, "F32", [1, 1], down_scale.tobytes()),
            down2_key: (s2, "F8_E4M3", [32, 32], w_down2.tobytes()),
            down2_scale_key: (s2, "F32", [1, 1], down2_scale.tobytes()),
        }
        _write_fixture_checkpoint(src, tensors)
        before_hashes = {
            p.relative_to(src).as_posix(): _sha256_file(p)
            for p in src.rglob("*") if p.is_file()
        }

        result = convert(src, out, scope="routed-experts", chunk_rows=17)
        assert result["status"] == "converted" and result["tensor_count"] == 4, result
        after_hashes = {
            p.relative_to(src).as_posix(): _sha256_file(p)
            for p in src.rglob("*") if p.is_file()
        }
        assert before_hashes == after_hashes, "source checkpoint changed"

        # Config/index markers and original entries preserved.
        out_cfg = _load_json(out / CONFIG, "config")
        assert out_cfg.get(CONFIG_MARKER_KEY) == CONFIG_MARKER
        out_idx = _load_json(out / INDEX, "index")
        wmap = out_idx["weight_map"]
        for original_key, shard_rel in _load_json(src / INDEX, "src idx")["weight_map"].items():
            assert wmap.get(original_key) == shard_rel, original_key
        assert ("dragha_engine_mxfp8." + shared_key) not in wmap
        # Original FP8 shard is retained byte-identically in output.
        assert _sha256_file(out / s1) == before_hashes[s1]
        assert _sha256_file(out / s2) == before_hashes[s2]

        man = _load_json(out / MANIFEST, "manifest")
        assert man["status"] == "complete"
        assert man["metadata"]["format"] == FORMAT
        assert man["metadata"]["scale_granularity"] == [1, 32]
        assert man["metadata"]["scale_layout"] == "row_major_[N,K/32]"
        assert man["metadata"]["production_dispatch_wired"] is False
        assert man["metadata"]["research_prototype"] is True
        assert len(man["tensors"]) == 4
        by_src = {e["source_weight_key"]: e for e in man["tensors"]}
        assert set(by_src) == {gate_key, up_key, down_key, down2_key}

        # Verify each converted tensor against dequantize + scalar reference.
        source_defs = {
            gate_key: (w_gate, gate_scale, (135, 96)),
            up_key: (w_up, up_scale, (64, 64)),
            down_key: (w_down, down_scale, (128, 128)),
            down2_key: (w_down2, down2_scale, (32, 32)),
        }
        for key, (w_u8, w_scale, (n, k)) in source_defs.items():
            entry = by_src[key]
            assert entry["shape"] == [n, k]
            assert entry["scale_shape"] == [n, k // 32]
            side = out / entry["output_file"]
            w_name, s_name = _sidecar_keys(key)
            w_dtype, w_shape, w_raw = _tensor_payload(side, w_name)
            s_dtype, s_shape, s_raw = _tensor_payload(side, s_name)
            assert w_dtype == "F8_E4M3" and w_shape == [n, k]
            assert s_dtype == "F8_E8M0" and s_shape == [n, k // 32]
            assert len(w_raw) == n * k and len(s_raw) == n * (k // 32)
            assert not np.any((np.frombuffer(w_raw, np.uint8) & 0x7F) == 0x7F)
            assert not np.any(np.frombuffer(s_raw, np.uint8) == 255)
            # Recompute dequantized reference and scalar requantization.
            scales = w_scale.astype(np.float32)
            row_scales = scales[(np.arange(n) // 128), :]
            expanded = np.repeat(row_scales, 128, axis=1)[:, :k]
            deq = FP8_E4M3_LUT[w_u8] * expanded
            ref_codes, ref_scales = _reference_quantize_rows_scalar(deq)
            assert w_raw == ref_codes, f"{key}: vectorized weight differs from scalar reference"
            assert s_raw == ref_scales, f"{key}: vectorized scales differ from scalar reference"
            assert entry["source_sha256"] == _combine_hashes(
                hashlib.sha256(w_u8.tobytes()), hashlib.sha256(w_scale.tobytes())
            )
            # Sidecar payload bytes match header offsets.
            assert w_raw == _tensor_payload(side, w_name)[2]
            assert entry["metrics"]["elements"] == n * k
            assert entry["metrics"]["blocks"] == n * (k // 32)
            assert entry["metrics"]["blocks"] > 0
            if key == up_key:
                assert entry["metrics"]["zero_blocks"] == n * (k // 32)
                assert w_raw == bytes(n * k)
                assert s_raw == bytes([105] * (n * (k // 32))), (
                    "all-zero blocks must use the margin exponent 105"
                )

        # Default scope excludes shared expert; all-block128 includes it.
        out_all = base / "out_all"
        r_all = convert(src, out_all, scope="all-block128", chunk_rows=64)
        assert r_all["tensor_count"] == 5, r_all
        man_all = _load_json(out_all / MANIFEST, "manifest all")
        assert any(e["source_weight_key"] == shared_key for e in man_all["tensors"])

        # Chunk-size independence: chunk_rows=13 must match chunk_rows=17 bytes.
        out_chunk = base / "out_chunk"
        convert(src, out_chunk, scope="routed-experts", chunk_rows=13)
        for rel in ("dragha_engine_mxfp8/" + s1, "dragha_engine_mxfp8/" + s2):
            assert _sha256_file(out / rel) == _sha256_file(out_chunk / rel), rel

        # Idempotent rerun with unchanged source returns already_current.
        again = convert(src, out, scope="routed-experts", chunk_rows=17)
        assert again["status"] == "already_current", again

        # Strict failure fixtures.
        def expect_failure(label: str, tensors_bad: dict, needle: str) -> None:
            bad_src = base / ("bad_src_" + label)
            bad_out = base / ("bad_out_" + label)
            _write_fixture_checkpoint(bad_src, tensors_bad)
            try:
                convert(bad_src, bad_out, scope="routed-experts")
            except ConversionError as exc:
                assert needle in str(exc), f"{label}: expected {needle!r} in {exc!r}"
                assert not bad_out.exists(), f"{label}: output published on failure"
                return
            raise AssertionError(f"{label}: conversion unexpectedly succeeded")

        def one_tensor_fixture(w, w_shape, s, s_shape, dtype_w="F8_E4M3", dtype_s="F32"):
            k = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
            sk = k + "_scale_inv"
            return {
                k: ("model.safetensors", dtype_w, list(w_shape), w.tobytes()),
                sk: ("model.safetensors", dtype_s, list(s_shape), s.tobytes()),
            }

        bad_w = _fixture_fp8((32, 64), 3).copy()
        bad_w[5, 7] = 0x7F
        expect_failure("fp8_nan", one_tensor_fixture(
            bad_w, (32, 64), np.array([[0.5]], dtype="<f4"), (1, 1)), "non-finite source E4M3")
        bad_w2 = _fixture_fp8((32, 64), 3).copy()
        bad_w2[2, 1] = 0xFF
        expect_failure("fp8_nan_ff", one_tensor_fixture(
            bad_w2, (32, 64), np.array([[0.5]], dtype="<f4"), (1, 1)), "non-finite source E4M3")
        expect_failure("scale_nan", one_tensor_fixture(
            _fixture_fp8((32, 64), 4), (32, 64), np.array([[np.nan]], dtype="<f4"), (1, 1)),
            "non-finite source block scale")
        expect_failure("scale_inf", one_tensor_fixture(
            _fixture_fp8((32, 64), 4), (32, 64), np.array([[np.inf]], dtype="<f4"), (1, 1)),
            "non-finite source block scale")
        expect_failure("scale_neg", one_tensor_fixture(
            _fixture_fp8((32, 64), 4), (32, 64), np.array([[-1.0]], dtype="<f4"), (1, 1)),
            "negative source block scale")
        expect_failure("scale_shape", one_tensor_fixture(
            _fixture_fp8((32, 64), 4), (32, 64), np.array([[1.0, 2.0]], dtype="<f4"), (1, 2)),
            "scale shape")
        expect_failure("scale_dtype", one_tensor_fixture(
            _fixture_fp8((32, 64), 4), (32, 64),
            np.array([[1.0]], dtype="<f2"), (1, 1), dtype_s="F16"), "must be F32")
        expect_failure("weight_dtype", one_tensor_fixture(
            _fixture_fp8((32, 64), 4), (32, 64), np.array([[1.0]], dtype="<f4"), (1, 1),
            dtype_w="BF16"), "must be F8_E4M3")
        expect_failure("k_not_32", one_tensor_fixture(
            _fixture_fp8((32, 48), 4), (32, 48), np.array([[1.0, 2.0]], dtype="<f4"), (1, 2)),
            "K % 32")
        # Dequant overflow: 448 * 1e38 -> +inf in FP32.
        overflow_w = np.full((32, 32), 0x7E, dtype=np.uint8)
        expect_failure("dequant_overflow", one_tensor_fixture(
            overflow_w, (32, 32), np.array([[1e38]], dtype="<f4"), (1, 1)),
            "non-finite FP32 dequantized value")

        # Missing scale companion.
        k = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
        bad_missing = {
            k: ("model.safetensors", "F8_E4M3", [32, 32], _fixture_fp8((32, 32), 5).tobytes()),
        }
        expect_failure("missing_scale", bad_missing, "missing FP32 block-128 scale")

        # Resumability: simulate an interrupted staging directory (no output yet).
        resume_src = base / "resume_src"
        resume_out = base / "resume_out"
        _write_fixture_checkpoint(resume_src, tensors)
        staging_dir = resume_out.parent / (resume_out.name + STAGING_SUFFIX)
        # First run to completion into a throwaway location, then copy staging state.
        tmp_done = base / "tmp_done"
        convert(resume_src, tmp_done, scope="routed-experts", chunk_rows=17)
        # Remove output and populate staging with completed first shard + manifest progress.
        full_man = _load_json(tmp_done / MANIFEST, "done manifest")
        staging_dir.mkdir(parents=True, exist_ok=True)
        _materialize(resume_src, staging_dir)
        (staging_dir / SIDECAR_DIR).mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_done / "dragha_engine_mxfp8" / s1, staging_dir / "dragha_engine_mxfp8" / s1)
        partial = dict(full_man)
        partial["status"] = "in_progress"
        partial["tensors"] = [e for e in full_man["tensors"] if e["source_shard"] == s1]
        partial["shards"] = {s1: full_man["shards"][s1]}
        _write_json(staging_dir / MANIFEST, partial)
        r = convert(resume_src, resume_out, scope="routed-experts", chunk_rows=17)
        assert r["status"] == "converted"
        assert _sha256_file(resume_out / "dragha_engine_mxfp8" / s1) == \
               _sha256_file(tmp_done / "dragha_engine_mxfp8" / s1)
        assert _sha256_file(resume_out / "dragha_engine_mxfp8" / s2) == \
               _sha256_file(tmp_done / "dragha_engine_mxfp8" / s2)
    print("self-test ok")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Emit additive MXFP8 (E4M3 + UE8M0/32) research sidecars from FP8 block-128 experts."
    )
    ap.add_argument("source_dir", nargs="?")
    ap.add_argument("output_dir", nargs="?")
    ap.add_argument("--scope", choices=("routed-experts", "all-block128"),
                    default="routed-experts")
    ap.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    ap.add_argument("--self-test", action="store_true",
                    help="run CPU-only synthetic fixture checks and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        if args.source_dir or args.output_dir:
            ap.error("--self-test takes no source/output arguments")
        try:
            _self_test()
        except (AssertionError, ConversionError) as exc:
            print(f"self-test failed: {exc}", file=sys.stderr)
            return 1
        return 0
    if not args.source_dir or not args.output_dir:
        ap.error("source_dir and output_dir are required (or use --self-test)")
    try:
        result = convert(
            args.source_dir, args.output_dir, scope=args.scope, chunk_rows=args.chunk_rows
        )
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
