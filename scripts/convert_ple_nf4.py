#!/usr/bin/env python3
"""Sprint 35.4 offline converter: PLE n-gram table FP8 -> NF4 block-32 + channel norm.

Reads a Qwen4 checkpoint's FP8 PLE shards (`...ngram_embedding.shard_{N}.weight`
plus `weight_scale`), fits per-channel RMS normalization scales across the table
(and optionally a 16-entry k-means codebook), and writes interleaved 4-bit
sidecar shards (`dragha_engine_ple_nf4.*`) into a converted checkpoint copy while
retaining hardlinked original files for 100% FP8 fallback.

Interleaved row layout (matches `src/dtype.rs` and `qwen_ple_dequant_nf4_interleaved`):
  * packed nibbles: `ceil(dim / 2)` bytes (even col in low nibble, odd in high)
  * optional 1-byte zero pad so block scales start at `scale_off = (ceil(dim/2)+1) & ~1`
  * F16 block scales: `ceil(dim / 32)` little-endian IEEE-754 half floats
For Qwen4-35B (`dim = 128`), `scale_off = 64`, `row_bytes = 72` (~10.73 GiB for 160M rows).

Usage:
    python scripts/convert_ple_nf4.py <source_dir> <output_dir> --device cuda|cpu
    python scripts/convert_ple_nf4.py <source_dir> <output_dir> --device cuda --codebook kmeans16
    python scripts/convert_ple_nf4.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

INDEX_FILE = "model.safetensors.index.json"
PLE_NF4_PREFIX = "dragha_engine_ple_nf4."
PLE_NF4_MARKER_KEY = "dragha_engine_ple_nf4_pack"
PLE_NF4_SIDECAR_DIR = "dragha_engine_ple_nf4"
PLE_NF4_MANIFEST = "dragha_engine_ple_nf4_manifest.json"
STAGING_SUFFIX = ".ple_nf4_staging"
BLOCK_SIZE = 32
RMS_FLOOR = 1e-4
SHARDS_PER_FILE = 8

# Exact bitsandbytes NF4 codebook matching src/dtype.rs::NF4_CODEBOOK.
NF4_CODEBOOK = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()


def nf4_packed_row_bytes(dim: int) -> int:
    return (dim + 1) // 2


def nf4_interleaved_scale_offset(dim: int) -> int:
    return (nf4_packed_row_bytes(dim) + 1) & ~1


def nf4_block_scales_per_row(dim: int) -> int:
    return (dim + BLOCK_SIZE - 1) // BLOCK_SIZE


def nf4_interleaved_row_bytes(dim: int) -> int:
    return nf4_interleaved_scale_offset(dim) + nf4_block_scales_per_row(dim) * 2


def ple_nf4_shard_key(layer: int, shard: int) -> str:
    return f"{PLE_NF4_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.rows"


def ple_nf4_channel_scales_key(layer: int) -> str:
    return f"{PLE_NF4_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.channel_scales"


def ple_nf4_codebook_key(layer: int) -> str:
    return f"{PLE_NF4_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.codebook"


def _bf16_bits_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def _read_safetensors_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise RuntimeError(f"truncated safetensors header: {path}")
        (hlen,) = struct.unpack("<Q", prefix)
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    ordered: list[bytes] = []
    for name in sorted(tensors.keys()):
        dtype, shape, payload = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        ordered.append(payload)
    hbytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        for chunk in ordered:
            fh.write(chunk)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_json(path: Path, payload: dict) -> None:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _locate_ple_sources(src_dir: Path) -> tuple[dict, dict, dict, int, int, list[tuple[str, Path, int, int, tuple[int, int]]], list[float]]:
    config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = config.get("text_config", config)
    ple_layers = text_cfg.get("ple_layer_ids") or [2]
    layer = int(ple_layers[0]) - 1
    num_shards = int(text_cfg.get("split_ngram_parts") or 0)
    if num_shards <= 0:
        raise RuntimeError(f"config has no split_ngram_parts: {src_dir}")

    index_path = src_dir / INDEX_FILE
    if index_path.is_file():
        index_top = json.loads(index_path.read_text(encoding="utf-8"))
        wmap = dict(index_top["weight_map"])
    else:
        single = src_dir / "model.safetensors"
        if not single.is_file():
            raise RuntimeError(f"neither {INDEX_FILE} nor model.safetensors in {src_dir}")
        _, hdr = _read_safetensors_header(single)
        wmap = {k: "model.safetensors" for k in hdr.keys() if k != "__metadata__"}
        index_top = {"metadata": {}, "weight_map": wmap}

    header_cache: dict[str, tuple[int, dict]] = {}

    def get_entry(key: str) -> tuple[Path, int, dict]:
        rel = wmap[key]
        if rel not in header_cache:
            header_cache[rel] = _read_safetensors_header(src_dir / rel)
        data_start, hdr = header_cache[rel]
        return src_dir / rel, data_start, hdr[key]

    stem = f"layers.{layer}.ple.ple_embedding.ngram_embedding"
    shards_info: list[tuple[str, Path, int, int, tuple[int, int]]] = []
    shard_scales: list[float] = []
    for s in range(num_shards):
        full = f"model.language_model.{stem}.shard_{s}.weight"
        short = f"{stem}.shard_{s}.weight"
        key = full if full in wmap else short
        if key not in wmap:
            raise RuntimeError(f"missing PLE shard {s}: tried {full!r} and {short!r}")
        path, data_start, entry = get_entry(key)
        if entry["dtype"] != "F8_E4M3" or len(entry["shape"]) != 2:
            raise RuntimeError(f"{key}: expected 2D F8_E4M3, got {entry['dtype']} {entry['shape']}")
        off0, off1 = entry["data_offsets"]
        shards_info.append((key, path, data_start + off0, off1 - off0, (int(entry["shape"][0]), int(entry["shape"][1]))))

        # Scale lookup matching Rust probe_scale_name order: shared weight_scale -> per-shard weight_scale -> weight_scale_inv
        base = key[: -len(".weight")] if key.endswith(".weight") else key
        shared_prefix = key.rsplit(".shard_", 1)[0]
        scale_key = None
        for cand in (
            f"{shared_prefix}.weight_scale",
            f"{base}.weight_scale",
            f"{base}.weight_scale_inv",
        ):
            if cand in wmap:
                scale_key = cand
                break
        if scale_key is None:
            raise RuntimeError(f"missing PLE scale for {key}")
        spath, sdata_start, sentry = get_entry(scale_key)
        soff0, soff1 = sentry["data_offsets"]
        with open(spath, "rb") as fh:
            fh.seek(sdata_start + soff0)
            sraw = fh.read(soff1 - soff0)
        if sentry["dtype"] == "BF16":
            scale_val = _bf16_bits_to_f32(struct.unpack("<H", sraw)[0])
        elif sentry["dtype"] == "F32":
            scale_val = struct.unpack("<f", sraw)[0]
        else:
            raise RuntimeError(f"{scale_key}: unsupported PLE scale dtype {sentry['dtype']}")
        shard_scales.append(float(scale_val))

    return config, index_top, wmap, layer, num_shards, shards_info, shard_scales


def _read_shard_u8(path: Path, abs_offset: int, nbytes: int, shape: tuple[int, int]) -> np.ndarray:
    with open(path, "rb") as fh:
        fh.seek(abs_offset)
        buf = fh.read(nbytes)
    if len(buf) != nbytes:
        raise RuntimeError(f"short read from {path}: got {len(buf)}, expected {nbytes}")
    return np.frombuffer(buf, dtype=np.uint8).reshape(shape)


def _fit_kmeans16_codebook(samples: np.ndarray, iters: int = 40) -> np.ndarray:
    """Deterministic 1D Lloyd k-means on normalized values in [-1, 1] with exact 0 slot."""
    vals = np.asarray(samples, dtype=np.float32).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return NF4_CODEBOOK.copy()
    # Initialize from NF4 quantiles for deterministic convergence.
    centers = NF4_CODEBOOK.copy()
    for _ in range(iters):
        mids = 0.5 * (centers[:-1] + centers[1:])
        assign = np.searchsorted(mids, vals, side="left")
        new_centers = centers.copy()
        for k in range(16):
            mask = assign == k
            if np.any(mask):
                new_centers[k] = float(np.mean(vals[mask], dtype=np.float64))
        new_centers = np.sort(new_centers).astype(np.float32)
        if np.max(np.abs(new_centers - centers)) < 1e-6:
            centers = new_centers
            break
        centers = new_centers
    # Pin exact 0.0 on the entry closest to zero so zero blocks decode to exact 0.
    zero_idx = int(np.argmin(np.abs(centers)))
    centers[zero_idx] = 0.0
    centers = np.sort(centers).astype(np.float32)
    return centers


def _quantize_shard_numpy(
    raw_u8: np.ndarray,
    shard_scale: float,
    ch_scales_f32: np.ndarray,
    codebook_f32: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Quantize one FP8 shard [rows, dim] -> interleaved U8 [rows, row_bytes] + (sse, ref_ss, max_abs)."""
    rows, dim = raw_u8.shape
    packed_len = nf4_packed_row_bytes(dim)
    scale_off = nf4_interleaved_scale_offset(dim)
    n_blocks = nf4_block_scales_per_row(dim)
    row_bytes = nf4_interleaved_row_bytes(dim)
    mids = 0.5 * (codebook_f32[:-1] + codebook_f32[1:])
    zero_code = int(np.argmin(np.abs(codebook_f32)))

    out = np.zeros((rows, row_bytes), dtype=np.uint8)
    sse = 0.0
    ref_ss = 0.0
    max_abs = 0.0

    # Process in 65536-row chunks to keep host RAM bounded (~64 MiB working set).
    chunk_rows = 65536
    inv_ch = 1.0 / ch_scales_f32[None, :]
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        n = r1 - r0
        ref = FP8_E4M3_LUT[raw_u8[r0:r1]] * np.float32(shard_scale)
        norm = ref * inv_ch

        scales_f16 = np.empty((n, n_blocks), dtype=np.float16)
        codes = np.empty((n, dim), dtype=np.uint8)
        recon = np.empty((n, dim), dtype=np.float32)

        for b in range(n_blocks):
            c0 = b * BLOCK_SIZE
            c1 = min(dim, c0 + BLOCK_SIZE)
            blk = norm[:, c0:c1]
            amax = np.max(np.abs(blk), axis=1)
            s_f16 = amax.astype(np.float16)
            scales_f16[:, b] = s_f16
            s_f32 = s_f16.astype(np.float32)[:, None]
            nonzero = s_f32 > 0.0
            scaled = np.divide(blk, s_f32, out=np.zeros_like(blk), where=nonzero)
            c = np.searchsorted(mids, scaled, side="left").astype(np.uint8)
            c = np.where(nonzero, c, np.uint8(zero_code))
            codes[:, c0:c1] = c
            recon[:, c0:c1] = (codebook_f32[c] * s_f32) * ch_scales_f32[None, c0:c1]

        # Pack even -> low nibble, odd -> high nibble.
        even = codes[:, 0::2]
        if dim % 2 == 0:
            packed = even | (codes[:, 1::2] << 4)
        else:
            packed = np.zeros((n, packed_len), dtype=np.uint8)
            packed[:, : dim // 2] = even[:, : dim // 2] | (codes[:, 1::2] << 4)
            packed[:, -1] = even[:, -1]
        out[r0:r1, :packed_len] = packed
        out[r0:r1, scale_off:] = scales_f16.view(np.uint8).reshape(n, n_blocks * 2)

        diff = recon - ref
        sse += float(np.sum(diff.astype(np.float64) ** 2))
        ref_ss += float(np.sum(ref.astype(np.float64) ** 2))
        max_abs = max(max_abs, float(np.max(np.abs(diff))))

    return out, sse, ref_ss, max_abs


def _quantize_shard_torch_cuda(
    raw_u8: np.ndarray,
    shard_scale: float,
    ch_scales_f32: np.ndarray,
    codebook_f32: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """GPU-accelerated shard quantization using PyTorch CUDA (exact match to NumPy path)."""
    import torch

    rows, dim = raw_u8.shape
    packed_len = nf4_packed_row_bytes(dim)
    scale_off = nf4_interleaved_scale_offset(dim)
    n_blocks = nf4_block_scales_per_row(dim)
    row_bytes = nf4_interleaved_row_bytes(dim)
    zero_code = int(np.argmin(np.abs(codebook_f32)))

    lut_t = torch.from_numpy(FP8_E4M3_LUT).cuda()
    ch_t = torch.from_numpy(ch_scales_f32).cuda()
    inv_ch_t = 1.0 / ch_t
    cb_t = torch.from_numpy(codebook_f32).cuda()
    mids_t = 0.5 * (cb_t[:-1] + cb_t[1:])

    out = np.zeros((rows, row_bytes), dtype=np.uint8)
    sse = 0.0
    ref_ss = 0.0
    max_abs = 0.0

    chunk_rows = 262144
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        n = r1 - r0
        raw_t = torch.from_numpy(np.ascontiguousarray(raw_u8[r0:r1])).cuda()
        ref_t = lut_t[raw_t.to(torch.int64)] * float(shard_scale)
        norm_t = ref_t * inv_ch_t.unsqueeze(0)

        if dim % BLOCK_SIZE == 0:
            blk_t = norm_t.view(n, n_blocks, BLOCK_SIZE)
            amax_t = blk_t.abs().amax(dim=2)
            s_f16_t = amax_t.to(torch.float16)
            s_f32_t = s_f16_t.to(torch.float32).unsqueeze(2)
            nz = s_f32_t > 0.0
            scaled_t = torch.where(nz, blk_t / torch.where(nz, s_f32_t, torch.ones_like(s_f32_t)), torch.zeros_like(blk_t))
            # side='left' equivalent via bucketize(right=False): exact tie goes to lower index.
            codes_blk = torch.bucketize(scaled_t, mids_t, right=False).to(torch.uint8)
            codes_blk = torch.where(nz, codes_blk, torch.full_like(codes_blk, zero_code))
            recon_t = (cb_t[codes_blk.to(torch.int64)] * s_f32_t).view(n, dim) * ch_t.unsqueeze(0)
            codes_t = codes_blk.view(n, dim)
        else:
            # General tail-block path
            s_f16_list = []
            codes_list = []
            recon_list = []
            for b in range(n_blocks):
                c0 = b * BLOCK_SIZE
                c1 = min(dim, c0 + BLOCK_SIZE)
                blk_t = norm_t[:, c0:c1]
                amax_t = blk_t.abs().amax(dim=1)
                s_f16 = amax_t.to(torch.float16)
                s_f32 = s_f16.to(torch.float32).unsqueeze(1)
                nz = s_f32 > 0.0
                scaled_t = torch.where(nz, blk_t / torch.where(nz, s_f32, torch.ones_like(s_f32)), torch.zeros_like(blk_t))
                c_t = torch.bucketize(scaled_t, mids_t, right=False).to(torch.uint8)
                c_t = torch.where(nz, c_t, torch.full_like(c_t, zero_code))
                s_f16_list.append(s_f16)
                codes_list.append(c_t)
                recon_list.append((cb_t[c_t.to(torch.int64)] * s_f32) * ch_t[c0:c1].unsqueeze(0))
            s_f16_t = torch.stack(s_f16_list, dim=1)
            codes_t = torch.cat(codes_list, dim=1)
            recon_t = torch.cat(recon_list, dim=1)

        if dim % 2 == 0:
            packed_t = codes_t[:, 0::2] | (codes_t[:, 1::2] << 4)
        else:
            packed_t = torch.zeros((n, packed_len), dtype=torch.uint8, device="cuda")
            packed_t[:, : dim // 2] = codes_t[:, 0 : dim - 1 : 2] | (codes_t[:, 1::2] << 4)
            packed_t[:, -1] = codes_t[:, -1]

        out[r0:r1, :packed_len] = packed_t.cpu().numpy()
        out[r0:r1, scale_off:] = s_f16_t.cpu().numpy().view(np.uint8).reshape(n, n_blocks * 2)

        diff_t = recon_t - ref_t
        sse += float(diff_t.double().pow(2).sum().item())
        ref_ss += float(ref_t.double().pow(2).sum().item())
        max_abs = max(max_abs, float(diff_t.abs().max().item()))

    return out, sse, ref_ss, max_abs


def convert_ple_nf4_into_staging(
    src_dir: Path,
    staging_dir: Path,
    wmap: dict[str, str],
    config: dict,
    device: str = "cpu",
    codebook_kind: str = "nf4",
    calib_rows: int = 16384,
) -> dict:
    """Emit NF4 PLE sidecar safetensors into `staging_dir` and update `wmap` + `config` in place."""
    if codebook_kind not in ("nf4", "kmeans16"):
        raise ValueError(f"unsupported codebook_kind {codebook_kind!r}: expected 'nf4' or 'kmeans16'")
    t0 = time.monotonic()
    _, _, _, layer, num_shards, shards_info, shard_scales = _locate_ple_sources(src_dir)
    shard_rows, dim = shards_info[0][4]
    for key, _, _, _, shape in shards_info:
        if shape != (shard_rows, dim):
            raise RuntimeError(f"{key}: inconsistent shape {shape}, expected {(shard_rows, dim)}")
    total_rows = shard_rows * num_shards
    row_bytes = nf4_interleaved_row_bytes(dim)

    # Pass 1: exact streaming per-channel RMS across all shards (and sample for kmeans16 if requested).
    sum_sq = np.zeros(dim, dtype=np.float64)
    sample_list: list[np.ndarray] = []
    sample_per_shard = max(1, (calib_rows + num_shards - 1) // num_shards)
    rng = np.random.default_rng(3504)
    use_cuda = device == "cuda"
    torch_mod = None
    if use_cuda:
        import torch as torch_mod
        if not torch_mod.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        lut_gpu = torch_mod.from_numpy(FP8_E4M3_LUT).cuda()

    for s, (_, path, abs_off, nbytes, shape) in enumerate(shards_info):
        raw_u8 = _read_shard_u8(path, abs_off, nbytes, shape)
        scale = shard_scales[s]
        if use_cuda:
            # Accumulate on GPU in chunks to avoid OOM on large shards.
            for r0 in range(0, shard_rows, 262144):
                r1 = min(shard_rows, r0 + 262144)
                rt = torch_mod.from_numpy(np.ascontiguousarray(raw_u8[r0:r1])).cuda()
                ft = lut_gpu[rt.to(torch_mod.int64)] * float(scale)
                sum_sq += ft.double().pow(2).sum(dim=0).cpu().numpy()
        else:
            for r0 in range(0, shard_rows, 65536):
                r1 = min(shard_rows, r0 + 65536)
                f = FP8_E4M3_LUT[raw_u8[r0:r1]] * np.float32(scale)
                sum_sq += np.sum(f.astype(np.float64) ** 2, axis=0)
        if codebook_kind == "kmeans16":
            k = min(sample_per_shard, shard_rows)
            idx = rng.choice(shard_rows, size=k, replace=False) if k < shard_rows else np.arange(shard_rows)
            sample_list.append(FP8_E4M3_LUT[raw_u8[idx]] * np.float32(scale))

    rms = np.sqrt(sum_sq / float(total_rows))
    ch_scales_f16 = np.maximum(rms, RMS_FLOOR).astype(np.float16)
    ch_scales_f32 = ch_scales_f16.astype(np.float32)

    if codebook_kind == "kmeans16":
        calib = np.concatenate(sample_list, axis=0)
        norm = calib / ch_scales_f32[None, :]
        n_blocks = nf4_block_scales_per_row(dim)
        scaled_parts = []
        for b in range(n_blocks):
            c0 = b * BLOCK_SIZE
            c1 = min(dim, c0 + BLOCK_SIZE)
            blk = norm[:, c0:c1]
            s_f32 = np.max(np.abs(blk), axis=1).astype(np.float16).astype(np.float32)[:, None]
            nz = s_f32 > 0.0
            scaled_parts.append(np.divide(blk, s_f32, out=np.zeros_like(blk), where=nz))
        codebook_f32 = _fit_kmeans16_codebook(np.concatenate(scaled_parts, axis=1))
    else:
        codebook_f32 = NF4_CODEBOOK.copy()

    # Pass 2: quantize shards and emit grouped sidecar safetensors.
    sidecar_dir = staging_dir / PLE_NF4_SIDECAR_DIR
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    meta_rel = f"{PLE_NF4_SIDECAR_DIR}/ple_nf4_meta.safetensors"
    ch_key = ple_nf4_channel_scales_key(layer)
    cb_key = ple_nf4_codebook_key(layer)
    _write_safetensors(
        staging_dir / meta_rel,
        {
            ch_key: ("F16", [dim], ch_scales_f16.tobytes()),
            cb_key: ("F32", [16], codebook_f32.astype("<f4").tobytes()),
        },
        metadata={
            "format": "nf4_block32_chan_rms",
            "layout": "interleaved_row",
            "codebook_kind": codebook_kind,
            "version": "1",
        },
    )
    wmap[ch_key] = meta_rel
    wmap[cb_key] = meta_rel

    quant_fn = _quantize_shard_torch_cuda if use_cuda else _quantize_shard_numpy
    total_sse = 0.0
    total_ref_ss = 0.0
    worst_abs = 0.0
    part_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    part_idx = 0

    def flush_part() -> None:
        nonlocal part_tensors, part_idx
        if not part_tensors:
            return
        rel = f"{PLE_NF4_SIDECAR_DIR}/ple_nf4_part_{part_idx:03d}.safetensors"
        _write_safetensors(
            staging_dir / rel,
            part_tensors,
            metadata={"format": "nf4_block32_chan_rms", "layout": "interleaved_row", "version": "1"},
        )
        for k in part_tensors:
            wmap[k] = rel
        part_tensors = {}
        part_idx += 1

    for s, (_, path, abs_off, nbytes, shape) in enumerate(shards_info):
        raw_u8 = _read_shard_u8(path, abs_off, nbytes, shape)
        interleaved, sse, ref_ss, max_abs = quant_fn(raw_u8, shard_scales[s], ch_scales_f32, codebook_f32)
        total_sse += sse
        total_ref_ss += ref_ss
        worst_abs = max(worst_abs, max_abs)
        skey = ple_nf4_shard_key(layer, s)
        part_tensors[skey] = ("U8", [shard_rows, row_bytes], interleaved.tobytes())
        if len(part_tensors) >= SHARDS_PER_FILE:
            flush_part()
        if (s + 1) % 16 == 0 or s + 1 == num_shards:
            rel_mse_so_far = total_sse / total_ref_ss if total_ref_ss > 0 else 0.0
            print(
                f"[ple-nf4] shard {s + 1}/{num_shards} rel_mse={rel_mse_so_far:.6f} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )
    flush_part()

    marker = {
        "version": 1,
        "format": "nf4_block32_chan_rms",
        "layout": "interleaved_row",
        "block_size": BLOCK_SIZE,
        "dim": dim,
        "row_bytes": row_bytes,
        "codebook_kind": codebook_kind,
    }
    config[PLE_NF4_MARKER_KEY] = marker

    fp8_bytes = total_rows * dim
    nf4_bytes = total_rows * row_bytes
    rel_mse = total_sse / total_ref_ss if total_ref_ss > 0 else 0.0
    rmse = float(np.sqrt(total_sse / float(total_rows * dim)))
    manifest = {
        "artifact": "dragha_engine_ple_nf4_pack",
        "version": 1,
        "marker_key": PLE_NF4_MARKER_KEY,
        "marker": marker,
        "layer": layer,
        "num_shards": num_shards,
        "shard_rows": shard_rows,
        "total_rows": total_rows,
        "dim": dim,
        "row_bytes": row_bytes,
        "codebook_kind": codebook_kind,
        "codebook": [float(x) for x in codebook_f32.tolist()],
        "channel_scales_f16": [float(x) for x in ch_scales_f32.tolist()],
        "metrics": {
            "rel_mse": rel_mse,
            "rmse": rmse,
            "max_abs": worst_abs,
            "fp8_table_bytes": fp8_bytes,
            "nf4_table_bytes": nf4_bytes,
            "footprint_ratio": nf4_bytes / fp8_bytes if fp8_bytes > 0 else 0.0,
            "elapsed_seconds": time.monotonic() - t0,
        },
        "status": "complete",
    }
    _write_json(staging_dir / PLE_NF4_MANIFEST, manifest)
    return manifest


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_standalone(
    source_dir: str | Path,
    output_dir: str | Path,
    device: str = "cpu",
    codebook_kind: str = "nf4",
    calib_rows: int = 16384,
) -> dict:
    src = Path(source_dir).resolve()
    out = Path(output_dir).resolve()
    if out == src:
        raise RuntimeError("output_dir must differ from source_dir")
    if out.exists():
        man_path = out / PLE_NF4_MANIFEST
        if man_path.is_file():
            man = json.loads(man_path.read_text(encoding="utf-8"))
            if man.get("status") == "complete" and man.get("codebook_kind") == codebook_kind:
                print(f"already current: {out}")
                return man
        raise RuntimeError(f"output_dir {out} already exists; remove it or pick another path")

    staging = out.parent / (out.name + STAGING_SUFFIX)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        # Hardlink every original file (zero extra disk bytes for original shards).
        for item in sorted(src.iterdir()):
            if item.name in ("config.json", INDEX_FILE, PLE_NF4_MANIFEST, PLE_NF4_SIDECAR_DIR):
                continue
            if item.is_file():
                _hardlink_or_copy(item, staging / item.name)
            elif item.is_dir():
                shutil.copytree(item, staging / item.name)

        config, index_top, wmap, _, _, _, _ = _locate_ple_sources(src)
        # Drop any pre-existing PLE NF4 keys before regenerating.
        wmap = {k: v for k, v in wmap.items() if not k.startswith(PLE_NF4_PREFIX)}
        manifest = convert_ple_nf4_into_staging(
            src,
            staging,
            wmap,
            config,
            device=device,
            codebook_kind=codebook_kind,
            calib_rows=calib_rows,
        )
        _write_json(staging / "config.json", config)
        index_out = dict(index_top)
        index_out["weight_map"] = wmap
        _write_json(staging / INDEX_FILE, index_out)
        os.rename(staging, out)
        print(
            f"published NF4 PLE pack: {out} (codebook={codebook_kind}, "
            f"rel_mse={manifest['metrics']['rel_mse']:.6f}, "
            f"fp8={manifest['metrics']['fp8_table_bytes'] / (1024**3):.2f} GiB -> "
            f"nf4={manifest['metrics']['nf4_table_bytes'] / (1024**3):.2f} GiB)"
        )
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _self_test() -> None:
    tiny = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tiny_qwen4"
    assert tiny.is_dir(), f"missing tiny fixture at {tiny}"
    with tempfile.TemporaryDirectory(prefix="dragha_engine_ple_nf4_test_") as td:
        for cb in ("nf4", "kmeans16"):
            out_dir = Path(td) / f"tiny_{cb}"
            man = convert_standalone(tiny, out_dir, device="cpu", codebook_kind=cb, calib_rows=256)
            assert man["status"] == "complete"
            assert man["dim"] == 8
            assert man["row_bytes"] == 6
            assert man["metrics"]["rel_mse"] < 0.05, man["metrics"]
            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            assert cfg[PLE_NF4_MARKER_KEY]["codebook_kind"] == cb
            idx = json.loads((out_dir / INDEX_FILE).read_text(encoding="utf-8"))
            wm = idx["weight_map"]
            assert ple_nf4_channel_scales_key(1) in wm
            assert ple_nf4_codebook_key(1) in wm
            for s in range(4):
                assert ple_nf4_shard_key(1, s) in wm
            # Verify idempotency skip.
            man2 = convert_standalone(tiny, out_dir, device="cpu", codebook_kind=cb, calib_rows=256)
            assert man2["status"] == "complete"
    # Verify exact row_bytes for production dim=128.
    assert nf4_interleaved_scale_offset(128) == 64
    assert nf4_interleaved_row_bytes(128) == 72
    print("convert_ple_nf4 self-test ok")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert Qwen4 FP8 PLE n-gram table to interleaved NF4 block-32 + channel-norm sidecars."
    )
    ap.add_argument("source_dir", nargs="?")
    ap.add_argument("output_dir", nargs="?")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--codebook", choices=("nf4", "kmeans16"), default="nf4")
    ap.add_argument("--calib-rows", type=int, default=16384)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    if not args.source_dir or not args.output_dir:
        ap.error("source_dir and output_dir are required (or use --self-test)")
    convert_standalone(
        args.source_dir,
        args.output_dir,
        device=args.device,
        codebook_kind=args.codebook,
        calib_rows=args.calib_rows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
