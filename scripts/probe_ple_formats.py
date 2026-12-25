#!/usr/bin/env python3
"""Sprint 35.4 probe: real-row PLE reconstruction error for 4-bit formats.

Compares candidate 4-bit encodings of the Qwen4 PLE n-gram embedding table
against the checkpoint's own dequantized FP8 reference, on identical sampled
rows, with an independent calibration/test split:

  * ``nf4_block32``               NF4 (bitsandbytes levels), block-32 FP16 scales
  * ``nf4_block32_chan_rms``      NF4 block-32 + per-channel RMS normalization
  * ``int4_block32_chan_rms``     symmetric INT4 block-32 + channel RMS norm
  * ``nvfp4_block16``             E2M1 FP4, block-16 UE4M3 scales, per-row FP32
                                  global scale (in-tree NVFP4 convention)
  * ``nf4_row_chan_rms``          NF4 per-row scale + channel RMS norm
  * ``kmeans16_block32_chan_rms`` trained 16-entry scalar codebook (k-means on
                                  chan-normalized, block-32-amax-normalized
                                  calibration values), block-32 FP16 scales

Conventions (part of the measured metric, not post-hoc corrections):

* NF4 levels are the standard ascending bitsandbytes values.
* Two 4-bit codes are packed per byte with the **even channel in the low
  nibble** and the odd channel in the high nibble (the packing the Rust codec
  agent owns; this probe round-trips through actual packed bytes).
* Every FP16-encoded quantity -- block/row scales, per-channel RMS scales and
  k-means centers -- is rounded to FP16 and the *rounded* value is used for
  both quantization division and dequantization multiplication.
* NVFP4 block scales are UE4M3-encoded (unsigned E4M3, code ``0x7F`` never
  emitted, mirroring ``f32_to_e4m3_pos`` in
  ``csrc/cuda_shims/qwen_moe_nvfp4.cuh``); its per-row global scale stays FP32,
  matching the in-tree dense NVFP4 quantizer.

Real-checkpoint sampling uses only NumPy + raw mmap'd safetensors (no torch,
no GPU): shard tensors ``...layers.{L}.ple.ple_embedding.ngram_embedding
.shard_{N}.weight`` (F8_E4M3) plus the scalar BF16 ``weight_scale`` companion
(shared ``ngram_embedding.weight_scale`` preferred, then per-shard
``shard_{N}.weight_scale``, then ``.weight_scale_inv`` -- the resolution order
of ``src/model_executor/models/qwen4/layers.rs`` / ``weights.rs``). The
reference row is ``FP8_E4M3(byte) * weight_scale`` in float32 (optionally
BF16-rounded with ``--reference-bf16`` to mirror the gathered-row rounding).

Frequent-token rows: ``--frequent-token-ids`` / ``--frequent-token-ids-file``
accept token ids whose PLE rows are derived with the engine's own
``ngram_index`` hash replication (``ple.rs`` semantics) from the checkpoint's
``layer_multipliers`` / ``ngram_heads_offsets`` / ``ngram_heads_vocab_sizes``
constants, using an EOS-padded history ``[eos, eos, token]`` by default
(``--frequent-context self`` uses ``[token, token, token]``). Those rows are
held out of calibration and appended to the test set; per-format metrics over
that subset are reported separately when present.

Scope guardrail: this measures reconstruction error against the FP8 source
rows only. It makes **no claim about gold/downstream quality** -- that is the
Sprint 35.0 perplexity/logprob harness's job.

Usage
-----
    # small synthetic end-to-end validation (writes a fixture checkpoint):
    python scripts/probe_ple_formats.py --synthetic \
        --n-calib 1024 --n-test 1024 --json-out ple_synth.json

    # real checkpoint (rows are mmap-sampled; nothing else is loaded):
    python scripts/probe_ple_formats.py \
        --checkpoint /content/models/Qwen4-35B-A3B-FP8 \
        --n-calib 8192 --n-test 8192 \
        --frequent-token-ids-file frequent_tokens.json \
        --json-out ple35_report.json

    # committed tiny fixture (width-8 shards, 256 rows total):
    python scripts/probe_ple_formats.py \
        --checkpoint tests/fixtures/tiny_qwen4 --n-calib 64 --n-test 64

    # codec/metric invariant checks only:
    python scripts/probe_ple_formats.py --self-check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Format constants
# --------------------------------------------------------------------------

# Standard NF4 levels (bitsandbytes), ascending.
NF4_LEVELS = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526825,
        -0.39491748809814453,
        -0.2844413819652509,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.2461123017578125,
        0.33791524171829224,
        0.44070982933044434,
        0.56261700391769477,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)

# Symmetric signed INT4 codes -8..7 (scale = amax/7, so magnitudes map to
# -7..7; code -8 is representable but never emitted by this scaling).
INT4_LEVELS = np.arange(-8, 8, dtype=np.float32)

# FP4 E2M1 magnitudes indexed by low 3 bits of the nibble (sign = bit 3),
# matching fp4_e2m1_to_f32 in csrc/cuda_shims/qwen_common.cuh.
E2M1_MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_LUT16 = np.array(
    [E2M1_MAGNITUDES[n & 0x7] * (-1.0 if n & 0x8 else 1.0) for n in range(16)],
    dtype=np.float32,
)

VARIANT_ORDER = [
    "nf4_block32",
    "nf4_block32_chan_rms",
    "int4_block32_chan_rms",
    "nvfp4_block16",
    "nf4_row_chan_rms",
    "kmeans16_block32_chan_rms",
]

VARIANT_DESCRIPTIONS = {
    "nf4_block32": (
        "NF4 ascending bitsandbytes levels, per-32-element FP16 absmax scale, "
        "no channel normalization"
    ),
    "nf4_block32_chan_rms": (
        "NF4 per-32 FP16 scales after dividing by per-channel RMS scales "
        "(FP16-encoded, fit on calibration rows)"
    ),
    "int4_block32_chan_rms": (
        "Symmetric INT4 (codes -8..7, scale=amax/7) per-32 FP16 scales after "
        "per-channel RMS normalization"
    ),
    "nvfp4_block16": (
        "NVFP4: E2M1 nibbles, block-16 UE4M3 scales, per-row FP32 global scale "
        "gs=amax/(6*448) (in-tree dense convention), no channel normalization"
    ),
    "nf4_row_chan_rms": (
        "NF4 with one FP16 scale per row (amax over the chan-normalized row) "
        "+ per-channel RMS normalization"
    ),
    "kmeans16_block32_chan_rms": (
        "16-entry scalar codebook trained by deterministic k-means on "
        "chan-normalized calibration values divided by their block-32 amax "
        "(unit-range training distribution, like NF4 levels; centers "
        "FP16-encoded, sorted ascending), per-32 FP16 block scales"
    ),
}


def bytes_per_row(variant: str, width: int) -> tuple[int, int]:
    """(packed bytes/row excluding shared vectors, shared overhead bytes)."""
    nibbles = (width + 1) // 2
    chan_overhead = width * 2  # FP16 per-channel vector, amortized over table
    if variant == "nf4_block32":
        return nibbles + ((width + 31) // 32) * 2, 0
    if variant in ("nf4_block32_chan_rms", "int4_block32_chan_rms"):
        return nibbles + ((width + 31) // 32) * 2, chan_overhead
    if variant == "nvfp4_block16":
        # nibbles + one UE4M3 byte per 16 + one FP32 global scale per row.
        return nibbles + ((width + 15) // 16) * 1 + 4, 0
    if variant == "nf4_row_chan_rms":
        return nibbles + 2, chan_overhead
    if variant == "kmeans16_block32_chan_rms":
        return nibbles + ((width + 31) // 32) * 2, chan_overhead + 16 * 2
    raise ValueError(f"unknown variant {variant!r}")


# --------------------------------------------------------------------------
# Scalar codecs: FP8 E4M3 (reference), UE4M3 (NVFP4 scales), BF16, FP16
# --------------------------------------------------------------------------


def build_e4m3_lut() -> np.ndarray:
    """float8_e4m3fn byte -> f32, mirroring src/dtype.rs exactly."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.float32(np.nan)
        elif exp == 0:
            lut[b] = np.float32(sign * (mant / 8.0) * 2.0**-6)
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 8.0) * 2.0 ** (exp - 7))
    return lut


E4M3_LUT = build_e4m3_lut()
E4M3_NAN_CODES = np.array([0x7F, 0xFF], dtype=np.uint8)


def _build_ue4m3_positive_values() -> np.ndarray:
    """UE4M3 representable positives for codes 0..=126 (127 never emitted)."""
    vals = np.empty(127, dtype=np.float32)
    for code in range(127):
        exp = code >> 3
        mant = code & 0x07
        if exp == 0:
            vals[code] = np.float32((mant / 8.0) * 2.0**-6)
        else:
            vals[code] = np.float32((1.0 + mant / 8.0) * 2.0 ** (exp - 7))
    return vals


UE4M3_POS_VALS = _build_ue4m3_positive_values()
UE4M3_POS_MIDS = (UE4M3_POS_VALS[:-1] + UE4M3_POS_VALS[1:]) / 2.0
# Positive E4M3 magnitudes (same numbers, indexed by magnitude code 0..126).
E4M3_POS_VALS = UE4M3_POS_VALS
E4M3_POS_MIDS = UE4M3_POS_MIDS


def ue4m3_encode(values: np.ndarray) -> np.ndarray:
    """Nearest UE4M3 code (0..126); input clamped to [0, 448] (ties up)."""
    v = np.clip(np.nan_to_num(values.astype(np.float32), nan=0.0), 0.0, 448.0)
    return np.searchsorted(UE4M3_POS_MIDS, v, side="right").astype(np.uint8)


def ue4m3_decode(codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(codes)
    out = np.array(UE4M3_POS_VALS[np.minimum(codes.astype(np.intp), 126)], dtype=np.float32)
    out = np.where(codes == 127, np.float32(np.nan), out)
    return out


def encode_e4m3(values: np.ndarray) -> np.ndarray:
    """Nearest float8_e4m3fn bytes (used only for the synthetic fixture)."""
    v = np.asarray(values, dtype=np.float32)
    sign = np.signbit(v)
    idx = np.searchsorted(E4M3_POS_MIDS, np.minimum(np.abs(v), 448.0), side="right")
    codes = idx.astype(np.uint8)
    codes[sign] |= np.uint8(0x80)
    codes[np.isnan(v)] = np.uint8(0x7F)
    return codes


def fp16_round(values: np.ndarray, *, nonnegative: bool = False) -> np.ndarray:
    """Round to FP16 then back to FP32; the rounded value is what gets used."""
    v = np.asarray(values, dtype=np.float32)
    lo, hi = (0.0, 65504.0) if nonnegative else (-65504.0, 65504.0)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.clip(v, lo, hi).astype(np.float16).astype(np.float32)


def bf16_round(values: np.ndarray) -> np.ndarray:
    """Round float32 to BF16 (round-to-nearest-even), as in src/dtype.rs."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def bf16_bytes_to_f32(data: bytes) -> np.ndarray:
    bits = np.frombuffer(data, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32)


# --------------------------------------------------------------------------
# Nibble packing: even channel -> low nibble, odd channel -> high nibble
# --------------------------------------------------------------------------


def pack_codes(codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.ndim != 2:
        raise ValueError("pack_codes expects a 2D [rows, width] code array")
    even = codes[:, 0::2]
    odd = codes[:, 1::2]
    if odd.shape[1] < even.shape[1]:
        odd = np.pad(odd, ((0, 0), (0, even.shape[1] - odd.shape[1])))
    return even | (odd << np.uint8(4))


def unpack_codes(packed: np.ndarray, width: int) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    out = np.empty((packed.shape[0], width), dtype=np.uint8)
    out[:, 0::2] = packed & np.uint8(0x0F)
    odd_cols = packed >> np.uint8(4)
    n_odd = out[:, 1::2].shape[1]
    out[:, 1::2] = odd_cols[:, :n_odd]
    return out


def _nearest_idx(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Index of nearest level (midpoints, ties go to the upper level)."""
    mids = (levels[:-1].astype(np.float64) + levels[1:].astype(np.float64)) / 2.0
    return np.searchsorted(mids, values, side="right").astype(np.uint8)


# --------------------------------------------------------------------------
# Quantizers (all round-trip through packed nibbles)
# --------------------------------------------------------------------------


def _normalize(x: np.ndarray, channel_used: np.ndarray | None) -> np.ndarray:
    if channel_used is None:
        return x
    denom = np.where(channel_used > 0, channel_used, np.float32(1.0))
    return x / denom[None, :]


def _denormalize(xn: np.ndarray, channel_used: np.ndarray | None) -> np.ndarray:
    if channel_used is None:
        return xn
    return xn * channel_used[None, :]


def _lut_block_recon(
    xn: np.ndarray, levels: np.ndarray, block: int, amax_divisor: float
) -> np.ndarray:
    rows, width = xn.shape
    nblocks = (width + block - 1) // block
    padded_width = nblocks * block
    xp = xn if padded_width == width else np.pad(xn, ((0, 0), (0, padded_width - width)))
    blocks = xp.reshape(rows, nblocks, block)
    amax = np.max(np.abs(blocks), axis=2)
    scale = fp16_round(amax / np.float32(amax_divisor), nonnegative=True)
    denom = np.where(scale > 0, scale, np.float32(1.0))
    codes = _nearest_idx(blocks / denom[:, :, None], levels)
    packed = pack_codes(codes.reshape(rows, padded_width))
    codes2 = unpack_codes(packed, padded_width).reshape(rows, nblocks, block)
    recon = levels[codes2] * scale[:, :, None]
    return recon.reshape(rows, padded_width)[:, :width]


def _lut_row_recon(xn: np.ndarray, levels: np.ndarray, amax_divisor: float) -> np.ndarray:
    rows, width = xn.shape
    amax = np.max(np.abs(xn), axis=1)
    scale = fp16_round(amax / np.float32(amax_divisor), nonnegative=True)
    denom = np.where(scale > 0, scale, np.float32(1.0))
    codes = _nearest_idx(xn / denom[:, None], levels)
    packed = pack_codes(codes)
    codes2 = unpack_codes(packed, width)
    return levels[codes2] * scale[:, None]


def _nvfp4_recon(x: np.ndarray) -> np.ndarray:
    rows, width = x.shape
    block = 16
    nblocks = (width + block - 1) // block
    padded_width = nblocks * block
    xp = x if padded_width == width else np.pad(x, ((0, 0), (0, padded_width - width)))
    blocks = xp.reshape(rows, nblocks, block)
    row_amax = np.max(np.abs(xp), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        gs = np.where(row_amax > 0, row_amax / np.float32(6.0 * 448.0), np.float32(0.0))
        block_amax = np.max(np.abs(blocks), axis=2)
        target = np.where(
            gs[:, None] > 0, block_amax / (np.float32(6.0) * gs[:, None]), np.float32(0.0)
        )
    ue_code = ue4m3_encode(target)
    s_q = ue4m3_decode(ue_code) * gs[:, None]
    denom = np.where(s_q > 0, s_q, np.float32(1.0))
    norm = blocks / denom[:, :, None]
    mag_idx = _nearest_idx(np.abs(norm), E2M1_MAGNITUDES)
    nibbles = ((norm < 0).astype(np.uint8) << np.uint8(3)) | mag_idx
    packed = pack_codes(nibbles.reshape(rows, padded_width))
    nibbles2 = unpack_codes(packed, padded_width).reshape(rows, nblocks, block)
    recon = E2M1_LUT16[nibbles2] * s_q[:, :, None]
    return recon.reshape(rows, padded_width)[:, :width]


def reconstruct_variant(
    variant: str,
    x: np.ndarray,
    channel_used: np.ndarray | None,
    kmeans_centers: np.ndarray | None,
) -> np.ndarray:
    if variant == "nf4_block32":
        return _lut_block_recon(x, NF4_LEVELS, 32, 1.0)
    if variant == "nf4_block32_chan_rms":
        recon_n = _lut_block_recon(_normalize(x, channel_used), NF4_LEVELS, 32, 1.0)
        return _denormalize(recon_n, channel_used)
    if variant == "int4_block32_chan_rms":
        recon_n = _lut_block_recon(_normalize(x, channel_used), INT4_LEVELS, 32, 7.0)
        return _denormalize(recon_n, channel_used)
    if variant == "nvfp4_block16":
        return _nvfp4_recon(x)
    if variant == "nf4_row_chan_rms":
        recon_n = _lut_row_recon(_normalize(x, channel_used), NF4_LEVELS, 1.0)
        return _denormalize(recon_n, channel_used)
    if variant == "kmeans16_block32_chan_rms":
        if kmeans_centers is None:
            raise ValueError("kmeans16 variant requires trained centers")
        amax_div = float(np.max(np.abs(kmeans_centers)))
        if amax_div <= 0:
            raise ValueError("degenerate k-means codebook (all centers are zero)")
        recon_n = _lut_block_recon(
            _normalize(x, channel_used), kmeans_centers, 32, amax_div
        )
        return _denormalize(recon_n, channel_used)
    raise ValueError(f"unknown variant {variant!r}")


def train_channel_rms(calib: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel RMS over calibration rows; returns (FP16-used, raw)."""
    rms = np.sqrt(np.mean(calib.astype(np.float64) ** 2, axis=0)).astype(np.float32)
    return fp16_round(rms, nonnegative=True), rms


def _block32_normalized_values(calib_norm: np.ndarray, block: int = 32) -> np.ndarray:
    """Chan-normalized calib values divided by their per-block amax.

    Training distribution matches deployment: at reconstruction each block is
    scaled by amax/max|center|, so centers live on roughly the NF4 unit
    range instead of the raw (heavy-tailed) chan-normalized range.
    """
    xn = np.asarray(calib_norm, dtype=np.float32)
    rows, width = xn.shape
    nblocks = (width + block - 1) // block
    padded_width = nblocks * block
    xp = xn if padded_width == width else np.pad(xn, ((0, 0), (0, padded_width - width)))
    blocks = xp.reshape(rows, nblocks, block)
    amax = np.max(np.abs(blocks), axis=2, keepdims=True)
    normed = blocks / np.where(amax > 0, amax, np.float32(1.0))
    return normed.reshape(rows, padded_width)[:, :width].ravel().astype(np.float64)


def train_kmeans16(
    calib_norm: np.ndarray, max_samples: int, iters: int
) -> tuple[np.ndarray, dict]:
    """Deterministic Lloyd k-means (16 centers) on block-normalized values.

    Training values are the chan-normalized calibration values divided by
    their block-32 amax. Init: NF4 levels scaled by the sample RMS. Empty
    clusters keep their previous center. Final centers are FP16-rounded and
    sorted ascending; the rounded centers are what reconstruction uses.
    """
    flat = _block32_normalized_values(calib_norm)
    if flat.size > max_samples and max_samples > 0:
        step = flat.size / float(max_samples)
        idx = (np.arange(max_samples) * step).astype(np.int64)
        vals = flat[idx]
    else:
        vals = flat
    scale0 = float(np.sqrt(np.mean(vals**2))) if vals.size else 0.0
    info: dict = {
        "training": "chan-normalized calib values / per-block32 amax",
        "samples_used": int(vals.size),
        "scale0_rms": scale0,
        "iterations": 0,
    }
    counts = np.zeros(16, dtype=np.int64)
    if not np.isfinite(scale0) or scale0 <= 0:
        # Degenerate (all-zero) calibration: fall back to unit NF4 shape.
        centers = NF4_LEVELS.astype(np.float64).copy()
        info["fallback"] = "zero calibration RMS; NF4-shaped centers"
        return fp16_round(centers.astype(np.float32)), info
    centers = NF4_LEVELS.astype(np.float64) * scale0
    for it in range(max(1, iters)):
        mids = (centers[:-1] + centers[1:]) / 2.0
        assign = np.searchsorted(mids, vals, side="right")
        sums = np.bincount(assign, weights=vals, minlength=16)
        counts = np.bincount(assign, minlength=16)
        new = centers.copy()
        nonempty = counts > 0
        new[nonempty] = sums[nonempty] / counts[nonempty]
        shift = float(np.max(np.abs(new - centers)))
        centers = new
        info["iterations"] = it + 1
        if shift < 1e-7 * max(1.0, scale0):
            break
    centers_used = np.sort(fp16_round(centers.astype(np.float32)))
    info["empty_clusters_final"] = int(np.count_nonzero(counts == 0))
    return centers_used, info


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def _summarize_rows(
    row_sse: np.ndarray, row_energy: np.ndarray, row_ids: np.ndarray
) -> dict:
    total_sse = float(np.sum(row_sse, dtype=np.float64))
    denom = float(np.sum(row_energy, dtype=np.float64))
    if denom > 0:
        global_rel = total_sse / denom
    else:
        global_rel = 0.0 if total_sse == 0 else float("inf")
    # Per-row relative MSE; zero-energy rows fall back to absolute MSE.
    with np.errstate(divide="ignore", invalid="ignore"):
        row_rel = np.where(row_energy > 0, row_sse / np.where(row_energy > 0, row_energy, 1.0), row_sse)
    out: dict = {
        "global_rel_mse": global_rel,
        "n_rows": int(len(row_ids)),
        "row_rel_mse_mean": float(np.mean(row_rel)) if len(row_rel) else 0.0,
    }
    if len(row_rel):
        p50, p90, p95, p99 = (float(v) for v in np.percentile(row_rel, [50, 90, 95, 99]))
        worst_pos = int(np.argmax(row_rel))
        order = np.argsort(row_rel)[-5:][::-1]
        out.update(
            {
                "row_rel_mse_p50": p50,
                "row_rel_mse_p90": p90,
                "row_rel_mse_p95": p95,
                "row_rel_mse_p99": p99,
                "row_rel_mse_max": float(row_rel[worst_pos]),
                "worst_row_global_id": int(row_ids[worst_pos]),
                "worst_rows_top5": [
                    {"global_id": int(row_ids[i]), "row_rel_mse": float(row_rel[i])}
                    for i in order
                ],
            }
        )
    else:
        out.update(
            {
                "row_rel_mse_p50": 0.0,
                "row_rel_mse_p90": 0.0,
                "row_rel_mse_p95": 0.0,
                "row_rel_mse_p99": 0.0,
                "row_rel_mse_max": 0.0,
                "worst_row_global_id": None,
                "worst_rows_top5": [],
            }
        )
    return out


def evaluate_variant(
    variant: str,
    x: np.ndarray,
    ids: np.ndarray,
    channel_used: np.ndarray | None,
    kmeans_centers: np.ndarray | None,
    chunk_rows: int,
) -> tuple[dict, np.ndarray, np.ndarray]:
    row_sse = np.empty(len(ids), dtype=np.float64)
    row_energy = np.empty(len(ids), dtype=np.float64)
    for start in range(0, len(ids), max(1, chunk_rows)):
        sl = slice(start, start + chunk_rows)
        chunk = x[sl]
        recon = reconstruct_variant(variant, chunk, channel_used, kmeans_centers)
        diff = recon.astype(np.float64) - chunk.astype(np.float64)
        row_sse[sl] = np.sum(diff * diff, axis=1)
        row_energy[sl] = np.sum(chunk.astype(np.float64) ** 2, axis=1)
    return _summarize_rows(row_sse, row_energy, ids), row_sse, row_energy


# --------------------------------------------------------------------------
# Raw safetensors access (mmap; no torch)
# --------------------------------------------------------------------------

_DTYPE_ITEMSIZE = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "I64": 8,
    "I32": 4,
}


class SafetensorsFile:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        if len(self.mm) < 8:
            raise ValueError(f"{self.path}: too small to be a safetensors file")
        header_len = struct.unpack("<Q", bytes(self.mm[:8]))[0]
        if 8 + header_len > len(self.mm):
            raise ValueError(f"{self.path}: safetensors header overruns file")
        header = json.loads(bytes(self.mm[8 : 8 + header_len]).decode("utf-8"))
        self.metadata = header.pop("__metadata__", {})
        self.header: dict = header
        self.data_start = 8 + header_len

    def meta(self, name: str) -> dict:
        try:
            return self.header[name]
        except KeyError:
            raise KeyError(f"tensor {name!r} not found in {self.path}") from None

    def data_offsets(self, name: str) -> tuple[int, int]:
        m = self.meta(name)
        start, end = m["data_offsets"]
        return self.data_start + int(start), self.data_start + int(end)

    def tensor_bytes(self, name: str) -> bytes:
        start, end = self.data_offsets(name)
        return bytes(self.mm[start:end])

    def scalar_f32(self, name: str) -> float:
        meta = self.meta(name)
        dtype = meta["dtype"]
        raw = self.tensor_bytes(name)
        if dtype == "BF16":
            vals = bf16_bytes_to_f32(raw)
        elif dtype == "F32":
            vals = np.frombuffer(raw, dtype="<f4")
        elif dtype == "F16":
            vals = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "F8_E8M0":
            b = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
            vals = np.power(2.0, b - 127.0).astype(np.float32)
        elif dtype == "F8_E4M3":
            vals = E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)]
        else:
            raise ValueError(f"{name}: unsupported scale dtype {dtype!r}")
        return float(vals[0]) if len(vals) else float("nan")

    def int64_array(self, name: str) -> np.ndarray:
        meta = self.meta(name)
        if meta["dtype"] != "I64":
            raise ValueError(f"{name}: expected I64, got {meta['dtype']}")
        return np.frombuffer(self.tensor_bytes(name), dtype="<i8").astype(np.int64)


_SHARD_RE = re.compile(
    r"^(?P<stem>.+\.ple\.ple_embedding\.ngram_embedding)\.shard_(?P<idx>\d+)\.weight$"
)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding$")


class PleCheckpoint:
    """Mmap-backed access to one PLE n-gram table in a HF checkpoint dir."""

    def __init__(self, path: Path, ple_layer: int | None = None):
        self.path = Path(path)
        self.dir = self.path.parent if self.path.is_file() else self.path
        self._files: dict[str, SafetensorsFile] = {}
        self.weight_map: dict[str, str] = {}
        self._load_index()
        self.config: dict = {}
        cfg_path = self.dir / "config.json"
        if cfg_path.is_file():
            try:
                self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.config = {}

        groups: dict[str, list[tuple[int, str]]] = {}
        for name in self.weight_map:
            m = _SHARD_RE.match(name)
            if m:
                groups.setdefault(m.group("stem"), []).append((int(m.group("idx")), name))
        if not groups:
            raise ValueError(
                f"no PLE ngram_embedding shards found under {self.path} "
                "(expected ...ple.ple_embedding.ngram_embedding.shard_{N}.weight)"
            )

        def layer_of(stem: str) -> int | None:
            lm = _LAYER_RE.search(stem)
            return int(lm.group(1)) if lm else None

        stem = self._choose_stem(groups, layer_of, ple_layer)
        self.stem = stem
        self.ple_layer_internal = layer_of(stem)
        shards = sorted(groups[stem])
        indices = [i for i, _ in shards]
        if indices != list(range(len(indices))):
            raise ValueError(f"PLE shard indices for {stem} are not 0..N-1: {indices[:10]}...")
        self.shards: list[dict] = []
        width: int | None = None
        for idx, name in shards:
            meta = self.meta(name)
            shape = list(meta["shape"])
            if meta["dtype"] != "F8_E4M3" or len(shape) != 2:
                raise ValueError(f"{name}: expected 2D F8_E4M3, got {meta['dtype']} {shape}")
            rows, w = int(shape[0]), int(shape[1])
            if width is None:
                width = w
            elif w != width:
                raise ValueError(f"{name}: width {w} != first shard width {width}")
            scale_name, scale_value = self._resolve_scale(name)
            self.shards.append(
                {
                    "index": idx,
                    "name": name,
                    "file": self.weight_map[name],
                    "dtype": meta["dtype"],
                    "shape": shape,
                    "rows": rows,
                    "scale_name": scale_name,
                    "scale_dtype": self.meta(scale_name)["dtype"],
                    "scale_value": scale_value,
                }
            )
        self.width = int(width or 0)
        self.shard_starts = np.zeros(len(self.shards) + 1, dtype=np.int64)
        for i, sh in enumerate(self.shards):
            self.shard_starts[i + 1] = self.shard_starts[i] + sh["rows"]
        self.total_rows = int(self.shard_starts[-1])

    def _choose_stem(self, groups, layer_of, ple_layer):
        def pref(stem: str):
            return (0 if stem.startswith("model.language_model.") else 1, stem)

        candidates = sorted(groups.keys(), key=pref)
        if ple_layer is not None:
            match = [s for s in candidates if layer_of(s) == ple_layer]
            if not match:
                raise ValueError(
                    f"no PLE shards for internal layer {ple_layer}; available stems: {candidates}"
                )
            return match[0]
        if len(candidates) == 1:
            return candidates[0]
        layer1 = [s for s in candidates if layer_of(s) == 1]
        if layer1:
            return layer1[0]
        raise ValueError(
            f"multiple PLE shard groups {candidates}; pass --ple-layer to select one"
        )

    def _load_index(self) -> None:
        if self.path.is_file():
            f = SafetensorsFile(self.path)
            self._files[self.path.name] = f
            self.weight_map = {name: self.path.name for name in f.header}
            return
        if not self.path.is_dir():
            raise FileNotFoundError(f"checkpoint path does not exist: {self.path}")
        index_path = self.dir / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map = dict(index.get("weight_map", {}))
            return
        single = self.dir / "model.safetensors"
        if single.is_file():
            f = SafetensorsFile(single)
            self._files[single.name] = f
            self.weight_map = {name: single.name for name in f.header}
            return
        found = sorted(self.dir.glob("*.safetensors"))
        if len(found) == 1:
            f = SafetensorsFile(found[0])
            self._files[found[0].name] = f
            self.weight_map = {name: found[0].name for name in f.header}
            return
        raise FileNotFoundError(
            f"no model.safetensors.index.json / model.safetensors under {self.dir} "
            f"(found {len(found)} .safetensors files)"
        )

    def file_for(self, tensor_name: str) -> SafetensorsFile:
        fname = self.weight_map[tensor_name]
        if fname not in self._files:
            self._files[fname] = SafetensorsFile(self.dir / fname)
        return self._files[fname]

    def meta(self, tensor_name: str) -> dict:
        return self.file_for(tensor_name).meta(tensor_name)

    def _resolve_scale(self, shard_name: str) -> tuple[str, float]:
        shared = re.sub(r"\.shard_\d+\.weight$", ".weight_scale", shard_name)
        per_shard = shard_name[: -len(".weight")] + ".weight_scale"
        inv = shard_name[: -len(".weight")] + ".weight_scale_inv"
        for cand in (shared, per_shard, inv):
            if cand in self.weight_map:
                meta = self.meta(cand)
                numel = 1
                for d in meta["shape"]:
                    numel *= int(d)
                if numel != 1:
                    raise ValueError(
                        f"PLE scale {cand} has shape {meta['shape']}; "
                        "expected the scalar BF16 weight_scale scheme"
                    )
                value = self.file_for(cand).scalar_f32(cand)
                if not math.isfinite(value):
                    raise ValueError(f"PLE scale {cand} is not finite: {value}")
                return cand, value
        raise ValueError(f"no scale companion found for PLE shard {shard_name}")

    def shard_of(self, global_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shard_idx = np.searchsorted(self.shard_starts, global_ids, side="right") - 1
        local = global_ids - self.shard_starts[shard_idx]
        return shard_idx, local

    def load_rows(self, global_ids: np.ndarray, reference_bf16: bool = False) -> np.ndarray:
        ids = np.asarray(global_ids, dtype=np.int64)
        out = np.empty((len(ids), self.width), dtype=np.float32)
        if len(ids) == 0:
            return out
        if int(ids.min()) < 0 or int(ids.max()) >= self.total_rows:
            raise ValueError("global PLE row id out of bounds")
        shard_idx, local = self.shard_of(ids)
        cols = np.arange(self.width, dtype=np.int64)
        nan_count = 0
        for s in np.unique(shard_idx):
            s = int(s)
            positions = np.flatnonzero(shard_idx == s)
            shard = self.shards[s]
            f = self.file_for(shard["name"])
            data_start, _ = f.data_offsets(shard["name"])
            scale = np.float32(shard["scale_value"])
            for c0 in range(0, len(positions), 8192):
                pos_chunk = positions[c0 : c0 + 8192]
                rows_chunk = local[pos_chunk]
                offs = data_start + rows_chunk[:, None] * self.width + cols[None, :]
                codes = np.asarray(f.mm[offs])
                nan_count += int(np.count_nonzero(np.isin(codes, E4M3_NAN_CODES)))
                out[pos_chunk] = E4M3_LUT[codes] * scale
        if nan_count:
            raise ValueError(
                f"sampled rows contain {nan_count} NaN E4M3 codes (0x7F/0xFF); refusing to score them"
            )
        if reference_bf16:
            out = bf16_round(out)
        return out

    def hash_constants(self) -> tuple[list[int], list[int], list[int]]:
        prefix = re.sub(r"\.ngram_embedding\.shard_\d+\.weight$", "", self.shards[0]["name"])
        names = {
            "layer_multipliers": f"{prefix}.layer_multipliers",
            "ngram_heads_offsets": f"{prefix}.ngram_heads_offsets",
            "ngram_heads_vocab_sizes": f"{prefix}.ngram_heads_vocab_sizes",
        }
        missing = [n for n in names.values() if n not in self.weight_map]
        if missing:
            raise ValueError(
                "frequent-token mapping needs PLE hash constants; missing: " + ", ".join(missing)
            )
        mult = self.file_for(names["layer_multipliers"]).int64_array(names["layer_multipliers"])
        offs = self.file_for(names["ngram_heads_offsets"]).int64_array(names["ngram_heads_offsets"])
        sizes = self.file_for(names["ngram_heads_vocab_sizes"]).int64_array(
            names["ngram_heads_vocab_sizes"]
        )
        return [int(v) for v in mult], [int(v) for v in offs], [int(v) for v in sizes]

    def config_eos(self, override: int | None) -> int:
        if override is not None:
            return int(override)
        v = self.config.get("eos_token_id")
        if v is None:
            for sub in ("text_config", "language_config"):
                nested = self.config.get(sub)
                if isinstance(nested, dict) and nested.get("eos_token_id") is not None:
                    v = nested["eos_token_id"]
                    break
        if isinstance(v, (list, tuple)) and v:
            v = v[0]
        if isinstance(v, int):
            return int(v)
        return 248044


# --------------------------------------------------------------------------
# Engine n-gram hash replication for frequent-token rows (ple.rs semantics)
# --------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1


def _wrap_i64(x: int) -> int:
    x &= _MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


def ple_row_indices_for_token(
    token: int,
    eos: int,
    multipliers: list[int],
    offsets: list[int],
    vocab_sizes: list[int],
    context: str,
) -> list[int]:
    """Global PLE row indices for `token`, replicating ple.rs::ngram_index."""
    if context == "eos-pad":
        history = [eos, eos, int(token)]
    elif context == "self":
        history = [int(token)] * 3
    else:
        raise ValueError(f"unknown frequent context {context!r}")
    n_shifts = len(multipliers) - 1
    if n_shifts < 1 or len(offsets) != len(vocab_sizes) or len(offsets) % n_shifts:
        raise ValueError("inconsistent PLE hash constant shapes")
    per_ngram = len(offsets) // n_shifts
    pos = len(history) - 1
    out: list[int] = []
    for shift in range(n_shifts):
        ngram = 2 + shift
        shifted = [eos] * 3
        shifted[0] = history[pos]
        for p in range(1, ngram):
            if p <= pos and history[pos - p] != eos:
                shifted[p] = history[pos - p]
        mixed = 0
        for p in range(ngram):
            mixed = _wrap_i64(mixed ^ _wrap_i64(shifted[p] * multipliers[p]))
        start = shift * per_ngram
        for h in range(per_ngram):
            head = start + h
            idx = (mixed % int(vocab_sizes[head])) + int(offsets[head])
            out.append(int(idx))
    return out


def parse_token_ids(cli_value: str | None, file_value: str | None) -> list[int]:
    tokens: list[int] = []

    def add(tok) -> None:
        tok = int(tok)
        if tok < 0:
            raise ValueError(f"token id must be >= 0, got {tok}")
        if tok not in tokens:
            tokens.append(tok)

    if cli_value:
        for tok in re.findall(r"-?\d+", cli_value):
            add(int(tok))
    if file_value:
        text = Path(file_value).read_text(encoding="utf-8")
        parsed = None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        items: list | None = None
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            for key in ("token_ids", "frequent_token_ids", "ids", "tokens"):
                if isinstance(parsed.get(key), list):
                    items = parsed[key]
                    break
        if items is not None:
            for item in items:
                if isinstance(item, dict):
                    for key in ("token_id", "id", "token"):
                        if key in item:
                            add(item[key])
                            break
                    else:
                        raise ValueError(f"cannot extract token id from {item!r} in {file_value}")
                else:
                    add(item)
        else:
            for tok in re.findall(r"-?\d+", text):
                add(int(tok))
    return tokens


# --------------------------------------------------------------------------
# Sampling: reproducible, disjoint calib/test (+ held-out frequent rows)
# --------------------------------------------------------------------------


def _rejection_sample(
    rng: np.random.Generator, total: int, need: int, excluded: set[int]
) -> np.ndarray:
    seen: set[int] = set(excluded)
    out: list[int] = []
    while len(out) < need:
        batch = rng.integers(0, total, size=max(2 * (need - len(out)), 1024))
        for v in batch.tolist():
            if v not in seen:
                seen.add(v)
                out.append(v)
                if len(out) >= need:
                    break
    return np.array(out, dtype=np.int64)


def _ids_sha256(ids: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.sort(ids), dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


# --------------------------------------------------------------------------
# Synthetic fixture checkpoint (stdlib + NumPy writer; same loader path)
# --------------------------------------------------------------------------


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    hb = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for chunk in chunks:
            fh.write(chunk)


def write_synthetic_checkpoint(
    out_dir: Path,
    seed: int,
    n_shards: int = 4,
    rows_per_shard: int = 2048,
    width: int = 128,
    scale: float = 0.005126953125,
) -> Path:
    """Channel-outlier-heavy synthetic PLE table in a real safetensors layout."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    chan = (np.exp(rng.normal(0.0, 1.1, size=width)) * 0.01).astype(np.float32)
    hot = rng.choice(width, size=min(8, width), replace=False)
    chan[hot] *= np.float32(12.0)
    prefix = "model.language_model.layers.1.ple.ple_embedding"
    stem = f"{prefix}.ngram_embedding"
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for s in range(n_shards):
        row_scale = np.exp(rng.normal(0.0, 0.5, size=(rows_per_shard, 1))).astype(np.float32)
        vals = rng.normal(0.0, 1.0, size=(rows_per_shard, width)).astype(np.float32)
        vals *= chan[None, :]
        vals *= row_scale
        outlier = rng.random(size=(rows_per_shard, width)) < 0.02
        vals[outlier] *= np.float32(6.0)
        fp8 = encode_e4m3(vals / np.float32(scale))
        tensors[f"{stem}.shard_{s}.weight"] = (
            "F8_E4M3",
            [rows_per_shard, width],
            fp8.tobytes(),
        )
    scale_bits = int(np.array([scale], dtype=np.float32).view(np.uint32)[0]) >> 16
    tensors[f"{stem}.weight_scale"] = ("BF16", [1], struct.pack("<H", scale_bits))
    total = n_shards * rows_per_shard
    heads = 16
    vocab_per_head = total // heads
    if vocab_per_head * heads != total:
        raise ValueError("synthetic total rows must be divisible by 16 heads")
    tensors[f"{prefix}.layer_multipliers"] = (
        "I64",
        [3],
        np.array([1000003, 9176, 31], dtype="<i8").tobytes(),
    )
    tensors[f"{prefix}.ngram_heads_offsets"] = (
        "I64",
        [heads],
        np.array([h * vocab_per_head for h in range(heads)], dtype="<i8").tobytes(),
    )
    tensors[f"{prefix}.ngram_heads_vocab_sizes"] = (
        "I64",
        [heads],
        np.array([vocab_per_head] * heads, dtype="<i8").tobytes(),
    )
    _write_safetensors(out_dir / "model.safetensors", tensors)
    config = {
        "eos_token_id": 248044,
        "ple_layer_ids": [2],
        "ple_embed_dim": width * heads,
        "split_ngram_parts": n_shards,
        "ngram_size": 3,
        "heads_per_ngram": 8,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return out_dir


# --------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------


def run_self_check() -> int:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        if not ok:
            failures.append(name)

    check(
        "nf4_levels_ascending",
        len(NF4_LEVELS) == 16
        and bool(np.all(np.diff(NF4_LEVELS.astype(np.float64)) > 0))
        and float(NF4_LEVELS[0]) == -1.0
        and float(NF4_LEVELS[-1]) == 1.0,
    )
    codes = np.array([[0, 1, 14, 15, 7, 8]], dtype=np.uint8)
    packed = pack_codes(codes)
    check(
        "even_channel_low_nibble",
        int(packed[0, 0]) == (0 | (1 << 4)) and int(packed[0, 1]) == (14 | (15 << 4)),
        f"bytes={[int(b) for b in packed[0]]}",
    )
    check(
        "pack_unpack_roundtrip",
        bool(np.array_equal(unpack_codes(packed, 6), codes))
        and bool(
            np.array_equal(
                unpack_codes(pack_codes(np.array([[3, 9, 12]], dtype=np.uint8)), 3),
                np.array([[3, 9, 12]], dtype=np.uint8),
            )
        ),
    )
    # FP16 scale rounding is applied: amax 0.1 -> FP16(0.1)=0.0999755859375.
    x = np.zeros((1, 32), dtype=np.float32)
    x[0, 0] = np.float32(0.1)
    scale_expected = float(np.float16(0.1))
    recon = _lut_block_recon(x, NF4_LEVELS, 32, 1.0)
    check(
        "fp16_scale_in_metric",
        abs(float(recon[0, 0]) - scale_expected) < 1e-9,
        f"recon={float(recon[0, 0]):.10g} fp16(0.1)={scale_expected:.10g}",
    )
    ue_vals = np.array([0.0, 2.0**-9, 0.5, 1.0, 1.5, 448.0], dtype=np.float32)
    ue_codes = ue4m3_encode(ue_vals)
    check(
        "ue4m3_roundtrip_and_clamp",
        bool(np.allclose(ue4m3_decode(ue_codes), ue_vals))
        and int(ue4m3_encode(np.array([1e9], dtype=np.float32))[0]) == 0x7E
        and int(ue_codes[-1]) == 0x7E,
    )
    check(
        "e2m1_lut",
        [float(v) for v in E2M1_LUT16]
        == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    )
    rng = np.random.default_rng(7)
    calib_ids = _rejection_sample(rng, 1000, 100, {5, 6})
    test_ids = _rejection_sample(rng, 1000, 100, {5, 6} | set(calib_ids.tolist()))
    rng2 = np.random.default_rng(7)
    calib_ids2 = _rejection_sample(rng2, 1000, 100, {5, 6})
    check(
        "split_disjoint_and_reproducible",
        len(set(calib_ids.tolist()) & set(test_ids.tolist())) == 0
        and 5 not in calib_ids
        and bool(np.array_equal(calib_ids, calib_ids2)),
    )
    # ple.rs::ngram_index test vectors (hist [265,265,3], eos 265).
    mult = [1000003, 9176, 31]
    got = ple_row_indices_for_token(3, 265, mult, [0, 0], [64, 64], "eos-pad")
    exp2 = (3 * 1000003) ^ (265 * 9176)
    exp2 = ((exp2 + (1 << 63)) % (1 << 64)) - (1 << 63)
    exp3 = exp2 ^ (265 * 31)
    exp3 = ((exp3 + (1 << 63)) % (1 << 64)) - (1 << 63)
    # eos-pad history [265,265,3]: shifted=[3,265,265]; heads split 1+1 here.
    check(
        "ngram_index_eos_pad_vector",
        got == [exp2 % 64, exp3 % 64],
        f"got={got} want={[exp2 % 64, exp3 % 64]}",
    )
    synth = rng.normal(size=(512, 128)).astype(np.float32)
    synth[:, ::17] *= np.float32(9.0)
    ch_used, _ = train_channel_rms(synth)
    centers, _info = train_kmeans16(_normalize(synth, ch_used), 4096, 25)
    check(
        "kmeans_centers_sorted_fp16",
        len(centers) == 16
        and bool(np.all(np.diff(centers.astype(np.float64)) >= 0))
        and bool(np.allclose(centers, centers.astype(np.float16).astype(np.float32))),
    )
    zero = np.zeros((4, 128), dtype=np.float32)
    zc, _ = train_channel_rms(zero)
    zcenters, _ = train_kmeans16(_normalize(zero, zc), 1024, 5)
    metrics, _, _ = evaluate_variant("nf4_block32_chan_rms", zero, np.arange(4), zc, zcenters, 2)
    check("zero_matrix_rel_mse", metrics["global_rel_mse"] == 0.0)
    # E4M3 codec spot checks against src/dtype.rs semantics.
    check(
        "e4m3_lut_spot",
        float(E4M3_LUT[0x38]) == 1.0
        and float(E4M3_LUT[0x7E]) == 448.0
        and float(E4M3_LUT[0x01]) == 2.0**-9
        and math.isnan(float(E4M3_LUT[0x7F])),
    )
    if failures:
        print(f"self-check FAILED: {len(failures)} check(s): {', '.join(failures)}")
        return 1
    print("self-check OK")
    return 0


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sprint 35.4 PLE 4-bit reconstruction probe (real-row, calib/test split)"
    )
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="checkpoint dir (or single .safetensors file) with PLE F8_E4M3 shards")
    parser.add_argument("--synthetic", action="store_true",
                        help="write and probe a small synthetic checkpoint (channel-outlier values)")
    parser.add_argument("--synthetic-dir", type=Path, default=None,
                        help="where to write the synthetic checkpoint (default: temp dir)")
    parser.add_argument("--synthetic-shard-rows", type=int, default=2048)
    parser.add_argument("--synthetic-shards", type=int, default=4)
    parser.add_argument("--synthetic-width", type=int, default=128)
    parser.add_argument("--ple-layer", type=int, default=None,
                        help="0-indexed internal layer of the PLE table (default: auto; real checkpoint = 1)")
    parser.add_argument("--n-calib", type=int, default=4096, help="calibration rows (fit channel/k-means)")
    parser.add_argument("--n-test", type=int, default=4096, help="random test rows (frequent rows are added)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--frequent-token-ids", type=str, default=None,
                        help="comma/space separated frequent token ids, e.g. '9707,11,198'")
    parser.add_argument("--frequent-token-ids-file", type=Path, default=None,
                        help="JSON list or text file with frequent token ids")
    parser.add_argument("--frequent-context", choices=["eos-pad", "self"], default="eos-pad",
                        help="history used to hash frequent tokens to PLE rows (default eos-pad)")
    parser.add_argument("--eos-token-id", type=int, default=None,
                        help="override eos id for frequent-token hashing (default: config.json eos_token_id)")
    parser.add_argument("--reference-bf16", action="store_true",
                        help="BF16-round the FP8 reference rows (engine gathered-row rounding)")
    parser.add_argument("--formats", type=str, default=",".join(VARIANT_ORDER),
                        help="comma-separated subset of: " + ",".join(VARIANT_ORDER))
    parser.add_argument("--kmeans-max-samples", type=int, default=262144)
    parser.add_argument("--kmeans-iters", type=int, default=50)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--self-check", action="store_true", help="run codec/split invariants and exit")
    parser.add_argument("--json", action="store_true", help="also print the JSON report to stdout")
    parser.add_argument("--json-out", type=Path, default=None, help="write the JSON report to this file")
    parser.add_argument("--rows-out", type=Path, default=None,
                        help="dump full calib/test/frequent row id lists as JSON")
    args = parser.parse_args(argv)

    if args.self_check:
        return run_self_check()

    variants = [v.strip() for v in args.formats.split(",") if v.strip()]
    unknown = [v for v in variants if v not in VARIANT_ORDER]
    if unknown:
        parser.error(f"unknown --formats {unknown}; choose from {VARIANT_ORDER}")
    if args.n_calib < 0 or args.n_test < 0:
        parser.error("--n-calib/--n-test must be >= 0")

    synthetic_dir: Path | None = None
    if args.synthetic:
        if args.checkpoint is not None:
            parser.error("--synthetic and --checkpoint are mutually exclusive")
        synthetic_dir = args.synthetic_dir or Path(
            tempfile.mkdtemp(prefix="ple_probe_synthetic_")
        )
        checkpoint_path = write_synthetic_checkpoint(
            synthetic_dir,
            seed=args.seed,
            n_shards=args.synthetic_shards,
            rows_per_shard=args.synthetic_shard_rows,
            width=args.synthetic_width,
        )
    elif args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    else:
        parser.error("provide --checkpoint or --synthetic (or --self-check)")

    ckpt = PleCheckpoint(checkpoint_path, ple_layer=args.ple_layer)
    total = ckpt.total_rows

    # Frequent-token rows (held out of calibration; appended to test).
    freq_tokens = parse_token_ids(args.frequent_token_ids, args.frequent_token_ids_file)
    freq_rows: list[int] = []
    freq_provenance: list[dict] = []
    eos_id: int | None = None
    if freq_tokens:
        mult, offsets, sizes = ckpt.hash_constants()
        eos_id = ckpt.config_eos(args.eos_token_id)
        seen_rows: set[int] = set()
        for tok in freq_tokens:
            rows_for_tok = ple_row_indices_for_token(
                tok, eos_id, mult, offsets, sizes, args.frequent_context
            )
            too_big = [r for r in rows_for_tok if r >= total]
            if too_big:
                raise ValueError(
                    f"frequent token {tok} hashes to out-of-table PLE rows {too_big[:3]} "
                    f"(table rows={total})"
                )
            for head, r in enumerate(rows_for_tok):
                freq_provenance.append({"token_id": tok, "head_index": head, "global_row": r})
                if r not in seen_rows:
                    seen_rows.add(r)
                    freq_rows.append(r)
    freq_set = set(freq_rows)
    if args.n_calib + args.n_test + len(freq_set) > total:
        raise ValueError(
            f"requested calib({args.n_calib})+test({args.n_test})+frequent({len(freq_set)}) "
            f"exceeds total PLE rows ({total}); reduce --n-calib/--n-test"
        )

    rng = np.random.default_rng(args.seed)
    calib_ids = _rejection_sample(rng, total, args.n_calib, freq_set) if args.n_calib else np.empty(0, dtype=np.int64)
    test_random_ids = (
        _rejection_sample(rng, total, args.n_test, freq_set | set(calib_ids.tolist()))
        if args.n_test
        else np.empty(0, dtype=np.int64)
    )
    test_ids = np.concatenate([test_random_ids, np.array(freq_rows, dtype=np.int64)])
    if set(calib_ids.tolist()) & set(test_ids.tolist()):
        raise AssertionError("internal error: calib/test overlap")

    elements = (len(calib_ids) + len(test_ids)) * ckpt.width
    if elements > 20_000_000:
        print(
            f"warning: loading {(len(calib_ids) + len(test_ids))} rows x {ckpt.width} "
            f"({elements / 1e6:.1f}M floats) into memory",
            file=sys.stderr,
        )

    calib_x = ckpt.load_rows(calib_ids, reference_bf16=args.reference_bf16) if len(calib_ids) else np.empty((0, ckpt.width), dtype=np.float32)
    test_x = ckpt.load_rows(test_ids, reference_bf16=args.reference_bf16) if len(test_ids) else np.empty((0, ckpt.width), dtype=np.float32)

    need_channel = any(v != "nf4_block32" and v != "nvfp4_block16" for v in variants)
    channel_used: np.ndarray | None = None
    channel_raw: np.ndarray | None = None
    if need_channel:
        if len(calib_ids) == 0:
            raise ValueError("channel-normalized variants need --n-calib >= 1")
        channel_used, channel_raw = train_channel_rms(calib_x)

    kmeans_centers: np.ndarray | None = None
    kmeans_info: dict | None = None
    if "kmeans16_block32_chan_rms" in variants:
        calib_norm = _normalize(calib_x, channel_used)
        kmeans_centers, kmeans_info = train_kmeans16(
            calib_norm, args.kmeans_max_samples, args.kmeans_iters
        )

    freq_mask = np.array([int(r) in freq_set for r in test_ids.tolist()], dtype=bool) if freq_set else None

    format_results: dict[str, dict] = {}
    for variant in variants:
        metrics, row_sse, row_energy = evaluate_variant(
            variant, test_x, test_ids, channel_used, kmeans_centers, args.chunk_rows
        )
        packed_bpr, overhead = bytes_per_row(variant, ckpt.width)
        entry = {
            "description": VARIANT_DESCRIPTIONS[variant],
            "bytes_per_row_packed": packed_bpr,
            "global_overhead_bytes": overhead,
            "bytes_per_row_vs_fp8": packed_bpr / float(ckpt.width),
            "metrics": metrics,
        }
        if freq_mask is not None and int(np.count_nonzero(freq_mask)) > 0:
            idx = np.flatnonzero(freq_mask)
            entry["frequent_rows_metrics"] = _summarize_rows(
                row_sse[idx], row_energy[idx], test_ids[idx]
            )
        format_results[variant] = entry

    def coverage(ids: np.ndarray) -> dict:
        if len(ids) == 0 or not ckpt.shards:
            return {}
        shard_idx, _ = ckpt.shard_of(np.asarray(ids, dtype=np.int64))
        counts = np.bincount(shard_idx, minlength=len(ckpt.shards))
        return {str(i): int(c) for i, c in enumerate(counts.tolist()) if c}

    report: dict = {
        "schema": "probe_ple_formats/v1",
        "sprint": "35.4 (real-row PLE reconstruction; Sprint 35.0 quality harness gates any pick)",
        "disclaimer": (
            "Reconstruction error vs the checkpoint FP8 reference only. "
            "No claim about gold/downstream quality."
        ),
        "packing": "even channel -> low nibble, odd channel -> high nibble",
        "checkpoint": {
            "path": str(checkpoint_path),
            "synthetic": bool(args.synthetic),
            "synthetic_dir": str(synthetic_dir) if synthetic_dir else None,
            "ple_layer_internal": ckpt.ple_layer_internal,
            "stem": ckpt.stem,
            "width": ckpt.width,
            "total_rows": total,
            "n_shards": len(ckpt.shards),
            "shards": ckpt.shards,
        },
        "reference": {
            "definition": "float32(F8_E4M3 LUT byte * BF16 scalar weight_scale)"
            + (" then BF16-rounded (--reference-bf16)" if args.reference_bf16 else ""),
            "reference_bf16": bool(args.reference_bf16),
            "fp8_bytes_per_row": ckpt.width,
        },
        "sampling": {
            "seed": args.seed,
            "rng": "numpy Generator(PCG64(seed)) rejection sampling without replacement",
            "n_calib": int(len(calib_ids)),
            "n_test_random": int(len(test_random_ids)),
            "n_test_frequent_unique": int(len(freq_rows)),
            "n_test_total": int(len(test_ids)),
            "calib_ids_sha256_sorted": _ids_sha256(calib_ids),
            "test_ids_sha256_sorted": _ids_sha256(test_ids),
            "calib_test_disjoint": True,
            "frequent_rows_excluded_from_calib": bool(freq_set),
            "shard_coverage_calib": coverage(calib_ids),
            "shard_coverage_test": coverage(test_ids),
            "frequent": {
                "token_ids": freq_tokens,
                "context": args.frequent_context if freq_tokens else None,
                "eos_token_id": eos_id,
                "mapping": (
                    "ple.rs ngram_index replication over checkpoint layer_multipliers/"
                    "ngram_heads_offsets/ngram_heads_vocab_sizes; history "
                    + ("[eos, eos, token]" if args.frequent_context == "eos-pad" else "[token, token, token]")
                )
                if freq_tokens
                else None,
                "rows": freq_provenance,
            },
        },
        "calibration": {
            "channel_rms_fp16_used": [float(v) for v in channel_used.tolist()] if channel_used is not None else None,
            "channel_rms_raw_min": float(np.min(channel_raw)) if channel_raw is not None else None,
            "channel_rms_raw_max": float(np.max(channel_raw)) if channel_raw is not None else None,
            "kmeans": {
                "centers_fp16_sorted": [float(v) for v in kmeans_centers.tolist()] if kmeans_centers is not None else None,
                "train_info": kmeans_info,
            }
            if kmeans_info is not None
            else None,
        },
        "formats": format_results,
    }

    # Human-readable table.
    print(f"PLE reconstruction probe  width={ckpt.width}  calib={len(calib_ids)}  test={len(test_ids)}"
          f" (random={len(test_random_ids)}, frequent={len(freq_rows)})  seed={args.seed}")
    print(f"checkpoint: {checkpoint_path}  stem={ckpt.stem}")
    print(f"{'format':<28} {'B/row':>6} {'global relMSE':>14} {'p50':>11} {'p95':>11} {'p99':>11} {'max(row)':>11}  worst row")
    for variant in variants:
        e = format_results[variant]
        m = e["metrics"]
        print(
            f"{variant:<28} {e['bytes_per_row_packed']:>6} {_fmt(m['global_rel_mse']):>14} "
            f"{_fmt(m['row_rel_mse_p50']):>11} {_fmt(m['row_rel_mse_p95']):>11} "
            f"{_fmt(m['row_rel_mse_p99']):>11} {_fmt(m['row_rel_mse_max']):>11}  {m['worst_row_global_id']}"
        )
    if freq_set:
        print(f"frequent-token rows ({len(freq_set)} unique) are included in the test set above; "
              "per-format frequent-subset metrics are in the JSON report.")
    print("note: reconstruction vs FP8 reference only -- no gold-quality claim (Sprint 35.0 harness gates picks).")

    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote JSON report: {args.json_out}", file=sys.stderr)
    if args.json:
        print(json.dumps(report, indent=2))
    if args.rows_out:
        args.rows_out.write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "calib_ids": [int(v) for v in calib_ids.tolist()],
                    "test_random_ids": [int(v) for v in test_random_ids.tolist()],
                    "test_ids": [int(v) for v in test_ids.tolist()],
                    "frequent_rows": freq_rows,
                    "frequent_provenance": freq_provenance,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote row lists: {args.rows_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())