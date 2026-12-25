#!/usr/bin/env python3
"""Sprint 35.2 gate probe: FP8 E4M3 KV-storage error on real QSA Q/K/V rows.

Offline, CPU-only (NumPy only; works on Linux/Windows). Compares a BF16
reference against two candidate FP8 E4M3 storage schemes for the QSA Pool A
KV cache (Sprint 35.2), measuring K reconstruction error, attention
logit/probability error, and (when V is captured) attention-output error:

  * ``per_token_head`` (primary candidate): one F32 scale per (token, KV
    head) row, ``scale = amax(|row|) / 448``, codes E4M3FN saturating at 448.
  * ``block128`` (optional variant): one F32 scale per 128-element block of
    the row (2 scales/head at head_dim=256); skipped unless head_dim % 128 == 0.

This probe does not validate engine wiring and has NO pass/fail threshold: it
only reports errors vs the BF16 reference. Whether the numbers are acceptable is
the 35.2 gate decision (together with the 35.0 logprob harness); this script
must not be cited as evidence that an FP8 KV kernel works in the engine.

Input NPZ format (capture contract)
-----------------------------------
Arrays (``np.savez``/``np.savez_compressed``; no pickles):

  q          required  [Tq, Hq, D]   queries AS FED TO ATTENTION, i.e. after
                                     per-head RMSNorm + partial RoPE (the
                                     engine's ``q_out`` buffer), NOT raw proj.
  k          required  [Tk, Hkv, D]  KV-cache K rows AS STORED, i.e. after
                                     RMSNorm + partial RoPE (what Sprint
                                     35.2 would quantize at KV-write time).
  v          optional  [Tk, Hkv, D]  KV-cache V rows as stored (raw copy,
                                     no norm/RoPE). Same shape as ``k``.
  q_pos      optional  [Tq] int      global token position of each query row.
  k_pos      optional  [Tk] int      global token position of each K/V row.
  key_mask   optional  [Tk] bool/0-1 keys to include (e.g. the subset the
                                     QSA indexer actually selected). Combined
                                     AND with the causal mask from q_pos/k_pos.
  attn_scale optional  scalar        attention scale; CLI --attn-scale wins,
                                     else 1/sqrt(D).
  provenance optional  scalar str    free-form origin tag. If it contains
                                     "synthetic" (case-insensitive) the output
                                     is flagged ``evidence: false``.

Dtypes: float32/float64/float16 convert exactly to float32. uint16 is
interpreted as raw BF16 bit patterns (what a Rust capture naturally dumps),
so no ml_dtypes dependency is needed on either OS.

Positions/alignment: ``q_pos`` and ``k_pos`` must appear together or not at
all. With both, validity is exactly ``k_pos <= q_pos`` (plus ``key_mask``).
Without them the probe assumes the only unambiguous layout: the queries are
the LAST Tq positions of the key span (q_pos = Tk-Tq .. Tk-1). It reports
``alignment: assumed_trailing_window`` in that case. Any other pairing must
be captured explicitly via q_pos/k_pos (or key_mask for indexer-selected
subsets); the probe never guesses silently.

Shapes: Hq must be divisible by Hkv (GQA group = Hq // Hkv); Q head ``h``
attends KV head ``h // group``. q/k/v head_dim must agree. Non-finite values
in q/k/v are a hard error (count reported), as are shape mismatches and any
query with zero valid keys.

Sizing guidance: this is a sampled-rows probe, not a full-cache dump. Keep
Tq * Hq * Tk modest (order 1e8 logit entries or less; hard guard at 3e8);
subsample keys at capture time (strided window and/or indexer-selected set)
rather than exporting a 400K-token cache.

Minimal capture point (for the main agent; NOT implemented here)
----------------------------------------------------------------
No tensor-dump hook exists in the tree today. The capture needs, per QSA
layer, the post-``qsa_prep_kv_store`` state (BF16 branch): ``q_out`` rows
(post-norm/RoPE Q) and paged K/V rows read back through the block table via
``slot_mapping`` (K post-norm/RoPE, V raw copy), plus each row's token
position. Call sites: ``src/model_executor/models/qwen4/cuda_backend.rs``
(decode/prefill/verify QSA blocks, right after the ``qwen_qsa_prep_kv_store``
call; ``attn_scale = 1/sqrt(head_dim)`` is computed nearby), cache pointers
from ``cuda_qsa_layer_ptrs`` in ``src/worker/cache_engine.rs``. Kernel
semantics: ``qsa_prep_qkv_scatter_*_kernel`` in
``csrc/cuda_shims/qsa_indexer.cuh`` (norm+MRoPE for Q/K, raw copy for V).
A Rust-side writer can emit a valid .npz as an uncompressed (STORED) zip of
.npy entries, or dump raw BF16 .bin + sidecar and pack with one Python call
on the GPU box. Production geometry for reference: Hq=16, Hkv=2, D=256
(``Qwen4TextConfig::default`` in ``src/model_executor/models/qwen4/config.rs``).

Reference arithmetic: logits/outputs are computed in float32 from the exact
BF16 values. The engine's BF16 tensor-core MMA rounding is intentionally
excluded -- it affects reference and candidate alike in-engine; this probe
isolates the FP8 storage quantization error only (dequantized rows are also
kept in float32, not rounded to BF16 as an in-engine dequant would). The
attention output is the pre-gate softmax(QK^T * scale) @ V per head; the
sigmoid output gate is applied later in-engine and cancels out of a relative
V-error comparison.

Usage
-----
  python scripts/probe_qsa_kv_fp8.py TRACE.npz [--out REPORT.json]
      [--attn-scale F] [--schemes per_token_head,block128] [--max-queries N]
  python scripts/probe_qsa_kv_fp8.py --self-test [--out REPORT.json]
  python scripts/probe_qsa_kv_fp8.py --make-synthetic-npz PATH.npz

``--self-test`` and anything from ``--make-synthetic-npz`` are SYNTHETIC and
are never evidence for the 35.2 gate; outputs say so explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

FP8_MAX = 448.0
BLOCK = 128
KNOWN_SCHEMES = ("per_token_head", "block128")
MAX_LOGIT_ENTRIES = 300_000_000


class ProbeError(Exception):
    """Input validation failure; reported on stderr with exit code 2."""


# --------------------------------------------------------------------------
# FP8 E4M3FN encode/decode (manual: portable across NumPy versions/OSes,
# no ml_dtypes / np.float8_e4m3fn dependency). Encoding is round-to-nearest
# -even with saturation to 448 (0x7E), matching CUDA __nv_cvt_float_to_fp8
# with __NV_SATFINITE. The NaN code 0x7F decodes to 0.0, mirroring the
# in-tree qsa_fp8_e4m3_to_f32 (csrc/cuda_shims/qsa_indexer.cuh).
# --------------------------------------------------------------------------

def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0xF and man == 0x7:
            val = 0.0  # NaN code -> 0.0 per in-tree decode
        elif exp == 0:
            val = man * (2.0 ** -9)
        else:
            val = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        lut[code] = np.float32(-val if code & 0x80 else val)
    return lut


E4M3_LUT = _build_e4m3_lut()


def fp8_e4m3_encode(x: np.ndarray) -> np.ndarray:
    """float32/float64 array -> uint8 E4M3FN codes (RN-even, saturate 448)."""
    x64 = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x64), FP8_MAX)
    m, e = np.frexp(a)  # a = m * 2^e, m in [0.5, 1); a == 0 -> m=0, e=0
    biased = e + 6  # unbiased exp is e-1; E4M3 bias is 7
    mant = np.rint((2.0 * m - 1.0) * 8.0).astype(np.int64)
    carry = mant == 8
    mant = np.where(carry, 0, mant)
    biased = np.where(carry, biased + 1, biased)
    normal_code = (biased << 3) | mant
    sub_code = np.rint(a * 512.0).astype(np.int64)  # step 2^-9; 8 -> 0x08
    code = np.where(biased >= 1, normal_code, sub_code)
    code = np.clip(code, 0, 0x7E)  # 0x7F is NaN, never emitted
    sign = np.where(x64 < 0, 0x80, 0)
    return (code | sign).astype(np.uint8)


def quantize_dequantize(x: np.ndarray, scheme: str) -> np.ndarray:
    """BF16-exact float32 rows -> FP8(E4M3) storage -> float32 dequant rows.

    Scales are float32 ``amax/448`` per row (per_token_head) or per
    128-element block along the last axis (block128).
    """
    x = np.asarray(x, dtype=np.float32)
    if scheme == "per_token_head":
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        scale = (amax / np.float32(FP8_MAX)).astype(np.float32)
        scaled = np.zeros_like(x)
        np.divide(x, scale, out=scaled, where=scale > 0)
        return (E4M3_LUT[fp8_e4m3_encode(scaled)] * scale).astype(np.float32)
    if scheme == "block128":
        if x.shape[-1] % BLOCK != 0:
            raise ProbeError(
                f"block128 requires head_dim % {BLOCK} == 0, got {x.shape[-1]}")
        shp = x.shape
        blocks = x.reshape(*shp[:-1], -1, BLOCK)
        amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
        scale = (amax / np.float32(FP8_MAX)).astype(np.float32)
        scaled = np.zeros_like(blocks)
        np.divide(blocks, scale, out=scaled, where=scale > 0)
        deq = (E4M3_LUT[fp8_e4m3_encode(scaled)] * scale).astype(np.float32)
        return deq.reshape(shp)
    raise ProbeError(f"unknown scheme {scheme!r}")


# --------------------------------------------------------------------------
# Metrics accumulation
# --------------------------------------------------------------------------

class ErrAcc:
    """Running sum(|diff|), sum(diff^2), max|diff|, ref energy, count."""

    def __init__(self) -> None:
        self.se = 0.0
        self.ae = 0.0
        self.mx = 0.0
        self.ref_e = 0.0
        self.n = 0

    def add(self, ref: np.ndarray, cand: np.ndarray) -> None:
        if ref.size == 0:
            return
        diff = (cand - ref).astype(np.float32, copy=False)
        self.se += float(np.sum(diff.astype(np.float64) ** 2))
        self.ae += float(np.sum(np.abs(diff), dtype=np.float64))
        self.mx = max(self.mx, float(np.max(np.abs(diff))))
        self.ref_e += float(np.sum(ref.astype(np.float64) ** 2))
        self.n += int(ref.size)

    def stats(self) -> dict:
        if self.n == 0:
            return {"rmse": None, "mae": None, "max_abs": None, "rel_mse": None, "n": 0}
        mse = self.se / self.n
        rel = None
        if self.ref_e > 0:
            rel = mse / (self.ref_e / self.n)
        elif self.se == 0:
            rel = 0.0
        return {
            "rmse": math.sqrt(mse),
            "mae": self.ae / self.n,
            "max_abs": self.mx,
            "rel_mse": rel,
            "n": self.n,
        }


def _softmax(logits: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Softmax over last axis; invalid entries get prob 0. Rows must have >=1 valid."""
    masked = np.where(valid, logits, -np.inf)
    m = np.max(masked, axis=-1, keepdims=True)
    ex = np.where(valid, np.exp(masked - m), 0.0)
    denom = np.sum(ex, axis=-1, keepdims=True)
    return (ex / denom).astype(np.float32)


# --------------------------------------------------------------------------
# Input loading / validation
# --------------------------------------------------------------------------

def _to_f32(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.dtype == np.uint16:
        # Raw BF16 bit patterns (Rust capture convention documented above).
        return (arr.astype(np.uint32) << 16).view(np.float32)
    if arr.dtype.kind == "f":
        return arr.astype(np.float32)
    raise ProbeError(
        f"{name}: unsupported dtype {arr.dtype}; expected float16/32/64 or uint16 (BF16 bits)")


def _check_finite(arr: np.ndarray, name: str) -> None:
    bad = int(np.sum(~np.isfinite(arr)))
    if bad:
        raise ProbeError(f"{name}: {bad} non-finite value(s); refusing to probe dirty rows")


def _scalar_str(arr: np.ndarray) -> str:
    a = np.atleast_1d(arr)
    v = a.flat[0] if a.size else ""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return str(v)


def load_npz(path: str) -> dict:
    try:
        data = np.load(path, allow_pickle=False)
    except Exception as exc:  # missing file, bad zip, pickle payload, ...
        raise ProbeError(f"cannot open NPZ {path!r}: {exc}") from exc
    with data:
        keys = set(data.files)
        for req in ("q", "k"):
            if req not in keys:
                raise ProbeError(f"NPZ missing required array {req!r}; has {sorted(keys)}")
        q = _to_f32(data["q"], "q")
        k = _to_f32(data["k"], "k")
        v = _to_f32(data["v"], "v") if "v" in keys else None
        dtype_in = {n: str(data[n].dtype) for n in ("q", "k", "v") if n in keys}

        has_qpos, has_kpos = "q_pos" in keys, "k_pos" in keys
        if has_qpos != has_kpos:
            raise ProbeError("q_pos and k_pos must appear together or not at all")
        q_pos = data["q_pos"].astype(np.int64) if has_qpos else None
        k_pos = data["k_pos"].astype(np.int64) if has_kpos else None

        key_mask = None
        if "key_mask" in keys:
            km = data["key_mask"]
            if km.dtype.kind == "b":
                key_mask = km.astype(bool)
            elif km.dtype.kind in "iu" and set(np.unique(km).tolist()) <= {0, 1}:
                key_mask = km.astype(bool)
            else:
                raise ProbeError("key_mask must be bool or 0/1 integers")

        attn_scale_in = None
        if "attn_scale" in keys:
            attn_scale_in = float(np.atleast_1d(data["attn_scale"]).flat[0])
        provenance = _scalar_str(data["provenance"]) if "provenance" in keys else None

    for name, arr in (("q", q), ("k", k), ("v", v)):
        if arr is not None:
            if arr.ndim != 3:
                raise ProbeError(f"{name}: expected 3D [tokens, heads, head_dim], got shape {arr.shape}")
            _check_finite(arr, name)
    if q.shape[-1] != k.shape[-1]:
        raise ProbeError(f"head_dim mismatch: q D={q.shape[-1]} vs k D={k.shape[-1]}")
    if v is not None and v.shape != k.shape:
        raise ProbeError(f"v shape {v.shape} != k shape {k.shape}")
    if q.shape[1] % k.shape[1] != 0:
        raise ProbeError(f"GQA mismatch: Hq={q.shape[1]} not divisible by Hkv={k.shape[1]}")
    if q_pos is not None and q_pos.shape != (q.shape[0],):
        raise ProbeError(f"q_pos shape {q_pos.shape} != (Tq={q.shape[0]},)")
    if k_pos is not None and k_pos.shape != (k.shape[0],):
        raise ProbeError(f"k_pos shape {k_pos.shape} != (Tk={k.shape[0]},)")
    if key_mask is not None and key_mask.shape != (k.shape[0],):
        raise ProbeError(f"key_mask shape {key_mask.shape} != (Tk={k.shape[0]},)")

    return {
        "q": q, "k": k, "v": v, "q_pos": q_pos, "k_pos": k_pos,
        "key_mask": key_mask, "attn_scale_in": attn_scale_in,
        "provenance": provenance, "dtype_in": dtype_in,
    }


# --------------------------------------------------------------------------
# Core analysis
# --------------------------------------------------------------------------

def analyze(q, k, v, q_pos, k_pos, key_mask, attn_scale, schemes,
            provenance, source_desc, synthetic: bool) -> dict:
    """Run the probe on validated float32 arrays. Returns the report dict."""
    Tq, Hq, D = q.shape
    Tk, Hkv, _ = k.shape
    group = Hq // Hkv
    entries = Tq * Hq * Tk
    if entries > MAX_LOGIT_ENTRIES:
        raise ProbeError(
            f"too large for this probe: Tq*Hq*Tk = {entries:,} > {MAX_LOGIT_ENTRIES:,}; "
            "subsample keys/queries at capture time (see module docstring)")

    if q_pos is None:
        if Tk < Tq:
            raise ProbeError(
                f"no q_pos/k_pos and Tk={Tk} < Tq={Tq}: cannot assume trailing alignment; "
                "capture explicit positions")
        alignment = "assumed_trailing_window (q_pos = Tk-Tq .. Tk-1)"
        q_pos = np.arange(Tk - Tq, Tk, dtype=np.int64)
        k_pos = np.arange(Tk, dtype=np.int64)
    else:
        alignment = "explicit q_pos/k_pos"

    valid = k_pos[None, :] <= q_pos[:, None]  # [Tq, Tk]
    if key_mask is not None:
        valid = valid & key_mask[None, :]
    n_valid_per_q = np.sum(valid, axis=1)
    if np.any(n_valid_per_q == 0):
        bad = int(np.argmax(n_valid_per_q == 0))
        raise ProbeError(f"query row {bad} (pos {int(q_pos[bad])}) has zero valid keys after mask")

    notes = [
        "Reference: float32 matmul from exact BF16 inputs; in-engine BF16 MMA "
        "rounding and BF16 rounding of dequantized rows are excluded by design.",
        "Attention output is pre-gate softmax(QK^T*scale)@V per KV head group.",
    ]
    if provenance and "synthetic" in provenance.lower():
        synthetic = True
    if synthetic:
        notes.append("SYNTHETIC INPUT -- NOT EVIDENCE for the Sprint 35.2 gate.")

    report = {
        "probe": "probe_qsa_kv_fp8 (Sprint 35.2)",
        "evidence": not synthetic,
        "source": {
            "description": source_desc,
            "provenance": provenance,
            "alignment": alignment,
            "key_mask": None if key_mask is None else {
                "selected": int(np.sum(key_mask)), "total": int(Tk)},
            "attn_scale": attn_scale,
        },
        "geometry": {"Tq": int(Tq), "Tk": int(Tk), "Hq": int(Hq), "Hkv": int(Hkv),
                      "gqa_group": int(group), "head_dim": int(D)},
        "schemes": {},
        "notes": notes,
    }

    # Chunk query rows so [rows, group, Tk] logits stay bounded (~8M floats).
    rows_per_chunk = max(1, int(8_000_000 // max(1, group * Tk)))

    for scheme in schemes:
        if scheme == "block128" and D % BLOCK != 0:
            report["schemes"][scheme] = {
                "skipped": f"head_dim {D} not divisible by {BLOCK}"}
            continue
        k_q = quantize_dequantize(k, scheme)
        v_q = quantize_dequantize(v, scheme) if v is not None else None

        k_recon = ErrAcc()
        k_recon.add(k, k_q)
        per_head = []
        for h in range(Hkv):
            acc = ErrAcc()
            acc.add(k[:, h], k_q[:, h])
            per_head.append(acc.stats())

        logit_acc = ErrAcc()
        prob_ae_sum, prob_max, prob_l1_rows = 0.0, 0.0, []
        ref_sum, ref_sumsq, ref_n = 0.0, 0.0, 0
        logit_err_chunks = []
        out_accs = {"k_only": ErrAcc(), "v_only": ErrAcc(), "both": ErrAcc()} if v is not None else None

        for kvh in range(Hkv):
            qh = q[:, kvh * group:(kvh + 1) * group, :]
            k_ref_h = k[:, kvh, :]
            k_q_h = k_q[:, kvh, :]
            v_ref_h = v[:, kvh, :] if v is not None else None
            v_q_h = v_q[:, kvh, :] if v_q is not None else None
            for s in range(0, Tq, rows_per_chunk):
                e = min(Tq, s + rows_per_chunk)
                val = valid[s:e][:, None, :]  # [r, 1, Tk]
                logits_ref = np.einsum("qgd,kd->qgk", qh[s:e], k_ref_h) * attn_scale
                logits_cand = np.einsum("qgd,kd->qgk", qh[s:e], k_q_h) * attn_scale

                sel = np.broadcast_to(val, logits_ref.shape)
                ref_sel = logits_ref[sel].astype(np.float64)
                ref_sum += float(np.sum(ref_sel))
                ref_sumsq += float(np.sum(ref_sel ** 2))
                ref_n += int(ref_sel.size)
                logit_acc.add(logits_ref[sel], logits_cand[sel])
                logit_err_chunks.append(
                    np.abs(logits_cand[sel] - logits_ref[sel]).astype(np.float32))

                p_ref = _softmax(logits_ref, val)
                p_cand = _softmax(logits_cand, val)
                pdiff = np.abs(p_cand - p_ref)
                prob_ae_sum += float(np.sum(pdiff[sel], dtype=np.float64))
                prob_max = max(prob_max, float(np.max(pdiff)))
                prob_l1_rows.append(np.sum(pdiff, axis=-1).astype(np.float64))  # [r, G]

                if v is not None:
                    out_ref = np.einsum("qgk,kd->qgd", p_ref, v_ref_h)
                    out_accs["k_only"].add(out_ref, np.einsum("qgk,kd->qgd", p_cand, v_ref_h))
                    out_accs["v_only"].add(out_ref, np.einsum("qgk,kd->qgd", p_ref, v_q_h))
                    out_accs["both"].add(out_ref, np.einsum("qgk,kd->qgd", p_cand, v_q_h))

        ref_mean = ref_sum / ref_n if ref_n else 0.0
        ref_var = max(0.0, ref_sumsq / ref_n - ref_mean ** 2) if ref_n else 0.0
        ref_std = math.sqrt(ref_var)
        all_err = np.concatenate(logit_err_chunks) if logit_err_chunks else np.zeros(0, np.float32)
        # Deterministic stride subsample for the percentile on very large inputs.
        if all_err.size > 20_000_000:
            all_err = all_err[:: int(math.ceil(all_err.size / 20_000_000))]
        lstats = logit_acc.stats()
        scheme_report = {
            "k_reconstruction": k_recon.stats(),
            "k_reconstruction_per_kv_head": per_head,
            "logits": {
                "rmse": lstats["rmse"], "mae": lstats["mae"], "max_abs": lstats["max_abs"],
                "p99_abs": float(np.percentile(all_err, 99)) if all_err.size else None,
                "ref_std": ref_std,
                "rmse_over_ref_std": (lstats["rmse"] / ref_std) if (lstats["rmse"] is not None and ref_std > 0) else None,
                "prob_mae": (prob_ae_sum / ref_n) if ref_n else None,
                "prob_max_abs": prob_max if ref_n else None,
                "prob_l1_per_row_mean": float(np.mean(np.concatenate(prob_l1_rows))) if prob_l1_rows else None,
                "n_valid": int(ref_n),
            },
        }
        if v is not None:
            v_recon = ErrAcc()
            v_recon.add(v, v_q)
            scheme_report["v_reconstruction"] = v_recon.stats()
            scheme_report["attn_output"] = {name: acc.stats() for name, acc in out_accs.items()}
        else:
            scheme_report["v_reconstruction"] = None
            scheme_report["attn_output"] = None
        report["schemes"][scheme] = scheme_report

    return report


def print_summary(report: dict) -> None:
    src = report["source"]
    print(f"probe_qsa_kv_fp8  evidence={report['evidence']}  source={src['description']}")
    if src["provenance"]:
        print(f"  provenance: {src['provenance']}")
    g = report["geometry"]
    print(f"  geometry: Tq={g['Tq']} Tk={g['Tk']} Hq={g['Hq']} Hkv={g['Hkv']} "
          f"group={g['gqa_group']} D={g['head_dim']} attn_scale={src['attn_scale']:.6g}")
    print(f"  alignment: {src['alignment']}  key_mask: {src['key_mask']}")
    for scheme, sr in report["schemes"].items():
        if "skipped" in sr:
            print(f"  [{scheme}] skipped: {sr['skipped']}")
            continue
        kr = sr["k_reconstruction"]
        lg = sr["logits"]
        print(f"  [{scheme}] K relMSE={kr['rel_mse']:.3e} rmse={kr['rmse']:.3e} max={kr['max_abs']:.3e}")
        print(f"      logits rmse={lg['rmse']:.3e} ({lg['rmse_over_ref_std']:.3e} x ref_std) "
              f"mae={lg['mae']:.3e} p99={lg['p99_abs']:.3e} max={lg['max_abs']:.3e} "
              f"probL1/row={lg['prob_l1_per_row_mean']:.3e}")
        if sr["v_reconstruction"] is not None:
            vr = sr["v_reconstruction"]
            both = sr["attn_output"]["both"]
            print(f"      V relMSE={vr['rel_mse']:.3e}  attn-out(k+v) relMSE={both['rel_mse']:.3e} "
                  f"rmse={both['rmse']:.3e} max={both['max_abs']:.3e}")
        else:
            print("      V: not captured (no attn-output error)")
    if not report["evidence"]:
        print("  *** SYNTHETIC -- NOT EVIDENCE for the Sprint 35.2 gate ***")


# --------------------------------------------------------------------------
# Synthetic data (self-test / capture-format smoke only; NEVER evidence)
# --------------------------------------------------------------------------

def make_synthetic(seed: int = 1234):
    rng = np.random.default_rng(seed)
    Tq, Hq, Hkv, D, Tk = 8, 16, 2, 256, 1024
    chan = np.exp(rng.normal(0.0, 0.7, size=(Hkv, D))).astype(np.float32)
    q = rng.normal(size=(Tq, Hq, D)).astype(np.float32)
    q *= np.exp(rng.normal(0.0, 0.4, size=(Hq, D))).astype(np.float32)
    k = rng.normal(size=(Tk, Hkv, D)).astype(np.float32) * chan[None, :, :]
    # Mimic post-RMSNorm rows (RMS ~ per-(1+w) scale) with outlier tokens.
    rms = np.sqrt(np.mean(k.astype(np.float64) ** 2, axis=-1, keepdims=True))
    k = (k / np.maximum(rms, 1e-12)).astype(np.float32)
    k[::131] *= np.float32(4.0)
    v = (rng.normal(size=(Tk, Hkv, D)) * np.exp(rng.normal(0.0, 0.5, size=(Hkv, D)))[None]).astype(np.float32)
    v[::257] *= np.float32(6.0)
    q_pos = np.arange(Tk - Tq, Tk, dtype=np.int64)
    k_pos = np.arange(Tk, dtype=np.int64)
    key_mask = rng.random(Tk) < 0.8
    return q, k, v, q_pos, k_pos, key_mask


def run_self_test() -> dict:
    # E4M3 known-answer vectors (RN-even ties, saturation, subnormal step).
    cases = [
        (0.0, 0x00), (1.0, 0x38), (-1.0, 0xB8), (448.0, 0x7E), (-448.0, 0xFE),
        (500.0, 0x7E), (0.5, 0x30), (2.0 ** -9, 0x01), (1.0625, 0x38),
        (1.1875, 0x3A), (0.0009, 0x00),
    ]
    for val, want in cases:
        got = int(fp8_e4m3_encode(np.array([val], dtype=np.float32))[0])
        assert got == want, f"E4M3 encode({val}) = {got:#04x}, want {want:#04x}"
    assert float(E4M3_LUT[0x7F]) == 0.0  # NaN code -> 0.0 (in-tree behavior)
    assert float(E4M3_LUT[0x7E]) == 448.0 and float(E4M3_LUT[0x01]) == 2.0 ** -9
    # Independent check: decoded value must be a nearest finite E4M3 neighbor.
    rng = np.random.default_rng(7)
    mags = np.unique(E4M3_LUT[[c for c in range(256) if (c & 0x7F) != 0x7F]].astype(np.float64))
    mags = mags[mags >= 0]
    probe_vals = (rng.normal(size=20000) * np.exp(rng.uniform(-4, 3, size=20000))).astype(np.float32)
    dec = E4M3_LUT[fp8_e4m3_encode(probe_vals)].astype(np.float64)
    for val, d in zip(probe_vals[:2000].astype(np.float64), dec[:2000]):
        idx = int(np.searchsorted(mags, abs(val)))
        cand = [mags[j] for j in (idx - 1, idx) if 0 <= j < mags.size]
        nearest = min(abs(abs(val) - m) for m in cand) if cand else 0.0
        assert abs(abs(d) - abs(val)) <= nearest + 1e-9, (val, d, nearest)

    q, k, v, q_pos, k_pos, key_mask = make_synthetic()
    report = analyze(q, k, v, q_pos, k_pos, key_mask, 1.0 / math.sqrt(q.shape[-1]),
                     KNOWN_SCHEMES, "synthetic-self-test (NOT EVIDENCE)",
                     "synthetic self-test data (in-memory)", synthetic=True)
    assert report["evidence"] is False
    pt = report["schemes"]["per_token_head"]
    b128 = report["schemes"]["block128"]
    assert pt["k_reconstruction"]["rel_mse"] < 0.005, pt["k_reconstruction"]
    assert pt["logits"]["rmse_over_ref_std"] < 0.05, pt["logits"]
    assert b128["k_reconstruction"]["rel_mse"] <= pt["k_reconstruction"]["rel_mse"] * 1.05, (
        b128["k_reconstruction"], pt["k_reconstruction"])
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _ensure_parent(path: str) -> None:
    parent = pathlib.Path(path).expanduser().parent
    if str(parent):
        parent.mkdir(parents=True, exist_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Sprint 35.2 FP8 KV-storage error probe on QSA Q/K/V rows "
                    "(offline; reports errors vs BF16, no engine wiring).")
    ap.add_argument("input", nargs="?", help="real-trace NPZ (see module docstring for format)")
    ap.add_argument("--self-test", action="store_true",
                    help="run synthetic self-test (manipulated data; NEVER evidence)")
    ap.add_argument("--make-synthetic-npz", metavar="PATH",
                    help="write a synthetic NPZ in the documented format, then exit")
    ap.add_argument("--out", help="also write the JSON report to this path")
    ap.add_argument("--attn-scale", type=float, default=None,
                    help="attention logit scale (default: NPZ attn_scale, else 1/sqrt(head_dim))")
    ap.add_argument("--schemes", default="per_token_head,block128",
                    help="comma list subset of per_token_head,block128")
    ap.add_argument("--max-queries", type=int, default=None,
                    help="only use the first N query rows")
    args = ap.parse_args(argv)

    schemes = tuple(s.strip() for s in args.schemes.split(",") if s.strip())
    if not schemes or any(s not in KNOWN_SCHEMES for s in schemes):
        ap.error(f"--schemes must be a non-empty subset of {KNOWN_SCHEMES}")
    if args.attn_scale is not None and not (math.isfinite(args.attn_scale) and args.attn_scale > 0):
        ap.error("--attn-scale must be finite and > 0")
    if args.max_queries is not None and args.max_queries <= 0:
        ap.error("--max-queries must be > 0")

    try:
        if args.make_synthetic_npz:
            _ensure_parent(args.make_synthetic_npz)
            q, k, v, q_pos, k_pos, key_mask = make_synthetic()
            np.savez(args.make_synthetic_npz, q=q, k=k, v=v, q_pos=q_pos, k_pos=k_pos,
                     key_mask=key_mask,
                     provenance=np.array("synthetic-demo (NOT EVIDENCE)"))
            print(f"wrote SYNTHETIC npz (NOT EVIDENCE): {args.make_synthetic_npz}")
            return 0

        if args.self_test:
            if args.input:
                ap.error("--self-test takes no input NPZ")
            report = run_self_test()
            print("SELF-TEST (synthetic, NOT EVIDENCE): all checks passed")
            print_summary(report)
        else:
            if not args.input:
                ap.error("give an NPZ path, --self-test, or --make-synthetic-npz PATH")
            loaded = load_npz(args.input)
            q, k, v = loaded["q"], loaded["k"], loaded["v"]
            q_pos, k_pos = loaded["q_pos"], loaded["k_pos"]
            if args.max_queries is not None:
                q = q[:args.max_queries]
                if q_pos is not None:
                    q_pos = q_pos[:args.max_queries]
            if args.attn_scale is not None:
                attn_scale = args.attn_scale
            elif loaded["attn_scale_in"] is not None:
                attn_scale = loaded["attn_scale_in"]
                if not (math.isfinite(attn_scale) and attn_scale > 0):
                    raise ProbeError(f"NPZ attn_scale invalid: {attn_scale}")
            else:
                attn_scale = 1.0 / math.sqrt(q.shape[-1])
            report = analyze(q, k, v, q_pos, k_pos, loaded["key_mask"], attn_scale,
                             schemes, loaded["provenance"], f"npz:{args.input}",
                             synthetic=False)
            report["source"]["dtype_in"] = loaded["dtype_in"]
            print_summary(report)

        if args.out:
            _ensure_parent(args.out)
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, allow_nan=False)
                fh.write("\n")
            print(f"json report: {args.out}")
        return 0
    except ProbeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except AssertionError as exc:
        print(f"SELF-TEST FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
