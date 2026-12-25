#!/usr/bin/env python3
"""Sprint 35.3 selection-recall gate for QSA index keys (offline, CPU only).

PURPOSE
-------
Decide, on REAL captured traces, whether quantizing the post-pool / post-RoPE
BF16 QSA compressed keys ("k_comp", a.k.a. the idx_k_cache rows) destroys the
indexer's top-512 group selection. The BF16 keys are the reference; the
candidates are INT8 per-row (primary, Sprint 35.3) and FP4 E2M1 + E4M3
block-16 scale (aggressive variant). This script is REPORT-ONLY by default
(see below); it only issues pass/fail verdicts when recall thresholds are
explicitly supplied on the command line. It does no GPU work and wires
nothing into the runtime.

BACKEND SEMANTICS REPRODUCED (csrc/cuda_shims/qsa_indexer.cuh,
csrc/cuda_shims/qwen_attn_qsa.cu, csrc/cuda_shims/qwen_attn_qsa.hpp)
-------------------------------------------------------------------
* Score per group g and query: sum_h ReLU(dot_f32(q_idx[h], k_comp[g]))
  scaled by rsqrt(head_dim). The per-head ReLU is applied to each head dot
  BEFORE the head sum (indexer_score_kernel: "dot += fmaxf(part, 0.0f)").
  Heads = 4, head_dim = 128 for Qwen4 (config.rs indexer_n_heads /
  indexer_head_dim); compress_ratio = 4 tokens per group.
* Queries and keys are BF16 on device; values are widened to F32 for the dot.
  This probe rounds every input to BF16 (round-to-nearest-even) first, so the
  reference is exactly the BF16 values the backend would read.
* Dots are accumulated here in float64 from the BF16-exact values and the
  final score is rounded to float32, matching the float32 scores buffer the
  selector consumes. The backend's warp/block reduction ORDER differs between
  its several score kernels, so bit-identical scores to one specific kernel
  are not claimed; the probe reproduces the score SEMANTICS. Near-tie flips
  from summation order are bounded by the boundary-tie diagnostic reported
  per dataset (fraction of queries whose reference score tie straddles the
  rank-512 cutoff).
* Causal group validity: a query with context_len C (tokens causally
  available, = position+1; cf. per_q_ctx = pos+1 in cuda_backend.rs) may only
  select complete groups g < floor(C / compress_ratio). The partial tail
  group ((C % ratio) tokens) is never scored. Dense bypass
  (C <= indexer_budget = 2048) and the "groups <= top_groups" early-out mean
  selection only binds when floor(C/ratio) > top_groups; those queries are
  "saturated" here and excluded from the gate statistics (see below).
* Deterministic rank/ties: descending float32 score, ties broken by lowest
  group index first (qwen_attn_qsa.hpp: "ties lowest index first";
  float_to_ordered_u32 + smallest-index tie-break in the radix selector).
  Saturation: when n_valid <= topk the effective K is n_valid (all valid
  groups kept), so recall is 1.0 by construction and reported separately.

QUANTIZATION MODELS
-------------------
INT8 per-row (proposed Sprint 35.3 primary format; no device kernel yet):
per-group F32 scale = amax(row)/127, codes = clip(rint(x/scale), -127, 127)
with rint ties-to-even (CUDA __float2int_rn semantics), dequant =
float32(code * scale). --int8-dequant bf16 additionally BF16-rounds the
dequantized values, in case the future kernel dequantizes via the BF16
helper instead of keeping F32.
FP4 (offline comparator matching the REAL in-tree NVFP4 implementation,
qsa_indexer.cuh warp_pack_val_nvfp4 / f32_to_fp4_e2m1 /
f32_to_fp8_e4m3_scale and qwen_common.cuh dequant_fp4x16_to_bf16x16):
per 16-dimension block, E4M3 scale byte = RN-even E4M3(amax/6) saturated
to 448 with a nonzero scale forced to at least the min subnormal;
E2M1 codes by the device threshold table (magnitudes 0, .5, 1, 1.5, 2, 3,
4, 6); dequantized values BF16-rounded, exactly as the device helper
packs them back to BF16 before the score kernel widens them again.

INPUT FORMAT (one .npz per capture: one layer, one sequence, one snapshot)
--------------------------------------------------------------------------
Required arrays:
  k_comp            [G, D] float32/float16 -- logical group order (group 0
                    first), ALREADY mean-pooled, RMSNormed and group-start
                    RoPE applied (i.e. the idx_k_cache contents). Values are
                    BF16-rounded by this probe. Alternatively
                    k_comp_bf16_bits [G, D] uint16 holding raw BF16 bits.
  q_idx             [Q, H, D] (or [H, D] for one query) query/head weights
                    AFTER q_idx_norm and RoPE (the q_idx_out buffer).
                    Alternatively q_idx_bf16_bits uint16.
  context_lens      [Q] int -- per-query causal token count (position+1).
                    Aliases: per_q_ctx (same meaning), query_positions
                    (0-based positions; +1 applied). Or pass --context-len
                    applying one value to all queries.
Optional arrays:
  data_kind         scalar string; "synthetic..." marks the file synthetic
                    (excluded from the gate, reported separately). Absent =
                    treated as real with a warning.
  layer_idx, top_groups, compress_ratio  scalar ints (metadata echo; CLI
                    --topk / --compress-ratio override when set).
Store ONLY produced logical groups in k_comp (slice paged padding off at
capture time). If floor(context_len/ratio) exceeds the stored group count
the probe errors out -- that means the capture is truncated/padded wrong.

HOW TO OBTAIN REAL ARRAYS (no dump hook exists today; main-agent wiring)
-------------------------------------------------------------------------
Verified 2026-12-11: the tree has no tensor dump facility and no .npz/.npy
trace data (replay_agentic_trace.py replays HTTP JSONL only; the CUDA math
tests use synthetic uploaded buffers). Capture must be added in the eager
(non-graph) QSA path in src/model_executor/models/qwen4/cuda_backend.rs:
  1. After qwen_qsa_prep_kv_store (BF16 call ~line 6785, FP4-KV variant
     ~line 6744) and BEFORE qwen_qsa_indexer_topk_paged (~line 7020 prefill,
     ~7115 decode), on the same stream: copy q_idx_out_ptr
     ([total_q, indexer_n_heads, indexer_head_dim] BF16) and the layer's
     idx_k_ptr (idx_k_cache region) to host, then stream-sync. Do NOT capture
     inside CUDA-graph capture/replay (graph path ~lines 9435/9494);
     run eager with a prompt longer than indexer_budget (2048) so the sparse
     indexer actually binds, at several context lengths (e.g. 8K / 32K /
     425K) and across QSA layers.
  2. Gather k_comp in LOGICAL order using the same mapping the paged indexer
     uses: phys_blk = block_tables[req, g // idx_rows_per_block],
     phys_g = phys_blk * idx_rows_per_block + g % idx_rows_per_block,
     for g in 0 .. floor(max_context_len / compress_ratio).
     idx_rows_per_block comes from the cache layout (kv_cache.rs
     idx_rows_per_block()). Keep the rows for this sequence only.
  3. Keep q_idx rows belonging to the sequence (query_start_loc range) --
     stride-subsample them for long prefills and record context_lens =
     pos+1 per kept row (the per_q_ctx values built at ~line 6010).
  4. Save with numpy.savez: k_comp (float32 view of the BF16 bits is fine,
     or k_comp_bf16_bits uint16), q_idx likewise, context_lens int32,
     data_kind="real", layer_idx. Capture under the default BF16 KV config
     to avoid confounding (idx_k rows are BF16 in both prep variants).

REPORT-ONLY BY DEFAULT; GATING ONLY WHEN THRESHOLDS ARE SUPPLIED
------------------------------------------------------------------
No acceptance threshold for real selection recall is owner-approved yet
(the synthetic priors in the handoff, e.g. INT8 0.990, are NOT validated
gate values). Unless threshold arguments are explicitly supplied, this
probe is REPORT-ONLY for real rows: it prints/stores the causal recall
statistics (per-query top-512 recall distributions over non-saturated
queries, pooled and per file, plus saturated/empty counts and
boundary-tie diagnostics) and issues NO pass/fail verdict and no
recall-based exit code (exit 0 for a valid run).
Recall per query = |selected_quantized intersection selected_BF16|
/ min(topk, n_valid), computed over non-saturated queries (n_valid > topk).

Supplying any threshold argument (--int8-*-min, --fp4-*-min,
--min-gate-queries, --min-dataset-queries, or --gate-fp4) switches to
GATE mode. In gate mode only the metrics whose thresholds were supplied
are checked (unspecified metrics are skipped; no defaults are invented
for recall), pooled and per eligible file:
  mean recall >= --int8-mean-min / --fp4-mean-min   (if supplied)
  p5 recall   >= --int8-p5-min / --fp4-p5-min       (if supplied)
  min recall  >= --int8-min-min / --fp4-min-min     (if supplied; the
    conservative non-saturated-query minimum is a criterion only here)
INT8 is blocking in gate mode; FP4 is advisory unless --gate-fp4.
Sufficiency applies in gate mode only: pooled non-saturated real
queries >= --min-gate-queries (sufficiency default 32 when gating),
else INSUFFICIENT. Supplied thresholds are echoed in the JSON report.

EXIT CODES: report-only valid run = 0; gate PASS = 0, gate FAIL = 1,
gate INSUFFICIENT / invalid input = 2. (Synthetic self-test mechanics
failure = 1.)

SYNTHETIC SELF-TEST
-------------------
--synthetic-self-test builds a seeded synthetic dataset IN MEMORY (never a
real trace), runs hand-checked unit assertions plus the full pipeline, and
labels every output SYNTHETIC. Synthetic results never count toward the
gate and never produce a PASS verdict for real data.
"""

import argparse
import json
import math
import sys

import numpy as np

DEFAULT_TOP_GROUPS = 512
DEFAULT_COMPRESS_RATIO = 4
# No recall acceptance thresholds by default: report-only mode (see docstring).
# Sufficiency minima below are applied only in gate mode, when thresholds are supplied.
DEFAULT_MIN_GATE_QUERIES = 32
DEFAULT_MIN_DATASET_QUERIES = 8


# --------------------------------------------------------------------------
# BF16 helpers (round-to-nearest-even, matching CUDA __floats2bfloat162_rn)
# --------------------------------------------------------------------------

def bf16_round_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 values to BF16 (RN-even) and back to float32."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    bits = a.view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = bits + np.uint32(0x7FFF) + lsb
    out = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("value overflowed BF16 rounding to inf/nan")
    return out


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << 16
    out = b.view(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("BF16 bits contain inf/nan")
    return out


def to_bf16_values(arr: np.ndarray, what: str) -> np.ndarray:
    a = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{what}: non-finite input values")
    return bf16_round_f32(a)


# --------------------------------------------------------------------------
# FP8 E4M3 (positive scale bytes) -- matches f32_to_fp8_e4m3_scale semantics:
# RN-even encode, saturate at 448 (0x7E), nonzero scale forced to >= 1 code.
# --------------------------------------------------------------------------

def _e4m3_positive_table() -> np.ndarray:
    vals = np.empty(0x7F, dtype=np.float64)  # codes 0x00..0x7E (0x7F = NaN)
    for c in range(0x7F):
        exp = (c >> 3) & 0xF
        mant = c & 0x7
        if exp == 0:
            vals[c] = mant / 512.0
        else:
            vals[c] = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return vals


_E4M3_POS = _e4m3_positive_table()  # index == code, values ascending, max 448


def e4m3_encode_positive(x: np.ndarray) -> np.ndarray:
    """Encode non-negative finite values to E4M3 codes 0..0x7E, RN-even."""
    v = np.clip(np.asarray(x, dtype=np.float64), 0.0, 448.0)
    hi = np.clip(np.searchsorted(_E4M3_POS, v, side="left"), 0, 0x7E)
    lo = np.clip(hi - 1, 0, 0x7E)
    d_hi = _E4M3_POS[hi] - v
    d_lo = v - _E4M3_POS[lo]
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    code = np.where(choose_hi, hi, lo).astype(np.uint8)
    # Device: enc == 0 -> 1 for any positive scale (f32_to_fp8_e4m3_scale).
    code = np.where((v > 0.0) & (code == 0), np.uint8(1), code)
    code[v <= 0.0] = 0
    return code


def e4m3_decode_positive(code: np.ndarray) -> np.ndarray:
    c = np.asarray(code).astype(np.int64)
    out = _E4M3_POS[np.clip(c, 0, 0x7E)].astype(np.float32)
    out = np.where(c == 0, np.float32(0.0), out)
    return out


# --------------------------------------------------------------------------
# FP4 E2M1 -- matches f32_to_fp4_e2m1 thresholds and fp4_e2m1_to_f32 LUT.
# --------------------------------------------------------------------------

_E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def fp4_encode_nibble(x_div_scale: np.ndarray) -> np.ndarray:
    """Encode already-scaled values to E2M1 nibbles (sign bit 8 | magnitude)."""
    a = np.abs(np.asarray(x_div_scale, dtype=np.float32))
    mag = np.where(
        a <= np.float32(0.25), 0,
        np.where(a < np.float32(0.75), 1,
        np.where(a <= np.float32(1.25), 2,
        np.where(a < np.float32(1.75), 3,
        np.where(a <= np.float32(2.5), 4,
        np.where(a < np.float32(3.5), 5,
        np.where(a <= np.float32(5.0), 6, 7)))))))
    sign = (np.asarray(x_div_scale) < 0).astype(np.uint8) << 3
    return (mag.astype(np.uint8) | sign)


def fp4_decode_nibble(nib: np.ndarray) -> np.ndarray:
    n = np.asarray(nib).astype(np.int64)
    mag = _E2M1_MAG[n & 7]
    return np.where((n & 8) != 0, -mag, mag).astype(np.float32)


# --------------------------------------------------------------------------
# Quantizers: rows [G, D] float32 (BF16-exact) -> dequantized float32 [G, D]
# --------------------------------------------------------------------------

def quantize_int8_per_row(k: np.ndarray, dequant_bf16: bool = False) -> np.ndarray:
    amax = np.max(np.abs(k), axis=1)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    safe = np.where(scale > 0, scale, np.float32(1.0))
    q = np.clip(np.rint(k / safe[:, None]), np.float32(-127.0), np.float32(127.0))
    deq = (q.astype(np.float32) * scale[:, None]).astype(np.float32)
    deq[scale == 0] = np.float32(0.0)
    if dequant_bf16:
        deq = bf16_round_f32(deq)
    return deq


def quantize_fp4_block16(k: np.ndarray) -> np.ndarray:
    """Match warp_pack_val_nvfp4 + dequant_fp4x16_to_bf16x16 (BF16 out)."""
    g, d = k.shape
    if d % 16 != 0:
        raise ValueError(f"FP4 block16 needs head_dim divisible by 16, got {d}")
    blocks = k.reshape(g, d // 16, 16)
    amax = np.max(np.abs(blocks), axis=2)                       # [G, nb] f32
    raw = (amax * np.float32(1.0 / 6.0)).astype(np.float32)     # device: /6
    code = e4m3_encode_positive(raw)                            # [G, nb] u8
    scale = e4m3_decode_positive(code)                          # [G, nb] f32
    safe = np.where(scale > 0, scale, np.float32(1.0))
    scaled = (blocks / safe[:, :, None]).astype(np.float32)
    nib = fp4_encode_nibble(scaled)
    nib = np.where((scale > 0)[:, :, None], nib, np.uint8(0))
    deq = fp4_decode_nibble(nib) * scale[:, :, None]
    deq = deq.reshape(g, d).astype(np.float32)
    return bf16_round_f32(deq)


# --------------------------------------------------------------------------
# Scoring + deterministic top-k (backend semantics)
# --------------------------------------------------------------------------

def valid_groups(context_len: int, ratio: int) -> int:
    return int(context_len) // int(ratio)


def compute_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """q [Q,H,D] f32, k [G,D] f32 -> scores [Q,G] f32.

    score = rsqrt(D) * sum_h ReLU(dot(q[h], k[g])), accumulated in float64
    from BF16-exact inputs and rounded to float32 for the selector.
    """
    _, _, d = q.shape
    scale = np.float32(1.0 / math.sqrt(float(d)))
    k64t = np.ascontiguousarray(k.astype(np.float64).T)  # [D, G]
    out = np.empty((q.shape[0], k.shape[0]), dtype=np.float32)
    # Chunk queries so [chunk, H, G] f64 stays bounded (~8M elems).
    per_chunk = max(1, int(8_000_000 // max(1, q.shape[1] * max(1, k.shape[0]))))
    for s in range(0, q.shape[0], per_chunk):
        qc = q[s:s + per_chunk].astype(np.float64)
        dots = np.matmul(qc, k64t)                        # [c, H, G]
        acc = np.maximum(dots, 0.0).sum(axis=1)           # per-head ReLU, sum
        out[s:s + per_chunk] = (acc * float(scale)).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite indexer score produced")
    return out


def topk_set(scores: np.ndarray, ksel: int):
    """Deterministic top-k set: descending score, ties -> lowest index.

    Returns (chosen_set, threshold_or_None, n_greater, n_equal).
    """
    n = int(scores.shape[0])
    if ksel >= n:
        return set(range(n)), None, n, 0
    if ksel <= 0:
        return set(), None, 0, 0
    thr = np.partition(scores, n - ksel)[n - ksel]
    greater = np.flatnonzero(scores > thr)
    equal = np.flatnonzero(scores == thr)  # ascending index order
    need = ksel - int(greater.shape[0])
    chosen = set(greater.tolist())
    chosen.update(equal[:need].tolist())
    return chosen, thr, int(greater.shape[0]), int(equal.shape[0])


# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------

class Dataset:
    def __init__(self, name, kind, assumed_kind, k, q, ctx, layer_idx,
                 file_top_groups, file_ratio, orig_queries):
        self.name = name
        self.kind = kind                # "real" | "synthetic"
        self.assumed_kind = assumed_kind
        self.k = k                      # [G, D] BF16-exact f32
        self.q = q                      # [Q, H, D] BF16-exact f32
        self.ctx = ctx                  # [Q] int64 context_lens
        self.layer_idx = layer_idx
        self.file_top_groups = file_top_groups
        self.file_ratio = file_ratio
        self.orig_queries = orig_queries
        self.meta = {}


def _scalar_int(z, key, default=None):
    if key not in z.files:
        return default
    a = np.asarray(z[key])
    if a.size != 1:
        return default
    return int(a.reshape(-1)[0])


def _load_array(z, bits_key, val_key, what):
    if bits_key in z.files:
        return bf16_bits_to_f32(np.asarray(z[bits_key])), "bits"
    if val_key in z.files:
        return to_bf16_values(np.asarray(z[val_key]), what), "values"
    raise ValueError(f"missing {what}: expected '{val_key}' or '{bits_key}' in npz")


def load_dataset(path, cli_ratio, cli_topk, cli_context_len, max_queries):
    z = np.load(path, allow_pickle=False)
    k, k_form = _load_array(z, "k_comp_bf16_bits", "k_comp", "k_comp")
    q, q_form = _load_array(z, "q_idx_bf16_bits", "q_idx", "q_idx")
    if k.ndim != 2:
        raise ValueError(f"{path}: k_comp must be [G, D], got shape {k.shape}")
    if q.ndim == 2:
        q = q[None, :, :]
    if q.ndim != 3:
        raise ValueError(f"{path}: q_idx must be [Q, H, D] or [H, D], got {q.shape}")
    if q.shape[2] != k.shape[1]:
        raise ValueError(f"{path}: q dim {q.shape[2]} != k dim {k.shape[1]}")

    nq = q.shape[0]
    if "context_lens" in z.files:
        ctx = np.asarray(z["context_lens"]).reshape(-1).astype(np.int64)
    elif "per_q_ctx" in z.files:
        ctx = np.asarray(z["per_q_ctx"]).reshape(-1).astype(np.int64)
    elif "query_positions" in z.files:
        ctx = np.asarray(z["query_positions"]).reshape(-1).astype(np.int64) + 1
    elif cli_context_len is not None:
        ctx = np.full(nq, int(cli_context_len), dtype=np.int64)
    else:
        raise ValueError(f"{path}: no context_lens/per_q_ctx/query_positions "
                         "and no --context-len given")
    if not (ctx.shape[0] == 1 and nq == 1) and ctx.shape[0] != nq:
        raise ValueError(f"{path}: context_lens length {ctx.shape[0]} != Q {nq}")
    if np.any(ctx < 0):
        raise ValueError(f"{path}: negative context_len")

    ratio = cli_ratio or _scalar_int(z, "compress_ratio") or DEFAULT_COMPRESS_RATIO
    topk = cli_topk or _scalar_int(z, "top_groups") or DEFAULT_TOP_GROUPS
    layer_idx = _scalar_int(z, "layer_idx", -1)

    kind, assumed = "real", False
    if "data_kind" in z.files:
        raw = np.asarray(z["data_kind"]).reshape(-1)
        s = str(raw[0].decode() if isinstance(raw[0], bytes) else raw[0]).lower()
        kind = "synthetic" if s.startswith("synth") else "real"
    else:
        assumed = True

    # Validate causal coverage: stored groups must cover every query.
    nvalid = ctx // int(ratio)
    bad = np.flatnonzero(nvalid > k.shape[0])
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"{path}: query {i} needs {int(nvalid[i])} complete groups "
            f"(context_len={int(ctx[i])}, ratio={ratio}) but only "
            f"{k.shape[0]} k_comp rows stored -- capture truncated or padded")

    orig_queries = int(nq)
    if max_queries and max_queries > 0 and nq > max_queries:
        idx = np.unique(np.round(np.linspace(0, nq - 1, max_queries)).astype(int))
        q, ctx = q[idx], ctx[idx]

    ds = Dataset(str(path), kind, assumed, k, q, ctx, layer_idx,
                 int(topk), int(ratio), orig_queries)
    ds.meta = {"k_form": k_form, "q_form": q_form,
               "stored_groups": int(k.shape[0]), "dim": int(k.shape[1]),
               "heads": int(q.shape[1])}
    return ds


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def _rel_mse(ref: np.ndarray, cand: np.ndarray) -> float:
    num = float(np.sum((cand.astype(np.float64) - ref.astype(np.float64)) ** 2))
    den = float(np.sum(ref.astype(np.float64) ** 2))
    return num / den if den > 0 else 0.0


def _distribution(recalls: np.ndarray) -> dict:
    if recalls.size == 0:
        return {"count": 0}
    q = np.quantile(recalls, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "count": int(recalls.size),
        "mean": float(np.mean(recalls)),
        "min": float(np.min(recalls)),
        "p1": float(q[0]), "p5": float(q[1]), "p25": float(q[2]),
        "p50": float(q[3]), "p75": float(q[4]), "p95": float(q[5]),
        "p99": float(q[6]), "max": float(np.max(recalls)),
        "frac_perfect": float(np.mean(recalls >= 1.0)),
    }


def evaluate_dataset(ds: Dataset, cfg: dict) -> dict:
    ratio, topk = ds.file_ratio, ds.file_top_groups
    nvalid = (ds.ctx // ratio).astype(np.int64)
    max_valid = int(nvalid.max()) if nvalid.size else 0
    k_ref = ds.k[:max_valid] if max_valid > 0 else ds.k[:0]

    variants = {"bf16": k_ref}
    variants["int8"] = quantize_int8_per_row(k_ref, cfg["int8_dequant_bf16"]) \
        if max_valid > 0 else k_ref
    if cfg["fp4"]:
        variants["fp4"] = quantize_fp4_block16(k_ref) if max_valid > 0 else k_ref

    scores = {name: compute_scores(ds.q, mat) for name, mat in variants.items()}
    ref_scores = scores["bf16"]

    rec = {name: np.full(ds.q.shape[0], np.nan) for name in variants if name != "bf16"}
    boundary_ties = 0
    n_nonsat = 0
    for i in range(ds.q.shape[0]):
        nv = int(nvalid[i])
        if nv <= 0:
            continue
        ksel = min(topk, nv)
        ref_set, thr, n_gt, n_eq = topk_set(ref_scores[i, :nv], ksel)
        if nv > topk:
            n_nonsat += 1
            need = ksel - n_gt
            if thr is not None and n_eq > max(need, 0):
                boundary_ties += 1
        for name in rec:
            cand_set, _, _, _ = topk_set(scores[name][i, :nv], ksel)
            rec[name][i] = len(ref_set & cand_set) / float(ksel) if ksel else 1.0

    saturated_mask = (nvalid > 0) & (nvalid <= topk)
    empty_mask = nvalid <= 0
    nonsat_mask = nvalid > topk

    out = {
        "name": ds.name, "kind": ds.kind, "assumed_kind": ds.assumed_kind,
        "layer_idx": ds.layer_idx, "ratio": ratio, "topk": topk,
        "meta": ds.meta, "orig_queries": ds.orig_queries,
        "queries_used": int(ds.q.shape[0]),
        "stored_groups": int(ds.k.shape[0]),
        "max_valid_groups": max_valid,
        "n_empty": int(empty_mask.sum()),
        "n_saturated": int(saturated_mask.sum()),
        "n_nonsaturated": int(nonsat_mask.sum()),
        "boundary_tie_queries": int(boundary_ties),
        "boundary_tie_frac_nonsat": (boundary_ties / n_nonsat) if n_nonsat else 0.0,
        "rel_mse": {}, "recall_nonsat": {}, "recall_saturated": {}, "buckets": {},
    }
    buckets = [(0, topk), (topk, 2048), (2048, 16384), (16384, None)]
    for name in rec:
        r = rec[name]
        out["rel_mse"][name] = _rel_mse(k_ref, variants[name]) if max_valid else 0.0
        out["recall_nonsat"][name] = _distribution(r[nonsat_mask])
        out["recall_saturated"][name] = _distribution(r[saturated_mask])
        bk = {}
        for lo, hi in buckets:
            m = nonsat_mask & (nvalid > lo) & ((nvalid <= hi) if hi else True)
            lab = f"({lo},{hi}]" if hi else f"({lo},inf)"
            if m.any():
                bk[lab] = _distribution(r[m])
        out["buckets"][name] = bk
    out["_rec_nonsat"] = {name: rec[name][nonsat_mask] for name in rec}
    return out


def gate_check(pooled: dict, per_dataset: list, thresholds: dict,
               min_pooled: int, min_dataset: int):
    """Returns (verdict, checks) with verdict PASS/FAIL/INSUFFICIENT."""
    checks = []
    if pooled.get("count", 0) < min_pooled:
        return "INSUFFICIENT", checks + [
            {"scope": "pooled", "metric": "count", "value": pooled.get("count", 0),
             "threshold": f">= {min_pooled}", "pass": False}]
    summaries = [("pooled", pooled)] + [
        (label, d) for label, d in per_dataset if d.get("count", 0) >= min_dataset]
    ok = True
    for scope, s in summaries:
        for metric, thr in (("mean", thresholds["mean_min"]),
                            ("p5", thresholds["p5_min"]),
                            ("min", thresholds["min_min"])):
            if thr is None:
                continue  # only supplied thresholds are checked in gate mode
            passed = bool(s[metric] >= thr)
            ok = ok and passed
            checks.append({"scope": scope, "metric": metric,
                           "value": float(s[metric]), "threshold": float(thr),
                           "pass": passed})
    return ("PASS" if ok else "FAIL"), checks


# --------------------------------------------------------------------------
# Synthetic self-test (labelled SYNTHETIC; never feeds the gate)
# --------------------------------------------------------------------------

def _check(cond, msg):
    if not cond:
        raise AssertionError(f"SYNTHETIC SELF-TEST FAILURE: {msg}")


def synthetic_unit_checks():
    n = 0
    def C(cond, msg):
        nonlocal n
        _check(cond, msg); n += 1
    # BF16 RN-even: midpoint 1+2^-8 -> 1.0 (even); 1+3*2^-8 -> 1+2^-6 (even)
    C(float(bf16_round_f32(np.array([1.0 + 2**-8], np.float32))[0]) == 1.0, "bf16 tie low")
    C(float(bf16_round_f32(np.array([1.0 + 3 * 2**-8], np.float32))[0]) == 1.015625, "bf16 tie high")
    # Score semantics: H=4,D=4, only head0 active, rsqrt(4)=0.5, per-head ReLU
    q = np.zeros((1, 4, 4), np.float32); q[0, 0] = [1, 0, 0, 0]
    k = np.array([[2, 0, 0, 0], [-3, 0, 0, 0], [0, 0, 0, 0]], np.float32)
    s = compute_scores(q, k)[0]
    C(np.allclose(s, [1.0, 0.0, 0.0]), f"score semantics {s}")
    # Causal validity: complete groups only
    C(valid_groups(7, 4) == 1 and valid_groups(8, 4) == 2 and valid_groups(3, 4) == 0,
      "causal group validity")
    # Deterministic ties: lowest index wins
    chosen, *_ = topk_set(np.array([1, 1, 1, 0], np.float32), 2)
    C(chosen == {0, 1}, f"tie order {chosen}")
    # INT8: scale=2 row, 63.5 rint -> 64 (ties-to-even)
    deq = quantize_int8_per_row(np.array([[254.0, 127.0, -127.0, 0.0]], np.float32))
    C(np.allclose(deq[0], [254.0, 128.0, -128.0, 0.0]), f"int8 {deq}")
    C(float(quantize_int8_per_row(np.zeros((1, 4), np.float32)).sum()) == 0.0, "int8 zero row")
    # E4M3 encode: 448->0x7E, 0->0, tiny positive forced to 1, 1.0->0x38,
    # midpoint 1.0625 ties-to-even -> 0x38
    enc = e4m3_encode_positive(np.array([448.0, 0.0, 0.0005, 1.0, 1.0625]))
    C(list(enc) == [0x7E, 0, 1, 0x38, 0x38], f"e4m3 {list(enc)}")
    # FP4 nibble thresholds exactly as f32_to_fp4_e2m1
    nib = fp4_encode_nibble(np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.1, -0.5], np.float32))
    C(list(nib) == [0, 2, 2, 4, 4, 6, 6, 7, 9], f"fp4 nibbles {list(nib)}")
    # FP4 block: amax 6 -> raw scale 1.0 (0x38); values 6,3,0 round-trip
    row = np.zeros((1, 16), np.float32); row[0, 0], row[0, 1] = 6.0, 3.0
    dq = quantize_fp4_block16(row)
    C(dq[0, 0] == 6.0 and dq[0, 1] == 3.0, f"fp4 block {dq[0, :4]}")
    return n


def build_synthetic_dataset(cfg) -> Dataset:
    rng = np.random.default_rng(20261211)
    G, D, H, Q = 1024, 128, 4, 32
    k = rng.standard_normal((G, D)).astype(np.float32)
    k /= np.sqrt(np.mean(k ** 2, axis=1, keepdims=True))  # RMS ~ 1 like RMSNormed keys
    q = rng.standard_normal((Q, H, D)).astype(np.float32)
    q /= np.sqrt(np.mean(q ** 2, axis=2, keepdims=True))
    pattern = np.array([3, 40, 2040, 2048, 2100, 4000, 4096], np.int64)
    ctx = pattern[np.arange(Q) % pattern.size]
    ds = Dataset("SYNTHETIC (seeded, in-memory)", "synthetic", False,
                 bf16_round_f32(k), bf16_round_f32(q), ctx, -1,
                 DEFAULT_TOP_GROUPS, DEFAULT_COMPRESS_RATIO, Q)
    ds.meta = {"synthetic_seed": 20261211}
    return ds


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def _fmt_dist(d: dict) -> str:
    if d.get("count", 0) == 0:
        return "count=0"
    return (f"n={d['count']} mean={d['mean']:.4f} p5={d['p5']:.4f} "
            f"p50={d['p50']:.4f} min={d['min']:.4f} perfect={d['frac_perfect']:.3f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Sprint 35.3 QSA index-key selection-recall probe (offline; "
                    "report-only unless recall thresholds are supplied). "
                    "See module docstring for input format and capture recipe.")
    p.add_argument("inputs", nargs="*", help=".npz capture files (real traces)")
    p.add_argument("--synthetic-self-test", action="store_true",
                   help="also run the labelled SYNTHETIC self-test (random keys, "
                        "never counted toward the gate)")
    p.add_argument("--no-fp4", dest="fp4", action="store_false", default=True,
                   help="skip the FP4 block16 comparator")
    p.add_argument("--gate-fp4", action="store_true",
                   help="gate mode: make the FP4 verdict blocking for the exit code")
    p.add_argument("--topk", type=int, default=None, help="top groups (default 512/file meta)")
    p.add_argument("--compress-ratio", type=int, default=None, help="default 4/file meta")
    p.add_argument("--context-len", type=int, default=None,
                   help="single context_len for all queries (only if file lacks it)")
    p.add_argument("--max-queries-per-file", type=int, default=0,
                   help="deterministic evenly-spaced query subsample (0 = all)")
    p.add_argument("--int8-dequant", choices=("f32", "bf16"), default="f32",
                   help="INT8 dequantized values kept in F32 (default) or BF16-rounded")
    # Recall thresholds default to None: supplying any of them (or the
    # sufficiency minima / --gate-fp4) switches from report-only to gate mode.
    p.add_argument("--int8-mean-min", type=float, default=None,
                   help="gate mode: minimum pooled/per-file mean INT8 recall")
    p.add_argument("--int8-p5-min", type=float, default=None,
                   help="gate mode: minimum pooled/per-file p5 INT8 recall")
    p.add_argument("--int8-min-min", type=float, default=None,
                   help="gate mode: minimum pooled/per-file min INT8 recall")
    p.add_argument("--fp4-mean-min", type=float, default=None,
                   help="gate mode: minimum pooled/per-file mean FP4 recall")
    p.add_argument("--fp4-p5-min", type=float, default=None,
                   help="gate mode: minimum pooled/per-file p5 FP4 recall")
    p.add_argument("--fp4-min-min", type=float, default=None,
                   help="gate mode: minimum pooled/per-file min FP4 recall")
    p.add_argument("--min-gate-queries", type=int, default=None,
                   help="gate mode sufficiency: pooled non-saturated queries "
                        f"required (default {DEFAULT_MIN_GATE_QUERIES} when gating)")
    p.add_argument("--min-dataset-queries", type=int, default=None,
                   help="gate mode: per-file eligibility minimum "
                        f"(default {DEFAULT_MIN_DATASET_QUERIES} when gating)")
    p.add_argument("--out", help="write JSON report to this path")
    args = p.parse_args(argv)

    if not args.inputs and not args.synthetic_self_test:
        p.error("give .npz inputs and/or --synthetic-self-test")

    cfg = {"fp4": args.fp4, "int8_dequant_bf16": args.int8_dequant == "bf16"}
    # Report-only unless threshold args were explicitly supplied (see docstring).
    min_gate_queries = (args.min_gate_queries if args.min_gate_queries is not None
                        else DEFAULT_MIN_GATE_QUERIES)
    min_dataset_queries = (args.min_dataset_queries
                           if args.min_dataset_queries is not None
                           else DEFAULT_MIN_DATASET_QUERIES)
    thresholds_supplied = args.gate_fp4 or any(
        v is not None for v in (args.int8_mean_min, args.int8_p5_min, args.int8_min_min,
                                args.fp4_mean_min, args.fp4_p5_min, args.fp4_min_min,
                                args.min_gate_queries, args.min_dataset_queries))
    mode = "gate" if thresholds_supplied else "report-only"
    if mode == "gate":
        print("MODE: GATE (thresholds supplied; only supplied metrics are checked)")
    else:
        print("MODE: REPORT-ONLY (no recall thresholds supplied; "
              "statistics only, no verdict)")
    report = {
        "probe": "probe_qsa_index_keys.py (Sprint 35.3 selection-recall probe)",
        "mode": mode,
        "gate_config": {
            "int8": {"mean_min": args.int8_mean_min, "p5_min": args.int8_p5_min,
                     "min_min": args.int8_min_min},
            "fp4": {"mean_min": args.fp4_mean_min, "p5_min": args.fp4_p5_min,
                    "min_min": args.fp4_min_min},
            "fp4_blocking": bool(args.gate_fp4),
            "min_gate_queries": min_gate_queries,
            "min_dataset_queries": min_dataset_queries,
            "int8_dequant": args.int8_dequant,
        },
        "datasets": [],
    }

    exit_code = 0

    # --- synthetic self-test (clearly labelled, excluded from gate) ---
    if args.synthetic_self_test:
        print("=" * 72)
        print("SYNTHETIC SELF-TEST -- seeded random data, NOT a real trace.")
        print("Results below validate probe mechanics only; they are NOT a")
        print("Sprint 35.3 gate result and must not be cited as recall evidence.")
        print("=" * 72)
        try:
            nchecks = synthetic_unit_checks()
            print(f"unit checks passed: {nchecks}")
            sds = build_synthetic_dataset(cfg)
            sev = evaluate_dataset(sds, cfg)
            for name, dist in sorted(sev["recall_nonsat"].items()):
                print(f"  SYNTHETIC {name}: {_fmt_dist(dist)} "
                      f"(relMSE={sev['rel_mse'][name]:.6f})")
            for name, dist in sorted(sev["recall_saturated"].items()):
                print(f"  SYNTHETIC {name} saturated: {_fmt_dist(dist)}")
                if dist.get("count", 0):
                    _check(dist["min"] >= 1.0, "saturated recall must be 1.0")
            _check(sev["n_empty"] >= 1, "synthetic set must include an empty query")
            sev.pop("_rec_nonsat", None)
            report["synthetic_self_test"] = {
                "label": "SYNTHETIC -- not real-trace evidence",
                "unit_checks_passed": nchecks, "evaluation": sev}
            print("SYNTHETIC SELF-TEST: mechanics OK (no gate verdict issued)")
        except AssertionError as e:
            print(str(e), file=sys.stderr)
            report["synthetic_self_test"] = {"label": "SYNTHETIC", "error": str(e)}
            exit_code = 1

    # --- real datasets ---
    real_evals = []
    real_rec = []  # parallel to real_evals: _rec_nonsat dicts kept out of JSON
    for path in args.inputs:
        ds = load_dataset(path, args.compress_ratio, args.topk,
                          args.context_len, args.max_queries_per_file)
        if ds.assumed_kind:
            print(f"WARNING: {path}: data_kind absent; treating as REAL per caller",
                  file=sys.stderr)
        ev = evaluate_dataset(ds, cfg)
        print(f"\n[{ds.kind}] {path} layer={ds.layer_idx} "
              f"groups_stored={ev['stored_groups']} max_valid={ev['max_valid_groups']} "
              f"queries={ev['queries_used']}/{ev['orig_queries']} "
              f"empty={ev['n_empty']} saturated={ev['n_saturated']} "
              f"nonsaturated={ev['n_nonsaturated']} "
              f"boundary_tie_frac={ev['boundary_tie_frac_nonsat']:.3f}")
        for name in sorted(ev["recall_nonsat"]):
            print(f"  {name}: {_fmt_dist(ev['recall_nonsat'][name])} "
                  f"relMSE={ev['rel_mse'][name]:.6f} "
                  f"saturated[{_fmt_dist(ev['recall_saturated'][name])}]")
        if ds.kind == "real":
            real_evals.append(ev)
            real_rec.append(ev.pop("_rec_nonsat"))
        else:
            print("  (synthetic file: excluded from gate)")
            ev.pop("_rec_nonsat", None)
        report["datasets"].append(ev)

    # --- pooled stats always; verdicts only in gate mode ---
    pooled_stats = {}
    verdicts = {}
    if real_evals:
        dtype_names = ["int8"] + (["fp4"] if cfg["fp4"] else [])
        for name in dtype_names:
            parts = [r[name] for r in real_rec if r[name].size]
            pooled_rec = np.concatenate(parts) if parts else np.empty(0)
            pooled = _distribution(pooled_rec)
            pooled_stats[name] = pooled
            if mode != "gate":
                print(f"\n{name.upper()} REPORT-ONLY pooled: {_fmt_dist(pooled)} "
                      "(no verdict issued)")
                continue
            per_ds = [(e["name"], e["recall_nonsat"][name]) for e in real_evals]
            thr = ({"mean_min": args.int8_mean_min, "p5_min": args.int8_p5_min,
                    "min_min": args.int8_min_min} if name == "int8" else
                   {"mean_min": args.fp4_mean_min, "p5_min": args.fp4_p5_min,
                    "min_min": args.fp4_min_min})
            verdict, checks = gate_check(pooled, per_ds, thr,
                                         min_gate_queries, min_dataset_queries)
            verdicts[name] = {"verdict": verdict, "pooled": pooled, "checks": checks}
            tag = "advisory" if (name == "fp4" and not args.gate_fp4) else "blocking"
            print(f"\n{name.upper()} GATE ({tag}): {verdict}  pooled: {_fmt_dist(pooled)}")
            for c in checks:
                if not c["pass"]:
                    print(f"  FAIL {c['scope']} {c['metric']}={c['value']:.4f} "
                          f"(threshold {c['threshold']})")
            if verdict == "INSUFFICIENT" and (name == "int8" or args.gate_fp4):
                exit_code = 2
            elif verdict == "FAIL" and (name == "int8" or args.gate_fp4):
                exit_code = 1
    elif args.inputs and mode == "gate":
        print("\nNo REAL datasets supplied (only synthetic files): gate INSUFFICIENT")
        verdicts["int8"] = {"verdict": "INSUFFICIENT", "pooled": {"count": 0}}
        if exit_code == 0:
            exit_code = 2

    report["pooled_stats"] = pooled_stats
    report["verdicts"] = verdicts  # empty in report-only mode
    report["exit_code"] = exit_code
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nJSON report: {args.out}")

    if mode == "gate" and verdicts.get("int8", {}).get("verdict"):
        print(f"OVERALL: INT8 gate = {verdicts['int8']['verdict']}"
              + (f", FP4 gate = {verdicts['fp4']['verdict']} (blocking)"
                 if args.gate_fp4 and "fp4" in verdicts else "")
              + f"  -> exit {exit_code}")
    elif args.inputs:
        print(f"OVERALL: REPORT-ONLY -- recall statistics reported, "
              f"no gate verdict issued -> exit {exit_code}")
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, KeyError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)