#!/usr/bin/env python3
"""Generate a tiny Qwen4MoeForCausalLM fixture checkpoint (plan Phase 1.4).

The fixture is a *shape-plausible, deterministically initialised* Qwen4-MoE
model (4 layers: 3 GDN + 1 QSA, hidden 256, vocab 256) exercising every
tensor class the Qwen4 loader consumes: BF16 dense backbone, FP8
block-scaled routed experts, BF16 shared experts, PLE n-gram shards with a
BF16 scalar scale plus I64 hash constants, per-layer HC blocks, the final
readout mixer and one MTP layer.

Provenance
----------
* Tensor names mirror `src/hugging_face/names.rs` (HF names, optionally
  prefixed with `model.language_model.`); the flat `config.json` schema
  mirrors the required keys in
  `src/hugging_face/model_config_loader.rs::load_hf_model_config`.
* The value stream mirrors the convention of the read-only reference
  `DeepInfer_Rust/scripts/make_tiny_v41_checkpoint.py` (FNV-1a(name) ->
  SplitMix64, dense in [-0.05, 0.05), norms `1 + v * 0.1`, f32 rounding at
  the same points) so future parity work stays mechanical. The reference
  tree is never modified or imported.
* Production dims (hidden 2048, vocab 248320, 40 layers, 256 experts,
  128 n-gram shards) are documented next to each tiny dim; the tiny vocab
  of 256 covers the fixture prompts only.

 notable fixture simplifications (vs production Qwen4-35B-A3B-FP8)
 ----------------------------------------------------------------
* One HC block per backbone layer (attn-side, 4 tensors); production wraps
  both the attention and the MLP sublayer (8 tensors per layer).
* `o_proj` is `[256, 512]` per the Phase 1.4 spec (in-dim 512 = 4 heads x
  128); the gated attention output itself is 256-wide.
* `num_experts_per_tok` is 2 (production: top-8 of 256).
* PLE key/value projections are `[256, 256]` (ple_embed 256); the 4-stream
  residual width is 1024, hence `conv1d [1024,1,4]` and stream norms
  `[1024]`, while `norm_key` covers the `[256]`-wide K projection.
* I64 hash constants and shard offsets are fixture-consistent
  placeholders: 4 shards x 256 rows, offsets [0,256,512,768].
* `golden_tokens.json` is an empty-list placeholder. Real goldens are
  regenerated from HF transformers (+ torch) in a later step, which this
  stdlib-only script cannot do; `--refresh-goldens` therefore warns and
  rewrites the placeholder.

Usage
-----
    python scripts/make_tiny_qwen4_checkpoint.py
    python scripts/make_tiny_qwen4_checkpoint.py --out /tmp/foo --refresh-goldens

The script is pure stdlib and does not need torch/numpy.
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "tiny_qwen4"

# --- deterministic value stream (mirrors the reference conventions) --------

_U64 = (1 << 64) - 1
_FNV_OFFSET = 0xCBF29CE484222325
# NOTE: the reference spells this `0x1000_0000_01b3` (an extra zero compared
# with the canonical FNV-1a prime).  Mirror the literal exactly so both
# generators stay byte-compatible.
_FNV_PRIME = 0x1000000001B3
_SPLITMIX_MUL1 = 0xBF58476D1CE4E5B9
_SPLITMIX_MUL2 = 0x94D049BB133111EB
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15
_SEED_SALT = 0


def f32(x: float) -> float:
    """Round a double to the nearest f32 (ties to even, like Rust)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


_F32_005 = f32(0.05)
_F32_01 = f32(0.1)
_F32_SCALE = float(1 << 23)


def _synth_values(length: int, name: str) -> list[float]:
    """FNV-1a(name) seeds a SplitMix64 stream; values land in [-0.05, 0.05)."""
    tag = _FNV_OFFSET
    for byte in name.encode("utf-8"):
        tag = ((tag ^ byte) * _FNV_PRIME) & _U64
    out: list[float] = []
    for i in range(length):
        z = (0x5EED0000 + _SEED_SALT + tag + i * _GOLDEN_GAMMA) & _U64
        z = ((z ^ (z >> 30)) * _SPLITMIX_MUL1) & _U64
        z = ((z ^ (z >> 27)) * _SPLITMIX_MUL2) & _U64
        z ^= z >> 31
        unit = f32((z >> 40) / _F32_SCALE - 1.0)
        out.append(f32(unit * _F32_005))
    return out


def _dense(name: str, shape: list[int]) -> tuple[str, str, list[int], list[float]]:
    count = 1
    for dim in shape:
        count *= dim
    return name, "BF16", shape, _synth_values(count, name)


def _norm(name: str, shape: list[int]) -> tuple[str, str, list[int], list[float]]:
    count = 1
    for dim in shape:
        count *= dim
    return name, "BF16", shape, [f32(1.0 + f32(v * _F32_01)) for v in _synth_values(count, name)]


def _dense_f32(name: str, shape: list[int]) -> tuple[str, str, list[int], list[float]]:
    """F32 dense tensor (FP8 block scales): same stream, wider container."""
    count = 1
    for dim in shape:
        count *= dim
    return name, "F32", shape, _synth_values(count, name)


def _dense_fp8(name: str, shape: list[int]) -> tuple[str, str, list[int], list[float]]:
    """FP8 (E4M3) tensor: same stream, quantised at write time."""
    count = 1
    for dim in shape:
        count *= dim
    return name, "F8_E4M3", shape, _synth_values(count, name)


def _ints(name: str, values: list[int]) -> tuple[str, str, list[int], list[int]]:
    """I64 tensor (PLE hash constants): explicit small-int payload."""
    return name, "I64", [len(values)], list(values)


# --- fixture config (flat Qwen4 schema, cf. model_config_loader.rs) --------

# Tiny dims (production in comments).
_HIDDEN = 32  # reduced oracle geometry for fast CPU goldens
_VOCAB = 270  # prod 248320; includes the special IDs below
_N_LAYER = 4  # prod 40
_HC_STREAMS = 4  # prod 4
_HC_S = _HIDDEN * _HC_STREAMS  # 128; prod 8192
_HC_R = 8
# GDN: QK heads are repeated across V heads via head // (V/QK).
_L_QK, _L_V, _L_HD = 2, 4, 8  # prod 16/32/128
_Q_HEADS, _KV_HEADS, _Q_HD = 4, 2, 16
_ROTARY_DIM = 8
_IDX_Q, _IDX_K, _IDX_HD = 2, 1, 8
_N_EXPERTS, _INTER = 16, 16
_N_SHARDS, _SHARD_ROWS, _NGRAM_DIM = 4, 64, 8
_PLE_EOS = 265
_PROMPT = [3 + (i * 37) % 250 for i in range(32)]
_PROMPT[9] = _PLE_EOS

def _build_hf_config() -> dict:
    return {
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": _PLE_EOS,
        "pad_token_id": 2,
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
        "hidden_size": _HIDDEN,
        "num_hidden_layers": _N_LAYER,
        "vocab_size": _VOCAB,
        "num_attention_heads": _Q_HEADS,
        "num_key_value_heads": _KV_HEADS,
        "head_dim": _Q_HD,
        "partial_rotary_factor": _ROTARY_DIM / _Q_HD,
        "rope_parameters": {
            "rope_type": "mrope",
            "rope_theta": 10000000.0,
            "mrope_section": [_ROTARY_DIM // 4, _ROTARY_DIM // 4, 0],
            "mrope_interleaved": True,
        },
        "output_gate_type": "sigmoid",
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 8192,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_num_key_heads": _L_QK,
        "linear_num_value_heads": _L_V,
        "linear_key_head_dim": _L_HD,
        "linear_value_head_dim": _L_HD,
        "linear_conv_kernel_dim": 4,
        "linear_a_log": [0.0],
        "linear_dt_bias": [0.0],
        "indexer_n_heads": _IDX_Q,
        "indexer_kv_heads": _IDX_K,
        "indexer_head_dim": _IDX_HD,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "hc_count": _HC_STREAMS,
        "hc_lowrank": _HC_R,
        "ple_layer_ids": [2],
        "ple_embed_dim": _HIDDEN,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "split_ngram_parts": _N_SHARDS,
        "heads_per_ngram": 2,
        # Offline numerical goldens use a small independent scalar test repo head table.
        "num_experts": _N_EXPERTS,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": _INTER,
        "shared_expert_intermediate_size": _INTER,
        "norm_topk_prob": True,
        "mtp": {"num_nextn_predict_layers": 1},
    }


def _apply_profile(profile: str) -> None:
    global _HIDDEN, _HC_S, _HC_R, _L_QK, _L_V, _L_HD
    global _Q_HEADS, _KV_HEADS, _Q_HD, _ROTARY_DIM
    global _IDX_Q, _IDX_K, _IDX_HD, _N_EXPERTS, _INTER
    global _N_SHARDS, _SHARD_ROWS, _NGRAM_DIM, TINY_HF_CONFIG
    if profile == "tiny":
        _HIDDEN, _HC_S, _HC_R = 32, 128, 8
        _L_QK, _L_V, _L_HD = 2, 4, 8
        _Q_HEADS, _KV_HEADS, _Q_HD, _ROTARY_DIM = 4, 2, 16, 8
        _IDX_Q, _IDX_K, _IDX_HD = 2, 1, 8
        _N_EXPERTS, _INTER = 16, 16
        _N_SHARDS, _SHARD_ROWS, _NGRAM_DIM = 4, 64, 8
    elif profile == "cuda":
        _HIDDEN, _HC_S, _HC_R = 128, 512, 16
        _L_QK, _L_V, _L_HD = 2, 4, 32
        _Q_HEADS, _KV_HEADS, _Q_HD, _ROTARY_DIM = 4, 2, 64, 32
        _IDX_Q, _IDX_K, _IDX_HD = 2, 1, 64
        _N_EXPERTS, _INTER = 16, 128
        _N_SHARDS, _SHARD_ROWS, _NGRAM_DIM = 4, 64, 32
    else:
        raise ValueError(f"unsupported profile: {profile}")
    TINY_HF_CONFIG = _build_hf_config()


TINY_HF_CONFIG: dict = _build_hf_config()

# Backbone tensors carry the production `model.language_model.` prefix.
_P = "model.language_model."

Tensor = tuple[str, str, list[int], list]


def _one_hc(prefix: str) -> list[Tensor]:
    return [
        _norm(f"{prefix}.hc_norm.weight", [_HC_S]),
        _dense(f"{prefix}.input_mix_weight_down.weight", [_HC_R, _HC_S]),
        _dense(f"{prefix}.input_mix_weight_up.weight", [_HC_S, _HC_R]),
    ]


def _hc_tensors(prefix: str) -> list[Tensor]:
    """One 4-tensor HC block (attn-side in the tiny fixture)."""
    tensors: list[Tensor] = []
    for side in ("attn_hyper_connection", "mlp_hyper_connection"):
        tensors.extend(_one_hc(f"{prefix}.{side}"))
        tensors.append(_dense(f"{prefix}.{side}.block_inject_weight.weight", [_HC_STREAMS, _HC_S]))
    return tensors


def _gdn_tensors(prefix: str) -> list[Tensor]:
    """Gated DeltaNet attention projections (layers 0, 1, 2)."""
    q = _L_QK * _L_HD  # 128
    k = _L_QK * _L_HD  # 128
    v = _L_V * _L_HD  # 256
    return [
        _dense(f"{prefix}.linear_attn.in_proj_qkv.weight", [q + k + v, _HIDDEN]),
        _dense(f"{prefix}.linear_attn.in_proj_z.weight", [v, _HIDDEN]),
        _dense(f"{prefix}.linear_attn.in_proj_a.weight", [_L_V, _HIDDEN]),
        _dense(f"{prefix}.linear_attn.in_proj_b.weight", [_L_V, _HIDDEN]),
        _dense(f"{prefix}.linear_attn.out_proj.weight", [_HIDDEN, v]),
        _dense(f"{prefix}.linear_attn.conv1d.weight", [q + k + v, 1, 4]),
        _dense(f"{prefix}.linear_attn.A_log", [_L_V]),
        _dense(f"{prefix}.linear_attn.dt_bias", [_L_V]),
        _norm(f"{prefix}.linear_attn.norm.weight", [_L_HD]),
    ]


def _qsa_tensors(prefix: str) -> list[Tensor]:
    """Qwen Sparse Attention projections + indexer (layer 3)."""
    qkv = _Q_HEADS * _Q_HD  # 256
    kv = _KV_HEADS * _Q_HD  # 128
    return [
        # q_proj is interleaved (Q, sigmoid gate): 4 heads x (64 + 64).
        _dense(f"{prefix}.self_attn.q_proj.weight", [2 * qkv, _HIDDEN]),
        _dense(f"{prefix}.self_attn.k_proj.weight", [kv, _HIDDEN]),
        _dense(f"{prefix}.self_attn.v_proj.weight", [kv, _HIDDEN]),
        _dense(f"{prefix}.self_attn.o_proj.weight", [_HIDDEN, qkv]),
        _norm(f"{prefix}.self_attn.q_norm.weight", [_Q_HD]),
        _norm(f"{prefix}.self_attn.k_norm.weight", [_Q_HD]),
        _dense(
            f"{prefix}.self_attn.indexer.index_qk_proj.weight",
            [(_IDX_Q + _IDX_K) * _IDX_HD, _HIDDEN],
        ),
        _norm(f"{prefix}.self_attn.indexer.q_layernorm.weight", [_IDX_HD]),
        _norm(f"{prefix}.self_attn.indexer.k_layernorm.weight", [_IDX_HD]),
    ]


def _moe_tensors(prefix: str) -> list[Tensor]:
    """Softmax router + 16 FP8 routed experts + BF16 shared expert."""
    tensors: list[Tensor] = [_dense(f"{prefix}.mlp.gate.weight", [_N_EXPERTS, _HIDDEN])]
    # [128,128] blocks over [128,256] -> [1,2]; over [256,128] -> [2,1].
    for e in range(_N_EXPERTS):
        base = f"{prefix}.mlp.experts.{e}"
        tensors.append(_dense_fp8(f"{base}.gate_proj.weight", [_INTER, _HIDDEN]))
        tensors.append(_dense_f32(f"{base}.gate_proj.weight_scale_inv", [(_INTER + 127) // 128, (_HIDDEN + 127) // 128]))
        tensors.append(_dense_fp8(f"{base}.up_proj.weight", [_INTER, _HIDDEN]))
        tensors.append(_dense_f32(f"{base}.up_proj.weight_scale_inv", [(_INTER + 127) // 128, (_HIDDEN + 127) // 128]))
        tensors.append(_dense_fp8(f"{base}.down_proj.weight", [_HIDDEN, _INTER]))
        tensors.append(_dense_f32(f"{base}.down_proj.weight_scale_inv", [(_HIDDEN + 127) // 128, (_INTER + 127) // 128]))
    tensors.append(_dense(f"{prefix}.mlp.shared_expert.gate_proj.weight", [_INTER, _HIDDEN]))
    tensors.append(_dense(f"{prefix}.mlp.shared_expert.up_proj.weight", [_INTER, _HIDDEN]))
    tensors.append(_dense(f"{prefix}.mlp.shared_expert.down_proj.weight", [_HIDDEN, _INTER]))
    tensors.append(_dense(f"{prefix}.mlp.shared_expert_gate.weight", [1, _HIDDEN]))
    return tensors


# Large negative/positive i64 multipliers that wrap mod 2^64 and trigger
# negative XOR values requiring Euclidean modulo (`rem_euclid`), matching §2.2.3.
_PLE_MULTIPLIERS = [-6364136223846793005, 9176, 31]


def _ple_tensors(prefix: str) -> list[Tensor]:
    """PLE n-gram memory (layer 1 only): projections, conv, norms, shards."""
    tensors: list[Tensor] = [
        _dense(f"{prefix}.ple.key_proj.weight", [_HC_S, _HIDDEN]),
        _dense(f"{prefix}.ple.value_proj.weight", [_HIDDEN, _HIDDEN]),
        _dense(f"{prefix}.ple.conv1d.weight", [_HC_S, 1, 4]),
        _norm(f"{prefix}.ple.norm_query.weight", [_HC_S]),
        _norm(f"{prefix}.ple.norm_key.weight", [_HC_S]),
        _norm(f"{prefix}.ple.norm_conv.weight", [_HC_S]),
    ]
    for s in range(_N_SHARDS):
        shard = f"{prefix}.ple.ple_embedding.ngram_embedding.shard_{s}"
        tensors.append(_dense_fp8(f"{shard}.weight", [_SHARD_ROWS, _NGRAM_DIM]))
        # Scale belongs to the namespace object in canonical Qwen4 checkpoints.
    tensors.append(_ints(f"{prefix}.ple.ple_embedding.layer_multipliers", _PLE_MULTIPLIERS))
    tensors.append(
        _ints(
            f"{prefix}.ple.ple_embedding.ngram_heads_offsets",
            [(i % _N_SHARDS) * _SHARD_ROWS for i in range(4)],
        )
    )
    tensors.append(
        _ints(
            f"{prefix}.ple.ple_embedding.ngram_heads_vocab_sizes",
            [_SHARD_ROWS] * 4,
        )
    )
    tensors.append(_dense(f"{prefix}.ple.ple_embedding.ngram_embedding.weight_scale", [1]))
    return tensors


def build_tensors() -> list[Tensor]:
    """The full tiny tensor list, in stable (sorted-header) order."""
    tensors: list[Tensor] = [
        _dense(f"{_P}embed_tokens.weight", [_VOCAB, _HIDDEN]),
        _dense("lm_head.weight", [_VOCAB, _HIDDEN]),
    ]
    tensors.append(_norm(f"{_P}hyper_connection_mixer.hc_norm.weight", [_HC_S]))
    tensors.append(_dense(f"{_P}hyper_connection_mixer.input_mix_weight_down.weight", [_HC_R, _HC_S]))
    tensors.append(_dense(f"{_P}hyper_connection_mixer.input_mix_weight_up.weight", [_HC_S, _HC_R]))

    for layer in range(_N_LAYER):
        prefix = f"{_P}layers.{layer}"
        tensors.extend(_hc_tensors(prefix))
        if layer % 4 == 3:
            tensors.extend(_qsa_tensors(prefix))
        else:
            tensors.extend(_gdn_tensors(prefix))
        tensors.extend(_moe_tensors(prefix))
        if layer == 1:
            tensors.extend(_ple_tensors(prefix))

    # Single MTP layer: extras + mixer + one QSA+MoE+HC block copy.
    tensors.append(_norm("mtp.pre_fc_norm_embedding.weight", [_HIDDEN]))
    tensors.append(_norm("mtp.pre_fc_norm_hidden.weight", [_HC_S]))
    tensors.append(_dense("mtp.fc_embedding.weight", [_HIDDEN, _HIDDEN]))
    tensors.append(_dense("mtp.fc_hidden.weight", [_HIDDEN, _HIDDEN]))
    tensors.append(_norm("mtp.hyper_connection_mixer.hc_norm.weight", [_HC_S]))
    tensors.append(_dense("mtp.hyper_connection_mixer.input_mix_weight_down.weight", [_HC_R, _HC_S]))
    tensors.append(_dense("mtp.hyper_connection_mixer.input_mix_weight_up.weight", [_HC_S, _HC_R]))
    mtp = "mtp.layers.0"
    tensors.extend(_one_hc(f"{mtp}.attn_hyper_connection"))
    tensors.extend(_one_hc(f"{mtp}.mlp_hyper_connection"))
    tensors.extend(_qsa_tensors(mtp))
    tensors.extend(_moe_tensors(mtp))
    return tensors


# --- dtype encoders (pure stdlib) --------------------------------------------


def _f32_to_bf16_bits(x: float) -> int:
    """Round f32 to BF16 bits (round-half-to-even on the truncated word)."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    if (b & 0x7F800000) == 0x7F800000:  # inf/nan: keep payload class
        return 0x7FC0 if (b & 0x007FFFFF) else ((b >> 16) & 0xFFFF)
    lsb = (b >> 16) & 1
    return ((b + 0x7FFF + lsb) >> 16) & 0xFFFF


def _f32_to_e4m3_bits(x: float) -> int:
    """Round f32 to FP8 E4M3 (fn: no inf; overflow saturates to 448)."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    s = (b >> 24) & 0x80
    e = ((b >> 23) & 0xFF) - 127
    m = b & 0x7FFFFF
    if e == 128:  # inf/nan from the f32 container
        return (s | 0x7F) if m else (s | 0x7E)
    e8 = e + 8  # E4M3 bias is 8
    if e8 >= 15:
        return s | 0x7E  # saturate at 448
    if e8 <= 0:
        # Subnormal: multiples of 2^-10; round-half-to-even.
        import math

        k = int(math.floor(abs(x) * 1024.0 + 0.5))
        if k >= 8:
            return s | 0x08  # smallest normal
        return s | k
    m3 = m >> 20
    rest = m & 0xFFFFF
    if rest > 0x80000 or (rest == 0x80000 and (m3 & 1)):
        m3 += 1
        if m3 == 8:
            m3 = 0
            e8 += 1
            if e8 >= 15:
                return s | 0x7E
    return s | (e8 << 3) | m3


def _encode(dtype: str, values: list) -> bytes:
    if dtype == "F32":
        return struct.pack(f"<{len(values)}f", *values)
    if dtype == "BF16":
        out = bytearray(2 * len(values))
        for i, v in enumerate(values):
            out[2 * i : 2 * i + 2] = struct.pack("<H", _f32_to_bf16_bits(v))
        return bytes(out)
    if dtype == "F8_E4M3":
        return bytes(_f32_to_e4m3_bits(v) for v in values)
    if dtype == "I64":
        return struct.pack(f"<{len(values)}q", *values)
    raise ValueError(f"unsupported dtype {dtype!r}")


_DTYPE_SIZES = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "I64": 8}

# --- safetensors writer ------------------------------------------------------


def write_safetensors(path: Path, tensors: list[Tensor]) -> None:
    header: dict[str, dict] = {}
    payload = bytearray()
    for name, dtype, shape, values in tensors:
        raw = _encode(dtype, values)
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))


# --- tokenizer files ---------------------------------------------------------

# Merge-chain tokens so the loader derives merges for "hello" / " world".
_TIKTOKEN_EXTRA_TOKENS = [
    "he",
    "hel",
    "hell",
    "hello",
    " w",
    " wo",
    " wor",
    " worl",
    " world",
]


def _write_tiktoken_model(path: Path) -> int:
    """One `BASE64 RANK` per line: all 256 bytes + merge-chain tokens."""
    lines: list[str] = []
    for byte in range(256):
        lines.append(f"{base64.b64encode(bytes([byte])).decode('ascii')} {byte}")
    rank = 256
    for token in _TIKTOKEN_EXTRA_TOKENS:
        lines.append(f"{base64.b64encode(token.encode('utf-8')).decode('ascii')} {rank}")
        rank += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _write_tokenizer_config(path: Path) -> None:
    """`added_tokens_decoder` specials (base ids live in tiktoken.model).

    Base ranks occupy 0..264 (256 bytes + 9 merge-chain tokens), so
    specials start at 265 to avoid id collisions with base tokens.
    """
    specials = {
        "265": "<|endoftext|>",
        "266": "<|im_start|>",
        "267": "<|im_end|>",
        "268": "<think>",
        "269": "</think>",
    }
    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "bos_token": "<|im_start|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "added_tokens_decoder": {
            sid: {"content": text, "special": True} for sid, text in specials.items()
        },
        "tokenizer_class": "Qwen4Tokenizer",
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def write_fixture(out_dir: Path, require_hf: bool = False) -> int:
    global TINY_HF_CONFIG
    TINY_HF_CONFIG = _build_hf_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(TINY_HF_CONFIG, indent=2) + "\n", encoding="utf-8")

    tensors = build_tensors()
    shard = "model.safetensors"
    write_safetensors(out_dir / shard, tensors)

    weight_map = {name: shard for name, _, _, _ in tensors}
    index = {"metadata": {}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _write_tiktoken_model(out_dir / "tiktoken.model")
    _write_tokenizer_config(out_dir / "tokenizer_config.json")
    write_golden_oracle(out_dir, _PROMPT, require_hf=require_hf)
    return len(tensors)


def _read_safetensors(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for name, meta in header.items():
        start, end = meta["data_offsets"]
        out[name] = (meta["dtype"], tuple(meta["shape"]), raw[8 + header_len + start : 8 + header_len + end])
    return out


def compare_with(out_dir: Path, other_dir: Path) -> int:
    """Fail when this generator's shard differs from another fixture."""
    mine = _read_safetensors(out_dir / "model.safetensors")
    theirs = _read_safetensors(other_dir / "model.safetensors")
    problems: list[str] = []
    for name in sorted(set(mine) - set(theirs)):
        problems.append(f"missing in {other_dir}: {name}")
    for name in sorted(set(theirs) - set(mine)):
        problems.append(f"extra in {other_dir}: {name}")
    for name in sorted(set(mine) & set(theirs)):
        if mine[name][:2] != theirs[name][:2]:
            problems.append(f"{name}: metadata {mine[name][:2]} != {theirs[name][:2]}")
        elif mine[name][2] != theirs[name][2]:
            problems.append(f"{name}: payload differs ({len(mine[name][2])} bytes)")
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    print(f"OK: {len(mine)} tensors match {other_dir}")
    return 0


# Independent numerical oracle. It reads the written byte representation rather
# than the generator's unquantized floats. This deliberately does not import the
# Rust execution code: its expected values are a separate reference for tests.
class GoldenOracle:
    def __init__(self, path: Path):
        self.path = path
        self.raw = _read_safetensors(path)
        # Load into f32 NumPy arrays for independent matrix operations.
        import numpy as np
        self.np = np
        self.tensors = {}
        for name, (dtype, shape, data) in self.raw.items():
            if dtype == "BF16":
                        bits = np.frombuffer(data, dtype="<u2").astype(np.uint32) << np.uint32(16)
                        values = bits.view("float32")
            else:
                values = np.array([self.decode_one(name, i) for i in range(len(data) // {"F8_E4M3": 1, "F32": 4, "I64": 8}[dtype])], dtype="float32" if dtype != "I64" else "int64")
            if dtype == "F8_E4M3" and name.endswith("mlp.experts.0.weight"):
                raise AssertionError("unreachable: FP8 inventories use named projections")
            self.tensors[name] = values.reshape(shape)
        # Multiply FP8 E4M3 routed weights by their independent FP32 block scales.
        for name in list(self.tensors):
            if ".mlp.experts." not in name or not name.endswith(".weight"): continue
            block = 128
            shape = self.tensors[name].shape
            scale = self.tensors[name + "_scale_inv"]
            assert scale.shape == ((shape[0] + block - 1) // block, (shape[1] + block - 1) // block), (name, shape, scale.shape)
            self.tensors[name] = (self.tensors[name].astype("float32") *
                np.kron(scale, np.ones((block, block), dtype="float32"))[:shape[0], :shape[1]]).astype("float32")
        self.cfg = TINY_HF_CONFIG
        self.gdn = [{"s": np.zeros((_L_V, _L_HD, _L_HD), dtype="float32"), "c": np.zeros((_L_QK * _L_HD + _L_QK * _L_HD + _L_V * _L_HD, 3), dtype="float32")} for _ in range(3)]
        self.qsa_cache = {"k": [], "v": [], "ik": [], "ip": [], "tail": []}
        self.history = [_PLE_EOS] * 2
        self.ple_conv = np.zeros((_HC_S, 9), dtype="float32")

    def decode_one(self, name, index):
        dtype, shape, data = self.raw[name]
        if dtype == "I64": return struct.unpack_from("<q", data, index * 8)[0]
        if dtype == "F32": return struct.unpack_from("<f", data, index * 4)[0]
        if dtype == "F8_E4M3": return _e4m3_to_f32(data[index])
        raise AssertionError("dense BF16 is decoded in bulk")

    def t(self, name): return self.tensors[name]
    def bf(self, x):
        rounded = self.bfa(x)
        return rounded if self.np.ndim(rounded) else float(rounded)
    def bfa(self, x):
        np = self.np
        val = np.asarray(x, dtype="float32")
        bits = val.view("uint32")
        rounded = (bits + np.uint32(0x7fff) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
        result = (rounded << np.uint32(16)).view("float32")
        return result.astype("float32")
    def linear(self, name, x): return self.t(name) @ self.np.asarray(x, dtype="float32")
    def norm(self, x, w, group=None, offset=True):
        np = self.np
        x = np.asarray(x, dtype="float32")
        groups = x.reshape(-1, group) if group else x.reshape(1, -1)
        out = groups * np.reciprocal(np.sqrt(np.mean(groups.astype("float64") ** 2, axis=-1, keepdims=True) + 1e-6)).astype("float32")
        weight = self.t(w).reshape(-1)
        weights = weight.reshape(groups.shape) if weight.size == groups.size else np.broadcast_to(weight, groups.shape)
        if offset: out *= (1.0 + weights).astype("float32")
        else: out *= weights
        return out.reshape(x.shape)
    def hc(self, p, h, inject=True):
        np = self.np
        hn = self.norm(h, f"{p}.hc_norm.weight", _HIDDEN)
        low = self.linear(f"{p}.input_mix_weight_down.weight", hn) / 4
        low = low / (1 + np.exp(-low))
        mix = 1 / (1 + np.exp(-self.linear(f"{p}.input_mix_weight_up.weight", low)))
        x = np.mean((mix * hn).reshape(_HC_STREAMS, _HIDDEN), axis=0)
        if not inject: return x, None
        g = self.linear(f"{p}.block_inject_weight.weight", hn)
        return x, 2 / (1 + np.exp(-g / 4))
    def ple_indices(self, new_id):
        p = _P + "layers.1.ple.ple_embedding."
        mult = self.t(p + "layer_multipliers")
        offsets = self.t(p + "ngram_heads_offsets")
        sizes = self.t(p + "ngram_heads_vocab_sizes")
        hist = self.history + [new_id]
        pos = len(hist) - 1
        segment_start = 0
        for idx in range(pos - 1, -1, -1):
            if hist[idx] == _PLE_EOS:
                segment_start = idx + 1
                break
        result = []
        per_ngram = len(sizes) // (len(mult) - 1)
        for ngram in range(2, len(mult) + 1):
            mixed = 0
            for shift in range(ngram):
                if shift == 0:
                    tok = hist[pos]
                else:
                    i = pos - shift
                    tok = hist[i] if (i >= segment_start and hist[i] != _PLE_EOS) else _PLE_EOS
                v = (int(tok) * int(mult[shift])) & ((1 << 64) - 1)
                v = v - (1 << 64) if v >= (1 << 63) else v
                mixed = (mixed ^ v) & ((1 << 64) - 1)
            if mixed >= (1 << 63):
                mixed -= (1 << 64)
            base_head = (ngram - 2) * per_ngram
            for head in range(per_ngram):
                h = base_head + head
                # Python `%` with positive divisor `sizes[h]` is Euclidean (`rem_euclid`).
                result.append((mixed % int(sizes[h])) + int(offsets[h]))
        return result
    def run(self, ids):
        np = self.np
        prompt_logits, generated, following = [], [], []
        for pos, current in enumerate(ids + [None] * 16):
            if current is None:
                current = int(np.argmax(last_logits))
                generated.append(current)
            if current == _PLE_EOS: pass
            base = _P + "layers."
            h = np.tile(self.t(_P + "embed_tokens.weight")[current], 4).astype("float32")
            for layer in range(4):
                p = base + str(layer)
                if layer == 1:
                    pp = p + ".ple"
                    stem = pp + ".ple_embedding."
                    scale = float(self.t(stem + "ngram_embedding.weight_scale")[0])
                    emb = np.concatenate([self.t(stem + f"ngram_embedding.shard_{i // _SHARD_ROWS}.weight")[i % _SHARD_ROWS].astype("float32") * scale for i in self.ple_indices(current)])
                    k = self.norm(self.linear(pp + ".key_proj.weight", emb), pp + ".norm_key.weight", _HIDDEN)
                    q = self.norm(h, pp + ".norm_query.weight", _HIDDEN)
                    v = self.linear(pp + ".value_proj.weight", emb)
                    gv = []
                    for s in range(4):
                        gs = np.dot(k[s*_HIDDEN:(s+1)*_HIDDEN], q[s*_HIDDEN:(s+1)*_HIDDEN]) / np.sqrt(_HIDDEN)
                        gs = np.sign(gs) * np.sqrt(max(abs(gs), 1e-6))
                        gv.extend((1 / (1 + np.exp(-gs)) * v).tolist())
                    gv = self.bf(np.asarray(gv, dtype="float32"))
                    gn = self.norm(gv, pp + ".norm_conv.weight", _HIDDEN)
                    taps = self.t(pp + ".conv1d.weight").reshape(_HC_S, 4)
                    # Evaluate all 4 dilated taps {x_{t-9}, x_{t-6}, x_{t-3}, x_t} matching Conv1d [C, 1, 4].
                    points = np.concatenate([self.ple_conv, gn[:, None]], axis=1)
                    conv = np.array(
                        [sum(taps[i, tap] * points[i, 3 * tap] for tap in range(4)) for i in range(_HC_S)],
                        dtype="float32",
                    )
                    self.ple_conv = points[:, 1:].copy()
                    conv = conv / (1 + np.exp(-conv))
                    ple_out = self.bf(gv + conv)
                    h = self.bf(h + ple_out)
                    if pos == 0: self.ple_hidden = h.copy(); self.ple_values = (gv, gn, conv)
                p_attn = p + ".attn_hyper_connection"
                x, inj = self.hc(p_attn, h)
                if layer == 3:
                    p_q = p + ".self_attn"
                    qkv = self.t(p_q + ".q_proj.weight")
                    k_w = self.t(p_q + ".k_proj.weight")
                    v_w = self.t(p_q + ".v_proj.weight")
                    idx_w = self.t(p_q + ".indexer.index_qk_proj.weight")
                    proj = np.concatenate([qkv, k_w, v_w, idx_w], axis=0) @ x
                    q, gate = [], []
                    for head in range(_Q_HEADS):
                        pair = proj[head*2*_Q_HD:(head+1)*2*_Q_HD]
                        q.extend(self.norm(pair[:_Q_HD], p_q + ".q_norm.weight"))
                        gate.extend(pair[_Q_HD:])
                    kv = _KV_HEADS * _Q_HD
                    k = self.norm(proj[2*_Q_HEADS*_Q_HD:2*_Q_HEADS*_Q_HD+kv], p_q + ".k_norm.weight", _Q_HD)
                    v = proj[2*_Q_HEADS*_Q_HD+kv:2*_Q_HEADS*_Q_HD+2*kv]
                    cos, sin = rope_cos_sin(pos, _ROTARY_DIM)
                    q = apply_rope(np.asarray(q).reshape(_Q_HEADS, _Q_HD), cos, sin).reshape(-1)
                    k = apply_rope(np.asarray(k).reshape(_KV_HEADS, _Q_HD), cos, sin).reshape(-1)
                    self.qsa_cache["k"].append(self.bf(k))
                    self.qsa_cache["v"].append(self.bf(np.asarray(v)))
                    ib = 2*_Q_HEADS*_Q_HD + 2*kv
                    iq = self.norm(proj[ib:ib+_IDX_Q*_IDX_HD], p_q + ".indexer.q_layernorm.weight", _IDX_HD)
                    iq = apply_rope(iq.reshape(_IDX_Q, _IDX_HD), cos, sin).reshape(-1)
                    ik = proj[ib+_IDX_Q*_IDX_HD:]
                    self.qsa_cache["tail"].append([pos, ik.copy(), cos, sin])
                    if len(self.qsa_cache["tail"]) == 4:
                        mean = self.bf(np.mean([a[1] for a in self.qsa_cache["tail"]], axis=0))
                        comp = self.norm(mean, p_q + ".indexer.k_layernorm.weight")
                        comp = apply_rope(comp.reshape(1,-1), np.asarray(self.qsa_cache["tail"][0][2]), np.asarray(self.qsa_cache["tail"][0][3])).reshape(-1)
                        self.qsa_cache["ik"].append(self.bf(comp))
                        self.qsa_cache["ip"].append(self.qsa_cache["tail"][0][0])
                        self.qsa_cache["tail"] = []
                    if len(self.qsa_cache["ik"]):
                        score = np.sum(np.maximum((iq.reshape(_IDX_Q,1,_IDX_HD) @ np.asarray(self.qsa_cache["ik"]).reshape(len(self.qsa_cache["ik"]),_IDX_HD).T).reshape(_IDX_Q,-1), 0), axis=0) / np.sqrt(_IDX_HD)
                        order = np.argsort(-score, kind="stable")
                        if pos + 1 <= 16: groups = range(len(self.qsa_cache["ik"]))
                        else: groups = order[:4]
                        positions = [i for g in groups for i in range(self.qsa_cache["ip"][g], self.qsa_cache["ip"][g] + 4)]
                    else: positions = []
                    positions += [a[0] for a in self.qsa_cache["tail"]]
                    positions = sorted(set(positions))
                    out = []
                    for head in range(_Q_HEADS):
                        kh, qh = head // 2, q[head*_Q_HD:(head+1)*_Q_HD]
                        kk, vv = np.asarray(self.qsa_cache["k"]), np.asarray(self.qsa_cache["v"])
                        sc = np.array([qh @ kk[j][kh*_Q_HD:(kh+1)*_Q_HD] / np.sqrt(_Q_HD) for j in positions])
                        weights = np.exp(sc - sc.max()); weights /= weights.sum()
                        value = self.bf(sum((w * vv[j][kh*_Q_HD:(kh+1)*_Q_HD] for j,w in zip(positions, weights)), np.zeros(_Q_HD, dtype="float32")))
                        out.extend(self.bf(value / (1 + np.exp(-np.asarray(gate[head*_Q_HD:(head+1)*_Q_HD])))))
                    y = self.t(p_q + ".o_proj.weight") @ np.asarray(out)
                else:
                    pg = p + ".linear_attn"
                    g = self.gdn[layer]
                    q0 = self.t(pg + ".in_proj_qkv.weight")
                    z0 = self.t(pg + ".in_proj_z.weight")
                    a0 = self.t(pg + ".in_proj_a.weight")
                    b0 = self.t(pg + ".in_proj_b.weight")
                    widths = q0.shape[0], z0.shape[0], a0.shape[0], b0.shape[0]
                    pq, z, a, b = np.split(np.concatenate([q0,z0,a0,b0]) @ x, np.cumsum(widths)[:-1])
                    history = np.concatenate([g["c"], self.bf(pq)[:, None]], axis=1)
                    g["c"] = history[:, 1:].copy()
                    taps = self.t(pg + ".conv1d.weight").reshape(pq.shape[0],4)
                    conv = np.sum(taps * history, axis=1); conv = self.bf(conv/(1+np.exp(-conv)))
                    qk, val, zc, ac, bc = _L_QK*_L_HD, _L_V*_L_HD, z, a, b
                    outs = []
                    for head in range(_L_V):
                        ih = head // (_L_V // _L_QK)
                        q = conv[ih*_L_HD:(ih+1)*_L_HD].astype("float32")
                        k = conv[(qk+ih*_L_HD):(qk+(ih+1)*_L_HD)].astype("float32")
                        q *= np.reciprocal(np.sqrt(np.sum(q*q)+1e-6)) / np.sqrt(_L_HD)
                        k *= np.reciprocal(np.sqrt(np.sum(k*k)+1e-6))
                        v = conv[2*qk+head*_L_HD:2*qk+(head+1)*_L_HD]
                        decay = np.exp(-np.exp(self.t(pg+".A_log")[head])*np.log1p(np.exp(ac[head]+self.t(pg+".dt_bias")[head])))
                        beta = 1/(1+np.exp(-bc[head]))
                        g["s"][head] *= decay
                        mem = k @ g["s"][head]
                        g["s"][head] += np.outer(k, (v-mem)*beta)
                        o = q @ g["s"][head]
                        oo = o * np.reciprocal(np.sqrt(np.mean(o.astype("float64") ** 2) + 1e-6)).astype("float32")
                        oo = oo * self.t(pg + ".norm.weight")
                        outs.extend(oo / (1 + np.exp(-zc[head * _L_HD : (head + 1) * _L_HD])))

                    if pos == 0 and layer == 0:
                        self.first_gdn_state = g["s"][0].copy()
                        self.first_gdn_output = outs.copy()
                    y = self.t(pg + ".out_proj.weight") @ np.asarray(outs)
                h = (h.reshape(_HC_STREAMS,_HIDDEN) + inj[:,None]*self.bf(y)[None,:]).reshape(-1)
                pm = p + ".mlp_hyper_connection"
                x, inj = self.hc(pm, h)
                logits = self.t(p + ".mlp.gate.weight") @ x
                pr = np.exp(logits - logits.max()); pr /= pr.sum()
                order = np.argsort(-pr, kind="stable")[:2]
                weights = pr[order]/pr[order].sum()
                out = np.zeros(_HIDDEN,dtype="float32")
                for e,w in zip(order,weights):
                    ep = p + f".mlp.experts.{e}."
                    gg = self.t(ep+"gate_proj.weight") @ x
                    up = self.t(ep+"up_proj.weight") @ x
                    mid = self.bf((gg/(1+np.exp(-gg)))*up)
                    out += w * (self.t(ep+"down_proj.weight") @ mid)
                sg = self.t(p+".mlp.shared_expert.gate_proj.weight") @ x
                su = self.t(p+".mlp.shared_expert.up_proj.weight") @ x
                sv = self.t(p+".mlp.shared_expert.down_proj.weight") @ self.bf(sg/(1+np.exp(-sg))*su)
                gate = 1/(1+np.exp(-float(np.dot(x,self.t(p+".mlp.shared_expert_gate.weight").reshape(-1)))))
                y = self.bf(out + gate*sv)
                h = (h.reshape(_HC_STREAMS,_HIDDEN)+inj[:,None]*y[None,:]).reshape(-1)
                if pos == 0:
                    setattr(self, f"layer{layer}_hidden", h.copy())
                if pos == 0 and layer == 0:
                    self.layer0_hidden = h.copy()
                    self.layer0_x = x.copy()
            stem = self.history[:] 
            if pos == 0:
                self.final_h = h.copy()
                self.final_x = self.hc(_P+"hyper_connection_mixer", h, False)[0]
            stem.append(current)
            self.history = stem[-2:]
            last_logits = self.t("lm_head.weight") @ self.hc(_P+"hyper_connection_mixer", h, False)[0]
            if pos < len(ids):
                prompt_logits.extend(last_logits.tolist())
            else:
                following.extend(last_logits.tolist())
        return {"prompt": ids, "prompt_logits": prompt_logits, "generated_tokens": generated, "decode_logits": following}


def rope_cos_sin(position: int, dim: int):
    import numpy as np
    inv = np.power(10000000.0, -np.arange(0, dim, 2, dtype="float64") / dim)
    theta = float(position) * inv
    return np.cos(theta).astype("float32"), np.sin(theta).astype("float32")


def apply_rope(x, cos, sin):
    import numpy as np
    x = np.array(x, dtype="float32", copy=True)
    half, dim = len(cos), len(cos) * 2
    first, second = x[:, :half].copy(), x[:, half:dim].copy()
    x[:, :half] = first * cos - second * sin
    x[:, half:dim] = first * sin + second * cos
    return x


def _e4m3_to_f32(byte: int) -> float:
    sign = -1.0 if byte & 0x80 else 1.0
    exponent, mantissa = (byte >> 3) & 15, byte & 7
    if exponent == 15 and mantissa == 7: return float("nan")
    if exponent == 0: return sign * mantissa * 2 ** -9
    return sign * (1.0 + mantissa / 8) * 2 ** (exponent - 7)


def _try_hf_qwen4_oracle(out_dir: Path, ids: list[int]) -> dict | None:
    """Use PyTorch + transformers `Qwen4MoeForCausalLM` when available locally."""
    try:
        import torch  # type: ignore
        from safetensors import safe_open  # type: ignore
        from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig  # type: ignore
    except ImportError:
        return None

    cfg_dict = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    tdict = {k: v for k, v in cfg_dict.items() if k not in ("architectures", "mtp")}
    rope = dict(tdict.get("rope_parameters") or {})
    rope["rope_type"] = "default"
    rope.setdefault("partial_rotary_factor", cfg_dict.get("partial_rotary_factor", 0.5))
    tdict["rope_parameters"] = rope
    tdict["ngram_vocab_size_base"] = 64
    tdict["make_ngram_vocab_size_divisible_by"] = 64

    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as f:
        raw = {k: f.get_tensor(k) for k in f.keys()}

    model = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**tdict))
    dtype = torch.bfloat16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sd: dict[str, "torch.Tensor"] = {}
    for k, v in raw.items():
        if k.startswith("mtp.") or ".experts." in k or ".ngram_embedding." in k:
            continue
        nk = k.replace("model.language_model.", "model.")
        sd[nk] = v.to(dtype) if v.is_floating_point() else v

    for lid in cfg_dict.get("ple_layer_ids", []):
        l0 = int(lid) - 1
        raw_ple = f"model.language_model.layers.{l0}.ple.ple_embedding.ngram_embedding"
        hf_ple = f"model.layers.{l0}.ple.ple_embedding.ngram_embedding"
        scale = raw[f"{raw_ple}.weight_scale"].float()
        parts = int(cfg_dict.get("split_ngram_parts", 4))
        shards = [raw[f"{raw_ple}.shard_{i}.weight"].float() * scale for i in range(parts)]
        ple_w = torch.cat(shards, dim=0).to(dtype)
        model.model.layers[l0].ple.ple_embedding.ngram_embedding = torch.nn.Embedding.from_pretrained(
            ple_w, freeze=True
        )
        sd[f"{hf_ple}.weight"] = ple_w

    num_experts = int(cfg_dict["num_experts"])
    for l_idx in range(int(cfg_dict["num_hidden_layers"])):
        gate_up_list, down_list = [], []
        for e_idx in range(num_experts):
            pfx = f"model.language_model.layers.{l_idx}.mlp.experts.{e_idx}"

            def _deq(proj: str) -> "torch.Tensor":
                w = raw[f"{pfx}.{proj}.weight"].float()
                s = raw[f"{pfx}.{proj}.weight_scale_inv"].float()
                return (w * s).to(dtype)

            gate_up_list.append(torch.cat([_deq("gate_proj"), _deq("up_proj")], dim=0))
            down_list.append(_deq("down_proj"))
        sd[f"model.layers.{l_idx}.mlp.experts.gate_up_proj"] = torch.stack(gate_up_list, dim=0)
        sd[f"model.layers.{l_idx}.mlp.experts.down_proj"] = torch.stack(down_list, dim=0)

    model.load_state_dict(sd, strict=True)
    inv_freq_f32 = model.model.rotary_emb.inv_freq.detach().clone().float()
    model = model.to(dtype=dtype, device=device)
    model.model.rotary_emb.inv_freq.data = inv_freq_f32.to(device)
    model.eval()
    print(f"[oracle] PyTorch HF Qwen4MoeForCausalLM (device={device}, dtype={dtype})")
    with torch.no_grad():
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=input_ids, use_cache=True)
        prompt_logits = out.logits[0].float().cpu().reshape(-1).tolist()
        past = out.past_key_values
        next_tok = int(torch.argmax(out.logits[0, -1]).item())
        generated: list[int] = []
        decode_logits: list[float] = []
        for _ in range(16):
            generated.append(next_tok)
            step = model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = step.past_key_values
            logits = step.logits[0, -1].float().cpu()
            decode_logits.extend(logits.tolist())
            next_tok = int(torch.argmax(logits).item())
    return {
        "prompt": ids,
        "prompt_logits": prompt_logits,
        "generated_tokens": generated,
        "decode_logits": decode_logits,
    }


def write_golden_oracle(out_dir: Path, ids: list[int], require_hf: bool = False) -> None:
    """Generate golden logits via HF `Qwen4MoeForCausalLM` if installed, else the exact §2.2 NumPy oracle."""
    result = _try_hf_qwen4_oracle(out_dir, ids)
    if result is None:
        if require_hf:
            raise RuntimeError(
                "--require-hf was passed but `transformers.models.qwen4_moe.Qwen4MoeForCausalLM` could not be imported/run"
            )
        print("[oracle] NumPy GoldenOracle")
        # Exact mathematical reference oracle per QWEN4_MIGRATION_PLAN.md §2.2
        # (used when PyTorch + transformers `Qwen4MoeForCausalLM` are not installed locally).
        result = GoldenOracle(out_dir / "model.safetensors").run(ids)
    (out_dir / "golden_logits.json").write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    (out_dir / "golden_tokens.json").write_text(json.dumps(result["generated_tokens"]) + "\n", encoding="utf-8")


def refresh_goldens(out_dir: Path, require_hf: bool = False) -> None:
    write_golden_oracle(out_dir, _PROMPT, require_hf=require_hf)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"fixture directory (default: {DEFAULT_OUT})")
    parser.add_argument(
        "--profile",
        choices=("tiny", "cuda"),
        default="tiny",
        help="fixture geometry profile (default: tiny; use cuda for SM120/SM90 shim dims)",
    )
    parser.add_argument(
        "--refresh-goldens",
        action="store_true",
        help="recompute offline golden expectations (requires NumPy or transformers)",
    )
    parser.add_argument(
        "--require-hf",
        action="store_true",
        help="fail instead of falling back to NumPy GoldenOracle when PyTorch HF Qwen4MoeForCausalLM is unavailable",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="deterministic weight PRNG seed (default: 42)",
    )
    parser.add_argument(
        "--compare-with",
        type=Path,
        metavar="DIR",
        help="compare the generated shard against another fixture directory and exit non-zero on drift",
    )
    parser.add_argument(
        "--ple-nf4",
        action="store_true",
        help="also emit Sprint 35.4 interleaved NF4 block-32 + channel-norm PLE sidecars into the fixture",
    )
    parser.add_argument(
        "--ple-codebook",
        choices=("nf4", "kmeans16"),
        default="nf4",
        help="codebook for --ple-nf4 (default: nf4)",
    )
    args = parser.parse_args(argv)
    global _SEED_SALT
    _SEED_SALT = 0 if args.seed == 42 else ((int(args.seed) * _GOLDEN_GAMMA) & _U64)
    _apply_profile(args.profile)

    count = write_fixture(args.out, require_hf=args.require_hf)
    if args.ple_nf4:
        import convert_ple_nf4

        cfg_path = args.out / "config.json"
        idx_path = args.out / "model.safetensors.index.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = dict(idx["weight_map"])
        convert_ple_nf4.convert_ple_nf4_into_staging(
            args.out,
            args.out,
            wmap,
            cfg,
            device="cpu",
            codebook_kind=args.ple_codebook,
            calib_rows=256,
        )
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        idx["weight_map"] = wmap
        idx_path.write_text(json.dumps(idx, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    size = (args.out / "model.safetensors").stat().st_size
    files = sorted(p.name for p in args.out.iterdir())
    print(f"wrote {count} tensors ({size} bytes) to {args.out}: {', '.join(files)}")

    status = 0
    if args.compare_with is not None:
        status = compare_with(args.out, args.compare_with)

    if args.refresh_goldens and not args.require_hf:
        refresh_goldens(args.out, require_hf=False)
    return status


if __name__ == "__main__":
    sys.exit(main())
