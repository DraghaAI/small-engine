#!/usr/bin/env python3
"""Offline ModelOpt Speculative Decoding Helper for Qwen4-35B-A3B (C1, C2, C5).

Supports three ModelOpt speculative workflows that map 1:1 onto `dragha_engine`:
  1. `mtp_boost` (C2): Generates the offline 5-step TTT + `lk_lambda` (`eta=3.0`)
     Native MTP Boosting recipe (`modelopt/torch/speculative/mtp/adapter.py` &
     `DeepSeek-V4-Pro/speculative_decoding/mtp_boost.yaml`) for Qwen4-35B-A3B's
     bundled `mtp.layers.0.*` QSA+MoE+HC head. Boosted weights export back into
     the exact native `mtp.layers.0.*` safetensors layout consumed by `mtp.rs`
     with zero runtime code changes.
  2. `dflash2_lilicorr` (C5): Generates the ModelOpt `HFLiLiCorrModel`
     (`arXiv:2608.20530`, `projector_type="lilicorr"`, `w_ce=0.125`,
     `w_margin=0.125`, `w_pen=0.25`) training/export config for Qwen4 DFlash 2
     (5 layers, `DFlashGroupedConv` `taps=2`/`group_size=16`, `CandidateSelector`
     `rank=256`/`top_k=16`), matching `dragha_engine`'s `dflash2.rs` / `qwen_dflash2.cu`.
  3. `quantize_dflash2_fp8` (C1): Calibration-free FP8 drafter PTQ recipe
     (`examples/speculative_decoding/scripts/quantize_drafter.py`, `+0.1%` AL vs
     BF16) that quantizes the 5 draft transformer layers (`q/k/v/o_proj`,
     `gate/up/down_proj`) while explicitly keeping `attention_conv`, `mlp_conv`,
     `candidate_selector`, `embed_tokens`, and `lm_head` in BF16.

Examples:
    python3 scripts/export_modelopt_mtp_boost.py --self-test
    python3 scripts/export_modelopt_mtp_boost.py --mode mtp_boost --dry-run
    python3 scripts/export_modelopt_mtp_boost.py --mode dflash2_lilicorr --dry-run
    python3 scripts/export_modelopt_mtp_boost.py --mode quantize_dflash2_fp8 --dry-run
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path
from typing import Any, Sequence

MODE_CHOICES = ("mtp_boost", "dflash2_lilicorr", "quantize_dflash2_fp8")

# Exact Qwen4-35B-A3B native MTP structural parameters (matching src/model_executor/models/qwen4/mtp.rs).
QWEN4_MTP_SPEC: dict[str, Any] = {
    "adapter_name": "qwen4_exp_mtp",
    "mtp_layer_prefix": "mtp.layers.0",
    "pre_fc_norm_embedding": "mtp.pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden": "mtp.pre_fc_norm_hidden.weight",
    "fc_weight": "mtp.fc.weight",
    "state_shape": [4, 2048],  # 4-stream Hyper-Connection state (flattened 8192)
    "hidden_size": 2048,
    "vocab_size": 248_320,
    "rope_theta": 10_000_000.0,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
}

# Exact DFlash 2 structural parameters (matching src/model_executor/models/qwen4/dflash2.rs).
QWEN4_DFLASH2_ARCH: dict[str, Any] = {
    "projector_type": "lilicorr",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 248_320,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10_000_000.0,
    "block_size": 8,
    "sliding_window": 2048,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "mask_token_id": 248_077,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "is_causal": False,
}

# DFlash 2 FP8 calibration-free drafter exclusions (matching ModelOpt quantize_drafter.py + DFlash2).
DFLASH2_FP8_EXCLUDE_PATTERNS: tuple[str, ...] = (
    "*attention_conv*",
    "*mlp_conv*",
    "*candidate_selector*",
    "*predecessor_codebook*",
    "*successor_codebook*",
    "*hidden_projection*",
    "*markov_head*",
    "*confidence_head*",
    "*input_adapter*",
    "*output_adapter*",
    "*embed_tokens*",
    "*lm_head*",
    "*norm*",
)


def build_mtp_boost_recipe(
    model_path: str | None,
    offline_data_path: str | None,
    output_dir: str | None,
    *,
    ttt_steps: int = 5,
    lk_eta: float = 3.0,
    num_epochs: int = 3,
    learning_rate: float = 1.0e-4,
) -> dict[str, Any]:
    """Build ModelOpt `ModelOptMTPRecipe` config for boosting Qwen4's bundled `mtp.layers.0.*`."""
    if not (1 <= ttt_steps <= 8):
        raise ValueError(f"ttt_steps must be in 1..=8, got {ttt_steps}")
    return {
        "schema": "modelopt.recipe.config.ModelOptMTPRecipe",
        "metadata": {
            "description": (
                "Qwen4-35B-A3B native MTP boosting (5-step TTT + lk_lambda + HC hidden-state mixing) "
                "targeting bundled mtp.layers.0.* weights."
            ),
            "qwen4_mtp_spec": QWEN4_MTP_SPEC,
        },
        "model": {"model_name_or_path": model_path or "<QWEN4_CHECKPOINT_DIR>"},
        "data": {
            "offline_data_path": offline_data_path or "<OFFLINE_HIDDEN_STATES_DIR>",
            "offline_feature_key_mapping": {
                "target_mtp_hidden_states": "draft_hidden_states",
                "target_lm_head_hidden_states": "base_model_hidden_states",
            },
        },
        "training": {
            "output_dir": output_dir or "<MTP_BOOST_OUTPUT_DIR>",
            "num_train_epochs": num_epochs,
            "per_device_train_batch_size": 1,
            "learning_rate": learning_rate,
            "warmup_steps": 5,
            "training_seq_len": 8192,
            "answer_only_loss": True,
            "bf16": True,
            "optim": "adamw_torch",
            "lr_scheduler_type": "linear",
        },
        "mtp": {
            "mtp_adapter": QWEN4_MTP_SPEC["adapter_name"],
            "mtp_loss_type": "lk_lambda",
            "mtp_lk_eta": lk_eta,
            "mtp_ttt_steps": ttt_steps,
            "mtp_mix_hidden_states": True,
            "mtp_mix_hidden_states_mode": "uniform_layer_sample",
            "mtp_loss_decay_factor": 1.0,
        },
    }


def build_dflash2_lilicorr_recipe(
    model_path: str | None,
    output_dir: str | None,
    *,
    variant: str = "margin",
) -> dict[str, Any]:
    """Build ModelOpt `HFLiLiCorrModel` + DFlash2 training recipe (`arXiv:2608.20530`)."""
    if variant == "margin":
        w_ce, w_margin, w_pen = 0.125, 0.125, 0.25
    elif variant == "base":
        w_ce, w_margin, w_pen = 0.25, 0.0, 0.25
    else:
        raise ValueError(f"variant must be 'margin' or 'base', got {variant!r}")

    return {
        "schema": "modelopt.torch.speculative.config.DFlashConfig",
        "model": {"model_name_or_path": model_path or "<QWEN4_CHECKPOINT_DIR>"},
        "output_dir": output_dir or "<DFLASH2_LILICORR_OUTPUT_DIR>",
        "dflash": {
            "dflash_block_size": QWEN4_DFLASH2_ARCH["block_size"],
            "dflash_num_anchors": 512,
            "dflash_loss_objective": "dpace",
            "dflash_dpace_alpha": 0.5,
            "dflash_self_logit_distillation": True,
            "dflash_mask_token_id": QWEN4_DFLASH2_ARCH["mask_token_id"],
            "dflash_lilicorr_w_ce": w_ce,
            "dflash_lilicorr_w_margin": w_margin,
            "dflash_lilicorr_w_pen": w_pen,
            "dflash_architecture_config": QWEN4_DFLASH2_ARCH,
        },
    }


def build_dflash2_fp8_quant_recipe(
    drafter_path: str | None,
    output_dir: str | None,
) -> dict[str, Any]:
    """Build calibration-free FP8 PTQ recipe for DFlash 2 (matching `quantize_drafter.py`)."""
    return {
        "schema": "modelopt.drafter_ptq_fp8_v1",
        "drafter_path": drafter_path or "<DFLASH2_CHECKPOINT_DIR>",
        "export_path": output_dir or "<DFLASH2_FP8_OUTPUT_DIR>",
        "qformat": "fp8",
        "static_input_scale": 1.0,
        "static_act_amax": 448.0,
        "exclude_patterns": list(DFLASH2_FP8_EXCLUDE_PATTERNS),
        "expected_al_delta_pct": "+0.1% (ModelOpt Qwen3-8B DSpark benchmark; lossless via target verify)",
    }


def is_dflash2_tensor_quantized_fp8(tensor_name: str) -> bool:
    """Return True iff a DFlash 2 2-D linear weight should be quantized to FP8."""
    if not tensor_name.endswith(".weight"):
        return False
    return not any(fnmatch.fnmatch(tensor_name, pat) for pat in DFLASH2_FP8_EXCLUDE_PATTERNS)


def run_self_test() -> int:
    """Validate all three speculative recipes without GPU/torch dependencies."""
    mtp = build_mtp_boost_recipe(None, None, None, ttt_steps=5, lk_eta=3.0)
    assert mtp["mtp"]["mtp_ttt_steps"] == 5
    assert mtp["mtp"]["mtp_loss_type"] == "lk_lambda"
    assert mtp["metadata"]["qwen4_mtp_spec"]["state_shape"] == [4, 2048]

    lilicorr = build_dflash2_lilicorr_recipe(None, None, variant="margin")
    arch = lilicorr["dflash"]["dflash_architecture_config"]
    assert arch["block_size"] == 8 and arch["conv_kernel_size"] == 2
    assert arch["selector_rank"] == 256 and arch["selector_top_k"] == 16
    assert lilicorr["dflash"]["dflash_lilicorr_w_ce"] == 0.125
    assert lilicorr["dflash"]["dflash_lilicorr_w_margin"] == 0.125

    fp8_cfg = build_dflash2_fp8_quant_recipe(None, None)
    assert fp8_cfg["static_input_scale"] == 1.0
    checks = {
        "layers.0.self_attn.q_proj.weight": True,
        "layers.0.mlp.gate_proj.weight": True,
        "layers.0.mlp.down_proj.weight": True,
        "fc.weight": True,
        "layers.0.attention_conv.kernel_projection.weight": False,
        "layers.0.mlp_conv.base_kernel": False,
        "candidate_selector.hidden_projection.weight": False,
        "candidate_selector.predecessor_codebook": False,
        "lm_head.weight": False,
        "embed_tokens.weight": False,
        "norm.weight": False,
    }
    for name, expected in checks.items():
        got = is_dflash2_tensor_quantized_fp8(name)
        assert got == expected, f"DFlash2 FP8 skip check failed for {name}: got {got}, expected {expected}"

    print(
        "[export_modelopt_mtp_boost] self-test PASS: validated mtp_boost (TTT=5), "
        f"dflash2_lilicorr (block=8, rank=256), and quantize_dflash2_fp8 ({len(checks)} tensors)"
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ModelOpt MTP Boost / DFlash2 LiLiCorr / FP8 Drafter helper.")
    p.add_argument("--self-test", action="store_true", help="Run stdlib-only self-test and exit.")
    p.add_argument("--dry-run", action="store_true", help="Emit resolved recipe JSON and exit.")
    p.add_argument("--mode", choices=MODE_CHOICES, default="mtp_boost")
    p.add_argument("--model", type=str, default=None, help="Target Qwen4 checkpoint or DFlash2 drafter path.")
    p.add_argument("--offline-data", type=str, default=None, help="Offline hidden states directory (mtp_boost).")
    p.add_argument("--output", type=str, default=None, help="Output directory or recipe JSON path.")
    p.add_argument("--ttt-steps", type=int, default=5)
    p.add_argument("--lk-eta", type=float, default=3.0)
    p.add_argument("--lilicorr-variant", choices=("margin", "base"), default="margin")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.mode == "mtp_boost":
        recipe = build_mtp_boost_recipe(
            args.model, args.offline_data, args.output, ttt_steps=args.ttt_steps, lk_eta=args.lk_eta
        )
    elif args.mode == "dflash2_lilicorr":
        recipe = build_dflash2_lilicorr_recipe(
            args.model, args.output, variant=args.lilicorr_variant
        )
    else:
        recipe = build_dflash2_fp8_quant_recipe(args.model, args.output)

    rendered = json.dumps(recipe, indent=2) + "\n"
    if args.dry_run or args.output is None:
        print(rendered, end="")
        return 0

    out_path = Path(args.output)
    if out_path.suffix == ".json":
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"[export_modelopt_mtp_boost] wrote recipe -> {out_path}")
        return 0

    out_path.mkdir(parents=True, exist_ok=True)
    recipe_file = out_path / f"{args.mode}_recipe.json"
    recipe_file.write_text(rendered, encoding="utf-8")
    print(f"[export_modelopt_mtp_boost] wrote recipe -> {recipe_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
