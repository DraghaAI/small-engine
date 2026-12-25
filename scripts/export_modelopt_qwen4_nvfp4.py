#!/usr/bin/env python3
"""NVIDIA ModelOpt PTQ & Unified HF Export Helper for Qwen4-35B-A3B.

Generates and executes verified ModelOpt PTQ recipes tailored to Qwen4-35B-A3B's
hybrid architecture (30x Gated DeltaNet + 10x QSA w/ INT8 indexer + 256-expert
top-8 MoE + BF16 shared expert + rank-256 4-stream Hyper-Connections + 160M-row
PLE + bundled `mtp.layers.0.*` head) and exports unified HuggingFace checkpoints
(`hf_quant_config.json` + `config.json["quantization_config"]`) directly loadable
by `dragha_engine`'s ModelOpt B3 loader with zero load-time quantization overhead.

Key ModelOpt protections enforced automatically (matching NVIDIA's Qwen3.5/3.6/3.8
& Kimi-K3.1 production recipes and fixing the G4 `HC_SHARED_NVFP4` regression):
  - Always BF16: Hyper-Connection mixers (`*input_mix_weight*`, `*block_inject_weight*`,
    `*hc_norm*`), GDN scalar gates (`*linear_attn.in_proj_a*`, `*linear_attn.in_proj_b*`),
    `*linear_attn.conv1d*`, MoE routers (`*mlp.gate.*`), `*shared_expert_gate*`,
    PLE embeddings (`*ple*`), `*mtp.*`, embeddings, norms, and `lm_head` (unless
    `--quantize-lm-head` is explicitly requested).
  - Automatically applies `modelopt.torch.models.qwen4_exp.qsa_indexer.prepare_for_calibration`
    to bypass Transformers' slow Python QSA indexer loop during calibration.

Presets:
  - `nvfp4_experts_fp8_dense` (default): ModelOpt `Qwen3.8` / `Qwen3.5-MoE` recipe —
    MSE FP8-scale-sweep NVFP4 routed experts + FP8 W8A8 self_attn & linear_attn + BF16 rest.
  - `nvfp4_experts_only`: MSE FP8-scale-sweep NVFP4 routed experts only; all dense layers BF16.
  - `w4a4_nvfp4_headroom`: W4A4 NVFP4 routed experts using `NVFP4ActHeadroomCalibrator`
    (`anchor_percentile=1.0`, `upper_percentile=99.99`, `rho=16384.0`) + FP8 attention.
  - `nvfp4_4o6`: Four-Over-Six (`four_over_six=true`, `E4M3_MAX_46=256.0`) NVFP4 experts + FP8 dense.
  - `nvfp4_local_hessian`: Layerwise Local-Hessian FP8-scale-sweep (`dw^T H dw`) matching
    `nvidia/Qwen3.8-27B-NVFP4`.

Examples:
    python3 scripts/export_modelopt_qwen4_nvfp4.py --self-test
    python3 scripts/export_modelopt_qwen4_nvfp4.py --preset nvfp4_experts_fp8_dense --dry-run
    python3 scripts/export_modelopt_qwen4_nvfp4.py \
        --model /models/Qwen4-35B-A3B \
        --preset nvfp4_experts_fp8_dense \
        --output /models/Qwen4-35B-A3B-ModelOpt-NVFP4 \
        --calib-samples 512 --calib-seq-len 2048
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path
from typing import Any, Sequence

# Mandatory BF16 skip-list for Qwen4-35B-A3B (hybrid GDN + QSA + HC + PLE + MoE + MTP).
QWEN4_BF16_EXCLUDE_PATTERNS: tuple[str, ...] = (
    # Hyper-Connections (rank-256 4-stream residual gating — caused G4 +0.0278 NLL in RTN NVFP4)
    "*input_mix_weight_down*",
    "*input_mix_weight_up*",
    "*block_inject_weight*",
    "*hc_norm*",
    "*hyper_connection_mixer*",
    # Gated DeltaNet sensitive scalar gates & conv1d (ModelOpt default_disabled_quantizers.yaml)
    "*linear_attn.in_proj_a*",
    "*linear_attn.in_proj_b*",
    "*linear_attn.conv1d*",
    # MoE routers & shared expert gate
    "*mlp.gate.*",
    "*mlp.shared_expert_gate*",
    "*router*",
    # QSA sparse indexer (dragha_engine keeps INT8 runtime indexer keys; keep proj high-precision)
    "*indexer.index_qk_proj*",
    # PLE n-gram table & projections (handled separately by dragha_engine NF4 PLE pack)
    "*ple*",
    # Bundled native MTP head (quantized separately if ever desired)
    "*mtp*",
    # Embeddings & output head (unless --quantize-lm-head is passed)
    "*embed_tokens*",
    "*lm_head*",
)

PRESET_CHOICES = (
    "nvfp4_experts_fp8_dense",
    "nvfp4_experts_only",
    "w4a4_nvfp4_headroom",
    "nvfp4_4o6",
    "nvfp4_local_hessian",
)


def _nvfp4_block_cfg(*, static: bool, four_over_six: bool = False) -> dict[str, Any]:
    block_sizes: dict[Any, Any] = {
        -1: 16,
        "type": "static" if static else "dynamic",
        "scale_bits": (4, 3),
    }
    if four_over_six:
        block_sizes["four_over_six"] = True
    return {"num_bits": (2, 1), "block_sizes": block_sizes, "effective_bits": 4.5}


def _fp8_cfg() -> dict[str, Any]:
    return {"num_bits": (4, 3), "axis": None}


def build_qwen4_modelopt_recipe(
    preset: str,
    *,
    quantize_shared_expert: bool = False,
    quantize_lm_head: bool = False,
    kv_cache_algo: str = "none",
) -> dict[str, Any]:
    """Return a ModelOpt `mtq.quantize` config dict for Qwen4-35B-A3B."""
    if preset not in PRESET_CHOICES:
        raise ValueError(f"unknown preset {preset!r}; expected one of {PRESET_CHOICES}")
    if kv_cache_algo not in ("none", "fp8", "fp8_cast"):
        raise ValueError(f"unsupported kv_cache_algo {kv_cache_algo!r}")

    four_over_six = preset == "nvfp4_4o6"
    use_static_weights = preset in (
        "nvfp4_experts_fp8_dense",
        "nvfp4_experts_only",
        "nvfp4_4o6",
        "nvfp4_local_hessian",
        "w4a4_nvfp4_headroom",
    )
    quant_dense_fp8 = preset in (
        "nvfp4_experts_fp8_dense",
        "w4a4_nvfp4_headroom",
        "nvfp4_4o6",
        "nvfp4_local_hessian",
    )

    quant_cfg: list[dict[str, Any]] = [{"quantizer_name": "*", "enable": False}]

    # 1. Routed MoE experts -> NVFP4
    quant_cfg.append(
        {
            "quantizer_name": "*mlp.experts.*weight_quantizer",
            "cfg": _nvfp4_block_cfg(static=use_static_weights, four_over_six=four_over_six),
        }
    )
    quant_cfg.append(
        {
            "quantizer_name": "*mlp.experts.*input_quantizer",
            "cfg": _nvfp4_block_cfg(static=False, four_over_six=False),
        }
    )

    # 2. Optional shared expert -> NVFP4 (opt-in; kept FP8/BF16 by default)
    if quantize_shared_expert:
        quant_cfg.append(
            {
                "quantizer_name": "*mlp.shared_expert.*weight_quantizer",
                "cfg": _nvfp4_block_cfg(static=use_static_weights, four_over_six=four_over_six),
            }
        )
        quant_cfg.append(
            {
                "quantizer_name": "*mlp.shared_expert.*input_quantizer",
                "cfg": _nvfp4_block_cfg(static=False, four_over_six=False),
            }
        )
    elif quant_dense_fp8:
        quant_cfg.append(
            {"quantizer_name": "*mlp.shared_expert.*weight_quantizer", "cfg": _fp8_cfg()}
        )
        quant_cfg.append(
            {"quantizer_name": "*mlp.shared_expert.*input_quantizer", "cfg": _fp8_cfg()}
        )

    # 3. Dense attention & GDN projections -> FP8 W8A8 (matching NVIDIA Qwen3.8 recipes)
    if quant_dense_fp8:
        for pattern in (
            "*self_attn.*_proj.weight_quantizer",
            "*self_attn.*_proj.input_quantizer",
            "*linear_attn.in_proj_qkv*weight_quantizer",
            "*linear_attn.in_proj_qkv*input_quantizer",
            "*linear_attn.in_proj_z*weight_quantizer",
            "*linear_attn.in_proj_z*input_quantizer",
            "*linear_attn.out_proj*weight_quantizer",
            "*linear_attn.out_proj*input_quantizer",
        ):
            quant_cfg.append({"quantizer_name": pattern, "cfg": _fp8_cfg()})

    # 4. Optional KV cache static calibration (dragha_engine defaults to runtime dynamic FP4/FP8 KV)
    if kv_cache_algo == "fp8":
        quant_cfg.append({"quantizer_name": "*[kv]_bmm_quantizer", "cfg": _fp8_cfg()})
    elif kv_cache_algo == "fp8_cast":
        quant_cfg.append(
            {
                "quantizer_name": "*[kv]_bmm_quantizer",
                "cfg": {**_fp8_cfg(), "use_constant_amax": True},
            }
        )

    # 5. Mandatory BF16 skip-list (applied LAST so later entries override broad rules)
    for pat in QWEN4_BF16_EXCLUDE_PATTERNS:
        if quantize_lm_head and pat == "*lm_head*":
            continue
        quant_cfg.append({"quantizer_name": pat, "enable": False})

    if quantize_lm_head:
        quant_cfg.append(
            {
                "quantizer_name": "*lm_head.weight_quantizer",
                "cfg": _nvfp4_block_cfg(static=use_static_weights, four_over_six=four_over_six),
            }
        )
        quant_cfg.append(
            {
                "quantizer_name": "*lm_head.input_quantizer",
                "cfg": _nvfp4_block_cfg(static=False, four_over_six=False),
            }
        )

    # Calibration algorithm selection
    if preset == "nvfp4_local_hessian":
        algorithm: dict[str, Any] = {
            "method": "local_hessian",
            "fp8_scale_sweep": True,
            "block_size": 16,
            "layerwise": {"enable": True, "get_qdq_activations_from_prev_layer": True},
        }
    elif preset == "w4a4_nvfp4_headroom":
        algorithm = {
            "method": "nvfp4_act_headroom",
            "anchor_percentile": 1.0,
            "upper_percentile": 99.99,
            "rho": 16384.0,
            "weight_scale_algorithm": {"method": "mse", "fp8_scale_sweep": True},
        }
    else:
        algorithm = {
            "method": "mse",
            "fp8_scale_sweep": True,
            "layerwise": {"enable": False},
        }

    return {"quant_cfg": quant_cfg, "algorithm": algorithm}


def resolve_effective_precision(recipe: dict[str, Any], quantizer_name: str) -> str:
    """Evaluate ModelOpt ordered `quant_cfg` rules against a single quantizer name."""
    enabled = False
    cfg: dict[str, Any] | None = None
    for entry in recipe["quant_cfg"]:
        if fnmatch.fnmatch(quantizer_name, entry["quantizer_name"]):
            if "cfg" in entry and entry["cfg"] is not None:
                cfg = entry["cfg"]
                enabled = entry.get("enable", True)
            elif "enable" in entry:
                enabled = bool(entry["enable"])
    if not enabled or cfg is None:
        return "BF16"
    nb = cfg.get("num_bits")
    if nb == (2, 1):
        bs = cfg.get("block_sizes", {})
        return "NVFP4_4O6" if bs.get("four_over_six") else "NVFP4"
    if nb == (4, 3):
        return "FP8"
    return str(nb)


def preview_hf_quant_config(preset: str, *, quantize_lm_head: bool = False) -> dict[str, Any]:
    """Emit the ModelOpt unified `hf_quant_config.json` schema consumed by dragha_engine B3."""
    is_mixed = preset != "nvfp4_experts_only"
    exclude = [p for p in QWEN4_BF16_EXCLUDE_PATTERNS if not (quantize_lm_head and p == "*lm_head*")]
    return {
        "producer": {"name": "modelopt", "version": "dragha_engine-recipe"},
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION" if is_mixed else "NVFP4",
            "quant_method": "modelopt",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": exclude,
        },
    }


def run_self_test() -> int:
    """Validate all presets against canonical Qwen4-35B-A3B module paths (no GPU/torch)."""
    sample_modules = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_quantizer": "NVFP4",
        "model.language_model.layers.0.mlp.gate.weight_quantizer": "BF16",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight_quantizer": "BF16",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight_quantizer": "FP8",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_quantizer": "FP8",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight_quantizer": "FP8",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight_quantizer": "BF16",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight_quantizer": "BF16",
        "model.language_model.layers.0.linear_attn.conv1d.weight_quantizer": "BF16",
        "model.language_model.layers.0.linear_attn.out_proj.weight_quantizer": "FP8",
        "model.language_model.layers.3.self_attn.q_proj.weight_quantizer": "FP8",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight_quantizer": "BF16",
        "model.language_model.layers.0.hc_attn.input_mix_weight_down.weight_quantizer": "BF16",
        "model.language_model.layers.0.hc_attn.input_mix_weight_up.weight_quantizer": "BF16",
        "model.language_model.layers.0.hc_attn.block_inject_weight.weight_quantizer": "BF16",
        "model.language_model.layers.1.ple.ple_embedding.weight_quantizer": "BF16",
        "mtp.layers.0.mlp.experts.0.gate_proj.weight_quantizer": "BF16",
        "lm_head.weight_quantizer": "BF16",
    }

    for preset in PRESET_CHOICES:
        recipe = build_qwen4_modelopt_recipe(preset)
        hf_cfg = preview_hf_quant_config(preset)
        assert hf_cfg["quant_method"] == "modelopt"
        for qname, expected_default in sample_modules.items():
            got = resolve_effective_precision(recipe, qname)
            if preset == "nvfp4_experts_only":
                expected = "NVFP4" if expected_default == "NVFP4" else "BF16"
            elif preset == "nvfp4_4o6" and expected_default == "NVFP4":
                expected = "NVFP4_4O6"
            else:
                expected = expected_default
            assert got == expected, f"preset={preset} {qname}: got {got}, expected {expected}"

    print(
        f"[export_modelopt_qwen4_nvfp4] self-test PASS: validated {len(PRESET_CHOICES)} presets "
        f"x {len(sample_modules)} Qwen4 module paths"
    )
    return 0


def run_export(args: argparse.Namespace) -> int:
    """Run live ModelOpt PTQ calibration and unified HF checkpoint export."""
    recipe = build_qwen4_modelopt_recipe(
        args.preset,
        quantize_shared_expert=args.quantize_shared_expert,
        quantize_lm_head=args.quantize_lm_head,
        kv_cache_algo=args.kv_cache_algo,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "preset": args.preset,
                    "recipe": recipe,
                    "hf_quant_config_preview": preview_hf_quant_config(
                        args.preset, quantize_lm_head=args.quantize_lm_head
                    ),
                },
                indent=2,
            )
        )
        return 0

    if not args.model or not args.output:
        raise SystemExit("--model and --output are required unless --dry-run or --self-test is set")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import modelopt.torch.quantization as mtq
        from modelopt.torch.export import export_hf_checkpoint
    except ImportError as exc:
        raise SystemExit(
            f"Live export requires torch, transformers, and nvidia-modelopt ({exc}). "
            "Use --dry-run to inspect the recipe without GPU dependencies."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Speed up QSA calibration via ModelOpt's native qwen4_exp indexer short-circuit if available.
    try:
        from modelopt.torch.models.qwen4_exp.qsa_indexer import prepare_for_calibration

        if prepare_for_calibration(model):
            print("[export_modelopt_qwen4_nvfp4] enabled ModelOpt qwen4_exp QSA fast calibration path")
    except Exception as exc:
        print(f"[export_modelopt_qwen4_nvfp4] qwen4_exp QSA helper unavailable ({exc}); continuing")

    calib_prompts = _load_calib_prompts(args.calib_jsonl, args.calib_samples)

    def forward_loop(m: Any) -> None:
        device = next(m.parameters()).device
        with torch.no_grad():
            for text in calib_prompts:
                batch = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.calib_seq_len,
                ).to(device)
                m(**batch)

    print(f"[export_modelopt_qwen4_nvfp4] calibrating with preset={args.preset} ({len(calib_prompts)} samples)...")
    model = mtq.quantize(model, recipe, forward_loop=forward_loop)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_hf_checkpoint(model, export_dir=str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[export_modelopt_qwen4_nvfp4] exported unified ModelOpt HF checkpoint -> {out_dir}")
    return 0


def _load_calib_prompts(path: Path | None, num_samples: int) -> list[str]:
    if path is not None and path.is_file():
        prompts: list[str] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    txt = obj.get("text") or obj.get("prompt") or ""
                    if txt:
                        prompts.append(str(txt))
                if len(prompts) >= num_samples:
                    break
        if prompts:
            return prompts
    # Deterministic fallback calibration prompts spanning code, math, tool-JSON, and prose.
    seeds = [
        "Write a Rust async TCP server with graceful shutdown and zero-copy buffer pooling.",
        "Explain the derivation of the Gated Delta Rule recurrence S_t = alpha_t S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T.",
        '{"tool":"search_code","arguments":{"path":"src/model_executor","pattern":"nvfp4"}}',
        "Solve the differential equation y'' + 4y' + 4y = e^{-2x} with initial conditions y(0)=1, y'(0)=0.",
    ]
    return [seeds[i % len(seeds)] for i in range(max(1, num_samples))]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ModelOpt NVFP4/FP8 PTQ & Unified HF Export for Qwen4-35B-A3B.")
    p.add_argument("--self-test", action="store_true", help="Validate recipes & skip-lists without GPU/torch.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved ModelOpt recipe JSON and exit.")
    p.add_argument("--model", type=str, default=None, help="Source HF checkpoint path or repo ID.")
    p.add_argument("--output", type=str, default=None, help="Output directory for unified ModelOpt HF export.")
    p.add_argument("--preset", choices=PRESET_CHOICES, default="nvfp4_experts_fp8_dense")
    p.add_argument("--quantize-shared-expert", action="store_true", help="Also quantize shared_expert to NVFP4.")
    p.add_argument("--quantize-lm-head", action="store_true", help="Also quantize lm_head to NVFP4.")
    p.add_argument("--kv-cache-algo", choices=("none", "fp8", "fp8_cast"), default="none")
    p.add_argument("--calib-jsonl", type=Path, default=None, help="Optional JSONL calibration dataset.")
    p.add_argument("--calib-samples", type=int, default=256)
    p.add_argument("--calib-seq-len", type=int, default=2048)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    return run_export(args)


if __name__ == "__main__":
    sys.exit(main())
