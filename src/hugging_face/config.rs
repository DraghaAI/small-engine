//! Qwen4 (`Qwen/Qwen4-35B-A3B-FP8`) HF config helpers.
//!
//! Modern checkpoints keep backbone hyperparameters in `text_config`; legacy
//! flat checkpoints are accepted when no `text_config` object is present.
//! Accepted
//! `architectures` are `Qwen4MoeForConditionalGeneration` /
//! `Qwen4MoeForCausalLM`; accepted `model_type` values are `qwen4_moe` /
//! `qwen4_moe_text` (text-only by default, no `vl_aligner` requirement).
//!
//! The end-to-end entry point `load_hf_model_config` is re-exported from
//! `hugging_face/model_config_loader.rs`. This module exposes the individual
//! normalization helpers so they can be tested and reused independently. They
//! operate on `serde_json::Value` objects and produce `AttrDict`, matching
//! the Python `AttrDict`-returning functions. Python `int` dict keys become
//! strings; `dtype` stays the validated string `"bfloat16"`.
//!
//! No GPU allocation happens here: all work is file parsing and validation.

use serde_json::{json, Map, Value};

use crate::attrdict::AttrDict;
use crate::model_executor::models::qwen4::config::{
    QuantizationConfig, Qwen4TextConfig, SUPPORTED_ARCHITECTURES as QWEN4_ARCHITECTURES,
};

pub use crate::hugging_face::model_config_loader::{
    load_hf_model_config, ModelConfigError, REQUIRED_MODEL_TYPE, SUPPORTED_ARCHITECTURES,
};

fn err<T>(msg: impl Into<String>) -> Result<T, String> {
    Err(msg.into())
}

fn get<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, String> {
    o.get(key).ok_or_else(|| format!("missing key {key:?}"))
}

fn as_obj<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    v.as_object()
        .ok_or_else(|| format!("{what} must be an object"))
}

fn req_str<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a str, String> {
    get(o, key)?
        .as_str()
        .ok_or_else(|| format!("{key} must be a string"))
}

fn req_i64(o: &Map<String, Value>, key: &str) -> Result<i64, String> {
    get(o, key)?
        .as_i64()
        .ok_or_else(|| format!("{key} must be an integer"))
}

fn req_usize(o: &Map<String, Value>, key: &str) -> Result<usize, String> {
    let n = req_i64(o, key)?;
    if n < 0 {
        return err(format!("{key} must be non-negative, got {n}"));
    }
    Ok(n as usize)
}

/// Numeric equality matching Python `1 == 1.0` for JSON numbers.
fn num_eq(v: &Value, expected: f64) -> bool {
    v.as_f64() == Some(expected)
}

fn positive(hf: &Map<String, Value>, key: &str) -> Result<usize, String> {
    let value = req_usize(hf, key)?;
    if value == 0 {
        return err(format!("{key} must be positive"));
    }
    Ok(value)
}

fn number(hf: &Map<String, Value>, key: &str) -> Result<f64, String> {
    get(hf, key)?
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("{key} must be a finite number"))
}

/// Parse the validated text backbone, from either modern `text_config` or a
/// legacy flat HF object. Unknown fields remain available in the AttrDict
/// produced by `load_hf_model_config`; this type contains only stable shapes.
pub fn parse_qwen4_text_config(hf: &Map<String, Value>) -> Result<Qwen4TextConfig, String> {
    assert_supported(hf)?;
    let rope = as_obj(get(hf, "rope_parameters")?, "rope_parameters")?;
    let mrope = get(rope, "mrope_section")?
        .as_array()
        .ok_or_else(|| "mrope_section must be an integer list".to_string())?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "mrope_section entries must be u32".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mrope_section: [u32; 3] = mrope
        .try_into()
        .map_err(|_| "mrope_section must contain three integers".to_string())?;
    let ple_layers = get(hf, "ple_layer_ids")?
        .as_array()
        .ok_or_else(|| "ple_layer_ids must be a list".to_string())?;
    if ple_layers.len() != 1 {
        return err("exactly one PLE layer is supported");
    }
    let ple_layer_id_0indexed = ple_layers[0]
        .as_u64()
        .and_then(|v| v.checked_sub(1))
        .map(|v| v as usize)
        .ok_or_else(|| "ple_layer_ids are one-based positive integers".to_string())?;
    let layer_types = get(hf, "layer_types")?
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let cfg = Qwen4TextConfig {
        hidden_size: positive(hf, "hidden_size")?,
        num_hidden_layers: positive(hf, "num_hidden_layers")?,
        vocab_size: positive(hf, "vocab_size")?,
        num_attention_heads: positive(hf, "num_attention_heads")?,
        num_key_value_heads: positive(hf, "num_key_value_heads")?,
        head_dim: positive(hf, "head_dim")?,
        partial_rotary_factor: number(hf, "partial_rotary_factor")?,
        rope_theta: number(rope, "rope_theta")?,
        mrope_section,
        mrope_interleaved: get(rope, "mrope_interleaved")?
            .as_bool()
            .ok_or_else(|| "mrope_interleaved must be a bool".to_string())?,
        layer_types,
        linear_num_key_heads: positive(hf, "linear_num_key_heads")?,
        linear_num_value_heads: positive(hf, "linear_num_value_heads")?,
        linear_key_head_dim: positive(hf, "linear_key_head_dim")?,
        linear_value_head_dim: positive(hf, "linear_value_head_dim")?,
        linear_conv_kernel_dim: positive(hf, "linear_conv_kernel_dim")?,
        indexer_n_heads: positive(hf, "indexer_n_heads")?,
        indexer_kv_heads: positive(hf, "indexer_kv_heads")?,
        indexer_head_dim: positive(hf, "indexer_head_dim")?,
        indexer_budget: positive(hf, "indexer_budget")?,
        indexer_compress_ratio: positive(hf, "indexer_compress_ratio")?,
        hc_count: positive(hf, "hc_count")?,
        hc_lowrank: positive(hf, "hc_lowrank")?,
        ple_layer_id_0indexed,
        ple_embed_dim: positive(hf, "ple_embed_dim")?,
        ple_conv_kernel_size: match hf.get("ple_conv_kernel_size") {
            Some(_) => positive(hf, "ple_conv_kernel_size")?,
            None => 4,
        },
        split_ngram_parts: positive(hf, "split_ngram_parts")?,
        ngram_size: positive(hf, "ngram_size")?,
        ngram_vocab_size_base: match hf.get("ngram_vocab_size_base") {
            Some(_) => positive(hf, "ngram_vocab_size_base")?,
            None => 10_000_000,
        },
        heads_per_ngram: positive(hf, "heads_per_ngram")?,
        mamba_ssm_dtype: hf
            .get("mamba_ssm_dtype")
            .and_then(Value::as_str)
            .unwrap_or("float32")
            .to_string(),
        output_gate_type: req_str(hf, "output_gate_type")?.to_string(),
        rms_norm_eps: number(hf, "rms_norm_eps")?,
        num_experts: positive(hf, "num_experts")?,
        num_experts_per_tok: positive(hf, "num_experts_per_tok")?,
        moe_intermediate_size: positive(hf, "moe_intermediate_size")?,
        shared_expert_intermediate_size: positive(hf, "shared_expert_intermediate_size")?,
        norm_topk_prob: hf
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    };
    cfg.validate()?;
    if hf
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return err("Qwen4 loading requires untied word embeddings");
    }
    if hf
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|a| {
            a.len() == 1
                && a[0]
                    .as_str()
                    .is_some_and(|v| !QWEN4_ARCHITECTURES.contains(&v))
        })
    {
        return err("unsupported Qwen4 architecture");
    }
    Ok(cfg)
}

/// Return the typed configuration from a normalized runtime `gpt` AttrDict.
pub fn qwen4_text_config_from_runtime(gpt: &AttrDict) -> Result<Qwen4TextConfig, String> {
    parse_qwen4_text_config(gpt.as_map())
}

pub fn parse_quantization_config(hf: &Map<String, Value>) -> Result<QuantizationConfig, String> {
    let quantization = as_obj(get(hf, "quantization_config")?, "quantization_config")?;
    if req_str(quantization, "quant_method")? != "fp8" {
        return err("only FP8 quantization is supported");
    }
    let block_size = get(quantization, "weight_block_size")?
        .as_array()
        .ok_or_else(|| "weight_block_size must be [128, 128]".to_string())?;
    if block_size.len() != 2 || !num_eq(&block_size[0], 128.0) || !num_eq(&block_size[1], 128.0) {
        return err("weight_block_size must be [128, 128]");
    }
    Ok(QuantizationConfig::default())
}

// ---------------------------------------------------------------------------
// assert_supported (Qwen4)
// ---------------------------------------------------------------------------

/// The runtime requires SwiGLU, bias-free attention with zero dropout, valid
/// GQA geometry, BF16 parameters, and explicit supported layer types. Geometry
/// is deliberately configuration-driven so reduced golden fixtures work.
pub fn assert_supported(hf: &Map<String, Value>) -> Result<(), String> {
    if req_str(hf, "hidden_act")? != "silu" {
        return err(format!(
            "Unsupported HF hidden_act: {:?}; expected \"silu\"",
            hf.get("hidden_act")
        ));
    }
    let attention_bias = get(hf, "attention_bias")?;
    if attention_bias.as_bool() != Some(false) {
        return err(format!(
            "Unsupported HF attention_bias: {attention_bias:?}; expected false"
        ));
    }
    let attention_dropout = get(hf, "attention_dropout")?;
    if !num_eq(attention_dropout, 0.0) {
        return err(format!(
            "Unsupported HF attention_dropout: {attention_dropout:?}; expected 0.0"
        ));
    }
    let num_q = req_usize(hf, "num_attention_heads")?;
    let num_kv = req_usize(hf, "num_key_value_heads")?;
    if num_kv == 0 || num_q == 0 || num_q % num_kv != 0 {
        return err("num_attention_heads must be divisible by nonzero num_key_value_heads");
    }
    let head_dim = get(hf, "head_dim")?;
    let hd_ok = head_dim
        .as_i64()
        .map(|hd| hd > 0 && hd % 8 == 0)
        .unwrap_or(false);
    if !hd_ok {
        return err(format!(
            "Unsupported HF head_dim: {head_dim:?}; expected a positive multiple of 8"
        ));
    }
    let dtype = get(hf, "dtype")?;
    if dtype.as_str() != Some("bfloat16") {
        return err(format!(
            "Unsupported HF dtype: {dtype:?}; expected \"bfloat16\""
        ));
    }
    let n_layer = req_usize(hf, "num_hidden_layers")?;
    let layer_types = get(hf, "layer_types")?
        .as_array()
        .ok_or_else(|| "layer_types must be a list".to_string())?;
    if layer_types.len() != n_layer {
        return err(format!(
            "Unsupported HF layer_types length {} != num_hidden_layers({n_layer})",
            layer_types.len()
        ));
    }
    for (i, entry) in layer_types.iter().enumerate() {
        let kind = entry
            .as_str()
            .ok_or_else(|| format!("layer_types[{i}] must be a string"))?;
        if kind != "linear_attention" && kind != "full_attention" {
            return err(format!(
                "Unsupported HF layer_types[{i}]: {kind:?}; expected \"linear_attention\" or \"full_attention\""
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Layer-kind specs / build_attn_module_list (Qwen4)
// ---------------------------------------------------------------------------

/// Full (QSA) layer spec: `{cfg: {layer_kind, rope_*, partial_rotary, gate, indexer_* ...}}`.
pub fn full_attention_spec(hf: &Map<String, Value>) -> Result<AttrDict, String> {
    let rope = as_obj(get(hf, "rope_parameters")?, "rope_parameters")?;
    let mut cfg = AttrDict::new();
    cfg.set("layer_kind", json!("full_attention"));
    cfg.set("rope_theta", get(rope, "rope_theta")?.clone());
    cfg.set("mrope_section", get(rope, "mrope_section")?.clone());
    cfg.set("mrope_interleaved", get(rope, "mrope_interleaved")?.clone());
    cfg.set(
        "partial_rotary_factor",
        get(hf, "partial_rotary_factor")?.clone(),
    );
    cfg.set("output_gate_type", get(hf, "output_gate_type")?.clone());
    for key in [
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    ] {
        cfg.set(key, get(hf, key)?.clone());
    }
    for (k, v) in hf {
        if k.starts_with("indexer_") && !cfg.contains_key(k) {
            cfg.set(k.clone(), v.clone());
        }
    }
    cfg.set(
        "num_attention_heads",
        get(hf, "num_attention_heads")?.clone(),
    );
    cfg.set(
        "num_key_value_heads",
        get(hf, "num_key_value_heads")?.clone(),
    );
    cfg.set("head_dim", get(hf, "head_dim")?.clone());
    let mut out = AttrDict::new();
    out.set("cfg", Value::Object(cfg.into_map()));
    Ok(out)
}

/// Linear (Gated DeltaNet) layer spec: `{cfg: {layer_kind, linear_* ...}}`.
/// `linear_*` A_log / dt_bias dims are carried without deep validation.
pub fn linear_attention_spec(hf: &Map<String, Value>) -> Result<AttrDict, String> {
    let mut cfg = AttrDict::new();
    cfg.set("layer_kind", json!("linear_attention"));
    for key in [
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    ] {
        cfg.set(key, get(hf, key)?.clone());
    }
    for (k, v) in hf {
        if k.starts_with("linear_") && !cfg.contains_key(k) {
            cfg.set(k.clone(), v.clone());
        }
    }
    let mut out = AttrDict::new();
    out.set("cfg", Value::Object(cfg.into_map()));
    Ok(out)
}

/// `n_layer` backbone specs + one `None` lm-head placeholder (kept because
/// `model_metadata_utils` consumes it).
pub fn build_attn_module_list(hf: &Map<String, Value>) -> Result<Vec<Value>, String> {
    let n_layer = req_usize(hf, "num_hidden_layers")?;
    let layer_types = get(hf, "layer_types")?
        .as_array()
        .ok_or_else(|| "layer_types must be a list".to_string())?;
    if layer_types.len() != n_layer {
        return err(format!(
            "layer_types length {} != num_hidden_layers({n_layer})",
            layer_types.len()
        ));
    }
    let mut specs = Vec::with_capacity(n_layer + 1);
    for (i, entry) in layer_types.iter().enumerate() {
        let kind = entry
            .as_str()
            .ok_or_else(|| format!("layer_types[{i}] must be a string"))?;
        match kind {
            "full_attention" => specs.push(Value::Object(full_attention_spec(hf)?.into_map())),
            "linear_attention" => specs.push(Value::Object(linear_attention_spec(hf)?.into_map())),
            other => {
                return err(format!(
                    "Unsupported HF layer_types[{i}]: {other:?}; expected \"linear_attention\" or \"full_attention\""
                ));
            }
        }
    }
    specs.push(Value::Null);
    Ok(specs)
}

// ---------------------------------------------------------------------------
// build_moe (Qwen4)
// ---------------------------------------------------------------------------

/// Qwen4 MoE hyper-parameters (`norm_topk_prob` defaults to true).
pub fn build_moe(hf: &Map<String, Value>) -> Result<AttrDict, String> {
    let mut out = AttrDict::new();
    out.set("num_experts", get(hf, "num_experts")?.clone());
    out.set(
        "num_experts_per_tok",
        get(hf, "num_experts_per_tok")?.clone(),
    );
    out.set(
        "moe_intermediate_size",
        get(hf, "moe_intermediate_size")?.clone(),
    );
    out.set(
        "shared_expert_intermediate_size",
        get(hf, "shared_expert_intermediate_size")?.clone(),
    );
    out.set(
        "norm_topk_prob",
        json!(hf
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true)),
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hf() -> Value {
        json!({
            "architectures": ["Qwen4MoeForCausalLM"],
            "model_type": "qwen4_moe",
            "dtype": "bfloat16",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128]
            },
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "vocab_size": 1000,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_type": "mrope",
                "rope_theta": 10000000.0,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": true
            },
            "output_gate_type": "sigmoid",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "attention_bias": false,
            "attention_dropout": 0.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8192,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "linear_a_log": [0.0],
            "linear_dt_bias": [0.0],
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "mamba_ssm_dtype": "float32",
            "split_ngram_parts": 128,
            "heads_per_ngram": 8,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 16,
            "norm_topk_prob": true
        })
    }

    #[test]
    fn assert_supported_qwen4() {
        let cfg = hf();
        assert!(assert_supported(cfg.as_object().unwrap()).is_ok());
        // numeric equality: 0 (int) == 0.0.
        let mut ok_int = hf();
        ok_int["attention_dropout"] = json!(0);
        assert!(assert_supported(ok_int.as_object().unwrap()).is_ok());
        // qwen4_moe_text alias is accepted at the loader level; helper only
        // checks backbone fields so both pass here.
        let mut bad = hf();
        bad["hidden_act"] = json!("gelu");
        assert!(assert_supported(bad.as_object().unwrap()).is_err());
        bad = hf();
        bad["num_key_value_heads"] = json!(1);
        assert!(assert_supported(bad.as_object().unwrap()).is_ok());
        bad = hf();
        bad["head_dim"] = json!(7);
        assert!(assert_supported(bad.as_object().unwrap()).is_err());
        bad = hf();
        bad["head_dim"] = json!(129);
        assert!(assert_supported(bad.as_object().unwrap()).is_err());
        bad = hf();
        bad["dtype"] = json!("float16");
        assert!(assert_supported(bad.as_object().unwrap()).is_err());
        bad = hf();
        bad["layer_types"] = json!([
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention"
        ]);
        assert!(assert_supported(bad.as_object().unwrap()).is_ok());
        bad = hf();
        bad["layer_types"] = json!(["linear_attention", "linear_attention", "linear_attention"]);
        assert!(assert_supported(bad.as_object().unwrap()).is_err());
    }

    #[test]
    fn layer_specs_and_attn_module_list() {
        let cfg = hf();
        let obj = cfg.as_object().unwrap();
        let lin = linear_attention_spec(obj).unwrap();
        let lin_cfg = lin.get_object("cfg").unwrap();
        assert_eq!(
            lin_cfg.get("layer_kind").and_then(Value::as_str),
            Some("linear_attention")
        );
        assert_eq!(
            lin_cfg
                .get("linear_conv_kernel_dim")
                .and_then(Value::as_i64),
            Some(4)
        );
        // A_log / dt_bias carried without validation.
        assert!(lin_cfg.contains_key("linear_a_log"));
        assert!(lin_cfg.contains_key("linear_dt_bias"));
        let full = full_attention_spec(obj).unwrap();
        let full_cfg = full.get_object("cfg").unwrap();
        assert_eq!(
            full_cfg.get("layer_kind").and_then(Value::as_str),
            Some("full_attention")
        );
        assert_eq!(
            full_cfg.get("output_gate_type").and_then(Value::as_str),
            Some("sigmoid")
        );
        assert_eq!(
            full_cfg.get("indexer_n_heads").and_then(Value::as_i64),
            Some(4)
        );
        assert_eq!(
            full_cfg.get("mrope_interleaved").and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            full_cfg
                .get("partial_rotary_factor")
                .and_then(Value::as_f64),
            Some(0.25)
        );
        let specs = build_attn_module_list(obj).unwrap();
        assert_eq!(specs.len(), 5); // 4 layers + lm head
        assert!(specs[4].is_null());
        assert_eq!(
            specs[0]["cfg"]["layer_kind"].as_str(),
            Some("linear_attention")
        );
        assert_eq!(
            specs[3]["cfg"]["layer_kind"].as_str(),
            Some("full_attention")
        );
    }

    #[test]
    fn moe_qwen4_keys_and_default() {
        let cfg = hf();
        let obj = cfg.as_object().unwrap();
        let moe = build_moe(obj).unwrap();
        assert_eq!(moe.get_i64("num_experts"), Some(8));
        assert_eq!(moe.get_i64("num_experts_per_tok"), Some(2));
        assert_eq!(moe.get_i64("moe_intermediate_size"), Some(32));
        assert_eq!(moe.get_i64("shared_expert_intermediate_size"), Some(16));
        assert_eq!(moe.get_bool("norm_topk_prob"), Some(true));
        // Missing norm_topk_prob defaults to true.
        let mut no_norm = hf();
        no_norm.as_object_mut().unwrap().remove("norm_topk_prob");
        let moe_default = build_moe(no_norm.as_object().unwrap()).unwrap();
        assert_eq!(moe_default.get_bool("norm_topk_prob"), Some(true));
    }

    #[test]
    fn typed_config_tracks_fixture_geometry() {
        let mut tiny = hf();
        tiny["num_hidden_layers"] = json!(2);
        tiny["layer_types"] = json!(["full_attention", "linear_attention"]);
        tiny["num_attention_heads"] = json!(4);
        tiny["num_key_value_heads"] = json!(2);
        tiny["head_dim"] = json!(64);
        tiny["rope_parameters"]["mrope_section"] = json!([4, 2, 2]);
        tiny["linear_num_key_heads"] = json!(4);
        tiny["linear_num_value_heads"] = json!(8);
        tiny["linear_key_head_dim"] = json!(32);
        tiny["linear_value_head_dim"] = json!(32);
        tiny["indexer_n_heads"] = json!(2);
        tiny["indexer_head_dim"] = json!(32);
        tiny["indexer_budget"] = json!(16);
        tiny["heads_per_ngram"] = json!(4);
        tiny["ple_embed_dim"] = json!(32);
        tiny["split_ngram_parts"] = json!(4);
        let c = parse_qwen4_text_config(tiny.as_object().unwrap()).unwrap();
        assert!(c.is_full_attention_layer(0));
        assert!(c.is_linear_attention_layer(1));
        assert_eq!(c.num_full_attention_layers(), 1);
        assert_eq!(c.gdn_fused_input_shape().rows, 784);
        assert_eq!(c.qsa_fused_input_shape().rows, 864);
        assert_eq!(c.ple_embedding_width(), 4);
    }

    #[test]
    fn nested_text_config_and_legacy_metadata_coexist() {
        let mut outer = hf();
        let text = outer.as_object().unwrap();
        let mut nested = text.clone();
        nested.remove("architectures");
        nested.remove("model_type");
        nested.remove("dtype");
        nested.remove("quantization_config");
        outer["text_config"] = Value::Object(nested);
        let dir = std::env::temp_dir().join("dragha_engine_nested_text_config_test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&outer).unwrap(),
        )
        .unwrap();
        let cfg = load_hf_model_config(dir.join("config.json")).unwrap();
        assert_eq!(cfg.get_i64("hidden_size"), Some(64));
        assert!(cfg.contains_key("text_config"));
        assert!(cfg.get_object("gpt").unwrap()["moe"]["n_routed_experts"].is_number());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn end_to_end_loader_is_reexported() {
        let dir = std::env::temp_dir().join("dragha_engine_hf_config_test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&hf()).unwrap(),
        )
        .unwrap();
        let cfg = load_hf_model_config(dir.join("config.json")).unwrap();
        assert_eq!(cfg.get_str("architecture").unwrap(), "Qwen4MoeForCausalLM");
        assert!(cfg.contains_key("gpt"));
        let gpt = cfg.get_object("gpt").unwrap();
        assert_eq!(
            gpt.get("attn_module_list")
                .and_then(Value::as_array)
                .map(|a| a.len()),
            Some(5)
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
