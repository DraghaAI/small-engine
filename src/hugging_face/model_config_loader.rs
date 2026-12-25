//! Qwen4 (`Qwen/Qwen4-35B-A3B-FP8`) HF config parsing.
//!
//! `load_model_config(model)` reads `<model>/config.json` and builds `model_cfg`
//! (an [`AttrDict`]).
//!
//! Modern Qwen4 `config.json` nests backbone fields in `text_config`; legacy
//! flat fixtures remain supported. `vision_config` is preserved metadata.
//! Supported
//! `architectures` are `Qwen4MoeForConditionalGeneration` /
//! `Qwen4MoeForCausalLM`; accepted `model_type` values are `qwen4_moe` /
//! `qwen4_moe_text`. The checkpoint is text-only by default: no `vl_aligner`
//! is required.
//!
//! `model_cfg` shape:
//! - `model_cfg.architecture`: HF `architectures[0]`.
//! - `model_cfg.gpt`: flat copy of the relevant HF top-level keys plus
//!   normalized text fields: `rope_parameters`, `linear_*` / `indexer_*` / `hc` / `ple` / `ngram` /
//!   `moe` keys, `quant_method` / `weight_block_size`, optional `mtp`, and
//!   `attn_module_list` (`n_layer` layer-kind specs + one `Null` lm-head
//!   placeholder consumed by `model_metadata_utils`).
//! - `model_cfg.dtype`: validated `"bfloat16"` string (`torch.dtype` has no
//!   Rust equivalent).
//!
//! Python `int` dict keys become string keys.

use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use serde_json::{json, Map, Value};

use crate::attrdict::AttrDict;

/// Error type; Python raises `ValueError`, `KeyError`, `AssertionError`, or
/// `json.JSONDecodeError`, and `FileNotFoundError` for a missing file.
#[derive(Debug)]
pub enum ModelConfigError {
    /// The config file could not be read.
    Io(std::io::Error),
    /// The config file is not valid JSON.
    Json(serde_json::Error),
    /// A validation failure or missing key (`ValueError` / `KeyError` /
    /// `AssertionError` in Python).
    Message(String),
}

impl std::fmt::Display for ModelConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelConfigError::Io(e) => write!(f, "failed to read config: {e}"),
            ModelConfigError::Json(e) => write!(f, "invalid JSON: {e}"),
            ModelConfigError::Message(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for ModelConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ModelConfigError::Io(e) => Some(e),
            ModelConfigError::Json(e) => Some(e),
            ModelConfigError::Message(_) => None,
        }
    }
}

impl From<std::io::Error> for ModelConfigError {
    fn from(e: std::io::Error) -> Self {
        ModelConfigError::Io(e)
    }
}

impl From<String> for ModelConfigError {
    fn from(message: String) -> Self {
        ModelConfigError::Message(message)
    }
}

impl From<serde_json::Error> for ModelConfigError {
    fn from(e: serde_json::Error) -> Self {
        ModelConfigError::Json(e)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, ModelConfigError> {
    Err(ModelConfigError::Message(msg.into()))
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Supported Qwen4 HF architectures.
pub const SUPPORTED_ARCHITECTURES: &[&str] =
    &["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"];

/// Canonical `hf["model_type"]`; `qwen4_moe_text` is accepted as an alias.
pub const REQUIRED_MODEL_TYPE: &str = "qwen4_moe";

/// Accepted `hf["model_type"]` values.
const ACCEPTED_MODEL_TYPES: &[&str] = &["qwen4_moe", "qwen4_moe_text"];

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

fn get<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, ModelConfigError> {
    o.get(key)
        .ok_or_else(|| ModelConfigError::Message(format!("missing key {key:?}")))
}

fn as_obj<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>, ModelConfigError> {
    v.as_object()
        .ok_or_else(|| ModelConfigError::Message(format!("{what} must be an object")))
}

fn req_str<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a str, ModelConfigError> {
    get(o, key)?
        .as_str()
        .ok_or_else(|| ModelConfigError::Message(format!("{key} must be a string")))
}

fn req_i64(o: &Map<String, Value>, key: &str) -> Result<i64, ModelConfigError> {
    get(o, key)?
        .as_i64()
        .ok_or_else(|| ModelConfigError::Message(format!("{key} must be an integer")))
}

fn req_usize(o: &Map<String, Value>, key: &str) -> Result<usize, ModelConfigError> {
    let n = req_i64(o, key)?;
    if n < 0 {
        return err(format!("{key} must be non-negative, got {n}"));
    }
    Ok(n as usize)
}

/// Numeric equality matching Python `==` for JSON numbers (`1 == 1.0`).
fn num_eq(v: &Value, expected: f64) -> bool {
    v.as_f64() == Some(expected)
}

// ---------------------------------------------------------------------------
// `assert_supported` (Qwen4)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(dead_code)]
fn assert_supported(hf: &Map<String, Value>) -> Result<(), ModelConfigError> {
    // Qwen4 backbone: SwiGLU, bias-free attention with zero dropout, two KV
    // heads, head_dim 256 and BF16 parameters. All fields are top-level.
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
    let num_kv = get(hf, "num_key_value_heads")?;
    if !num_eq(num_kv, 2.0) {
        return err(format!(
            "Unsupported HF num_key_value_heads: {num_kv:?}; expected 2"
        ));
    }
    // head_dim: required, must be divisible by 8 (production Qwen4 uses 256).
    let head_dim = get(hf, "head_dim")?;
    let hd = head_dim
        .as_i64()
        .ok_or_else(|| ModelConfigError::Message("head_dim must be an integer".into()))?;
    if hd <= 0 || hd % 8 != 0 {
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
    // Hybrid 3:1 topology: `layer_types` length matches `num_hidden_layers`,
    // every index with `i % 4 == 3` is `full_attention` and all others are
    // `linear_attention`; the full count must equal `n_layer / 4`.
    let n_layer = req_usize(hf, "num_hidden_layers")?;
    let layer_types = get(hf, "layer_types")?
        .as_array()
        .ok_or_else(|| ModelConfigError::Message("layer_types must be a list".into()))?;
    if layer_types.len() != n_layer {
        return err(format!(
            "Unsupported HF layer_types length {} != num_hidden_layers({n_layer})",
            layer_types.len()
        ));
    }
    let mut full_count = 0usize;
    for (i, entry) in layer_types.iter().enumerate() {
        let kind = entry.as_str().ok_or_else(|| {
            ModelConfigError::Message(format!("layer_types[{i}] must be a string"))
        })?;
        if kind != "linear_attention" && kind != "full_attention" {
            return err(format!(
                "Unsupported HF layer_types[{i}]: {kind:?}; expected \"linear_attention\" or \"full_attention\""
            ));
        }
        if i % 4 == 3 {
            if kind != "full_attention" {
                return err(format!(
                    "Unsupported HF layer_types[{i}]: {kind:?}; expected \"full_attention\" (every L % 4 == 3)"
                ));
            }
            full_count += 1;
        } else if kind != "linear_attention" {
            return err(format!(
                "Unsupported HF layer_types[{i}]: {kind:?}; expected \"linear_attention\""
            ));
        }
    }
    if full_count != n_layer / 4 {
        return err(format!(
            "Unsupported HF layer_types: {full_count} full_attention layers, expected {}",
            n_layer / 4
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `build_moe` (Qwen4)
// ---------------------------------------------------------------------------

fn build_moe(hf: &Map<String, Value>) -> Result<Value, ModelConfigError> {
    let num_experts = req_i64(hf, "num_experts")?;
    let num_experts_per_tok = req_i64(hf, "num_experts_per_tok")?;
    let moe_intermediate_size = req_i64(hf, "moe_intermediate_size")?;
    let shared_expert_intermediate_size = req_i64(hf, "shared_expert_intermediate_size")?;
    // `norm_topk_prob` defaults to true when absent.
    let norm_topk_prob = hf
        .get("norm_topk_prob")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut out = Map::new();
    out.insert("num_experts".to_string(), json!(num_experts));
    out.insert(
        "num_experts_per_tok".to_string(),
        json!(num_experts_per_tok),
    );
    out.insert(
        "moe_intermediate_size".to_string(),
        json!(moe_intermediate_size),
    );
    out.insert(
        "shared_expert_intermediate_size".to_string(),
        json!(shared_expert_intermediate_size),
    );
    out.insert("norm_topk_prob".to_string(), json!(norm_topk_prob));
    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// Layer-kind specs / `build_attn_module_list` (Qwen4)
// ---------------------------------------------------------------------------

/// Full (QSA) layer spec: `{cfg: {layer_kind, rope_*, partial_rotary, gate, indexer_*, ...}}`.
fn full_attention_spec(hf: &Map<String, Value>) -> Result<Value, ModelConfigError> {
    let rope = as_obj(get(hf, "rope_parameters")?, "rope_parameters")?;
    let mut cfg = Map::new();
    cfg.insert("layer_kind".to_string(), json!("full_attention"));
    cfg.insert("rope_theta".to_string(), get(rope, "rope_theta")?.clone());
    cfg.insert(
        "mrope_section".to_string(),
        get(rope, "mrope_section")?.clone(),
    );
    cfg.insert(
        "mrope_interleaved".to_string(),
        get(rope, "mrope_interleaved")?.clone(),
    );
    cfg.insert(
        "partial_rotary_factor".to_string(),
        get(hf, "partial_rotary_factor")?.clone(),
    );
    cfg.insert(
        "output_gate_type".to_string(),
        get(hf, "output_gate_type")?.clone(),
    );
    for key in [
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    ] {
        cfg.insert(key.to_string(), get(hf, key)?.clone());
    }
    // Carry any other `indexer_*` keys without validation.
    for (k, v) in hf {
        if k.starts_with("indexer_") && !cfg.contains_key(k) {
            cfg.insert(k.clone(), v.clone());
        }
    }
    cfg.insert(
        "num_attention_heads".to_string(),
        get(hf, "num_attention_heads")?.clone(),
    );
    cfg.insert(
        "num_key_value_heads".to_string(),
        get(hf, "num_key_value_heads")?.clone(),
    );
    cfg.insert("head_dim".to_string(), get(hf, "head_dim")?.clone());
    let mut out = Map::new();
    out.insert("cfg".to_string(), Value::Object(cfg));
    Ok(Value::Object(out))
}

/// Linear (Gated DeltaNet) layer spec: `{cfg: {layer_kind, linear_* ...}}`.
fn linear_attention_spec(hf: &Map<String, Value>) -> Result<Value, ModelConfigError> {
    let mut cfg = Map::new();
    cfg.insert("layer_kind".to_string(), json!("linear_attention"));
    for key in [
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    ] {
        cfg.insert(key.to_string(), get(hf, key)?.clone());
    }
    // Carry `linear_*` A_log / dt_bias dims without deep validation.
    for (k, v) in hf {
        if k.starts_with("linear_") && !cfg.contains_key(k) {
            cfg.insert(k.clone(), v.clone());
        }
    }
    let mut out = Map::new();
    out.insert("cfg".to_string(), Value::Object(cfg));
    Ok(Value::Object(out))
}

/// `n_layer` backbone specs + one `Null` lm-head placeholder.
fn build_attn_module_list(hf: &Map<String, Value>) -> Result<Vec<Value>, ModelConfigError> {
    let n_layer = req_usize(hf, "num_hidden_layers")?;
    let layer_types = get(hf, "layer_types")?
        .as_array()
        .ok_or_else(|| ModelConfigError::Message("layer_types must be a list".into()))?;
    if layer_types.len() != n_layer {
        return err(format!(
            "layer_types length {} != num_hidden_layers({n_layer})",
            layer_types.len()
        ));
    }
    let mut specs: Vec<Value> = Vec::with_capacity(n_layer + 1);
    for (i, entry) in layer_types.iter().enumerate() {
        let kind = entry.as_str().ok_or_else(|| {
            ModelConfigError::Message(format!("layer_types[{i}] must be a string"))
        })?;
        match kind {
            "full_attention" => specs.push(full_attention_spec(hf)?),
            "linear_attention" => specs.push(linear_attention_spec(hf)?),
            other => {
                return err(format!(
                    "Unsupported HF layer_types[{i}]: {other:?}; expected \"linear_attention\" or \"full_attention\""
                ));
            }
        }
    }
    // lm head takes one entry but no attn is built.
    specs.push(Value::Null);
    Ok(specs)
}

// ---------------------------------------------------------------------------
// `load_hf_model_config`
// ---------------------------------------------------------------------------

/// Parse Qwen4 HF `config.json` into `model_cfg` (an [`AttrDict`]).
pub fn load_hf_model_config<P: AsRef<Path>>(path: P) -> Result<AttrDict, ModelConfigError> {
    let hf_path = path.as_ref();
    let raw = std::fs::read_to_string(hf_path)?;
    let hf_value: Value = serde_json::from_str(&raw)?;
    let root = as_obj(&hf_value, "config.json")?;
    let mut text = match root.get("text_config") {
        Some(value) => as_obj(value, "text_config")?.clone(),
        None => root.clone(),
    };
    for key in ["dtype", "quantization_config", "mtp"] {
        if !text.contains_key(key) {
            if let Some(value) = root.get(key) {
                text.insert(key.to_string(), value.clone());
            }
        }
    }
    let hf = &text;

    // architectures: exactly one architecture name.
    let architectures = match root
        .get("architectures")
        .or_else(|| hf.get("architectures"))
    {
        Some(Value::Array(a)) => a,
        other => {
            return err(format!(
            "Expected architectures to contain exactly one architecture name in {}, got {other:?}",
            hf_path.display()
        ))
        }
    };
    if architectures.len() != 1 || !architectures[0].is_string() {
        return err(format!(
            "Expected architectures to contain exactly one architecture name in {}, got {architectures:?}",
            hf_path.display()
        ));
    }
    let architecture = architectures[0].as_str().unwrap_or_default().to_string();
    if !SUPPORTED_ARCHITECTURES.contains(&architecture.as_str()) {
        return err(format!(
            "Unsupported HF architecture {architecture:?} in {}; supported architectures: {SUPPORTED_ARCHITECTURES:?}",
            hf_path.display()
        ));
    }
    let model_type = root
        .get("model_type")
        .or_else(|| hf.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !ACCEPTED_MODEL_TYPES.contains(&model_type) {
        return err(format!(
            "Expected a qwen4_moe HF config.json (model_type in {ACCEPTED_MODEL_TYPES:?}), got {model_type:?} in {}",
            hf_path.display()
        ));
    }

    crate::hugging_face::config::assert_supported(hf)?;

    // quantization: fp8 with [128, 128] blocks. Optional
    // `modules_to_not_convert` / `modules_to_convert` are accepted without
    // validation.
    let quant = as_obj(get(hf, "quantization_config")?, "quantization_config")?;
    if req_str(quant, "quant_method")? != "fp8" {
        return err(format!(
            "Unsupported HF quant_method: {:?}; expected \"fp8\"",
            quant.get("quant_method")
        ));
    }
    let weight_block_size = get(quant, "weight_block_size")?;
    let wbs_ok = match weight_block_size.as_array() {
        Some(a) => a.len() == 2 && num_eq(&a[0], 128.0) && num_eq(&a[1], 128.0),
        None => false,
    };
    if !wbs_ok {
        return err(format!(
            "Unsupported HF weight_block_size: {weight_block_size:?}; expected [128, 128]"
        ));
    }

    // Build gpt: flat copy of the relevant HF top-level keys.
    let mut gpt = Map::new();
    for key in [
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "partial_rotary_factor",
        "output_gate_type",
        "tie_word_embeddings",
        "hidden_act",
        "attention_bias",
        "attention_dropout",
        "rms_norm_eps",
        "max_position_embeddings",
        "layer_types",
        "rope_parameters",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "hc_count",
        "hc_lowrank",
        "ple_layer_ids",
        "ple_embed_dim",
        "ngram_size",
        "split_ngram_parts",
        "heads_per_ngram",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
    ] {
        gpt.insert(key.to_string(), get(hf, key)?.clone());
    }
    for (key, default) in [
        ("ngram_vocab_size_base", json!(10_000_000)),
        ("mamba_ssm_dtype", json!("float32")),
    ] {
        gpt.entry(key.to_string()).or_insert(default);
    }
    crate::hugging_face::config::parse_qwen4_text_config(hf)?;
    crate::hugging_face::config::parse_quantization_config(hf)?;
    // `norm_topk_prob` defaults to true when absent.
    let norm_topk_prob = hf
        .get("norm_topk_prob")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    gpt.insert("norm_topk_prob".to_string(), json!(norm_topk_prob));
    // Carry `linear_*` A_log / dt_bias dims plus any other `linear_` /
    // `indexer_` / `hc_` / `ple_` / `ngram_` keys without deep validation.
    for (k, v) in hf {
        if (k.starts_with("linear_")
            || k.starts_with("indexer_")
            || k.starts_with("hc_")
            || k.starts_with("ple_")
            || k.starts_with("ngram_"))
            && !gpt.contains_key(k)
        {
            gpt.insert(k.clone(), v.clone());
        }
    }
    // Optional PLE conv kernel width.
    if let Some(v) = hf.get("ple_conv_kernel_size") {
        gpt.insert("ple_conv_kernel_size".to_string(), v.clone());
    }
    // Quantization + optional module lists.
    gpt.insert("quant_method".to_string(), json!("fp8"));
    gpt.insert(
        "weight_block_size".to_string(),
        get(quant, "weight_block_size")?.clone(),
    );
    if let Some(v) = quant.get("modules_to_not_convert") {
        gpt.insert("modules_to_not_convert".to_string(), v.clone());
    }
    if let Some(v) = quant.get("modules_to_convert") {
        gpt.insert("modules_to_convert".to_string(), v.clone());
    }
    // Preserve multimodal and top-level metadata without interpreting it as
    // text geometry. `modules_to_*` may be stored on either config level.
    for key in [
        "vision_config",
        "modules_to_not_convert",
        "modules_to_convert",
    ] {
        if let Some(value) = root.get(key) {
            gpt.insert(key.to_string(), value.clone());
        }
    }
    // Flattened rope convenience keys from `rope_parameters`.
    if let Some(rope) = hf.get("rope_parameters").and_then(Value::as_object) {
        if let Some(v) = rope.get("rope_type") {
            gpt.insert("rope_type".to_string(), v.clone());
        }
        if let Some(v) = rope.get("rope_theta") {
            gpt.insert("rope_theta".to_string(), v.clone());
        }
        if let Some(v) = rope.get("mrope_section") {
            gpt.insert("mrope_section".to_string(), v.clone());
        }
        if let Some(v) = rope.get("mrope_interleaved") {
            gpt.insert("mrope_interleaved".to_string(), v.clone());
        }
    }
    // Optional MTP object: carried through without deep validation.
    let num_nextn = match hf.get("mtp") {
        None | Some(Value::Null) => 0,
        Some(Value::Object(_)) => {
            gpt.insert("mtp".to_string(), hf.get("mtp").unwrap().clone());
            1
        }
        Some(v) => {
            gpt.insert("mtp".to_string(), v.clone());
            1
        }
    };
    gpt.insert("architecture".to_string(), json!(architecture.clone()));
    gpt.insert("moe".to_string(), build_moe(hf)?);
    // Qwen4 advisor fallback: `moe` carries routed widths; mirror the shared
    // widths at top level so `model_from_attrdict` resolves them.
    gpt.insert(
        "intermediate_size".to_string(),
        get(hf, "shared_expert_intermediate_size")?.clone(),
    );
    gpt.insert("n_shared_experts".to_string(), json!(1));
    gpt.insert("text_config".to_string(), Value::Object(hf.clone()));
    if let Some(moe) = gpt.get_mut("moe").and_then(Value::as_object_mut) {
        if let Some(value) = moe.get("num_experts").cloned() {
            moe.insert("n_routed_experts".to_string(), value);
        }
    }
    gpt.insert(
        "attn_module_list".to_string(),
        Value::Array(build_attn_module_list(hf)?),
    );
    gpt.insert("num_nextn_predict_layers".to_string(), json!(num_nextn));

    let dtype = get(hf, "dtype")?.clone();
    let max_position_embeddings = get(hf, "max_position_embeddings")?.clone();
    let hidden_size = get(hf, "hidden_size")?.clone();
    let num_attention_heads = get(hf, "num_attention_heads")?.clone();

    let mut sentence_level_mask = Map::new();
    for key in ["bos_token_id", "eos_token_id"] {
        if let Some(value) = hf.get(key).or_else(|| root.get(key)) {
            sentence_level_mask.insert(key.to_string(), value.clone());
        }
    }

    let mut root = Map::new();
    root.insert("architecture".to_string(), json!(architecture));
    root.insert("gpt".to_string(), Value::Object(gpt));
    root.insert("text_config".to_string(), Value::Object(hf.clone()));
    root.insert(
        "sentence_level_mask".to_string(),
        Value::Object(sentence_level_mask),
    );
    root.insert("dtype".to_string(), dtype);
    root.insert(
        "max_position_embeddings".to_string(),
        max_position_embeddings,
    );
    root.insert("hidden_size".to_string(), hidden_size);
    root.insert("num_attention_heads".to_string(), num_attention_heads);
    root.insert("num_nextn_predict_layers".to_string(), json!(num_nextn));

    Ok(AttrDict::from(root))
}

/// Maximum speculative width supported by this checkpoint (`get_max_nextn`).
///
/// Returns the carried `num_nextn_predict_layers` (1 when an `mtp` object is
/// present, else 0).
pub fn get_max_nextn(gpt: &AttrDict) -> Result<i64, ModelConfigError> {
    match gpt.get("num_nextn_predict_layers") {
        None | Some(Value::Null) => match gpt.get("mtp") {
            None | Some(Value::Null) => Ok(0),
            Some(Value::Object(_)) => Ok(1),
            Some(_) => Ok(1),
        },
        Some(v) => v.as_i64().ok_or_else(|| {
            ModelConfigError::Message("num_nextn_predict_layers must be an integer".into())
        }),
    }
}

/// QSA budget is fixed at 2048; no candidate-block validation is needed.
pub fn validate_candidate_block_capacity(
    _gpt: &AttrDict,
    _max_model_len: i64,
) -> Result<(), ModelConfigError> {
    Ok(())
}

// ---------------------------------------------------------------------------
// `load_model_config`
// ---------------------------------------------------------------------------

/// Build `model_cfg` (an [`AttrDict`]) from a HF model directory.
///
/// `model` is a HF model directory; `config.json` is read from it. Qwen4 is
/// text-only by default: no `vl_aligner` is required.
pub fn load_model_config<P: AsRef<Path>>(model: P) -> Result<AttrDict, ModelConfigError> {
    load_hf_model_config(model.as_ref().join("config.json"))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> Value {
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
            "split_ngram_parts": 128,
            "heads_per_ngram": 8,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 16,
            "norm_topk_prob": true
        })
    }

    fn write_tmp_config(name: &str, cfg: &Value) -> PathBuf {
        let mut dir = std::env::temp_dir();
        dir.push(format!("dragha_engine_model_config_test_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(&path, serde_json::to_string(cfg).unwrap()).unwrap();
        dir
    }

    #[test]
    fn load_hf_model_config_basic() {
        let dir = write_tmp_config("basic", &sample_config());
        let cfg = load_hf_model_config(dir.join("config.json")).unwrap();
        assert_eq!(cfg.get_str("architecture").unwrap(), "Qwen4MoeForCausalLM");
        assert_eq!(cfg.get_str("dtype").unwrap(), "bfloat16");
        assert_eq!(cfg.get_i64("hidden_size"), Some(64));
        assert_eq!(cfg.get_i64("num_nextn_predict_layers"), Some(0));
        let gpt = cfg.get_object("gpt").unwrap();
        assert_eq!(
            gpt.get("num_hidden_layers").and_then(Value::as_i64),
            Some(4)
        );
        assert_eq!(
            gpt.get("num_key_value_heads").and_then(Value::as_i64),
            Some(2)
        );
        assert_eq!(gpt.get("head_dim").and_then(Value::as_i64), Some(256));
        assert_eq!(gpt.get("hidden_act").and_then(Value::as_str), Some("silu"));
        assert_eq!(
            gpt.get("output_gate_type").and_then(Value::as_str),
            Some("sigmoid")
        );
        assert_eq!(
            gpt.get("architecture").and_then(Value::as_str),
            Some("Qwen4MoeForCausalLM")
        );
        // rope_parameters carried + flattened.
        assert!(gpt.get("rope_parameters").unwrap().is_object());
        assert_eq!(
            gpt.get("rope_theta").and_then(Value::as_f64),
            Some(10000000.0)
        );
        assert_eq!(
            gpt.get("mrope_section")
                .and_then(Value::as_array)
                .map(|a| a.len()),
            Some(3)
        );
        assert_eq!(
            gpt.get("mrope_interleaved").and_then(Value::as_bool),
            Some(true)
        );
        // linear / indexer / hc / ple carried, including A_log / dt_bias.
        assert_eq!(
            gpt.get("linear_num_key_heads").and_then(Value::as_i64),
            Some(16)
        );
        assert!(gpt.contains_key("linear_a_log"));
        assert!(gpt.contains_key("linear_dt_bias"));
        assert_eq!(
            gpt.get("indexer_budget").and_then(Value::as_i64),
            Some(2048)
        );
        assert_eq!(gpt.get("hc_count").and_then(Value::as_i64), Some(4));
        assert_eq!(gpt.get("hc_lowrank").and_then(Value::as_i64), Some(256));
        assert_eq!(
            gpt.get("ple_layer_ids")
                .and_then(Value::as_array)
                .map(|a| a.len()),
            Some(1)
        );
        assert_eq!(gpt.get("ngram_size").and_then(Value::as_i64), Some(3));
        // quantization.
        assert_eq!(gpt.get("quant_method").and_then(Value::as_str), Some("fp8"));
        assert_eq!(
            gpt.get("weight_block_size")
                .and_then(Value::as_array)
                .map(|a| a.len()),
            Some(2)
        );
        // attn_module_list: n_layer + 1 with lm-head Null.
        let aml = gpt
            .get("attn_module_list")
            .and_then(Value::as_array)
            .unwrap();
        assert_eq!(aml.len(), 5);
        assert!(aml[4].is_null());
        let l0 = aml[0].as_object().unwrap();
        let l0cfg = l0.get("cfg").unwrap().as_object().unwrap();
        assert_eq!(
            l0cfg.get("layer_kind").and_then(Value::as_str),
            Some("linear_attention")
        );
        assert_eq!(
            l0cfg.get("linear_conv_kernel_dim").and_then(Value::as_i64),
            Some(4)
        );
        let l3 = aml[3].as_object().unwrap();
        let l3cfg = l3.get("cfg").unwrap().as_object().unwrap();
        assert_eq!(
            l3cfg.get("layer_kind").and_then(Value::as_str),
            Some("full_attention")
        );
        assert_eq!(
            l3cfg.get("output_gate_type").and_then(Value::as_str),
            Some("sigmoid")
        );
        assert_eq!(
            l3cfg.get("indexer_n_heads").and_then(Value::as_i64),
            Some(4)
        );
        assert_eq!(
            l3cfg.get("mrope_interleaved").and_then(Value::as_bool),
            Some(true)
        );
        // moe Qwen4 keys.
        let moe = gpt.get("moe").unwrap().as_object().unwrap();
        assert_eq!(moe.get("num_experts").and_then(Value::as_i64), Some(8));
        assert_eq!(
            moe.get("num_experts_per_tok").and_then(Value::as_i64),
            Some(2)
        );
        assert_eq!(
            moe.get("moe_intermediate_size").and_then(Value::as_i64),
            Some(32)
        );
        assert_eq!(
            moe.get("shared_expert_intermediate_size")
                .and_then(Value::as_i64),
            Some(16)
        );
        assert_eq!(
            moe.get("norm_topk_prob").and_then(Value::as_bool),
            Some(true)
        );
        // sentence_level_mask.
        let slm = cfg.get_object("sentence_level_mask").unwrap();
        assert_eq!(slm.get("bos_token_id").and_then(Value::as_i64), Some(0));
        assert_eq!(slm.get("eos_token_id").and_then(Value::as_i64), Some(1));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn load_model_config_reads_config_json() {
        let dir = write_tmp_config("load_model", &sample_config());
        let cfg = load_model_config(&dir).unwrap();
        assert_eq!(cfg.get_str("architecture").unwrap(), "Qwen4MoeForCausalLM");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_type_text_variant_accepted() {
        let mut cfg = sample_config();
        cfg["model_type"] = json!("qwen4_moe_text");
        cfg["architectures"] = json!(["Qwen4MoeForConditionalGeneration"]);
        let dir = write_tmp_config("text_variant", &cfg);
        let loaded = load_hf_model_config(dir.join("config.json")).unwrap();
        assert_eq!(
            loaded.get_str("architecture").unwrap(),
            "Qwen4MoeForConditionalGeneration"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_unsupported_architecture() {
        let mut cfg = sample_config();
        cfg["architectures"] = json!(["SomethingElse"]);
        let dir = write_tmp_config("bad_arch", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_wrong_model_type() {
        let mut cfg = sample_config();
        cfg["model_type"] = json!("not_qwen4");
        let dir = write_tmp_config("bad_type", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_unsupported_text_settings() {
        // hidden_act
        let mut cfg = sample_config();
        cfg["hidden_act"] = json!("gelu");
        let dir = write_tmp_config("bad_act", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        // attention_bias
        let mut cfg = sample_config();
        cfg["attention_bias"] = json!(true);
        let dir = write_tmp_config("bad_bias", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        // num_key_value_heads (Qwen4 requires 2)
        let mut cfg = sample_config();
        cfg["num_key_value_heads"] = json!(3);
        let dir = write_tmp_config("bad_kv", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        // head_dim (Qwen4 requires a positive multiple of 8)
        let mut cfg = sample_config();
        cfg["head_dim"] = json!(7);
        let dir = write_tmp_config("bad_hd", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        // dtype
        let mut cfg = sample_config();
        cfg["dtype"] = json!("float16");
        let dir = write_tmp_config("bad_dtype", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        // Arbitrary layer orderings are accepted; unknown layer kinds are not.
        let mut cfg = sample_config();
        cfg["layer_types"] = json!([
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "unsupported_attention"
        ]);
        let dir = write_tmp_config("bad_lt", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_unsupported_quantization() {
        let mut cfg = sample_config();
        cfg["quantization_config"]["quant_method"] = json!("none");
        let dir = write_tmp_config("bad_quant", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        // weight_block_size
        let mut cfg = sample_config();
        cfg["quantization_config"]["weight_block_size"] = json!([16, 16]);
        let dir = write_tmp_config("bad_wbs", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn optional_quant_modules_accepted() {
        let mut cfg = sample_config();
        cfg["quantization_config"]["modules_to_not_convert"] = json!(["embed_tokens"]);
        cfg["quantization_config"]["modules_to_convert"] = json!([]);
        let dir = write_tmp_config("opt_mod", &cfg);
        let loaded = load_hf_model_config(dir.join("config.json")).unwrap();
        let gpt = loaded.get_object("gpt").unwrap();
        assert!(gpt.contains_key("modules_to_not_convert"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn norm_topk_prob_defaults_true() {
        let mut cfg = sample_config();
        cfg.as_object_mut().unwrap().remove("norm_topk_prob");
        let dir = write_tmp_config("norm_default", &cfg);
        let loaded = load_hf_model_config(dir.join("config.json")).unwrap();
        let gpt = loaded.get_object("gpt").unwrap();
        assert_eq!(
            gpt.get("norm_topk_prob").and_then(Value::as_bool),
            Some(true)
        );
        let moe = gpt.get("moe").unwrap().as_object().unwrap();
        assert_eq!(
            moe.get("norm_topk_prob").and_then(Value::as_bool),
            Some(true)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_bad_architectures_field() {
        let mut cfg = sample_config();
        cfg["architectures"] = json!([]);
        let dir = write_tmp_config("empty_arch", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        let mut cfg = sample_config();
        cfg["architectures"] = json!(["Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration"]);
        let dir = write_tmp_config("two_arch", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn layer_types_length_validated() {
        let mut cfg = sample_config();
        cfg["layer_types"] = json!(["linear_attention", "linear_attention", "linear_attention"]); // len 3 != n_layer 4
        let dir = write_tmp_config("lt_len", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn numeric_equality_matches_python() {
        // attention_dropout `0` (int) == `0.0`.
        let mut cfg = sample_config();
        cfg["attention_dropout"] = json!(0);
        let dir = write_tmp_config("num_eq", &cfg);
        assert!(load_hf_model_config(dir.join("config.json")).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn get_max_nextn_and_candidate_block_capacity_checks() {
        // No mtp -> 0.
        let dir = write_tmp_config("nextn_none", &sample_config());
        let loaded = load_hf_model_config(dir.join("config.json")).unwrap();
        let gpt = AttrDict::from_value(loaded.get("gpt").unwrap().clone());
        assert_eq!(get_max_nextn(&gpt).unwrap(), 0);
        // validate is a no-op.
        validate_candidate_block_capacity(&gpt, 128).unwrap();
        validate_candidate_block_capacity(&gpt, 64).unwrap();

        // With mtp -> 1, carried through.
        let mut cfg = sample_config();
        cfg["mtp"] = json!({"num_hidden_layers": 1});
        let dir = write_tmp_config("nextn_mtp", &cfg);
        let loaded = load_hf_model_config(dir.join("config.json")).unwrap();
        let gpt = AttrDict::from_value(loaded.get("gpt").unwrap().clone());
        assert_eq!(get_max_nextn(&gpt).unwrap(), 1);
        assert!(gpt.get("mtp").unwrap().is_object());
        validate_candidate_block_capacity(&gpt, 64).unwrap();

        std::fs::remove_dir_all(&dir).ok();
    }
}
