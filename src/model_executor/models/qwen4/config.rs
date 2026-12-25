//! Qwen4 (`Qwen/Qwen4-35B-A3B-FP8`) model hyperparameters.
//!
//! Production defaults and configuration-derived geometry.
//!
//! Runtime loaders parse `text_config` into this type; reduced checkpoints
//! must never use these production dimensions implicitly.

use std::collections::HashMap;
use std::path::Path;

/// HF architectures accepted by this engine.
pub const SUPPORTED_ARCHITECTURES: &[&str] =
    &["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"];

/// Accepted HF `model_type` values.
pub const SUPPORTED_MODEL_TYPES: &[&str] = &["qwen4_moe", "qwen4_moe_text"];

/// Verified Qwen4-35B-A3B-FP8 text backbone hyperparameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub mrope_section: [u32; 3],
    pub mrope_interleaved: bool,
    pub layer_types: Vec<String>,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple_layer_id_0indexed: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub split_ngram_parts: usize,
    pub ngram_size: usize,
    pub ngram_vocab_size_base: usize,
    pub heads_per_ngram: usize,
    pub mamba_ssm_dtype: String,
    pub output_gate_type: String,
    pub rms_norm_eps: f64,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
}

impl Default for Qwen4TextConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            num_hidden_layers: 40,
            vocab_size: 248320,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 1e7,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
            layer_types: (0..40)
                .map(|l| {
                    if l % 4 == 3 {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect(),
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            hc_count: 4,
            hc_lowrank: 256,
            ple_layer_id_0indexed: 1,
            ple_embed_dim: 2048,
            ple_conv_kernel_size: 4,
            split_ngram_parts: 128,
            ngram_size: 3,
            ngram_vocab_size_base: 10_000_000,
            heads_per_ngram: 8,
            mamba_ssm_dtype: "float32".to_string(),
            output_gate_type: "sigmoid".to_string(),
            rms_norm_eps: 1e-6,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            norm_topk_prob: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantizationConfig {
    pub weight_block_size: [usize; 2],
}

impl Default for QuantizationConfig {
    fn default() -> Self {
        Self {
            weight_block_size: [128, 128],
        }
    }
}

/// Per-module quantization algorithm declared by an NVIDIA ModelOpt unified HF checkpoint (B3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelOptLayerAlgo {
    /// Block-16 NVFP4 (`weight` U8 `[N, K/2]`, `weight_scale` F8_E4M3 `[N, K/16]`, scalar `weight_scale_2`).
    Nvfp4,
    /// Per-tensor FP8 E4M3 (`weight` F8_E4M3 `[N, K]`, scalar `weight_scale` F32).
    Fp8,
    /// Weight-only NVFP4 (`W4A16_NVFP4`, identical tensor layout to `Nvfp4`).
    W4a16Nvfp4,
}

impl ModelOptLayerAlgo {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "NVFP4" | "FP4" => Some(Self::Nvfp4),
            "FP8" | "FP8_PER_CHANNEL_PER_TOKEN" | "FP8_PB_WO" => Some(Self::Fp8),
            "W4A16_NVFP4" => Some(Self::W4a16Nvfp4),
            _ => None,
        }
    }

    pub fn is_nvfp4(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::W4a16Nvfp4)
    }
}

/// Top-level quantization mode in a ModelOpt `hf_quant_config.json` / `config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelOptQuantAlgo {
    Nvfp4,
    Fp8,
    MixedPrecision,
    W4a16Nvfp4,
}

impl ModelOptQuantAlgo {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "NVFP4" | "FP4" => Some(Self::Nvfp4),
            "FP8" | "FP8_PER_CHANNEL_PER_TOKEN" => Some(Self::Fp8),
            "MIXED_PRECISION" => Some(Self::MixedPrecision),
            "W4A16_NVFP4" => Some(Self::W4a16Nvfp4),
            _ => None,
        }
    }
}

/// Parsed NVIDIA ModelOpt unified HF checkpoint metadata (`hf_quant_config.json` or
/// `config.json["quantization_config"]` with `quant_method == "modelopt"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelOptQuantConfig {
    pub quant_algo: ModelOptQuantAlgo,
    pub group_size: usize,
    pub kv_cache_quant_algo: Option<String>,
    pub exclude_modules: Vec<String>,
    pub quantized_layers: HashMap<String, ModelOptLayerAlgo>,
}

/// Iterative glob matcher (`*` matches 0+ chars, `?` matches 1 char) mirroring Python `fnmatch`.
pub fn modelopt_glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn strip_modelopt_module_prefix(name: &str) -> &str {
    name.strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name)
}

impl ModelOptQuantConfig {
    /// Detect and parse ModelOpt quantization config from a checkpoint directory.
    ///
    /// Checks `hf_quant_config.json` first, then `config.json["quantization_config"]`
    /// (and `text_config.quantization_config`). Returns `Ok(None)` with zero overhead
    /// for non-ModelOpt checkpoints.
    pub fn load_from_dir(dir: &Path) -> Result<Option<Self>, String> {
        let hf_quant_path = dir.join("hf_quant_config.json");
        if hf_quant_path.is_file() {
            let text = std::fs::read_to_string(&hf_quant_path)
                .map_err(|e| format!("failed to read {}: {e}", hf_quant_path.display()))?;
            let val: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| format!("invalid {}: {e}", hf_quant_path.display()))?;
            if let Some(cfg) = Self::from_json_value(&val)? {
                return Ok(Some(cfg));
            }
        }
        let cfg_path = dir.join("config.json");
        if cfg_path.is_file() {
            let text = std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
            let val: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;
            for node in [
                val.get("quantization_config"),
                val.get("text_config")
                    .and_then(|tc| tc.get("quantization_config")),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(cfg) = Self::from_json_value(node)? {
                    return Ok(Some(cfg));
                }
            }
        }
        Ok(None)
    }

    /// Parse a ModelOpt quantization JSON object (either top-level `hf_quant_config.json`
    /// with nested `"quantization"` or a flat `"quantization_config"` object).
    pub fn from_json_value(root: &serde_json::Value) -> Result<Option<Self>, String> {
        let top_method = root
            .get("quant_method")
            .and_then(serde_json::Value::as_str)
            .or_else(|| {
                root.get("producer")
                    .and_then(|p| p.get("name"))
                    .and_then(serde_json::Value::as_str)
            });
        let qobj = root.get("quantization").unwrap_or(root);
        let nested_method = qobj.get("quant_method").and_then(serde_json::Value::as_str);
        let is_modelopt = top_method.is_some_and(|m| m.eq_ignore_ascii_case("modelopt"))
            || nested_method.is_some_and(|m| m.eq_ignore_ascii_case("modelopt"));
        if !is_modelopt {
            return Ok(None);
        }

        let algo_raw = qobj
            .get("quant_algo")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "ModelOpt quantization config missing quant_algo".to_string())?;
        let quant_algo = ModelOptQuantAlgo::parse(algo_raw).ok_or_else(|| {
            format!(
                "unsupported ModelOpt quant_algo {algo_raw:?}: expected NVFP4, FP8, MIXED_PRECISION, or W4A16_NVFP4"
            )
        })?;
        let group_size = qobj
            .get("group_size")
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(16);
        let kv_cache_quant_algo = qobj
            .get("kv_cache_quant_algo")
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let exclude_modules = qobj
            .get("exclude_modules")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();

        let mut quantized_layers = HashMap::new();
        if let Some(map) = qobj
            .get("quantized_layers")
            .and_then(serde_json::Value::as_object)
        {
            for (layer_name, spec) in map {
                let algo_str = spec.as_str().or_else(|| {
                    spec.get("quant_algo").and_then(serde_json::Value::as_str)
                });
                if let Some(s) = algo_str {
                    if let Some(algo) = ModelOptLayerAlgo::parse(s) {
                        quantized_layers.insert(layer_name.clone(), algo);
                    }
                }
            }
        }

        Ok(Some(Self {
            quant_algo,
            group_size,
            kv_cache_quant_algo,
            exclude_modules,
            quantized_layers,
        }))
    }

    /// True if `module_name` (in either full `model.language_model.*` or short `layers.*` form)
    /// matches any `exclude_modules` fnmatch glob.
    pub fn is_excluded(&self, module_name: &str) -> bool {
        let short = strip_modelopt_module_prefix(module_name);
        let full = if module_name.starts_with("model.") {
            None
        } else {
            Some(format!("model.language_model.{short}"))
        };
        self.exclude_modules.iter().any(|pat| {
            modelopt_glob_match(pat, module_name)
                || modelopt_glob_match(pat, short)
                || full.as_deref().is_some_and(|f| modelopt_glob_match(pat, f))
        })
    }

    /// Resolve the quantization algorithm for `module_name`, or `None` when BF16 / excluded.
    pub fn algo_for_module(&self, module_name: &str) -> Option<ModelOptLayerAlgo> {
        if self.is_excluded(module_name) {
            return None;
        }
        let short = strip_modelopt_module_prefix(module_name);
        if let Some(&algo) = self
            .quantized_layers
            .get(module_name)
            .or_else(|| self.quantized_layers.get(short))
            .or_else(|| {
                self.quantized_layers
                    .get(&format!("model.language_model.{short}"))
            })
            .or_else(|| self.quantized_layers.get(&format!("model.{short}")))
        {
            return Some(algo);
        }
        match self.quant_algo {
            ModelOptQuantAlgo::Nvfp4 => Some(ModelOptLayerAlgo::Nvfp4),
            ModelOptQuantAlgo::Fp8 => Some(ModelOptLayerAlgo::Fp8),
            ModelOptQuantAlgo::W4a16Nvfp4 => Some(ModelOptLayerAlgo::W4a16Nvfp4),
            ModelOptQuantAlgo::MixedPrecision => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixShape {
    pub rows: usize,
    pub cols: usize,
}

impl Qwen4TextConfig {
    pub fn is_full_attention_layer(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .is_some_and(|kind| kind == "full_attention")
    }

    pub fn is_linear_attention_layer(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .is_some_and(|kind| kind == "linear_attention")
    }

    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|kind| kind.as_str() == "full_attention")
            .count()
    }

    pub fn num_linear_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|kind| kind.as_str() == "linear_attention")
            .count()
    }

    pub fn qsa_group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.partial_rotary_factor).round() as usize
    }

    pub fn gdn_qk_width(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdn_value_width(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_qkv_width(&self) -> usize {
        2 * self.gdn_qk_width() + self.gdn_value_width()
    }

    pub fn gdn_fused_input_shape(&self) -> MatrixShape {
        MatrixShape {
            rows: self.gdn_qkv_width() + self.gdn_value_width() + 2 * self.linear_num_value_heads,
            cols: self.hidden_size,
        }
    }

    pub fn qsa_fused_input_shape(&self) -> MatrixShape {
        MatrixShape {
            rows: 2 * self.num_attention_heads * self.head_dim
                + 2 * self.num_key_value_heads * self.head_dim
                + (self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim,
            cols: self.hidden_size,
        }
    }

    pub fn ple_ngram_heads(&self) -> usize {
        self.heads_per_ngram * (self.ngram_size - 1)
    }

    pub fn ple_embedding_width(&self) -> usize {
        self.ple_embed_dim / self.ple_ngram_heads()
    }

    pub fn shared_expert_fused_input_shape(&self) -> MatrixShape {
        MatrixShape {
            rows: 2 * self.shared_expert_intermediate_size,
            cols: self.hidden_size,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("hidden_size", self.hidden_size),
            ("vocab_size", self.vocab_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("linear_num_key_heads", self.linear_num_key_heads),
            ("linear_num_value_heads", self.linear_num_value_heads),
            ("linear_key_head_dim", self.linear_key_head_dim),
            ("linear_value_head_dim", self.linear_value_head_dim),
            ("indexer_n_heads", self.indexer_n_heads),
            ("indexer_kv_heads", self.indexer_kv_heads),
            ("indexer_head_dim", self.indexer_head_dim),
            ("indexer_budget", self.indexer_budget),
            ("indexer_compress_ratio", self.indexer_compress_ratio),
            ("hc_count", self.hc_count),
            ("hc_lowrank", self.hc_lowrank),
            ("num_experts", self.num_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("moe_intermediate_size", self.moe_intermediate_size),
            (
                "shared_expert_intermediate_size",
                self.shared_expert_intermediate_size,
            ),
        ] {
            if value == 0 {
                return Err(format!("{name} must be positive"));
            }
        }
        if self.num_hidden_layers != self.layer_types.len() {
            return Err("layer_types length != num_hidden_layers".into());
        }
        if self
            .layer_types
            .iter()
            .any(|kind| !matches!(kind.as_str(), "linear_attention" | "full_attention"))
        {
            return Err("layer types must be linear_attention or full_attention".into());
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err("num_attention_heads must be divisible by num_key_value_heads".into());
        }
        if self.linear_num_value_heads % self.linear_num_key_heads != 0 {
            return Err("linear_num_value_heads must be divisible by linear_num_key_heads".into());
        }
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.partial_rotary_factor.is_finite()
            || self.partial_rotary_factor <= 0.0
            || self.partial_rotary_factor > 1.0
        {
            return Err("invalid rotary or normalization parameter".into());
        }
        if self.linear_conv_kernel_dim == 0 || self.ple_conv_kernel_size == 0 {
            return Err("convolution kernel dimensions must be positive".into());
        }
        let rotary_dim = self.rotary_dim();
        if rotary_dim == 0
            || rotary_dim > self.head_dim
            || rotary_dim % 2 != 0
            || self
                .mrope_section
                .iter()
                .map(|&v| v as usize)
                .sum::<usize>()
                * 2
                != rotary_dim
        {
            return Err("mrope_section must sum to half the nonzero even rotary dimension".into());
        }
        if self.indexer_budget % self.indexer_compress_ratio != 0 {
            return Err("indexer_budget must be divisible by indexer_compress_ratio".into());
        }
        if self.num_experts_per_tok > self.num_experts {
            return Err("num_experts_per_tok exceeds num_experts".into());
        }
        if self.ple_layer_id_0indexed >= self.num_hidden_layers {
            return Err("ple_layer_ids must identify exactly one existing layer".into());
        }
        if self.ngram_size < 2
            || self.heads_per_ngram == 0
            || self.split_ngram_parts == 0
            || self.ple_embed_dim == 0
            || self.ple_embed_dim % self.ple_ngram_heads() != 0
        {
            return Err("invalid PLE n-gram geometry".into());
        }
        if self.mamba_ssm_dtype != "float32" || self.output_gate_type != "sigmoid" {
            return Err(
                "Qwen4 CPU loading requires float32 GDN state and sigmoid output gate".into(),
            );
        }
        Ok(())
    }

    /// FP32 GDN state and BF16 convolution/indexer tails for one sequence.
    pub fn hybrid_state_bytes_per_seq(&self) -> usize {
        let gdn_layers = self.num_linear_attention_layers();
        let qsa_layers = self.num_full_attention_layers();
        let conv_width = self.gdn_qkv_width();
        let ple_width = self.hidden_size * self.hc_count;
        let ple_layers = usize::from(self.num_hidden_layers > 0);
        gdn_layers
            * self.linear_num_value_heads
            * self.linear_key_head_dim
            * self.linear_value_head_dim
            * 4
            + gdn_layers * conv_width * (self.linear_conv_kernel_dim - 1) * 2
            + ple_layers * ple_width * (3 * (self.ple_conv_kernel_size - 1)) * 2
            + qsa_layers * (self.indexer_compress_ratio - 1) * self.head_dim * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_verified_spec() {
        let c = Qwen4TextConfig::default();
        assert_eq!(c.hidden_size, 2048);
        assert_eq!(c.num_hidden_layers, 40);
        assert_eq!(c.vocab_size, 248320);
        assert_eq!(c.num_attention_heads, 16);
        assert_eq!(c.head_dim, 256);
        assert_eq!(c.mrope_section, [11, 11, 10]);
        assert_eq!(c.layer_types.len(), 40);
        assert_eq!(c.layer_types[3], "full_attention");
        assert_eq!(c.layer_types[0], "linear_attention");
        c.validate().unwrap();
        assert!(c.is_full_attention_layer(39));
        assert!(!c.is_full_attention_layer(38));
        assert_eq!(c.qsa_group_size(), 8);
        assert_eq!(
            c.gdn_fused_input_shape(),
            MatrixShape {
                rows: 12352,
                cols: 2048
            }
        );
        assert_eq!(
            c.qsa_fused_input_shape(),
            MatrixShape {
                rows: 9856,
                cols: 2048
            }
        );
        assert_eq!(
            c.hybrid_state_bytes_per_seq(),
            30 * 32 * 128 * 128 * 4 + 30 * 8192 * 3 * 2 + 8192 * 9 * 2 + 10 * 3 * 256 * 2
        );
    }

    #[test]
    fn tiny_geometry_is_not_production_hardcoded() {
        let mut c = Qwen4TextConfig::default();
        c.hidden_size = 256;
        c.num_hidden_layers = 2;
        c.layer_types = vec!["full_attention".into(), "linear_attention".into()];
        c.vocab_size = 256;
        c.num_attention_heads = 4;
        c.head_dim = 64;
        c.mrope_section = [4, 2, 2];
        c.linear_num_key_heads = 4;
        c.linear_num_value_heads = 8;
        c.linear_key_head_dim = 32;
        c.linear_value_head_dim = 32;
        c.indexer_n_heads = 2;
        c.indexer_head_dim = 32;
        c.indexer_budget = 16;
        c.hc_lowrank = 64;
        c.ple_embed_dim = 256;
        c.heads_per_ngram = 2;
        c.split_ngram_parts = 4;
        c.num_experts = 16;
        c.num_experts_per_tok = 2;
        c.moe_intermediate_size = 128;
        c.shared_expert_intermediate_size = 64;
        c.validate().unwrap();
        assert_eq!(
            c.shared_expert_fused_input_shape(),
            MatrixShape {
                rows: 128,
                cols: 256
            }
        );
        assert!(c.is_full_attention_layer(0));
        assert!(!c.is_full_attention_layer(1));
        assert!(c.is_linear_attention_layer(1));
        assert_eq!(c.qsa_group_size(), 2);
        assert_eq!(c.rotary_dim(), 16);
        assert_eq!(
            c.gdn_fused_input_shape(),
            MatrixShape {
                rows: 784,
                cols: 256
            }
        );
        assert_eq!(
            c.qsa_fused_input_shape(),
            MatrixShape {
                rows: 864,
                cols: 256
            }
        );
        assert_eq!(c.ple_embedding_width(), 64);
        assert_eq!(
            c.hybrid_state_bytes_per_seq(),
            8 * 32 * 32 * 4 + 512 * 3 * 2 + 1024 * 9 * 2 + 3 * 64 * 2
        );
    }

    #[test]
    fn modelopt_quant_config_parses_nested_mixed_precision_and_globs() {
        let non_modelopt: serde_json::Value = serde_json::json!({
            "quant_method": "fp8",
            "weight_block_size": [128, 128]
        });
        assert_eq!(
            ModelOptQuantConfig::from_json_value(&non_modelopt).unwrap(),
            None
        );

        let mixed: serde_json::Value = serde_json::json!({
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quant_method": "modelopt",
                "group_size": 16,
                "kv_cache_quant_algo": "FP8",
                "exclude_modules": [
                    "*lm_head*",
                    "*mlp.gate",
                    "*shared_expert_gate*",
                    "*hyper_connection*",
                    "*in_proj_a*",
                    "*in_proj_b*",
                    "*mtp*"
                ],
                "quantized_layers": {
                    "model.language_model.layers.0.linear_attn.in_proj_qkv": {"quant_algo": "FP8"},
                    "layers.0.mlp.experts.0.gate_proj": "NVFP4"
                }
            }
        });
        let cfg = ModelOptQuantConfig::from_json_value(&mixed)
            .unwrap()
            .expect("modelopt config");
        assert_eq!(cfg.quant_algo, ModelOptQuantAlgo::MixedPrecision);
        assert_eq!(cfg.group_size, 16);
        assert_eq!(cfg.kv_cache_quant_algo.as_deref(), Some("FP8"));
        assert_eq!(cfg.algo_for_module("lm_head"), None);
        assert_eq!(cfg.algo_for_module("layers.0.mlp.gate"), None);
        assert_eq!(cfg.algo_for_module("layers.0.attn_hyper_connection.input_mix_weight_down"), None);
        assert_eq!(cfg.algo_for_module("layers.0.linear_attn.in_proj_a"), None);
        assert_eq!(cfg.algo_for_module("mtp.layers.0.mlp.experts.0.gate_proj"), None);
        assert_eq!(
            cfg.algo_for_module("layers.0.linear_attn.in_proj_qkv"),
            Some(ModelOptLayerAlgo::Fp8)
        );
        assert_eq!(
            cfg.algo_for_module("model.language_model.layers.0.mlp.experts.0.gate_proj"),
            Some(ModelOptLayerAlgo::Nvfp4)
        );
        assert_eq!(cfg.algo_for_module("layers.3.self_attn.q_proj"), None);

        let flat_nvfp4: serde_json::Value = serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "exclude_modules": ["*lm_head*"]
        });
        let nv = ModelOptQuantConfig::from_json_value(&flat_nvfp4)
            .unwrap()
            .expect("flat nvfp4");
        assert_eq!(
            nv.algo_for_module("layers.3.self_attn.q_proj"),
            Some(ModelOptLayerAlgo::Nvfp4)
        );
        assert_eq!(nv.algo_for_module("lm_head"), None);
    }
}
