//! Ported from Python: `dragha_engine/config.py`.
//!
//! Runtime configuration objects: `ModelConfig`, `CacheConfig`,
//! `ParallelConfig` and `SchedulerConfig`, plus the two derivation helpers.
//!
//! The dependency-free port in `engine/arg_utils.rs` already reproduces the
//! constructor arithmetic of `config.py`; this module is the faithful adapter
//! that adds the parts that file deliberately left out: the loaded HuggingFace
//! `model_cfg` (`AttrDict`), the runtime overrides pushed into
//! `model_cfg.gpt`, and pickle-style `__getstate__`/`__setstate__`.
//!
//! Python exceptions map to `Err(String)`. `torch.bfloat16` is kept as the
//! validated string `"bfloat16"`. No CUDA memory profiling is represented:
//! `CacheConfig` counts are `None` until profiling, as in Python.
//! FIXME(gpu): GPU memory utilization / profiling of `num_gpu_blocks` and
//! `bytes_per_block` needs the device allocator; no device copy happens here.

use std::ops::Deref;

use serde_json::{json, Map, Value};

use crate::attrdict::AttrDict;
use crate::engine::arg_utils;
#[cfg(test)]
use crate::engine::arg_utils::{CacheConfig, ParallelConfig};
use crate::engine::engine_type::EngineType;
use crate::engine::scheduler::SchedulerConfig;
use crate::environ::Envs;
use crate::hugging_face::model_config_loader::{
    get_max_nextn, load_model_config, validate_candidate_block_capacity,
};

pub use crate::engine::arg_utils::{get_max_num_batched_tokens, get_runtime_max_model_len};
pub use crate::engine::arg_utils::{
    CacheConfig as ArgCacheConfig, ParallelConfig as ArgParallelConfig,
};

/// `ModelConfig._GPT_RUNTIME_ATTRS`: fields copied from the runtime config
/// into `model_cfg.gpt` (and serialized as overrides across worker fork).
pub const GPT_RUNTIME_ATTRS: [&str; 4] = [
    "max_num_seqs",
    "max_num_batched_tokens",
    "runtime_max_model_len",
    "engine_type",
];

/// Full `ModelConfig`: the arg_utils subset plus the HF model config.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// Constructor arithmetic and scalar fields (mirrors the Python object).
    pub core: arg_utils::ModelConfig,
    /// Parsed HF config; `gpt` carries the runtime overrides below.
    pub model_cfg: AttrDict,
    /// `model_cfg.architecture` cache.
    pub architecture: String,
    /// Validated dtype name (`torch.bfloat16` in Python).
    pub dtype: String,
}

impl Deref for ModelConfig {
    type Target = arg_utils::ModelConfig;
    fn deref(&self) -> &Self::Target {
        &self.core
    }
}

impl ModelConfig {
    /// Python `ModelConfig.__init__` signature. `load_model_config` reads
    /// `<model>/config.json`; use `from_model_cfg` to inject a config that
    /// was loaded elsewhere (e.g. in tests or from a worker state).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &str,
        tokenizer: &str,
        trust_remote_code: bool,
        load_format: &str,
        seed: i64,
        max_num_seqs: i64,
        revision: Option<String>,
        tokenizer_revision: Option<String>,
        max_model_len: Option<i64>,
        max_num_batched_tokens: Option<i64>,
        ignore_len: i64,
        served_model_name: &str,
        engine_type: EngineType,
    ) -> Result<Self, String> {
        let core = arg_utils::ModelConfig::new(
            model,
            tokenizer,
            trust_remote_code,
            load_format,
            seed,
            max_num_seqs,
            revision,
            tokenizer_revision,
            max_model_len,
            max_num_batched_tokens,
            ignore_len,
            served_model_name,
            engine_type,
        )?;
        let model_cfg = load_model_config(model).map_err(|e| e.to_string())?;
        Self::from_model_cfg(core, model_cfg)
    }

    /// Install the runtime attributes on `model_cfg.gpt` (`_load_model_cfg`).
    pub fn from_model_cfg(
        core: arg_utils::ModelConfig,
        model_cfg: AttrDict,
    ) -> Result<Self, String> {
        Self::from_model_cfg_with_overrides(core, model_cfg, None)
    }

    fn from_model_cfg_with_overrides(
        core: arg_utils::ModelConfig,
        mut model_cfg: AttrDict,
        overrides: Option<&Map<String, Value>>,
    ) -> Result<Self, String> {
        let architecture = model_cfg
            .get_str("architecture")
            .unwrap_or_default()
            .to_string();
        let dtype = model_cfg.get_str("dtype").unwrap_or_default().to_string();
        let runtime = [
            ("max_num_seqs", json!(core.max_num_seqs)),
            ("max_num_batched_tokens", json!(core.max_num_batched_tokens)),
            ("runtime_max_model_len", json!(core.runtime_max_model_len)),
            ("engine_type", json!(core.engine_type.value())),
        ];
        let mut gpt = model_cfg
            .get_object("gpt")
            .cloned()
            .ok_or_else(|| "model_cfg.gpt is missing".to_string())?;
        let gpt_pre = AttrDict::from_value(Value::Object(gpt.clone()));
        let max_nextn = get_max_nextn(&gpt_pre).map_err(|e| e.to_string())?;
        let nextn = Envs::dragha_engine_use_nextn_decode();
        if !(0..=max_nextn).contains(&nextn) {
            return Err(format!(
                "DRAGHAENGINE_USE_NEXTN_DECODE={nextn} outside the model's supported range [0, {max_nextn}] ({})",
                core.model
            ));
        }
        for (key, value) in runtime {
            gpt.insert(key.to_string(), value);
        }
        if let Some(ov) = overrides {
            for (k, v) in ov {
                if GPT_RUNTIME_ATTRS.contains(&k.as_str()) {
                    gpt.insert(k.clone(), v.clone());
                }
            }
        }
        let gpt_post = AttrDict::from_value(Value::Object(gpt.clone()));
        validate_candidate_block_capacity(&gpt_post, core.max_model_len)
            .map_err(|e| e.to_string())?;
        model_cfg.set("gpt", Value::Object(gpt));
        Ok(Self {
            core,
            model_cfg,
            architecture,
            dtype,
        })
    }

    /// `ModelConfig.__getstate__`: drop `model_cfg` (not serializable in
    /// Python) and keep only the runtime scalars needed to rebuild it.
    pub fn getstate(&self) -> Value {
        let c = &self.core;
        let mut state = Map::new();
        state.insert("model".into(), json!(c.model));
        state.insert("tokenizer".into(), json!(c.tokenizer));
        state.insert("trust_remote_code".into(), json!(c.trust_remote_code));
        state.insert("load_format".into(), json!(c.load_format));
        state.insert("seed".into(), json!(c.seed));
        state.insert(
            "revision".into(),
            match &c.revision {
                Some(v) => json!(v),
                None => Value::Null,
            },
        );
        state.insert(
            "tokenizer_revision".into(),
            match &c.tokenizer_revision {
                Some(v) => json!(v),
                None => Value::Null,
            },
        );
        state.insert("max_num_seqs".into(), json!(c.max_num_seqs));
        state.insert("max_model_len".into(), json!(c.max_model_len));
        state.insert(
            "max_num_batched_tokens".into(),
            json!(c.max_num_batched_tokens),
        );
        state.insert("ignore_len".into(), json!(c.ignore_len));
        state.insert("served_model_name".into(), json!(c.served_model_name));
        state.insert(
            "use_compressed_tokenizer".into(),
            json!(c.use_compressed_tokenizer),
        );
        state.insert(
            "engram_tokenizer".into(),
            match &c.engram_tokenizer {
                Some(v) => json!(v),
                None => Value::Null,
            },
        );
        state.insert("engine_type".into(), json!(c.engine_type.value()));
        let mut overrides = Map::new();
        if let Some(gpt) = self.model_cfg.get_object("gpt") {
            for key in GPT_RUNTIME_ATTRS {
                if let Some(v) = gpt.get(key) {
                    overrides.insert(key.to_string(), v.clone());
                }
            }
        }
        state.insert("_gpt_runtime_overrides".into(), Value::Object(overrides));
        Value::Object(state)
    }

    /// `ModelConfig.__setstate__`: reload `model_cfg` from the model dir and
    /// reapply the scalar overrides captured by `getstate`.
    pub fn setstate(state: &Value) -> Result<Self, String> {
        let obj = state
            .as_object()
            .ok_or_else(|| "state must be an object".to_string())?;
        let s = |k: &str| obj.get(k).ok_or_else(|| format!("missing state key {k:?}"));
        let opt_str = |k: &str| -> Result<Option<String>, String> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(st)) => Ok(Some(st.clone())),
                Some(_) => Err(format!("{k} must be a string or null")),
            }
        };
        let opt_i64 = |k: &str| -> Result<Option<i64>, String> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Number(n)) => n
                    .as_i64()
                    .map(Some)
                    .ok_or_else(|| format!("{k} must be an integer")),
                Some(_) => Err(format!("{k} must be an integer or null")),
            }
        };
        let model = s("model")?
            .as_str()
            .ok_or("model must be a string")?
            .to_string();
        let mut core = arg_utils::ModelConfig::new(
            &model,
            s("tokenizer")?
                .as_str()
                .ok_or("tokenizer must be a string")?,
            s("trust_remote_code")?
                .as_bool()
                .ok_or("trust_remote_code must be a bool")?,
            s("load_format")?
                .as_str()
                .ok_or("load_format must be a string")?,
            s("seed")?.as_i64().ok_or("seed must be an integer")?,
            s("max_num_seqs")?
                .as_i64()
                .ok_or("max_num_seqs must be an integer")?,
            opt_str("revision")?,
            opt_str("tokenizer_revision")?,
            opt_i64("max_model_len")?,
            opt_i64("max_num_batched_tokens")?,
            s("ignore_len")?
                .as_i64()
                .ok_or("ignore_len must be an integer")?,
            s("served_model_name")?
                .as_str()
                .ok_or("served_model_name must be a string")?,
            {
                let raw = s("engine_type")?
                    .as_i64()
                    .ok_or("engine_type must be an integer")?;
                let v = i32::try_from(raw)
                    .map_err(|_| format!("engine_type {raw} out of i32 range"))?;
                EngineType::from_i32(v)
            },
        )?;
        if let Some(v) = obj.get("use_compressed_tokenizer") {
            core.use_compressed_tokenizer = v
                .as_bool()
                .ok_or("use_compressed_tokenizer must be a bool")?;
        }
        if let Some(v) = obj.get("engram_tokenizer") {
            core.engram_tokenizer = match v {
                Value::Null => None,
                Value::String(st) => Some(st.clone()),
                _ => return Err("engram_tokenizer must be a string or null".to_string()),
            };
        }
        let mcfg = load_model_config(&model).map_err(|e| e.to_string())?;
        let overrides = obj.get("_gpt_runtime_overrides").and_then(Value::as_object);
        Self::from_model_cfg_with_overrides(core, mcfg, overrides)
    }

    /// `ModelConfig.get_vocab_size()`.
    pub fn get_vocab_size(&self) -> Option<i64> {
        self.model_cfg
            .get_object("gpt")
            .and_then(|gpt| gpt.get("vocab_size"))
            .and_then(Value::as_i64)
    }
}

/// `SchedulerConfig.__init__`. `EngineType` is fixed to `Normal` in the
/// Python signature; the engine config factory passes the engine type through
/// separately. Returns `Err` where Python raises `ValueError`.
pub fn new_scheduler_config(
    max_num_batched_tokens: Option<i64>,
    max_num_seqs: i64,
    max_model_len: i64,
    stop_preempted_request: bool,
    chunked_prefill: bool,
    prefill_attempt_interval: i64,
    prefill_any_attempt_interval: i64,
) -> Result<SchedulerConfig, String> {
    new_scheduler_config_with_mtp_dp_sync(
        max_num_batched_tokens,
        max_num_seqs,
        max_model_len,
        stop_preempted_request,
        chunked_prefill,
        prefill_attempt_interval,
        prefill_any_attempt_interval,
        None,
    )
}

/// `SchedulerConfig.__init__` with explicit optional `mtp_dp_sync_algorithm`.
#[allow(clippy::too_many_arguments)]
pub fn new_scheduler_config_with_mtp_dp_sync(
    max_num_batched_tokens: Option<i64>,
    max_num_seqs: i64,
    max_model_len: i64,
    stop_preempted_request: bool,
    chunked_prefill: bool,
    prefill_attempt_interval: i64,
    prefill_any_attempt_interval: i64,
    mtp_dp_sync_algorithm: Option<&str>,
) -> Result<SchedulerConfig, String> {
    if !stop_preempted_request {
        return Err(
            "Preemption recompute is disabled; stop_preempted_request must be True".to_string(),
        );
    }
    let mtp_dp_sync_algorithm = match mtp_dp_sync_algorithm {
        Some(algo) => algo.to_string(),
        None => Envs::dragha_engine_mtp_dp_sync_algorithm(),
    };
    if !matches!(
        mtp_dp_sync_algorithm.as_str(),
        "auto" | "simple" | "complex" | "disable"
    ) {
        return Err(format!(
            "Invalid MTP DP sync algorithm: {mtp_dp_sync_algorithm:?}"
        ));
    }
    let max_num_batched_tokens =
        get_max_num_batched_tokens(max_model_len, max_num_batched_tokens, max_num_seqs)?;
    if !chunked_prefill && max_num_batched_tokens < max_model_len {
        return Err(format!(
            "max_num_batched_tokens ({max_num_batched_tokens}) is smaller than max_model_len ({max_model_len})"
        ));
    }
    if prefill_attempt_interval < 1 {
        return Err(format!(
            "prefill_attempt_interval ({prefill_attempt_interval}) should be >= 1"
        ));
    }
    if prefill_any_attempt_interval < 1 {
        return Err(format!(
            "prefill_any_attempt_interval ({prefill_any_attempt_interval}) should be >= 1"
        ));
    }
    let to_i32 = |name: &str, v: i64| -> Result<i32, String> {
        i32::try_from(v).map_err(|_| format!("{name} ({v}) out of i32 range"))
    };
    let runtime_max_model_len = get_runtime_max_model_len(max_model_len);
    Ok(SchedulerConfig {
        max_model_len: to_i32("max_model_len", max_model_len)?,
        runtime_max_model_len: to_i32("runtime_max_model_len", runtime_max_model_len)?,
        max_num_batched_tokens: to_i32("max_num_batched_tokens", max_num_batched_tokens)?,
        max_num_seqs: to_i32("max_num_seqs", max_num_seqs)?,
        stop_preempted_request,
        chunked_prefill,
        engine_type: EngineType::Normal,
        prefill_attempt_interval: to_i32("prefill_attempt_interval", prefill_attempt_interval)?,
        prefill_any_attempt_interval: to_i32(
            "prefill_any_attempt_interval",
            prefill_any_attempt_interval,
        )?,
        mtp_dp_sync_algorithm,
    })
}

/// Defaults used by `environ.py` for the two prefill vote intervals.
pub fn default_prefill_intervals() -> (i64, i64) {
    (
        Envs::dragha_engine_prefill_attempt_interval(),
        Envs::dragha_engine_prefill_any_attempt_interval(),
    )
}

/// Return the decoder `gpt` config for `CacheEngine` layout and VRAM sizing.
///
/// When `include_mtp_qsa` is `true` and the config defines a Qwen4 hybrid
/// `layer_types` array matching `num_hidden_layers`, appends one extra
/// `"full_attention"` layer (`layer_id = num_hidden_layers`, `qsa_layer_idx =
/// N_full`) so Pool A (`k_cache`/`v_cache`/`idx_k_cache`) and Pool B
/// (`qsa_idx_tail`/`qsa_tail_len`) automatically allocate, clone, snapshot,
/// restore, and zero storage for the native Qwen4 MTP QSA layer.
pub fn cache_gpt_cfg_with_mtp(model_cfg: &AttrDict, include_mtp_qsa: bool) -> AttrDict {
    let mut gpt = crate::model_executor::model_loader::gpt_cfg(model_cfg);
    if !include_mtp_qsa {
        return gpt;
    }
    let Some(n_layers) = gpt.get_i64("num_hidden_layers").filter(|&n| n >= 0) else {
        return gpt;
    };
    let n_layers_usize = n_layers as usize;
    let Some(mut layer_types) = gpt.get_array("layer_types").cloned() else {
        return gpt;
    };
    if layer_types.len() != n_layers_usize {
        return gpt;
    }
    layer_types.push(Value::String("full_attention".to_string()));
    gpt.set("layer_types", Value::Array(layer_types));
    gpt.set("num_hidden_layers", json!(n_layers + 1));
    gpt
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn sample_config() -> Value {
        json!({
            "architectures": ["Qwen4MoeForCausalLM"],
            "model_type": "qwen4_moe",
            "dtype": "bfloat16",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "vocab_size": 1000,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.25,
            "hidden_act": "silu",
            "attention_bias": false,
            "attention_dropout": 0.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "max_position_embeddings": 512,
            "rope_theta": 10000000.0,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "mrope_section": [1, 1, 0],
                "mrope_interleaved": true
            },
            "output_gate_type": "sigmoid",
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 16,
            "ple_layer_ids": [2],
            "ple_embed_dim": 64,
            "ngram_size": 3,
            "split_ngram_parts": 4,
            "heads_per_ngram": 2,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 16,
            "norm_topk_prob": true,
            "quantization_config": {
                "quant_method": "fp8", "weight_block_size": [128, 128]
            }
        })
    }

    fn tmp_model(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dragha_engine_config_test_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&sample_config()).unwrap(),
        )
        .unwrap();
        dir
    }

    fn model_config(dir: &Path) -> ModelConfig {
        // NOTE: caller must hold `environment_test_lock` and pin
        // `DRAGHAENGINE_USE_NEXTN_DECODE=0` (no-MTP fixture supports only nextn 0).
        let path = dir.to_string_lossy();
        ModelConfig::new(
            &path,
            &path,
            false,
            "auto",
            0,
            16,
            None,
            None,
            Some(4096),
            None,
            -1,
            "dragha_engine-model",
            EngineType::Normal,
        )
        .unwrap()
    }

    #[test]
    fn model_config_loads_and_applies_runtime_overrides() {
        let _lock = crate::environ::environment_test_lock();
        let _restore =
            crate::environ::EnvironmentRestore::capture(&["DRAGHAENGINE_USE_NEXTN_DECODE"]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        crate::environ::Envs::refresh_cache();
        let dir = tmp_model("overrides");
        let cfg = model_config(&dir);
        assert_eq!(cfg.architecture, "Qwen4MoeForCausalLM");
        assert_eq!(cfg.dtype, "bfloat16");
        assert_eq!(cfg.get_vocab_size(), Some(1000));
        let gpt = cfg.model_cfg.get_object("gpt").unwrap();
        assert_eq!(gpt.get("max_num_seqs").and_then(Value::as_i64), Some(16));
        assert_eq!(gpt.get("engine_type").and_then(Value::as_i64), Some(0));
        assert_eq!(
            gpt.get("runtime_max_model_len").and_then(Value::as_i64),
            Some(get_runtime_max_model_len(4096))
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn getstate_setstate_roundtrip() {
        let _lock = crate::environ::environment_test_lock();
        let _restore =
            crate::environ::EnvironmentRestore::capture(&["DRAGHAENGINE_USE_NEXTN_DECODE"]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        crate::environ::Envs::refresh_cache();
        let dir = tmp_model("state");
        let cfg = model_config(&dir);
        let state = cfg.getstate();
        assert!(state.get("_gpt_runtime_overrides").is_some());
        assert!(state.get("model_cfg").is_none());
        let restored = ModelConfig::setstate(&state).unwrap();
        assert_eq!(restored.model, cfg.model);
        assert_eq!(restored.architecture, cfg.architecture);
        assert_eq!(restored.get_vocab_size(), Some(1000));
        assert_eq!(
            restored
                .model_cfg
                .get_object("gpt")
                .unwrap()
                .get("max_num_seqs")
                .and_then(Value::as_i64),
            Some(16)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn setstate_rejects_invalid_optional_types_and_accepts_null_or_absent() {
        let _lock = crate::environ::environment_test_lock();
        let _restore =
            crate::environ::EnvironmentRestore::capture(&["DRAGHAENGINE_USE_NEXTN_DECODE"]);
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        crate::environ::Envs::refresh_cache();
        let dir = tmp_model("state_types");
        let path = dir.to_string_lossy();
        let cfg = ModelConfig::new(
            &path,
            &path,
            false,
            "auto",
            0,
            16,
            Some("rev1".to_string()),
            None,
            Some(2048),
            None,
            -1,
            "dragha_engine-model",
            EngineType::Normal,
        )
        .unwrap();
        let base = cfg.getstate();

        for (key, bad_val) in [
            ("max_model_len", json!("bad")),
            ("max_model_len", json!(1.5)),
            ("max_num_batched_tokens", json!(true)),
            ("revision", json!(123)),
            ("tokenizer_revision", json!(false)),
        ] {
            let mut bad = base.clone();
            bad.as_object_mut()
                .unwrap()
                .insert(key.to_string(), bad_val);
            assert!(
                ModelConfig::setstate(&bad).is_err(),
                "expected Err for invalid {key}"
            );
        }

        let mut null_and_absent = base;
        let obj = null_and_absent.as_object_mut().unwrap();
        obj.insert("max_model_len".to_string(), Value::Null);
        obj.remove("max_num_batched_tokens");
        obj.remove("revision");
        let restored = ModelConfig::setstate(&null_and_absent).unwrap();
        assert_eq!(restored.core.max_model_len, 4096);
        assert_eq!(restored.core.revision, None);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cache_parallel_and_scheduler_validation() {
        let mut cache = CacheConfig::new(128, 0.9, 0).unwrap();
        assert!(cache.num_gpu_blocks.is_none());
        cache.num_gpu_blocks = Some(42);
        assert_eq!(cache.num_gpu_blocks, Some(42));
        assert!(CacheConfig::new(128, 1.5, 0).is_err());

        let parallel = ParallelConfig::new(0, 1, 1, 0, 0, 0, EngineType::Normal).unwrap();
        assert_eq!(parallel.data_parallel_size, 1);
        assert_eq!(parallel.world_size, 1);
        assert!(ParallelConfig::new(1, 1, 0, 1, 0, 0, EngineType::Normal).is_err());

        let sched = new_scheduler_config(None, 4, 2048, true, false, 70, 100).unwrap();
        assert_eq!(sched.max_model_len, 2048);
        assert_eq!(
            sched.runtime_max_model_len,
            get_runtime_max_model_len(2048) as i32
        );
        assert_eq!(
            sched.max_num_batched_tokens,
            get_max_num_batched_tokens(2048, None, 4).unwrap() as i32
        );
        assert!(new_scheduler_config(None, 4, 2048, false, false, 70, 100).is_err());
        assert!(new_scheduler_config(Some(1), 4, 2048, true, false, 70, 100).is_err());
        assert!(new_scheduler_config(None, 4, 2048, true, false, 0, 100).is_err());
        assert!(new_scheduler_config(None, 4, 2048, true, false, 70, 0).is_err());
        // With chunked prefill a small batched-token budget is legal.
        assert!(new_scheduler_config(Some(64), 4, 2048, true, true, 70, 100).is_ok());

        for valid in ["auto", "simple", "complex", "disable"] {
            let s = new_scheduler_config_with_mtp_dp_sync(
                None,
                4,
                2048,
                true,
                false,
                70,
                100,
                Some(valid),
            )
            .unwrap();
            assert_eq!(s.mtp_dp_sync_algorithm, valid);
        }
        assert!(new_scheduler_config_with_mtp_dp_sync(
            None,
            4,
            2048,
            true,
            false,
            70,
            100,
            Some("bogus"),
        )
        .is_err());
    }

    #[test]
    fn defaults_follow_env() {
        let (a, b) = default_prefill_intervals();
        assert!(a >= 1 && b >= 1);
        assert_eq!(GPT_RUNTIME_ATTRS.len(), 4);
    }

    #[test]
    fn nextn_bounds_checked_against_mtp_config() {
        let _lock = crate::environ::environment_test_lock();
        let _restore =
            crate::environ::EnvironmentRestore::capture(&["DRAGHAENGINE_USE_NEXTN_DECODE"]);
        std::env::remove_var("DRAGHAENGINE_USE_NEXTN_DECODE");
        Envs::refresh_cache();
        // No MTP config: get_max_nextn is 0, so only nextn=0 is accepted.
        // NOTE: the process default DRAGHAENGINE_USE_NEXTN_DECODE=5 also fails;
        // pin 0 explicitly for the positive case.
        let dir = tmp_model("nextn");
        let path = dir.to_string_lossy().to_string();
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "1");
        Envs::refresh_cache();
        assert!(ModelConfig::new(
            &path, &path, false, "auto", 0, 16, None, None, Some(4096), None, -1,
            "dragha_engine-model", EngineType::Normal,
        )
        .is_err());
        std::env::remove_var("DRAGHAENGINE_USE_NEXTN_DECODE");
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        Envs::refresh_cache();
        assert!(ModelConfig::new(
            &path, &path, false, "auto", 0, 16, None, None, Some(4096), None, -1,
            "dragha_engine-model", EngineType::Normal,
        )
        .is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cache_gpt_cfg_with_mtp_appends_11th_qsa_layer_and_budgets_pool_a_and_pool_b() {
        use crate::worker::cache_engine::{CacheEngine, GPUCacheInterface};

        let _lock = crate::environ::environment_test_lock();
        let _restore = crate::environ::EnvironmentRestore::capture(&[
            "DRAGHAENGINE_KV_CACHE_DTYPE",
            "DRAGHAENGINE_INDEX_KEY_DTYPE",
            "DRAGHAENGINE_SSM_DTYPE",
        ]);
        std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", "fp8");
        std::env::set_var("DRAGHAENGINE_INDEX_KEY_DTYPE", "int8");
        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", "fp32");
        Envs::refresh_cache();

        let layer_types: Vec<Value> = (0..40)
            .map(|i| {
                Value::String(
                    if i % 4 == 3 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                    .to_string(),
                )
            })
            .collect();
        let mut gpt_val = sample_config();
        let obj = gpt_val.as_object_mut().unwrap();
        obj.insert("hidden_size".into(), json!(2048));
        obj.insert("num_hidden_layers".into(), json!(40));
        obj.insert("vocab_size".into(), json!(248320));
        obj.insert("num_attention_heads".into(), json!(16));
        obj.insert("num_key_value_heads".into(), json!(2));
        obj.insert("head_dim".into(), json!(256));
        obj.insert("layer_types".into(), Value::Array(layer_types));
        obj.insert(
            "rope_parameters".into(),
            json!({
                "rope_theta": 10000000.0,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": true
            }),
        );
        obj.insert("linear_num_key_heads".into(), json!(16));
        obj.insert("linear_num_value_heads".into(), json!(32));
        obj.insert("linear_key_head_dim".into(), json!(128));
        obj.insert("linear_value_head_dim".into(), json!(128));
        obj.insert("indexer_n_heads".into(), json!(4));
        obj.insert("indexer_kv_heads".into(), json!(1));
        obj.insert("indexer_head_dim".into(), json!(128));
        obj.insert("indexer_budget".into(), json!(2048));
        obj.insert("hc_lowrank".into(), json!(256));
        obj.insert("ple_embed_dim".into(), json!(2048));
        obj.insert("split_ngram_parts".into(), json!(128));
        obj.insert("heads_per_ngram".into(), json!(8));
        obj.insert("num_experts".into(), json!(256));
        obj.insert("num_experts_per_tok".into(), json!(8));
        obj.insert("moe_intermediate_size".into(), json!(512));
        obj.insert("shared_expert_intermediate_size".into(), json!(512));

        let mut wrapped = AttrDict::new();
        wrapped.set("gpt", gpt_val);

        let base_gpt = cache_gpt_cfg_with_mtp(&wrapped, false);
        let mtp_gpt = cache_gpt_cfg_with_mtp(&wrapped, true);

        assert_eq!(base_gpt.get_i64("num_hidden_layers"), Some(40));
        assert_eq!(base_gpt.get_array("layer_types").unwrap().len(), 40);
        assert_eq!(mtp_gpt.get_i64("num_hidden_layers"), Some(41));
        let mtp_types = mtp_gpt.get_array("layer_types").unwrap();
        assert_eq!(mtp_types.len(), 41);
        assert_eq!(mtp_types[40].as_str(), Some("full_attention"));

        let base_block = CacheEngine::get_block_shape(&base_gpt, 64).unwrap();
        let mtp_block = CacheEngine::get_block_shape(&mtp_gpt, 64).unwrap();
        assert!(base_block > 0);
        // 10 QSA layers -> 11 QSA layers: exact 11/10 (+10%) Pool A block byte budget.
        assert_eq!(mtp_block * 10, base_block * 11);

        let base_iface = GPUCacheInterface::layout(&base_gpt, 64, 4, 8).unwrap();
        let mtp_iface = GPUCacheInterface::layout(&mtp_gpt, 64, 4, 8).unwrap();
        assert_eq!(base_iface.cache_list.len(), 40);
        assert_eq!(mtp_iface.cache_list.len(), 41);
        assert_eq!(mtp_iface.cache_list[40].qsa_layer_idx, Some(10));
        assert!(mtp_iface.cache_list[40].k_cache.is_some());
        assert!(mtp_iface.cache_list[40].v_cache.is_some());
        assert!(mtp_iface.cache_list[40].idx_k_cache.is_some());

        let (base_slots, base_state) = CacheEngine::get_state_shape(&base_gpt, 4).unwrap();
        let (mtp_slots, mtp_state) = CacheEngine::get_state_shape(&mtp_gpt, 4).unwrap();
        assert_eq!(base_slots, mtp_slots);
        // 1 extra QSA layer adds one qsa_idx_tail (3 * 256 * 2 B) + one qsa_tail_len (4 B).
        assert_eq!(mtp_state - base_state, 3 * 256 * 2 + 4);

        // Non-Qwen4 configs without `layer_types` are left untouched.
        let mut synthetic = AttrDict::new();
        synthetic.set("num_hidden_layers", json!(4));
        let synthetic_mtp = cache_gpt_cfg_with_mtp(&synthetic, true);
        assert_eq!(synthetic_mtp.get_i64("num_hidden_layers"), Some(4));
        assert!(synthetic_mtp.get_array("layer_types").is_none());
    }
}
