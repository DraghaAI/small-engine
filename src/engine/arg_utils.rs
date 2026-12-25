//! Ported from Python: `dragha_engine/engine/arg_utils.py`.
//!
//! Adaptations for this CPU-only, dependency-free crate:
//!
//! * Python dataclass defaults become [`Default`] / [`EngineArgs::new`];
//!   `__post_init__` keeps its name and is called by `new`. It still applies
//!   `os.environ.setdefault` semantics and calls `environ.rearm` (a no-op in
//!   the Rust `environ` port).
//! * `ModelConfig`, `CacheConfig` and `ParallelConfig` have no Rust
//!   equivalents in this crate, so minimal local structs mirror the fields
//!   computed by `dragha_engine/config.py`. Loading a HuggingFace `model_cfg`
//!   (`load_model_config`) is out of scope; callers supply the only two derived
//!   values actually used here through [`ModelMetadata`]
//!   (`resolved_tokens_per_block`, which is 128 in Python, and engram flags).
//! * `SchedulerConfig` is the existing
//!   [`crate::engine::scheduler::SchedulerConfig`] type, populated with the
//!   same derivations as Python's config class (assert/ValueError become
//!   `Err(String)`).
//! * Integer types are `i64` instead of Python `int`; config fields that are
//!   `i32` in the existing Rust scheduler config are cast at the boundary.

use crate::engine::engine_type::EngineType;
use crate::engine::scheduler::SchedulerConfig;
use crate::environ::{rearm, Envs};

/// `ModelMetadata` subset used by `create_engine_configs`. Python obtains it
/// from `ModelMetadata(model_config.model_cfg.gpt)`; that requires full HF
/// model config loading, which is not part of this crate.
#[derive(Clone, Debug, Default)]
pub struct ModelMetadata {
    /// `ModelMetadata.resolved_tokens_per_block` (128 in the Python source).
    pub resolved_tokens_per_block: i64,
    /// `engram_cfg` fields used below.
    pub engram_cfg: EngramCfg,
}

impl ModelMetadata {
    /// A metadata value with the Python default `resolved_tokens_per_block`.
    pub fn with_defaults() -> Self {
        Self {
            resolved_tokens_per_block: 128,
            engram_cfg: EngramCfg::default(),
        }
    }
}

/// `ModelMetadata.engram_cfg` subset (`AttrDict` in Python).
#[derive(Clone, Debug, Default)]
pub struct EngramCfg {
    pub enable_tokenizer_compression: bool,
    pub tokenizer_name_or_path: Option<String>,
}

/// `ModelConfig` subset built by `EngineArgs.create_engine_configs`.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub model: String,
    pub tokenizer: String,
    pub trust_remote_code: bool,
    pub load_format: String,
    pub seed: i64,
    pub max_num_seqs: i64,
    pub revision: Option<String>,
    pub tokenizer_revision: Option<String>,
    pub max_model_len: i64,
    pub runtime_max_model_len: i64,
    pub max_num_batched_tokens: i64,
    pub ignore_len: i64,
    pub served_model_name: String,
    pub use_compressed_tokenizer: bool,
    pub engram_tokenizer: Option<String>,
    pub engine_type: EngineType,
}

impl ModelConfig {
    /// Python `ModelConfig.__init__` (same positional order), minus HF model
    /// config loading. Returns `Err` where Python asserts / raises.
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
        let load_format = load_format.to_lowercase();
        if !matches!(load_format.as_str(), "auto" | "dummy" | "cuda") {
            return Err(format!("unsupported load_format: {load_format:?}"));
        }
        let max_model_len = max_model_len.unwrap_or(4096);
        let runtime_max_model_len = get_runtime_max_model_len(max_model_len);
        let max_num_batched_tokens =
            get_max_num_batched_tokens(max_model_len, max_num_batched_tokens, max_num_seqs)?;
        Ok(Self {
            model: model.to_string(),
            tokenizer: tokenizer.to_string(),
            trust_remote_code,
            load_format,
            seed,
            max_num_seqs,
            revision,
            tokenizer_revision,
            max_model_len,
            runtime_max_model_len,
            max_num_batched_tokens,
            ignore_len,
            served_model_name: served_model_name.to_string(),
            use_compressed_tokenizer: false,
            engram_tokenizer: Some(tokenizer.to_string()),
            engine_type,
        })
    }
}

/// `CacheConfig` subset built by `create_engine_configs`. Block counts are
/// filled in later by profiling in Python, hence `Option`.
#[derive(Clone, Debug)]
pub struct CacheConfig {
    pub block_size: i64,
    pub gpu_memory_utilization: f64,
    pub lookahead_tokens: i64,
    pub num_gpu_blocks: Option<i64>,
    pub num_state_seqs: Option<i64>,
    pub bytes_of_state_per_seqs: Option<i64>,
    pub bytes_per_block: Option<i64>,
    /// Whether hybrid multi-turn prefix caching will be enabled on this engine,
    /// allowing the worker VRAM planner to reserve GPU-resident Pool B snapshot
    /// slots upfront (eliminating synchronous PCIe host fallback).
    pub enable_prefix_caching: bool,
}

impl CacheConfig {
    pub fn new(
        block_size: i64,
        gpu_memory_utilization: f64,
        lookahead_tokens: i64,
    ) -> Result<Self, String> {
        if gpu_memory_utilization > 1.0 {
            return Err(format!(
                "GPU memory utilization must be less than 1.0. Got {gpu_memory_utilization}."
            ));
        }
        Ok(Self {
            block_size,
            gpu_memory_utilization,
            lookahead_tokens,
            num_gpu_blocks: None,
            num_state_seqs: None,
            bytes_of_state_per_seqs: None,
            bytes_per_block: None,
            enable_prefix_caching: crate::environ::Envs::dragha_engine_enable_prefix_cache(),
        })
    }
}

/// `ParallelConfig` subset built by `create_engine_configs` (mirrors
/// `dragha_engine/config.py`, including derived ranks and verification).
#[derive(Clone, Debug)]
pub struct ParallelConfig {
    pub data_parallel_size: i64,
    pub context_parallel_size: i64,
    pub expert_parallel_size: i64,
    pub engram_parallel_size: i64,
    pub engine_rank: i64,
    pub data_parallel_rank: i64,
    pub engine_group_rank: i64,
    pub model_parallel_size: i64,
    pub world_size: i64,
    pub engine_type: EngineType,
}

impl ParallelConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        data_parallel_size: i64,
        context_parallel_size: i64,
        expert_parallel_size: i64,
        engram_parallel_size: i64,
        engine_rank: i64,
        engine_group_rank: i64,
        engine_type: EngineType,
    ) -> Result<Self, String> {
        let data_parallel_size = if data_parallel_size == 0 {
            (expert_parallel_size / context_parallel_size).max(1)
        } else {
            data_parallel_size
        };
        let model_parallel_size = context_parallel_size;
        let engram_parallel_size = if engram_parallel_size == 0 {
            model_parallel_size * data_parallel_size
        } else {
            engram_parallel_size
        };
        let world_size = (model_parallel_size * data_parallel_size).max(engram_parallel_size);
        let data_parallel_rank = engine_rank % data_parallel_size;

        if expert_parallel_size <= 0 {
            return Err("expert_parallel_size must be > 0".to_string());
        }
        if (model_parallel_size * data_parallel_size) % expert_parallel_size != 0 {
            return Err("(model_parallel_size * data_parallel_size) must be divisible by expert_parallel_size".to_string());
        }
        if engram_parallel_size <= 0 {
            return Err("engram_parallel_size must be > 0".to_string());
        }
        if world_size % (model_parallel_size * data_parallel_size) != 0
            || world_size % engram_parallel_size != 0
        {
            return Err("world_size must be divisible by both parallel sizes".to_string());
        }
        if !(0..world_size / model_parallel_size).contains(&engine_rank) {
            return Err(format!(
                "engine_rank {engine_rank} out of range [0, {})",
                world_size / model_parallel_size
            ));
        }
        Ok(Self {
            data_parallel_size,
            context_parallel_size,
            expert_parallel_size,
            engram_parallel_size,
            engine_rank,
            data_parallel_rank,
            engine_group_rank,
            model_parallel_size,
            world_size,
            engine_type,
        })
    }
}

/// `config._get_runtime_max_model_len`.
pub fn get_runtime_max_model_len(max_model_len: i64) -> i64 {
    let nextn = Envs::dragha_engine_use_nextn_decode();
    let scheduler_overhead = nextn
        + if Envs::dragha_engine_zero_overhead_scheduling() {
            nextn + 1
        } else {
            0
        };
    let draft_overhead = nextn;
    max_model_len + scheduler_overhead + draft_overhead
}

/// `config._get_max_num_batched_tokens`.
pub fn get_max_num_batched_tokens(
    max_model_len: i64,
    max_num_batched_tokens: Option<i64>,
    max_num_seqs: i64,
) -> Result<i64, String> {
    let max_num_decoding_tokens = max_num_seqs * (1 + Envs::dragha_engine_use_nextn_decode());
    match max_num_batched_tokens {
        Some(v) => {
            if v < max_num_decoding_tokens {
                return Err(format!(
                    "max_num_batched_tokens ({v}) must be >= max_num_decoding_tokens ({max_num_decoding_tokens})"
                ));
            }
            Ok(v)
        }
        None => Ok(max_model_len.max(4096).max(max_num_decoding_tokens)),
    }
}

/// `EngineArgs`. Dataclass fields are public and keep their Python names and
/// defaults. Construct via [`EngineArgs::new`] to get `__post_init__`.
#[derive(Clone, Debug)]
pub struct EngineArgs {
    pub model: String,
    pub served_model_name: String,
    pub tokenizer: Option<String>,
    pub trust_remote_code: bool,
    pub load_format: String,
    pub seed: i64,
    pub max_model_len: Option<i64>,
    pub data_parallel_size: i64,
    pub context_parallel_size: i64,
    pub expert_parallel_size: i64,
    pub engram_parallel_size: i64,
    pub engine_rank: i64,
    pub engine_group_rank: i64,
    pub gpu_memory_utilization: f64,
    pub max_num_batched_tokens: Option<i64>,
    pub max_num_seqs: i64,
    pub disable_log_stats: bool,
    pub revision: Option<String>,
    pub tokenizer_revision: Option<String>,
    pub stop_preempted_request: bool,
    pub engine_type: EngineType,
    pub chunked_prefill: bool,
    pub ignore_len: i64,
    pub tokens_per_block: i64,
    pub lookahead_tokens: i64,
    pub offline_inference: bool,
}

impl Default for EngineArgs {
    fn default() -> Self {
        Self {
            model: String::new(),
            served_model_name: "dragha_engine-model".to_string(),
            tokenizer: None,
            trust_remote_code: false,
            load_format: "auto".to_string(),
            seed: 0,
            max_model_len: None,
            data_parallel_size: 0,
            context_parallel_size: 1,
            expert_parallel_size: 1,
            engram_parallel_size: 0,
            engine_rank: 0,
            engine_group_rank: 0,
            gpu_memory_utilization: 0.90,
            max_num_batched_tokens: None,
            max_num_seqs: 256,
            disable_log_stats: false,
            revision: None,
            tokenizer_revision: None,
            stop_preempted_request: true,
            engine_type: EngineType::Normal,
            chunked_prefill: false,
            ignore_len: 128 << 20,
            tokens_per_block: -1,
            lookahead_tokens: 0,
            offline_inference: false,
        }
    }
}

impl EngineArgs {
    /// Python dataclass constructor: fills defaults, then calls
    /// `__post_init__`.
    pub fn new(model: impl Into<String>) -> Self {
        let mut args = Self {
            model: model.into(),
            ..Self::default()
        };
        args.__post_init__();
        args
    }

    /// `EngineArgs.__post_init__`.
    pub fn __post_init__(&mut self) {
        if self.tokenizer.is_none() {
            self.tokenizer = Some(self.model.clone());
        }
        if std::env::var_os("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING").is_none() {
            std::env::set_var(
                "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
                if self.engine_type.default_zero_overhead_scheduling() {
                    "1"
                } else {
                    "0"
                },
            );
        }
        rearm("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        if std::env::var_os("DRAGHAENGINE_USE_MULTIMODAL_POOL").is_none() {
            std::env::set_var(
                "DRAGHAENGINE_USE_MULTIMODAL_POOL",
                if self.engine_type != EngineType::Completion {
                    "1"
                } else {
                    "0"
                },
            );
        }
        rearm("DRAGHAENGINE_USE_MULTIMODAL_POOL");
    }

    /// `EngineArgs.create_engine_configs()`.
    ///
    /// Python loads a model config and derives metadata from it; here the
    /// caller supplies [`ModelMetadata`]. Returns `Err` where Python asserts
    /// or raises `ValueError`.
    pub fn create_engine_configs(&self, metadata: &ModelMetadata) -> Result<EngineConfigs, String> {
        let tokenizer = self.tokenizer.clone().unwrap_or_else(|| self.model.clone());
        let model_config = ModelConfig::new(
            &self.model,
            &tokenizer,
            self.trust_remote_code,
            &self.load_format,
            self.seed,
            self.max_num_seqs,
            self.revision.clone(),
            self.tokenizer_revision.clone(),
            self.max_model_len,
            self.max_num_batched_tokens,
            self.ignore_len,
            &self.served_model_name,
            self.engine_type,
        )?;

        let resolved_tokens_per_block = metadata.resolved_tokens_per_block;
        if self.tokens_per_block != -1 && resolved_tokens_per_block != self.tokens_per_block {
            return Err(format!(
                "resolved_tokens_per_block={resolved_tokens_per_block} tokens_per_block={}",
                self.tokens_per_block
            ));
        }

        let mut model_config = model_config;
        if metadata.engram_cfg.enable_tokenizer_compression
            || metadata.engram_cfg.tokenizer_name_or_path.is_some()
        {
            // Python keys `engram_enabled` off the presence of `cfg.engram`;
            // the subset exposed here treats any engram field as enabled.
            model_config.use_compressed_tokenizer =
                metadata.engram_cfg.enable_tokenizer_compression;
            model_config.engram_tokenizer = metadata
                .engram_cfg
                .tokenizer_name_or_path
                .clone()
                .or(Some(tokenizer));
        }

        let cache_config = CacheConfig::new(
            resolved_tokens_per_block,
            self.gpu_memory_utilization,
            self.lookahead_tokens,
        )?;
        let parallel_config = ParallelConfig::new(
            self.data_parallel_size,
            self.context_parallel_size,
            self.expert_parallel_size,
            self.engram_parallel_size,
            self.engine_rank,
            self.engine_group_rank,
            self.engine_type,
        )?;
        let scheduler_config = SchedulerConfig {
            max_model_len: model_config.max_model_len as i32,
            runtime_max_model_len: model_config.runtime_max_model_len as i32,
            max_num_batched_tokens: model_config.max_num_batched_tokens as i32,
            max_num_seqs: self.max_num_seqs as i32,
            stop_preempted_request: self.stop_preempted_request,
            chunked_prefill: self.chunked_prefill,
            engine_type: self.engine_type,
            prefill_attempt_interval: Envs::dragha_engine_prefill_attempt_interval() as i32,
            prefill_any_attempt_interval: Envs::dragha_engine_prefill_any_attempt_interval() as i32,
            mtp_dp_sync_algorithm: Envs::dragha_engine_mtp_dp_sync_algorithm(),
        };
        Ok(EngineConfigs {
            model: model_config,
            cache: cache_config,
            parallel: parallel_config,
            scheduler: scheduler_config,
        })
    }
}

/// Result of `create_engine_configs()`: Python returns a 4-tuple.
#[derive(Clone, Debug)]
pub struct EngineConfigs {
    pub model: ModelConfig,
    pub cache: CacheConfig,
    pub parallel: ParallelConfig,
    pub scheduler: SchedulerConfig,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct Restore(Vec<(&'static str, Option<String>)>);
    impl Restore {
        fn capture(keys: &[&'static str]) -> Self {
            Self(
                keys.iter()
                    .map(|k| {
                        (
                            *k,
                            std::env::var_os(k).map(|v| v.to_string_lossy().into_owned()),
                        )
                    })
                    .collect(),
            )
        }
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            for (key, value) in &self.0 {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
            crate::environ::Envs::refresh_cache();
        }
    }

    #[test]
    fn defaults_and_post_init() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = Restore::capture(&[
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
            "DRAGHAENGINE_USE_MULTIMODAL_POOL",
        ]);
        std::env::remove_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING");
        std::env::remove_var("DRAGHAENGINE_USE_MULTIMODAL_POOL");
        crate::environ::Envs::refresh_cache();

        let args = EngineArgs::new("my-model");
        assert_eq!(args.model, "my-model");
        assert_eq!(args.tokenizer.as_deref(), Some("my-model"));
        assert_eq!(args.served_model_name, "dragha_engine-model");
        assert_eq!(args.load_format, "auto");
        assert_eq!(args.seed, 0);
        assert_eq!(args.data_parallel_size, 0);
        assert_eq!(args.context_parallel_size, 1);
        assert_eq!(args.expert_parallel_size, 1);
        assert_eq!(args.engram_parallel_size, 0);
        assert_eq!(args.max_num_seqs, 256);
        assert_eq!(args.gpu_memory_utilization, 0.90);
        assert_eq!(args.ignore_len, 128 << 20);
        assert_eq!(args.tokens_per_block, -1);
        assert!(args.stop_preempted_request);
        assert!(!args.chunked_prefill);
        assert!(!args.offline_inference);
        assert_eq!(
            std::env::var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING").unwrap(),
            "1"
        );
        assert_eq!(std::env::var("DRAGHAENGINE_USE_MULTIMODAL_POOL").unwrap(), "1");

        // setdefault: pre-existing values are preserved.
        std::env::set_var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "0");
        crate::environ::Envs::refresh_cache();
        let mut other = EngineArgs::new("m2");
        other.engine_type = EngineType::Completion;
        other.__post_init__();
        assert_eq!(
            std::env::var("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING").unwrap(),
            "0"
        );
    }

    #[test]
    fn create_engine_configs_defaults() {
        let args = EngineArgs::new("m");
        let configs = args
            .create_engine_configs(&ModelMetadata::with_defaults())
            .unwrap();
        assert_eq!(configs.model.max_model_len, 4096);
        assert_eq!(configs.model.tokenizer, "m");
        assert_eq!(configs.cache.block_size, 128);
        assert_eq!(configs.parallel.data_parallel_size, 1); // derived from dp=0
        assert_eq!(configs.parallel.world_size, 1);
        assert_eq!(configs.scheduler.max_num_seqs, 256);
        assert_eq!(
            configs.scheduler.max_num_batched_tokens as i64,
            configs.model.max_num_batched_tokens
        );
        assert!(configs.scheduler.stop_preempted_request);
        assert_eq!(
            configs.scheduler.mtp_dp_sync_algorithm,
            Envs::dragha_engine_mtp_dp_sync_algorithm()
        );
    }

    #[test]
    fn create_engine_configs_engram_and_validation() {
        let mut args = EngineArgs::new("m");
        args.tokens_per_block = 128;
        args.tokens_per_block = -1;
        let mut metadata = ModelMetadata::with_defaults();
        metadata.engram_cfg.enable_tokenizer_compression = true;
        metadata.engram_cfg.tokenizer_name_or_path = Some("compressed-tok".to_string());
        let configs = args.create_engine_configs(&metadata).unwrap();
        assert!(configs.model.use_compressed_tokenizer);
        assert_eq!(
            configs.model.engram_tokenizer.as_deref(),
            Some("compressed-tok")
        );

        args.tokens_per_block = 64;
        assert!(args.create_engine_configs(&metadata).is_err());
        args.tokens_per_block = -1;
        args.gpu_memory_utilization = 1.5;
        assert!(args.create_engine_configs(&metadata).is_err());
    }

    #[test]
    fn helper_derivations() {
        let nextn = Envs::dragha_engine_use_nextn_decode();
        assert!(get_runtime_max_model_len(100) >= 100 + 2 * nextn);
        assert_eq!(
            get_max_num_batched_tokens(100, None, 2).unwrap(),
            4096.max(2 * (1 + nextn))
        );
        assert!(get_max_num_batched_tokens(100, Some(1), 2).is_err());
    }
}
