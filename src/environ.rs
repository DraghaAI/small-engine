//! Centralized environment variable definitions with lock-free snapshot caching.
//!
//! Port of `dragha_engine/environ.py`. Each `DRAGHAENGINE_*` variable keeps its name,
//! default and parsing semantics (`_bool`, `_int`, `_float`, `_str`, `choice`,
//! `int_or_none`, `str_or_none`, and the custom parsers). Boolean parsing
//! accepts `0/1/false/true` (case-insensitive); `_FALSE = {"0","","false"}`,
//! `_TRUE = {"1","true"}`. Invalid values produce an error mentioning the
//! variable name.
//!
//! Reads are backed by a process-wide cached [`EnvsSnapshot`] published via an
//! `AtomicPtr`, eliminating `std::env::var` syscalls and heap allocations on hot
//! paths. Call [`Envs::refresh_cache`] (or [`rearm`] / [`rearm_all`]) after
//! mutating process environment variables at runtime or in tests.

use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

/// `DEFAULT_PREFILL_MAX_SUM_SEQLEN_K = 2 << 20` (`2_097_152`).
pub const DEFAULT_PREFILL_MAX_SUM_SEQLEN_K: i64 = 2 << 20;

/// Parse a boolean environment variable without heap allocation.
///
/// Accepts `0`, `""`, `false` (case-insensitive) as `false`, and `1`, `true`
/// (case-insensitive) as `true`.
pub fn parse_bool(v: Option<&str>, default: bool) -> Result<bool, String> {
    match v {
        None => Ok(default),
        Some(s) => {
            if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("false") {
                Ok(false)
            } else if s == "1" || s.eq_ignore_ascii_case("true") {
                Ok(true)
            } else {
                Err("expected one of '0', '1', 'false', 'true' (case-insensitive)".to_string())
            }
        }
    }
}

/// Parse an integer environment variable (`_int`).
pub fn parse_int(v: Option<&str>, default: i64) -> Result<i64, String> {
    match v {
        Some(s) => s.trim().parse::<i64>().map_err(|e| e.to_string()),
        None => Ok(default),
    }
}

/// Parse a floating-point environment variable (`_float`).
pub fn parse_float(v: Option<&str>, default: f64) -> Result<f64, String> {
    match v {
        Some(s) => s.trim().parse::<f64>().map_err(|e| e.to_string()),
        None => Ok(default),
    }
}

/// Parse a string environment variable (`_str`).
pub fn parse_str(v: Option<&str>, default: &str) -> String {
    v.map(str::to_string).unwrap_or_else(|| default.to_string())
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn wrap<T>(name: &str, r: Result<T, String>) -> Result<T, String> {
    r.map_err(|e| format!("{name}: {e}"))
}

fn try_bool(name: &str, default: bool) -> Result<bool, String> {
    wrap(name, parse_bool(env(name).as_deref(), default))
}

fn try_int(name: &str, default: i64) -> Result<i64, String> {
    wrap(name, parse_int(env(name).as_deref(), default))
}

fn try_float(name: &str, default: f64) -> Result<f64, String> {
    wrap(name, parse_float(env(name).as_deref(), default))
}

fn try_choice(name: &str, default: &str, choices: &[&str]) -> Result<String, String> {
    match env(name) {
        None => Ok(default.to_string()),
        Some(v) => {
            if choices.contains(&v.as_str()) {
                Ok(v)
            } else {
                Err(format!("{name}: '{v}', must be one of {choices:?}"))
            }
        }
    }
}

fn try_kv_cache_dtype() -> Result<String, String> {
    match env("DRAGHAENGINE_KV_CACHE_DTYPE") {
        None => Ok("fp8".to_string()),
        Some(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "bf16" | "bfloat16" => Ok("bf16".to_string()),
                "fp4" => Ok("fp4".to_string()),
                "nvfp4" => Ok("nvfp4".to_string()),
                "fp8" => Ok("fp8".to_string()),
                "fp8k_fp4v" | "fp8_k_fp4_v" | "fp8_k_nvfp4_v" => Ok("fp8k_fp4v".to_string()),
                _ => Err(format!(
                    r#"DRAGHAENGINE_KV_CACHE_DTYPE: '{value}', must be one of ["bf16", "fp4", "nvfp4", "fp8", "fp8k_fp4v"]"#
                )),
            }
        }
    }
}

fn try_ssm_dtype() -> Result<String, String> {
    match env("DRAGHAENGINE_SSM_DTYPE") {
        None => Ok("fp32".to_string()),
        Some(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "fp32" | "float32" | "f32" => Ok("fp32".to_string()),
                "bf16" | "bfloat16" => Ok("bf16".to_string()),
                "fp8" | "fp8_e4m3" => Ok("fp8".to_string()),
                _ => Err(format!(
                    r#"DRAGHAENGINE_SSM_DTYPE: '{value}', must be one of ["fp32", "bf16", "fp8"]"#
                )),
            }
        }
    }
}

fn try_qsa_skip_softmax_thresh() -> Result<f64, String> {
    let thresh = try_float("DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH", 0.0)?;
    if thresh.is_finite() && (0.0..=0.1).contains(&thresh) {
        Ok(thresh)
    } else {
        Err(format!(
            "DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH: {thresh}, must be finite and in [0.0, 0.1]"
        ))
    }
}

fn try_nvfp4_quant_mode() -> Result<String, String> {
    match env("DRAGHAENGINE_NVFP4_QUANT_MODE") {
        None => Ok("rtn".to_string()),
        Some(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "rtn" => Ok("rtn".to_string()),
                "4o6" | "four_over_six" | "4_over_6" => Ok("4o6".to_string()),
                "mse_sweep" | "sweep" => Ok("mse_sweep".to_string()),
                _ => Err(format!(
                    r#"DRAGHAENGINE_NVFP4_QUANT_MODE: '{value}', must be one of ["rtn", "4o6", "mse_sweep"]"#
                )),
            }
        }
    }
}

fn try_index_key_dtype() -> Result<String, String> {
    match env("DRAGHAENGINE_INDEX_KEY_DTYPE") {
        None => Ok("int8".to_string()),
        Some(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "bf16" | "bfloat16" => Ok("bf16".to_string()),
                "int8" => Ok("int8".to_string()),
                _ => Err(format!(
                    r#"DRAGHAENGINE_INDEX_KEY_DTYPE: '{value}', must be one of ["bf16", "int8"]"#
                )),
            }
        }
    }
}

fn try_ple_dtype() -> Result<String, String> {
    match env("DRAGHAENGINE_PLE_DTYPE") {
        None => Ok("nf4".to_string()),
        Some(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "fp8" => Ok("fp8".to_string()),
                "nf4" => Ok("nf4".to_string()),
                _ => Err(format!(
                    r#"DRAGHAENGINE_PLE_DTYPE: '{value}', must be one of ["fp8", "nf4"]"#
                )),
            }
        }
    }
}

fn try_mtp_spec_steps() -> Result<i64, String> {
    let steps = try_int("DRAGHAENGINE_MTP_SPEC_STEPS", 0)?;
    if (0..=4).contains(&steps) {
        Ok(steps)
    } else {
        Err(format!(
            "DRAGHAENGINE_MTP_SPEC_STEPS: {steps}, must be in 0..=4"
        ))
    }
}

fn try_mixed_prefill_decode() -> Result<bool, String> {
    match env("DRAGHAENGINE_MIXED_PREFILL_DECODE") {
        None => Ok(true),
        Some(v) => {
            let t = v.trim();
            if t.is_empty()
                || t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("no")
                || t.eq_ignore_ascii_case("off")
            {
                Ok(false)
            } else if t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("yes")
                || t.eq_ignore_ascii_case("on")
            {
                Ok(true)
            } else {
                Err(format!(
                    "DRAGHAENGINE_MIXED_PREFILL_DECODE: '{v}', expected boolean ('0'/'1'/'false'/'true'/'off'/'on')"
                ))
            }
        }
    }
}

fn try_max_top_logprobs() -> Result<i64, String> {
    let k = try_int("DRAGHAENGINE_MAX_TOP_LOGPROBS", 1024)?;
    Ok(if k > 0 {
        ((k - 1) / 8).saturating_add(1).saturating_mul(8)
    } else {
        k
    })
}

fn try_str(name: &str, default: &str) -> String {
    parse_str(env(name).as_deref(), default)
}

fn try_usize(name: &str, default: usize) -> Result<usize, String> {
    match env(name) {
        None => Ok(default),
        Some(v) => wrap(name, v.trim().parse::<usize>().map_err(|e| e.to_string())),
    }
}

fn try_positive_opt_usize(name: &str) -> Result<Option<usize>, String> {
    match env(name) {
        None => Ok(None),
        Some(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let parsed = wrap(name, trimmed.parse::<usize>().map_err(|e| e.to_string()))?;
            if parsed == 0 {
                return Err(format!("{name}: '0', must be a positive integer (> 0)"));
            }
            Ok(Some(parsed))
        }
    }
}

fn log_and_default<T>(res: Result<T, String>, default: T) -> T {
    match res {
        Ok(v) => v,
        Err(err) => {
            crate::logger::print_error_line(&format!(
                "invalid environment variable ({err}); falling back to default"
            ));
            default
        }
    }
}

fn try_fa4_rescale_threshold() -> Result<f64, String> {
    let v = try_float("DRAGHAENGINE_FA4_RESCALE_THRESHOLD", 8.0)?;
    if !v.is_finite() || !(0.0..=32.0).contains(&v) {
        return Err(format!(
            "DRAGHAENGINE_FA4_RESCALE_THRESHOLD: '{v}', must be finite in [0.0, 32.0]"
        ));
    }
    Ok(v)
}

fn try_prefix_cache_gpu_slots() -> Result<Option<usize>, String> {
    match env("DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS") {
        None => Ok(None),
        Some(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return Ok(None);
            }
            if trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("no")
            {
                return Ok(Some(0));
            }
            let parsed = trimmed.parse::<usize>().map_err(|_| {
                format!(
                    "DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS: '{value}', must be 'auto', 'off', or a non-negative integer"
                )
            })?;
            Ok(Some(parsed))
        }
    }
}

fn try_kv_grow_chunk_mb() -> Result<i64, String> {
    let v = try_int("DRAGHAENGINE_KV_GROW_CHUNK_MB", 512)?;
    if !(1..=16_384).contains(&v) {
        return Err(format!(
            "DRAGHAENGINE_KV_GROW_CHUNK_MB: '{v}', must be in [1, 16384] MiB"
        ));
    }
    Ok(v)
}

fn try_qsa_tiered_kv() -> Result<String, String> {
    match env("DRAGHAENGINE_QSA_TIERED_KV") {
        None => Ok("off".to_string()),
        Some(v) => {
            let normalized = v.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "" | "off" | "none" | "0" | "false" => Ok("off".to_string()),
                "ram" | "disk" | "auto" => Ok(normalized),
                _ => Err(format!(
                    r#"DRAGHAENGINE_QSA_TIERED_KV: '{v}', must be one of ["off", "ram", "disk", "auto"]"#
                )),
            }
        }
    }
}

fn try_qsa_hot_kv_mb() -> Result<i64, String> {
    let v = try_int("DRAGHAENGINE_QSA_HOT_KV_MB", 768)?;
    if !(1..=1_048_576).contains(&v) {
        return Err(format!(
            "DRAGHAENGINE_QSA_HOT_KV_MB: '{v}', must be in [1, 1048576] MiB"
        ));
    }
    Ok(v)
}

fn try_kv_disk_budget_mb() -> Result<i64, String> {
    let v = try_int("DRAGHAENGINE_KV_DISK_BUDGET_MB", 16_384)?;
    if !(0..=1_048_576).contains(&v) {
        return Err(format!(
            "DRAGHAENGINE_KV_DISK_BUDGET_MB: '{v}', must be in [0, 1048576] MiB"
        ));
    }
    Ok(v)
}

fn try_expert_residency() -> Result<f64, String> {
    let v = try_float("DRAGHAENGINE_EXPERT_RESIDENCY", 1.0)?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!(
            "DRAGHAENGINE_EXPERT_RESIDENCY: '{v}', must be finite in [0.0, 1.0]"
        ));
    }
    Ok(v)
}

fn try_yoco_mode() -> Result<YocoPrefillTruncationMode, String> {
    match env("DRAGHAENGINE_YOCO_PREFILL_TRUNCATION_MODE").as_deref() {
        None | Some("off") => Ok(YocoPrefillTruncationMode::Off),
        Some("mask") => Ok(YocoPrefillTruncationMode::Mask),
        Some("compact") => Ok(YocoPrefillTruncationMode::Compact),
        Some(other) => Err(format!(
            "DRAGHAENGINE_YOCO_PREFILL_TRUNCATION_MODE: '{other}', must be one of ('off', 'mask', 'compact')"
        )),
    }
}

/// YoCo prefill truncation mode (`choice` in Python).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YocoPrefillTruncationMode {
    Off,
    Mask,
    Compact,
}

#[cfg(test)]
pub fn environment_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|error| error.into_inner())
}

#[cfg(test)]
pub struct EnvironmentRestore(Vec<(&'static str, Option<String>)>);

#[cfg(test)]
impl EnvironmentRestore {
    pub fn capture(keys: &[&'static str]) -> Self {
        Self(
            keys.iter()
                .map(|key| {
                    (
                        *key,
                        std::env::var_os(key).map(|value| value.to_string_lossy().into_owned()),
                    )
                })
                .collect(),
        )
    }
}

#[cfg(test)]
impl Drop for EnvironmentRestore {
    fn drop(&mut self) {
        for (key, value) in &self.0 {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
        Envs::refresh_cache();
    }
}

/// Environment variables read directly by the C++ CUDA shims via
/// `std::getenv` (bypassing the Rust snapshot). Profile-implied values for
/// these keys are published into the process environment at capture time so
/// native kernels see the same resolution as Rust; explicit user values are
/// never overwritten, and profile-injected values are removed when the
/// profile is changed/unset.
const NATIVE_GETENV_KNOBS: &[&str] = &[
    "DRAGHAENGINE_SM100_PDL",
    "DRAGHAENGINE_PREFILL_MOE_TILE",
    "DRAGHAENGINE_PREFILL_ATTN_TILE",
    "DRAGHAENGINE_PREFILL_TC_OVERLAP",
    "DRAGHAENGINE_MOE_FP8_PREFILL_BM64",
    "DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT",
    "DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4",
    "DRAGHAENGINE_QSA_SELECT_1PASS",
    "DRAGHAENGINE_QSA_SCORE_ASYNC_K",
    "DRAGHAENGINE_QSA_SCORE_INT8_TC",
    "DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH",
    "DRAGHAENGINE_KV_FP4_ROTATE",
];

/// Keys currently present in the process env only because this resolver
/// injected them from the active profile (key, injected value).
static PROFILE_ENV_INJECTIONS: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());

fn clear_profile_env_injections() {
    let mut injections = PROFILE_ENV_INJECTIONS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for (key, value) in injections.drain(..) {
        if std::env::var(key).ok().as_deref() == Some(value.as_str()) {
            std::env::remove_var(key);
        }
    }
}

fn reconcile_profile_env_injections(resolved: &[(&'static str, &'static str)]) {
    let mut injections = PROFILE_ENV_INJECTIONS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    // Drop ownership of entries the user removed or explicitly overwrote.
    injections.retain(|(key, value)| {
        std::env::var(key).ok().as_deref() == Some(value.as_str())
    });
    // Remove stale profile-injected native knobs (profile changed/unset).
    injections.retain(|(key, value)| {
        let still_implied = resolved
            .iter()
            .any(|(k, v)| *k == *key && *v == value.as_str());
        if still_implied {
            true
        } else {
            std::env::remove_var(*key);
            false
        }
    });
    // Publish newly resolved native-only knobs so C++ getenv observes them.
    for &(key, value) in resolved {
        if !NATIVE_GETENV_KNOBS.contains(&key) {
            continue;
        }
        if injections.iter().any(|(k, _)| *k == key) {
            continue;
        }
        if std::env::var_os(key).is_none() {
            std::env::set_var(key, value);
            injections.push((key, value.to_string()));
        }
    }
}

/// WS6 deployment profile (`DRAGHAENGINE_PROFILE=perf|low-vram|multi-gpu`).
///
/// Capture-time transform only: the resolver fills profile-implied values
/// ONLY for knobs the user did not explicitly set in the process env, so
/// every explicit per-flag env var always wins over the profile. Unset /
/// empty / `off` / `baseline` parses to `None` and leaves the snapshot
/// byte-identical to today's defaults. `Envs::deployment_profile_summary`
/// re-derives the name at startup.
///
/// Native-read knobs (see `NATIVE_GETENV_KNOBS`) are also exported into the
/// process environment for the C++ shims. Prefill tile knobs are still only
/// implied as `auto`/`false` (= the C++ unset behavior); to actually choose
/// a numeric tile, set the env var explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeploymentProfile {
    Perf,
    LowVram,
    /// Multi-GPU profile targeting **all supported NVIDIA GPUs (sm75
    /// Turing / sm80 / sm89 / sm90 / sm100 / sm120; sm70 V100 is not
    /// supported — CUDA 13 dropped `compute_70`)**, scaling from one card to
    /// a fleet: `MULTI_GPU=auto` probes visible devices and the planner
    /// splits weights and KV cache evenly across GPUs via a PP/EP/TP mesh.
    /// With a single visible GPU (including old architectures) the auto mode
    /// degenerates to a single-device plan that the existing single-device
    /// CUDA path serves.
    /// Full `perf` quality/speed stack is implied so single-GPU old-arch runs
    /// stay fast; arch-sensitive knobs are no-ops or shim-guarded elsewhere
    /// (see the `MultiGpu` arm of `DeploymentProfile::implied` and the
    /// architecture support matrix in `docs/deployment-profiles.md`).
    MultiGpu,
}

impl DeploymentProfile {
    /// Parse `DRAGHAENGINE_PROFILE`: `None` = unset/off/baseline (no-op).
    pub fn parse(raw: &str) -> Result<Option<Self>, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "baseline" | "none" => Ok(None),
            "perf" => Ok(Some(Self::Perf)),
            "low-vram" | "low_vram" | "lowvram" => Ok(Some(Self::LowVram)),
            "multi-gpu" | "multi_gpu" | "multigpu" => Ok(Some(Self::MultiGpu)),
            other => Err(format!(
                "DRAGHAENGINE_PROFILE: '{other}', must be one of ('perf', 'low-vram', 'multi-gpu')"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Perf => "perf",
            Self::LowVram => "low-vram",
            Self::MultiGpu => "multi-gpu",
        }
    }

    /// Knob values this profile implies (applied only when unset).
    /// `perf` preserves original checkpoint weights (BF16 dense + FP8 MoE +
    /// FP8 PLE, zero online weight quantization) while enabling the
    /// FP4-KV / INT8-indexer / elastic-KV+reclaim / ZOS / mixed-prefill-decode /
    /// CUDA-graph stack; QSA tiered KV stays off by default because it adds
    /// per-layer host syncs and lowers decode throughput (explicit opt-in for
    /// RAM/disk fit scenarios). Explicit env overrides still win.
    fn implied(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Perf => &[
                ("DRAGHAENGINE_DENSE_FP8", "false"),
                ("DRAGHAENGINE_DENSE_NVFP4", "false"),
                ("DRAGHAENGINE_PREFILL_DENSE_MXFP8", "true"),
                ("DRAGHAENGINE_HC_SHARED_NVFP4", "false"),
                ("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "fp8"),
                ("DRAGHAENGINE_PLE_DTYPE", "fp8"),
                ("DRAGHAENGINE_SSM_DTYPE", "bf16"),
                ("DRAGHAENGINE_KV_CACHE_DTYPE", "fp4"),
                ("DRAGHAENGINE_INDEX_KEY_DTYPE", "int8"),
                ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "true"),
                ("DRAGHAENGINE_MIXED_PREFILL_DECODE", "true"),
                ("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS", "0"),
                ("DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS", "0"),
                ("DRAGHAENGINE_CUDA_GRAPH", "true"),
                ("DRAGHAENGINE_SM100_PDL", "true"),
                ("DRAGHAENGINE_SM100_MULTI_STREAM", "true"),
                ("DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING", "true"),
                ("DRAGHAENGINE_KV_ELASTIC_GROWTH", "true"),
                ("DRAGHAENGINE_KV_GROW_CHUNK_MB", "2048"),
                ("DRAGHAENGINE_KV_ELASTIC_RECLAIM", "true"),
                ("DRAGHAENGINE_QSA_TIERED_KV", "off"),
                ("DRAGHAENGINE_PREFILL_MOE_TILE", "auto"),
                ("DRAGHAENGINE_PREFILL_ATTN_TILE", "auto"),
                ("DRAGHAENGINE_PREFILL_TC_OVERLAP", "false"),
                ("DRAGHAENGINE_MULTI_GPU", "off"),
                ("DRAGHAENGINE_LOW_VRAM_PROFILE", "off"),
                ("DRAGHAENGINE_MTP_SPEC_STEPS", "2"),
                ("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH", "true"),
                ("DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4", "1"),
                ("DRAGHAENGINE_MOE_FP8_PREFILL_BM64", "1"),
                ("DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT", "3"),
                ("DRAGHAENGINE_QSA_SELECT_1PASS", "1"),
                ("DRAGHAENGINE_QSA_SCORE_ASYNC_K", "1"),
                ("DRAGHAENGINE_QSA_SCORE_INT8_TC", "1"),
            ],
            Self::LowVram => &[
                ("DRAGHAENGINE_DENSE_NVFP4", "true"),
                ("DRAGHAENGINE_PREFILL_DENSE_MXFP8", "false"),
                ("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "nvfp4"),
                ("DRAGHAENGINE_PLE_DTYPE", "nf4"),
                ("DRAGHAENGINE_PLE_STORAGE_TIER", "ram"),
                ("DRAGHAENGINE_KV_CACHE_DTYPE", "fp4"),
                ("DRAGHAENGINE_KV_ELASTIC_GROWTH", "true"),
                ("DRAGHAENGINE_KV_ELASTIC_RECLAIM", "true"),
                ("DRAGHAENGINE_QSA_TIERED_KV", "auto"),
                ("DRAGHAENGINE_ENABLE_VRAM_OFFLOAD", "true"),
                ("DRAGHAENGINE_LOW_VRAM_PROFILE", "auto"),
                ("DRAGHAENGINE_EXPERT_RESIDENCY", "0.75"),
                ("DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS", "0"),
                ("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH", "false"),
                ("DRAGHAENGINE_MULTI_GPU", "off"),
            ],
            Self::MultiGpu => &[
                ("DRAGHAENGINE_DENSE_FP8", "false"),
                ("DRAGHAENGINE_DENSE_NVFP4", "false"),
                ("DRAGHAENGINE_PREFILL_DENSE_MXFP8", "true"),
                ("DRAGHAENGINE_HC_SHARED_NVFP4", "false"),
                ("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "fp8"),
                ("DRAGHAENGINE_PLE_DTYPE", "fp8"),
                ("DRAGHAENGINE_SSM_DTYPE", "bf16"),
                ("DRAGHAENGINE_KV_CACHE_DTYPE", "fp4"),
                ("DRAGHAENGINE_INDEX_KEY_DTYPE", "int8"),
                ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "true"),
                ("DRAGHAENGINE_MIXED_PREFILL_DECODE", "true"),
                ("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS", "0"),
                ("DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS", "0"),
                ("DRAGHAENGINE_CUDA_GRAPH", "true"),
                ("DRAGHAENGINE_SM100_PDL", "true"),
                ("DRAGHAENGINE_SM100_MULTI_STREAM", "true"),
                ("DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING", "true"),
                ("DRAGHAENGINE_KV_ELASTIC_GROWTH", "true"),
                ("DRAGHAENGINE_KV_GROW_CHUNK_MB", "2048"),
                ("DRAGHAENGINE_KV_ELASTIC_RECLAIM", "true"),
                ("DRAGHAENGINE_QSA_TIERED_KV", "off"),
                ("DRAGHAENGINE_PREFILL_MOE_TILE", "auto"),
                ("DRAGHAENGINE_PREFILL_ATTN_TILE", "auto"),
                ("DRAGHAENGINE_PREFILL_TC_OVERLAP", "false"),
                // `auto` probes the
                // visible CUDA fleet and plans a PP/EP/TP split; with 1 GPU
                // (any supported arch, sm75+) the planner yields a
                // single-device plan.
                ("DRAGHAENGINE_MULTI_GPU", "auto"),
                ("DRAGHAENGINE_LOW_VRAM_PROFILE", "advisory"),
                // Arch-portability of the stack implied above:
                // - SM100_PDL: host dispatch in qwen_gemm_moe.cpp and
                //   qwen_attn_qsa.cu gates on compute major >= 9; device PTX
                //   waits are compiled out below __CUDA_ARCH__ 900, and
                //   qwen_common.cuh's qwen_pdl_enabled also checks the device
                //   compute major, so this is a safe no-op on sm75-sm89.
                // - SM100_MULTI_STREAM: captured only; no kernel/Rust consumer
                //   yet, so inert on every arch.
                // - SM100_CUDA_GRAPH_PADDING: Rust-side batch-to-bucket padding
                //   in cuda_graph_runner.rs; arch-agnostic.
                // - MOE_FP8_PREFILL_BM64: guarded to sm120 (major==12,
                //   minor==0) in qwen_gemm_moe.cpp; no-op elsewhere.
                // - QSA_SCORE_ASYNC_K: only dispatched for INT8 indexer in the
                //   tiled paged path gated on compute major >= 8; no-op on sm75.
                // - QSA_SELECT_1PASS: portable single-pass streaming top-k.
                // - MTP_SPEC_STEPS: Rust-side drafter depth; MTP head is used
                //   only when the checkpoint ships `mtp.layers.0.*` tensors.
                // - KV_CACHE_DTYPE=fp4: FP4 KV read/dequant kernels are
                //   compiled for sm80+ TC paths with software E2M1/FP8 decode
                //   fallbacks (sm75 runtime remains unvalidated; see docs
                //   matrix).
                ("DRAGHAENGINE_MTP_SPEC_STEPS", "2"),
                ("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH", "true"),
                ("DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4", "1"),
                ("DRAGHAENGINE_MOE_FP8_PREFILL_BM64", "1"),
                ("DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT", "3"),
                ("DRAGHAENGINE_QSA_SELECT_1PASS", "1"),
                ("DRAGHAENGINE_QSA_SCORE_ASYNC_K", "1"),
                ("DRAGHAENGINE_QSA_SCORE_INT8_TC", "1"),
            ],
        }
    }
}

/// Resolve a profile name to the (knob, value) pairs to apply: profile
/// implied values minus every knob `explicit` reports as user-set.
/// Pure (no env access) so tests can drive it with a closure.
pub fn resolve_profile(
    name: &str,
    explicit: &dyn Fn(&str) -> Option<String>,
) -> Result<Vec<(&'static str, &'static str)>, String> {
    let profile = match DeploymentProfile::parse(name)? {
        Some(p) => p,
        None => return Ok(Vec::new()),
    };
    Ok(profile
        .implied()
        .iter()
        .copied()
        .filter(|(k, _)| explicit(k).is_none())
        .collect())
}

/// Immutable snapshot of supported `DRAGHAENGINE_*` configuration knobs.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvsSnapshot {
    pub dragha_engine_accelerator: String,
    pub dragha_engine_compute_sum_smaller_probs: bool,
    pub dragha_engine_jit_cache_dir: Option<String>,
    pub dragha_engine_nccl_num_sms: i64,
    pub dragha_engine_rearrange_p2p_groups: i64,
    pub dragha_engine_override_num_extra_experts: i64,
    pub dragha_engine_moe_lb_stat_interval: i64,
    pub dragha_engine_prefill_max_sum_seqlen_k: i64,
    pub dragha_engine_use_nextn_decode: i64,
    pub dragha_engine_enable_mtp_varlen: bool,
    pub dragha_engine_mtp_dp_sync_algorithm: String,
    pub dragha_engine_max_backtracking_tokens: i64,
    pub dragha_engine_sampler_force_topk: i64,
    pub dragha_engine_max_top_logprobs: i64,
    pub dragha_engine_decode_token_blacklist: String,
    pub dragha_engine_enforce_eager: bool,
    pub dragha_engine_cudagraph_batch_size_interval: i64,
    pub dragha_engine_cuda_graph: bool,
    pub dragha_engine_decode_perf_cache_dir: Option<String>,
    pub dragha_engine_decode_perf_cache_ttl_sec: i64,
    pub dragha_engine_kv_block_allocator: String,
    pub dragha_engine_num_state_slots_ratio: f64,
    pub dragha_engine_prefill_store_extra_state: bool,
    pub dragha_engine_prefill_store_extra_size: i64,
    pub dragha_engine_xgrammar_debug: bool,
    pub dragha_engine_xgrammar_disable_cache: bool,
    pub dragha_engine_xgrammar_cache_limit_bytes: i64,
    pub dragha_engine_prefill_attempt_interval: i64,
    pub dragha_engine_prefill_any_attempt_interval: i64,
    pub dragha_engine_zero_overhead_scheduling: bool,
    pub dragha_engine_mixed_prefill_decode: bool,
    pub dragha_engine_logging_interval_step: i64,
    pub dragha_engine_ringbuffer_warning_interval: i64,
    pub dragha_engine_yoco_prefill_truncation_mode: YocoPrefillTruncationMode,
    pub dragha_engine_yoco_prefill_keep_tokens: i64,
    pub dragha_engine_profile_http_enable: bool,
    pub dragha_engine_profile_http_port_base: i64,
    pub dragha_engine_torch_profiler_dir: String,
    pub dragha_engine_sm100_cuda_graph_padding: bool,
    pub dragha_engine_sm100_multi_stream: bool,
    pub dragha_engine_sm100_pdl: bool,
    pub dragha_engine_moe_backend: String,
    pub dragha_engine_mtp_decode: i64,
    pub dragha_engine_enable_mtp: bool,
    pub dragha_engine_ple_on_gpu: bool,
    pub dragha_engine_ple_storage_tier: String,
    pub dragha_engine_ple_dtype: String,
    pub dragha_engine_vram_headroom_mb: i64,
    pub dragha_engine_enable_prefix_cache: bool,
    pub dragha_engine_prefix_cache_max_entries: Option<usize>,
    pub dragha_engine_prefix_cache_every_tokens: usize,
    /// `DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS`: GPU-resident Pool B snapshot slots
    /// for zero-PCIe async D2D prefix-cache capture/restore (`None` = auto,
    /// `Some(0)` = disabled / host fallback only, `Some(n)` = explicit count).
    pub dragha_engine_prefix_cache_gpu_slots: Option<usize>,
    /// `DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH`: pre-size MTP target-verify CUDA
    /// graph workspaces once for `max_num_seqs` instead of stepping 4 -> 16 -> 64,
    /// eliminating mid-traffic CUDA graph invalidation storms on high-VRAM GPUs.
    pub dragha_engine_mtp_prealloc_max_batch: bool,
    pub dragha_engine_decode_interleave_steps: usize,
    pub dragha_engine_decode_interleave_chunk_tokens: usize,
    pub dragha_engine_ssm_dtype: String,
    pub dragha_engine_kv_cache_dtype: String,
    pub dragha_engine_index_key_dtype: String,
    pub dragha_engine_moe_weight_dtype: String,
    pub dragha_engine_dense_fp8: bool,
    pub dragha_engine_dense_nvfp4: bool,
    /// `DRAGHAENGINE_PREFILL_DENSE_MXFP8`: build VRAM-cached SM120 MXFP8
    /// (`VEC32_UE8M0`) shadow weights for heavy BF16 attention projections
    /// and use them only for prefill (`M >= 256`), keeping exact BF16 for
    /// decode, `lm_head`, and hyper-connections (default `false`; enabled on
    /// `perf` and `multi-gpu` profiles).
    pub dragha_engine_prefill_dense_mxfp8: bool,
    /// `DRAGHAENGINE_DENSE_FP8_PACK`: direct-upload persisted FP8 block-128
    /// dense pack tensors (attn in/out projections + `lm_head`) when the
    /// checkpoint carries the converted-pack marker (default `false`).
    /// Only takes effect with `DRAGHAENGINE_DENSE_FP8=true` and
    /// `DRAGHAENGINE_DENSE_NVFP4=false`; otherwise the existing BF16 load
    /// path (runtime rowwise-FP8 quantization / NVFP4) is unchanged.
    pub dragha_engine_dense_fp8_pack: bool,
    pub dragha_engine_profile_decode_ops: bool,
    pub dragha_engine_attn_backend: String,
    pub dragha_engine_fa4_rescale_threshold: f64,
    pub dragha_engine_use_multimodal_pool: bool,
    pub dragha_engine_multimodal_pool_size_gb: i64,
    // -- Elastic KV, kernel levers, multi-GPU, deployment profiles --
    /// `DRAGHAENGINE_KV_ELASTIC_GROWTH`: back the paged KV pool with on-demand
    /// physical chunks (CUDA VMM) instead of pre-allocating the full
    /// VRAM-budget block count at startup (default `false`).
    pub dragha_engine_kv_elastic_growth: bool,
    /// `DRAGHAENGINE_KV_GROW_CHUNK_MB`: physical chunk size in MiB for elastic
    /// KV growth requests (default `512`).
    pub dragha_engine_kv_grow_chunk_mb: i64,
    /// `DRAGHAENGINE_KV_ELASTIC_RECLAIM`: automatically unmap unused elastic KV
    /// chunks back to the driver when idle (default `false`).
    pub dragha_engine_kv_elastic_reclaim: bool,
    /// `DRAGHAENGINE_QSA_TIERED_KV`: index-resident tiered QSA KV mode
    /// (`off` | `ram` | `disk` | `auto`; default `off`).
    pub dragha_engine_qsa_tiered_kv: String,
    /// `DRAGHAENGINE_QSA_HOT_KV_MB`: HBM budget for hot K/V blocks in tiered QSA
    /// KV mode (default `768` MiB).
    pub dragha_engine_qsa_hot_kv_mb: i64,
    /// `DRAGHAENGINE_KV_DISK_BUDGET_MB`: disk budget for cold KV spill
    /// (default `16384` MiB).
    pub dragha_engine_kv_disk_budget_mb: i64,
    /// `DRAGHAENGINE_HC_SHARED_NVFP4`: NVFP4 fused HC-mix and shared-expert
    /// decode kernels mirroring the dense NVFP4 scheme (default `false`).
    pub dragha_engine_hc_shared_nvfp4: bool,
    /// `DRAGHAENGINE_PREFILL_MOE_TILE`: routed-expert prefill TC tile family
    /// (`auto` | `64` | `128` | `256`; default `auto`).
    pub dragha_engine_prefill_moe_tile: String,
    /// `DRAGHAENGINE_PREFILL_ATTN_TILE`: QSA/FA4 prefill attention tile family
    /// (`auto` | `64` | `128`; default `auto`).
    pub dragha_engine_prefill_attn_tile: String,
    /// `DRAGHAENGINE_PREFILL_TC_OVERLAP`: overlap activation quantization with
    /// MoE TC prefill compute (default `false`).
    pub dragha_engine_prefill_tc_overlap: bool,
    /// `DRAGHAENGINE_MULTI_GPU`: multi-GPU fleet mode (`off` | `auto` | `<n>`;
    /// default `off`, which keeps the single-device path untouched).
    pub dragha_engine_multi_gpu: String,
    /// `DRAGHAENGINE_MULTI_GPU_STRATEGY`: mesh family override (`auto` | `pp` |
    /// `tp` | `ep` | `ppxtp` | `ppxep` | `tpxep` | `3d`; default `auto`).
    pub dragha_engine_multi_gpu_strategy: String,
    /// `DRAGHAENGINE_EXPERT_RESIDENCY`: fraction of routed experts kept
    /// VRAM-resident in multi-GPU plans (0.0–1.0; default `1.0`).
    pub dragha_engine_expert_residency: f64,
    /// Opt-in paper-derived performance extensions.
    pub dragha_engine_servecast_calib_path: Option<String>,
    pub dragha_engine_servecast_curve: bool,
    pub dragha_engine_servecast_admission_tpot_ms: Option<f64>,
    pub dragha_engine_servecast_gpu_sku: Option<String>,
    pub dragha_engine_servecast_precision: Option<String>,
    pub dragha_engine_servecast_weight_precision: Option<String>,
    pub dragha_engine_servecast_kv_precision: Option<String>,
    pub dragha_engine_servecast_clock_mhz: Option<f64>,
    pub dragha_engine_servecast_graph_batches: Option<String>,
    pub dragha_engine_servecast_eta_c: Option<f64>,
    pub dragha_engine_servecast_c0_cycles: Option<f64>,
    pub dragha_engine_servecast_cd_cycles: Option<f64>,
    pub dragha_engine_servecast_curve_context_tokens: Option<u64>,
    pub dragha_engine_fastmm: bool,
    pub dragha_engine_fastmm_calib_path: Option<String>,
    pub dragha_engine_fastmm_max_growth: f64,
    pub dragha_engine_fastmm_workspace_mb: i64,
    pub dragha_engine_fastmm_prescale: bool,
    /// VRAM-scarcity GPU+CPU/RAM/disk tandem offload settings.
    pub dragha_engine_enable_vram_offload: bool,
    pub dragha_engine_offload_ram_budget_gb: Option<f64>,
    pub dragha_engine_offload_disk_dir: Option<String>,
    /// `DRAGHAENGINE_LOW_VRAM_PROFILE`: low-VRAM planner mode (`off` | `advisory`
    /// | `auto`; default `off` = baseline behaviour unchanged).
    pub dragha_engine_low_vram_profile: String,
    /// `DRAGHAENGINE_DFLASH2_PATH`: optional local directory containing a DFlash 2
    /// block speculative drafter checkpoint (`config.json` + `model.safetensors`).
    pub dragha_engine_dflash2_path: Option<String>,
    /// `DRAGHAENGINE_MTP_SPEC_STEPS`: number of speculative draft steps for native
    /// Qwen4 MTP (`mtp.layers.0.*`, valid `0..=4`, default `0`; `perf` profile
    /// implies `2`).
    pub dragha_engine_mtp_spec_steps: i64,
    // -- ModelOpt runtime & quantization extensions --
    /// `DRAGHAENGINE_KV_FP4_ROTATE`: apply register-only 16-pt normalized
    /// Walsh-Hadamard rotation `H_16` to post-RoPE Q & K before FP4 KV packing
    /// (default `false`).
    pub dragha_engine_kv_fp4_rotate: bool,
    /// `DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH`: online FlashSkipSoftmax threshold
    /// in `[0.0, 0.1]` (`0.0` = disabled, default `0.0`).
    pub dragha_engine_qsa_skip_softmax_thresh: f64,
    /// `DRAGHAENGINE_SHARED_EXPERT_NVFP4`: quantize shared expert MLP to NVFP4
    /// independently of Hyper-Connection mixers (default `false`).
    pub dragha_engine_shared_expert_nvfp4: bool,
    /// `DRAGHAENGINE_GDN_AB_BF16`: keep `linear_attn.in_proj_a` and `in_proj_b`
    /// in BF16 even when dense quantization (`DENSE_NVFP4` / `DENSE_FP8`) is
    /// enabled (default `true`).
    pub dragha_engine_gdn_ab_bf16: bool,
    /// `DRAGHAENGINE_NVFP4_QUANT_MODE`: load-time NVFP4 quantization algorithm
    /// (`rtn` | `4o6` | `mse_sweep`, default `rtn`). `rtn` is optimal for
    /// data-free load-time quantization; `4o6` and `mse_sweep` are opt-in or
    /// intended for AWQ-calibrated ModelOpt export.
    pub dragha_engine_nvfp4_quant_mode: String,
    /// `DRAGHAENGINE_DFLASH2_FP8`: quantize 5-layer DFlash 2 draft attention/MLP
    /// weights to rowwise FP8 at load time (default `false`).
    pub dragha_engine_dflash2_fp8: bool,
    /// `DRAGHAENGINE_MTP_ADAPTIVE_K`: enable EMA acceptance-gated adaptive
    /// speculation depth `K_eff in 0..=MTP_SPEC_STEPS` (default `false`).
    pub dragha_engine_mtp_adaptive_k: bool,
    /// `DRAGHAENGINE_DRAFT_VOCAB_PATH`: optional path to frequency-calibrated
    /// `d2t.bin`/`d2t.json` hot-vocab draft `lm_head` map (default `None`).
    pub dragha_engine_draft_vocab_path: Option<String>,
}

impl EnvsSnapshot {
    /// Capture and strictly validate all supported `DRAGHAENGINE_*` environment variables.
    pub fn try_capture() -> Result<Self, String> {
        let dragha_engine_accelerator = try_str("DRAGHAENGINE_ACCELERATOR", "nvidia");
        let dragha_engine_use_nextn_decode = try_int("DRAGHAENGINE_USE_NEXTN_DECODE", 5)?;
        let raw_backtrack = try_int("DRAGHAENGINE_MAX_BACKTRACKING_TOKENS", 0)?;
        let dragha_engine_max_backtracking_tokens =
            raw_backtrack.max(dragha_engine_use_nextn_decode.saturating_add(1));

        let mut snap = Self {
            dragha_engine_accelerator,
            dragha_engine_compute_sum_smaller_probs: try_bool(
                "DRAGHAENGINE_COMPUTE_SUM_SMALLER_PROBS",
                false,
            )?,
            dragha_engine_jit_cache_dir: env("DRAGHAENGINE_JIT_CACHE_DIR"),
            dragha_engine_nccl_num_sms: try_int("DRAGHAENGINE_NCCL_NUM_SMS", 32)?,
            dragha_engine_rearrange_p2p_groups: try_int("DRAGHAENGINE_REARRANGE_P2P_GROUPS", 1)?,
            dragha_engine_override_num_extra_experts: try_int(
                "DRAGHAENGINE_OVERRIDE_NUM_EXTRA_EXPERTS",
                0,
            )?,
            dragha_engine_moe_lb_stat_interval: try_int("DRAGHAENGINE_MOE_LB_STAT_INTERVAL", 128)?,
            dragha_engine_prefill_max_sum_seqlen_k: try_int(
                "DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K",
                DEFAULT_PREFILL_MAX_SUM_SEQLEN_K,
            )?,
            dragha_engine_use_nextn_decode,
            dragha_engine_enable_mtp_varlen: try_bool("DRAGHAENGINE_ENABLE_MTP_VARLEN", false)?,
            dragha_engine_mtp_dp_sync_algorithm: try_choice(
                "DRAGHAENGINE_MTP_DP_SYNC_ALGORITHM",
                "auto",
                &["disable", "auto", "simple", "complex"],
            )?,
            dragha_engine_max_backtracking_tokens,
            dragha_engine_sampler_force_topk: try_int("DRAGHAENGINE_SAMPLER_FORCE_TOPK", 0)?,
            dragha_engine_max_top_logprobs: try_max_top_logprobs()?,
            dragha_engine_decode_token_blacklist: try_str("DRAGHAENGINE_DECODE_TOKEN_BLACKLIST", ""),
            dragha_engine_enforce_eager: try_bool("DRAGHAENGINE_ENFORCE_EAGER", false)?,
            dragha_engine_cudagraph_batch_size_interval: try_int(
                "DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL",
                8,
            )?,
            dragha_engine_cuda_graph: try_bool("DRAGHAENGINE_CUDA_GRAPH", true)?,
            dragha_engine_decode_perf_cache_dir: env("DRAGHAENGINE_DECODE_PERF_CACHE_DIR"),
            dragha_engine_decode_perf_cache_ttl_sec: try_int(
                "DRAGHAENGINE_DECODE_PERF_CACHE_TTL_SEC",
                60 * 60,
            )?,
            dragha_engine_kv_block_allocator: try_choice(
                "DRAGHAENGINE_KV_BLOCK_ALLOCATOR",
                "freelist",
                &["freelist", "buddy", "min_id"],
            )?,
            dragha_engine_num_state_slots_ratio: try_float("DRAGHAENGINE_NUM_STATE_SLOTS_RATIO", 1.2)?,
            dragha_engine_prefill_store_extra_state: try_bool(
                "DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE",
                false,
            )?,
            dragha_engine_prefill_store_extra_size: try_int("DRAGHAENGINE_PREFILL_STORE_EXTRA_SIZE", 128)?,
            dragha_engine_xgrammar_debug: try_bool("DRAGHAENGINE_XGRAMMAR_DEBUG", false)?,
            dragha_engine_xgrammar_disable_cache: try_bool("DRAGHAENGINE_XGRAMMAR_DISABLE_CACHE", false)?,
            dragha_engine_xgrammar_cache_limit_bytes: try_int(
                "DRAGHAENGINE_XGRAMMAR_CACHE_LIMIT_BYTES",
                10 * 1024 * 1024 * 1024,
            )?,
            dragha_engine_prefill_attempt_interval: try_int("DRAGHAENGINE_PREFILL_ATTEMPT_INTERVAL", 70)?,
            dragha_engine_prefill_any_attempt_interval: try_int(
                "DRAGHAENGINE_PREFILL_ANY_ATTEMPT_INTERVAL",
                100,
            )?,
            dragha_engine_zero_overhead_scheduling: try_bool(
                "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
                true,
            )?,
            dragha_engine_mixed_prefill_decode: try_mixed_prefill_decode()?,
            dragha_engine_logging_interval_step: try_int("DRAGHAENGINE_LOGGING_INTERVAL_STEP", 100)?,
            dragha_engine_ringbuffer_warning_interval: try_int(
                "DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL",
                60,
            )?,
            dragha_engine_yoco_prefill_truncation_mode: try_yoco_mode()?,
            dragha_engine_yoco_prefill_keep_tokens: try_int("DRAGHAENGINE_YOCO_PREFILL_KEEP_TOKENS", 0)?,
            dragha_engine_profile_http_enable: try_bool("DRAGHAENGINE_PROFILE_HTTP_ENABLE", false)?,
            dragha_engine_profile_http_port_base: try_int("DRAGHAENGINE_PROFILE_HTTP_PORT_BASE", 6070)?,
            dragha_engine_torch_profiler_dir: try_str("DRAGHAENGINE_TORCH_PROFILER_DIR", "/tmp"),
            dragha_engine_sm100_cuda_graph_padding: try_bool(
                "DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING",
                true,
            )?,
            dragha_engine_sm100_multi_stream: try_bool("DRAGHAENGINE_SM100_MULTI_STREAM", true)?,
            dragha_engine_sm100_pdl: try_bool("DRAGHAENGINE_SM100_PDL", true)?,
            dragha_engine_moe_backend: try_str("DRAGHAENGINE_MOE_BACKEND", "auto"),
            dragha_engine_mtp_decode: try_int("DRAGHAENGINE_MTP_DECODE", 1)?,
            dragha_engine_enable_mtp: try_bool("DRAGHAENGINE_ENABLE_MTP", false)?,
            dragha_engine_ple_on_gpu: try_bool("DRAGHAENGINE_PLE_ON_GPU", false)?,
            dragha_engine_ple_storage_tier: try_choice(
                "DRAGHAENGINE_PLE_STORAGE_TIER",
                "ram",
                &["auto", "ram", "disk", "gpu"],
            )?,
            dragha_engine_ple_dtype: try_ple_dtype()?,
            dragha_engine_vram_headroom_mb: try_int("DRAGHAENGINE_VRAM_HEADROOM_MB", 0)?,
            dragha_engine_enable_prefix_cache: try_bool("DRAGHAENGINE_ENABLE_PREFIX_CACHE", false)?,
            dragha_engine_prefix_cache_max_entries: try_positive_opt_usize(
                "DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES",
            )?,
            dragha_engine_prefix_cache_every_tokens: try_usize(
                "DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS",
                8192,
            )?,
            dragha_engine_prefix_cache_gpu_slots: try_prefix_cache_gpu_slots()?,
            dragha_engine_mtp_prealloc_max_batch: try_bool(
                "DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH",
                false,
            )?,
            dragha_engine_decode_interleave_steps: try_usize("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS", 8)?,
            dragha_engine_decode_interleave_chunk_tokens: try_usize(
                "DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS",
                4096,
            )?,
            dragha_engine_ssm_dtype: try_ssm_dtype()?,
            dragha_engine_kv_cache_dtype: try_kv_cache_dtype()?,
            dragha_engine_index_key_dtype: try_index_key_dtype()?,
            dragha_engine_moe_weight_dtype: try_choice(
                "DRAGHAENGINE_MOE_WEIGHT_DTYPE",
                "fp8",
                &["fp8", "nvfp4"],
            )?,
            dragha_engine_dense_fp8: try_bool("DRAGHAENGINE_DENSE_FP8", true)?,
            dragha_engine_dense_nvfp4: try_bool("DRAGHAENGINE_DENSE_NVFP4", false)?,
            dragha_engine_prefill_dense_mxfp8: try_bool("DRAGHAENGINE_PREFILL_DENSE_MXFP8", false)?,
            dragha_engine_dense_fp8_pack: try_bool("DRAGHAENGINE_DENSE_FP8_PACK", false)?,
            dragha_engine_profile_decode_ops: try_bool("DRAGHAENGINE_PROFILE_DECODE_OPS", false)?,
            dragha_engine_attn_backend: try_choice(
                "DRAGHAENGINE_ATTN_BACKEND",
                "auto",
                &["auto", "fa4", "qsa", "cpu_fa4"],
            )?,
            dragha_engine_fa4_rescale_threshold: try_fa4_rescale_threshold()?,
            dragha_engine_use_multimodal_pool: try_bool("DRAGHAENGINE_USE_MULTIMODAL_POOL", false)?,
            dragha_engine_multimodal_pool_size_gb: try_int("DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB", 8)?,
            dragha_engine_kv_elastic_growth: try_bool("DRAGHAENGINE_KV_ELASTIC_GROWTH", false)?,
            dragha_engine_kv_grow_chunk_mb: try_kv_grow_chunk_mb()?,
            dragha_engine_kv_elastic_reclaim: try_bool("DRAGHAENGINE_KV_ELASTIC_RECLAIM", false)?,
            dragha_engine_qsa_tiered_kv: try_qsa_tiered_kv()?,
            dragha_engine_qsa_hot_kv_mb: try_qsa_hot_kv_mb()?,
            dragha_engine_kv_disk_budget_mb: try_kv_disk_budget_mb()?,
            dragha_engine_hc_shared_nvfp4: try_bool("DRAGHAENGINE_HC_SHARED_NVFP4", false)?,
            dragha_engine_prefill_moe_tile: try_str("DRAGHAENGINE_PREFILL_MOE_TILE", "auto"),
            dragha_engine_prefill_attn_tile: try_str("DRAGHAENGINE_PREFILL_ATTN_TILE", "auto"),
            dragha_engine_prefill_tc_overlap: try_bool("DRAGHAENGINE_PREFILL_TC_OVERLAP", false)?,
            dragha_engine_multi_gpu: try_str("DRAGHAENGINE_MULTI_GPU", "off"),
            dragha_engine_multi_gpu_strategy: try_choice(
                "DRAGHAENGINE_MULTI_GPU_STRATEGY",
                "auto",
                &["auto", "pp", "tp", "ep", "ppxtp", "ppxep", "tpxep", "3d"],
            )?,
            dragha_engine_expert_residency: try_expert_residency()?,
            dragha_engine_servecast_calib_path: env("DRAGHAENGINE_SERVECAST_CALIB_PATH"),
            dragha_engine_servecast_curve: try_bool("DRAGHAENGINE_SERVECAST_CURVE", false)?,
            dragha_engine_servecast_admission_tpot_ms: env("DRAGHAENGINE_SERVECAST_ADMISSION_TPOT_MS")
                .map(|_| try_float("DRAGHAENGINE_SERVECAST_ADMISSION_TPOT_MS", 0.0))
                .transpose()?,
            dragha_engine_servecast_gpu_sku: env("DRAGHAENGINE_SERVECAST_GPU_SKU"),
            dragha_engine_servecast_precision: env("DRAGHAENGINE_SERVECAST_PRECISION"),
            dragha_engine_servecast_weight_precision: env("DRAGHAENGINE_SERVECAST_WEIGHT_PRECISION"),
            dragha_engine_servecast_kv_precision: env("DRAGHAENGINE_SERVECAST_KV_PRECISION"),
            dragha_engine_servecast_clock_mhz: env("DRAGHAENGINE_SERVECAST_CLOCK_MHZ")
                .map(|_| try_float("DRAGHAENGINE_SERVECAST_CLOCK_MHZ", 0.0))
                .transpose()?,
            dragha_engine_servecast_graph_batches: env("DRAGHAENGINE_SERVECAST_GRAPH_BATCHES"),
            dragha_engine_servecast_eta_c: env("DRAGHAENGINE_SERVECAST_ETA_C")
                .map(|_| try_float("DRAGHAENGINE_SERVECAST_ETA_C", 0.0))
                .transpose()?,
            dragha_engine_servecast_c0_cycles: env("DRAGHAENGINE_SERVECAST_C0_CYCLES")
                .map(|_| try_float("DRAGHAENGINE_SERVECAST_C0_CYCLES", 0.0))
                .transpose()?,
            dragha_engine_servecast_cd_cycles: env("DRAGHAENGINE_SERVECAST_CD_CYCLES")
                .map(|_| try_float("DRAGHAENGINE_SERVECAST_CD_CYCLES", 0.0))
                .transpose()?,
            dragha_engine_servecast_curve_context_tokens: env(
                "DRAGHAENGINE_SERVECAST_CURVE_CONTEXT_TOKENS",
            )
            .map(|value| {
                wrap(
                    "DRAGHAENGINE_SERVECAST_CURVE_CONTEXT_TOKENS",
                    value
                        .trim()
                        .parse::<u64>()
                        .map_err(|error| error.to_string()),
                )
            })
            .transpose()?,
            dragha_engine_fastmm: try_bool("DRAGHAENGINE_FASTMM", false)?,
            dragha_engine_fastmm_calib_path: env("DRAGHAENGINE_FASTMM_CALIB_PATH"),
            dragha_engine_fastmm_max_growth: try_float("DRAGHAENGINE_FASTMM_MAX_GROWTH", 1.0)?,
            dragha_engine_fastmm_workspace_mb: try_int("DRAGHAENGINE_FASTMM_WORKSPACE_MB", 512)?,
            dragha_engine_fastmm_prescale: try_bool("DRAGHAENGINE_FASTMM_PRESCALE", false)?,
            dragha_engine_enable_vram_offload: try_bool("DRAGHAENGINE_ENABLE_VRAM_OFFLOAD", false)?,
            dragha_engine_offload_ram_budget_gb: env("DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB")
                .map(|_| try_float("DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB", 0.0))
                .transpose()?,
            dragha_engine_offload_disk_dir: env("DRAGHAENGINE_OFFLOAD_DISK_DIR"),
            dragha_engine_low_vram_profile: try_choice(
                "DRAGHAENGINE_LOW_VRAM_PROFILE",
                "off",
                &["off", "advisory", "auto"],
            )?,
            dragha_engine_dflash2_path: env("DRAGHAENGINE_DFLASH2_PATH")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            dragha_engine_mtp_spec_steps: try_mtp_spec_steps()?,
            dragha_engine_kv_fp4_rotate: try_bool("DRAGHAENGINE_KV_FP4_ROTATE", false)?,
            dragha_engine_qsa_skip_softmax_thresh: try_qsa_skip_softmax_thresh()?,
            dragha_engine_shared_expert_nvfp4: try_bool("DRAGHAENGINE_SHARED_EXPERT_NVFP4", false)?,
            dragha_engine_gdn_ab_bf16: try_bool("DRAGHAENGINE_GDN_AB_BF16", true)?,
            dragha_engine_nvfp4_quant_mode: try_nvfp4_quant_mode()?,
            dragha_engine_dflash2_fp8: try_bool("DRAGHAENGINE_DFLASH2_FP8", false)?,
            dragha_engine_mtp_adaptive_k: try_bool("DRAGHAENGINE_MTP_ADAPTIVE_K", false)?,
            dragha_engine_draft_vocab_path: env("DRAGHAENGINE_DRAFT_VOCAB_PATH")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        };
        snap.apply_deployment_profile()?;
        Ok(snap)
    }

    /// WS6: fill profile-implied values for knobs absent from the process
    /// env. Runs on BOTH capture paths so strict and lenient snapshots
    /// honour `DRAGHAENGINE_PROFILE` identically. Errors only on an invalid
    /// profile name, before any field is written.
    pub fn apply_deployment_profile(&mut self) -> Result<(), String> {
        let raw = match env("DRAGHAENGINE_PROFILE") {
            None => {
                clear_profile_env_injections();
                return Ok(());
            }
            Some(v) => v,
        };
        let profile = match DeploymentProfile::parse(&raw) {
            Ok(Some(p)) => p,
            Ok(None) => {
                clear_profile_env_injections();
                return Ok(());
            }
            Err(err) => {
                clear_profile_env_injections();
                return Err(err);
            }
        };
        // A value we injected earlier for the active profile is not a user
        // explicit override; treat it as unset for resolution so profile
        // changes/refresh reconcile cleanly.
        let explicit = |k: &str| {
            let current = env(k)?;
            let injected = PROFILE_ENV_INJECTIONS
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .iter()
                .any(|(ik, iv)| *ik == k && *iv == current);
            if injected {
                None
            } else {
                Some(current)
            }
        };
        let resolved = resolve_profile(profile.as_str(), &explicit)?;
        for &(key, value) in &resolved {
            match key {
                "DRAGHAENGINE_DENSE_FP8" => self.dragha_engine_dense_fp8 = value == "true",
                "DRAGHAENGINE_DENSE_NVFP4" => self.dragha_engine_dense_nvfp4 = value == "true",
                "DRAGHAENGINE_PREFILL_DENSE_MXFP8" => {
                    self.dragha_engine_prefill_dense_mxfp8 = value == "true"
                }
                "DRAGHAENGINE_MOE_WEIGHT_DTYPE" => {
                    self.dragha_engine_moe_weight_dtype = value.to_string()
                }
                "DRAGHAENGINE_PLE_DTYPE" => self.dragha_engine_ple_dtype = value.to_string(),
                "DRAGHAENGINE_SSM_DTYPE" => self.dragha_engine_ssm_dtype = value.to_string(),
                "DRAGHAENGINE_KV_CACHE_DTYPE" => self.dragha_engine_kv_cache_dtype = value.to_string(),
                "DRAGHAENGINE_INDEX_KEY_DTYPE" => self.dragha_engine_index_key_dtype = value.to_string(),
                "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING" => {
                    self.dragha_engine_zero_overhead_scheduling = value == "true"
                }
                "DRAGHAENGINE_MIXED_PREFILL_DECODE" => {
                    self.dragha_engine_mixed_prefill_decode = value == "true"
                }
                "DRAGHAENGINE_DECODE_INTERLEAVE_STEPS" => {
                    self.dragha_engine_decode_interleave_steps = value.parse().unwrap_or(0)
                }
                "DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS" => {
                    self.dragha_engine_decode_interleave_chunk_tokens = value.parse().unwrap_or(0)
                }
                "DRAGHAENGINE_CUDA_GRAPH" => self.dragha_engine_cuda_graph = value == "true",
                "DRAGHAENGINE_SM100_PDL" => self.dragha_engine_sm100_pdl = value == "true",
                "DRAGHAENGINE_SM100_MULTI_STREAM" => {
                    self.dragha_engine_sm100_multi_stream = value == "true"
                }
                "DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING" => {
                    self.dragha_engine_sm100_cuda_graph_padding = value == "true"
                }
                "DRAGHAENGINE_KV_ELASTIC_GROWTH" => {
                    self.dragha_engine_kv_elastic_growth = value == "true"
                }
                "DRAGHAENGINE_KV_GROW_CHUNK_MB" => {
                    self.dragha_engine_kv_grow_chunk_mb = value.parse().unwrap_or(512)
                }
                "DRAGHAENGINE_KV_ELASTIC_RECLAIM" => {
                    self.dragha_engine_kv_elastic_reclaim = value == "true"
                }
                "DRAGHAENGINE_QSA_TIERED_KV" => {
                    self.dragha_engine_qsa_tiered_kv = value.to_string()
                }
                "DRAGHAENGINE_QSA_HOT_KV_MB" => {
                    self.dragha_engine_qsa_hot_kv_mb = value.parse().unwrap_or(768)
                }
                "DRAGHAENGINE_KV_DISK_BUDGET_MB" => {
                    self.dragha_engine_kv_disk_budget_mb = value.parse().unwrap_or(16_384)
                }
                "DRAGHAENGINE_HC_SHARED_NVFP4" => {
                    self.dragha_engine_hc_shared_nvfp4 = value == "true"
                }
                "DRAGHAENGINE_PREFILL_MOE_TILE" => {
                    self.dragha_engine_prefill_moe_tile = value.to_string()
                }
                "DRAGHAENGINE_PREFILL_ATTN_TILE" => {
                    self.dragha_engine_prefill_attn_tile = value.to_string()
                }
                "DRAGHAENGINE_PREFILL_TC_OVERLAP" => {
                    self.dragha_engine_prefill_tc_overlap = value == "true"
                }
                "DRAGHAENGINE_MULTI_GPU" => self.dragha_engine_multi_gpu = value.to_string(),
                "DRAGHAENGINE_EXPERT_RESIDENCY" => {
                    self.dragha_engine_expert_residency =
                        parse_float(Some(value), 1.0).unwrap_or(1.0)
                }
                "DRAGHAENGINE_LOW_VRAM_PROFILE" => {
                    self.dragha_engine_low_vram_profile = value.to_string()
                }
                "DRAGHAENGINE_MTP_SPEC_STEPS" => {
                    self.dragha_engine_mtp_spec_steps = value.parse().unwrap_or(0)
                }
                "DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH" => {
                    self.dragha_engine_mtp_prealloc_max_batch = value == "true"
                }
                "DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS" => {
                    self.dragha_engine_prefix_cache_gpu_slots = if value == "auto" {
                        None
                    } else {
                        value.parse().ok()
                    };
                }
                "DRAGHAENGINE_ENABLE_VRAM_OFFLOAD" => {
                    self.dragha_engine_enable_vram_offload = value == "true"
                }
                "DRAGHAENGINE_PLE_STORAGE_TIER" => {
                    self.dragha_engine_ple_storage_tier = value.to_string()
                }
                _ => {}
            }
        }
        reconcile_profile_env_injections(&resolved);
        Ok(())
    }

    fn apply_deployment_profile_lenient(mut self) -> Self {
        if let Err(err) = self.apply_deployment_profile() {
            crate::logger::print_error_line(&format!(
                "invalid environment variable ({err}); falling back to default"
            ));
        }
        self
    }

    /// Capture supported `DRAGHAENGINE_*` variables, logging invalid values and falling back to defaults.
    pub fn capture() -> Self {
        if let Ok(snap) = Self::try_capture() {
            return snap;
        }
        let dragha_engine_accelerator = try_str("DRAGHAENGINE_ACCELERATOR", "nvidia");
        let dragha_engine_use_nextn_decode =
            log_and_default(try_int("DRAGHAENGINE_USE_NEXTN_DECODE", 5), 5);
        let raw_backtrack = log_and_default(try_int("DRAGHAENGINE_MAX_BACKTRACKING_TOKENS", 0), 0);
        let dragha_engine_max_backtracking_tokens =
            raw_backtrack.max(dragha_engine_use_nextn_decode.saturating_add(1));

        let snap = Self {
            dragha_engine_accelerator,
            dragha_engine_compute_sum_smaller_probs: log_and_default(
                try_bool("DRAGHAENGINE_COMPUTE_SUM_SMALLER_PROBS", false),
                false,
            ),
            dragha_engine_jit_cache_dir: env("DRAGHAENGINE_JIT_CACHE_DIR"),
            dragha_engine_nccl_num_sms: log_and_default(try_int("DRAGHAENGINE_NCCL_NUM_SMS", 32), 32),
            dragha_engine_rearrange_p2p_groups: log_and_default(
                try_int("DRAGHAENGINE_REARRANGE_P2P_GROUPS", 1),
                1,
            ),
            dragha_engine_override_num_extra_experts: log_and_default(
                try_int("DRAGHAENGINE_OVERRIDE_NUM_EXTRA_EXPERTS", 0),
                0,
            ),
            dragha_engine_moe_lb_stat_interval: log_and_default(
                try_int("DRAGHAENGINE_MOE_LB_STAT_INTERVAL", 128),
                128,
            ),
            dragha_engine_prefill_max_sum_seqlen_k: log_and_default(
                try_int(
                    "DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K",
                    DEFAULT_PREFILL_MAX_SUM_SEQLEN_K,
                ),
                DEFAULT_PREFILL_MAX_SUM_SEQLEN_K,
            ),
            dragha_engine_use_nextn_decode,
            dragha_engine_enable_mtp_varlen: log_and_default(
                try_bool("DRAGHAENGINE_ENABLE_MTP_VARLEN", false),
                false,
            ),
            dragha_engine_mtp_dp_sync_algorithm: log_and_default(
                try_choice(
                    "DRAGHAENGINE_MTP_DP_SYNC_ALGORITHM",
                    "auto",
                    &["disable", "auto", "simple", "complex"],
                ),
                "auto".to_string(),
            ),
            dragha_engine_max_backtracking_tokens,
            dragha_engine_sampler_force_topk: log_and_default(
                try_int("DRAGHAENGINE_SAMPLER_FORCE_TOPK", 0),
                0,
            ),
            dragha_engine_max_top_logprobs: log_and_default(try_max_top_logprobs(), 1024),
            dragha_engine_decode_token_blacklist: try_str("DRAGHAENGINE_DECODE_TOKEN_BLACKLIST", ""),
            dragha_engine_enforce_eager: log_and_default(
                try_bool("DRAGHAENGINE_ENFORCE_EAGER", false),
                false,
            ),
            dragha_engine_cudagraph_batch_size_interval: log_and_default(
                try_int("DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL", 8),
                8,
            ),
            dragha_engine_cuda_graph: log_and_default(try_bool("DRAGHAENGINE_CUDA_GRAPH", true), true),
            dragha_engine_decode_perf_cache_dir: env("DRAGHAENGINE_DECODE_PERF_CACHE_DIR"),
            dragha_engine_decode_perf_cache_ttl_sec: log_and_default(
                try_int("DRAGHAENGINE_DECODE_PERF_CACHE_TTL_SEC", 60 * 60),
                60 * 60,
            ),
            dragha_engine_kv_block_allocator: log_and_default(
                try_choice(
                    "DRAGHAENGINE_KV_BLOCK_ALLOCATOR",
                    "freelist",
                    &["freelist", "buddy", "min_id"],
                ),
                "freelist".to_string(),
            ),
            dragha_engine_num_state_slots_ratio: log_and_default(
                try_float("DRAGHAENGINE_NUM_STATE_SLOTS_RATIO", 1.2),
                1.2,
            ),
            dragha_engine_prefill_store_extra_state: log_and_default(
                try_bool("DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE", false),
                false,
            ),
            dragha_engine_prefill_store_extra_size: log_and_default(
                try_int("DRAGHAENGINE_PREFILL_STORE_EXTRA_SIZE", 128),
                128,
            ),
            dragha_engine_xgrammar_debug: log_and_default(
                try_bool("DRAGHAENGINE_XGRAMMAR_DEBUG", false),
                false,
            ),
            dragha_engine_xgrammar_disable_cache: log_and_default(
                try_bool("DRAGHAENGINE_XGRAMMAR_DISABLE_CACHE", false),
                false,
            ),
            dragha_engine_xgrammar_cache_limit_bytes: log_and_default(
                try_int(
                    "DRAGHAENGINE_XGRAMMAR_CACHE_LIMIT_BYTES",
                    10 * 1024 * 1024 * 1024,
                ),
                10 * 1024 * 1024 * 1024,
            ),
            dragha_engine_prefill_attempt_interval: log_and_default(
                try_int("DRAGHAENGINE_PREFILL_ATTEMPT_INTERVAL", 70),
                70,
            ),
            dragha_engine_prefill_any_attempt_interval: log_and_default(
                try_int("DRAGHAENGINE_PREFILL_ANY_ATTEMPT_INTERVAL", 100),
                100,
            ),
            dragha_engine_zero_overhead_scheduling: log_and_default(
                try_bool("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", true),
                true,
            ),
            dragha_engine_mixed_prefill_decode: log_and_default(try_mixed_prefill_decode(), true),
            dragha_engine_logging_interval_step: log_and_default(
                try_int("DRAGHAENGINE_LOGGING_INTERVAL_STEP", 100),
                100,
            ),
            dragha_engine_ringbuffer_warning_interval: log_and_default(
                try_int("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL", 60),
                60,
            ),
            dragha_engine_yoco_prefill_truncation_mode: log_and_default(
                try_yoco_mode(),
                YocoPrefillTruncationMode::Off,
            ),
            dragha_engine_yoco_prefill_keep_tokens: log_and_default(
                try_int("DRAGHAENGINE_YOCO_PREFILL_KEEP_TOKENS", 0),
                0,
            ),
            dragha_engine_profile_http_enable: log_and_default(
                try_bool("DRAGHAENGINE_PROFILE_HTTP_ENABLE", false),
                false,
            ),
            dragha_engine_profile_http_port_base: log_and_default(
                try_int("DRAGHAENGINE_PROFILE_HTTP_PORT_BASE", 6070),
                6070,
            ),
            dragha_engine_torch_profiler_dir: try_str("DRAGHAENGINE_TORCH_PROFILER_DIR", "/tmp"),
            dragha_engine_sm100_cuda_graph_padding: log_and_default(
                try_bool("DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING", true),
                true,
            ),
            dragha_engine_sm100_multi_stream: log_and_default(
                try_bool("DRAGHAENGINE_SM100_MULTI_STREAM", true),
                true,
            ),
            dragha_engine_sm100_pdl: log_and_default(try_bool("DRAGHAENGINE_SM100_PDL", true), true),
            dragha_engine_moe_backend: try_str("DRAGHAENGINE_MOE_BACKEND", "auto"),
            dragha_engine_mtp_decode: log_and_default(try_int("DRAGHAENGINE_MTP_DECODE", 1), 1),
            dragha_engine_enable_mtp: log_and_default(try_bool("DRAGHAENGINE_ENABLE_MTP", false), false),
            dragha_engine_ple_on_gpu: log_and_default(try_bool("DRAGHAENGINE_PLE_ON_GPU", false), false),
            dragha_engine_ple_storage_tier: log_and_default(
                try_choice(
                    "DRAGHAENGINE_PLE_STORAGE_TIER",
                    "ram",
                    &["auto", "ram", "disk", "gpu"],
                ),
                "ram".to_string(),
            ),
            dragha_engine_ple_dtype: log_and_default(try_ple_dtype(), "nf4".to_string()),
            dragha_engine_vram_headroom_mb: log_and_default(
                try_int("DRAGHAENGINE_VRAM_HEADROOM_MB", 0),
                0,
            ),
            dragha_engine_enable_prefix_cache: log_and_default(
                try_bool("DRAGHAENGINE_ENABLE_PREFIX_CACHE", false),
                false,
            ),
            dragha_engine_prefix_cache_max_entries: log_and_default(
                try_positive_opt_usize("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES"),
                None,
            ),
            dragha_engine_prefix_cache_every_tokens: log_and_default(
                try_usize("DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS", 8192),
                8192,
            ),
            dragha_engine_prefix_cache_gpu_slots: log_and_default(
                try_prefix_cache_gpu_slots(),
                None,
            ),
            dragha_engine_mtp_prealloc_max_batch: log_and_default(
                try_bool("DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH", false),
                false,
            ),
            dragha_engine_decode_interleave_steps: log_and_default(
                try_usize("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS", 8),
                8,
            ),
            dragha_engine_decode_interleave_chunk_tokens: log_and_default(
                try_usize("DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS", 4096),
                4096,
            ),
            dragha_engine_ssm_dtype: log_and_default(try_ssm_dtype(), "fp32".to_string()),
            dragha_engine_kv_cache_dtype: log_and_default(try_kv_cache_dtype(), "fp8".to_string()),
            dragha_engine_index_key_dtype: log_and_default(try_index_key_dtype(), "int8".to_string()),
            dragha_engine_moe_weight_dtype: log_and_default(
                try_choice("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "fp8", &["fp8", "nvfp4"]),
                "fp8".to_string(),
            ),
            dragha_engine_dense_fp8: log_and_default(try_bool("DRAGHAENGINE_DENSE_FP8", true), true),
            dragha_engine_dense_nvfp4: log_and_default(
                try_bool("DRAGHAENGINE_DENSE_NVFP4", false),
                false,
            ),
            dragha_engine_prefill_dense_mxfp8: log_and_default(
                try_bool("DRAGHAENGINE_PREFILL_DENSE_MXFP8", false),
                false,
            ),
            dragha_engine_dense_fp8_pack: log_and_default(
                try_bool("DRAGHAENGINE_DENSE_FP8_PACK", false),
                false,
            ),
            dragha_engine_profile_decode_ops: log_and_default(
                try_bool("DRAGHAENGINE_PROFILE_DECODE_OPS", false),
                false,
            ),
            dragha_engine_attn_backend: log_and_default(
                try_choice(
                    "DRAGHAENGINE_ATTN_BACKEND",
                    "auto",
                    &["auto", "fa4", "qsa", "cpu_fa4"],
                ),
                "auto".to_string(),
            ),
            dragha_engine_fa4_rescale_threshold: log_and_default(try_fa4_rescale_threshold(), 8.0),
            dragha_engine_use_multimodal_pool: log_and_default(
                try_bool("DRAGHAENGINE_USE_MULTIMODAL_POOL", false),
                false,
            ),
            dragha_engine_multimodal_pool_size_gb: log_and_default(
                try_int("DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB", 8),
                8,
            ),
            dragha_engine_kv_elastic_growth: log_and_default(
                try_bool("DRAGHAENGINE_KV_ELASTIC_GROWTH", false),
                false,
            ),
            dragha_engine_kv_grow_chunk_mb: log_and_default(try_kv_grow_chunk_mb(), 512),
            dragha_engine_kv_elastic_reclaim: log_and_default(
                try_bool("DRAGHAENGINE_KV_ELASTIC_RECLAIM", false),
                false,
            ),
            dragha_engine_qsa_tiered_kv: log_and_default(try_qsa_tiered_kv(), "off".to_string()),
            dragha_engine_qsa_hot_kv_mb: log_and_default(try_qsa_hot_kv_mb(), 768),
            dragha_engine_kv_disk_budget_mb: log_and_default(try_kv_disk_budget_mb(), 16_384),
            dragha_engine_hc_shared_nvfp4: log_and_default(
                try_bool("DRAGHAENGINE_HC_SHARED_NVFP4", false),
                false,
            ),
            dragha_engine_prefill_moe_tile: try_str("DRAGHAENGINE_PREFILL_MOE_TILE", "auto"),
            dragha_engine_prefill_attn_tile: try_str("DRAGHAENGINE_PREFILL_ATTN_TILE", "auto"),
            dragha_engine_prefill_tc_overlap: log_and_default(
                try_bool("DRAGHAENGINE_PREFILL_TC_OVERLAP", false),
                false,
            ),
            dragha_engine_multi_gpu: try_str("DRAGHAENGINE_MULTI_GPU", "off"),
            dragha_engine_multi_gpu_strategy: log_and_default(
                try_choice(
                    "DRAGHAENGINE_MULTI_GPU_STRATEGY",
                    "auto",
                    &["auto", "pp", "tp", "ep", "ppxtp", "ppxep", "tpxep", "3d"],
                ),
                "auto".to_string(),
            ),
            dragha_engine_expert_residency: log_and_default(try_expert_residency(), 1.0),
            dragha_engine_servecast_calib_path: env("DRAGHAENGINE_SERVECAST_CALIB_PATH"),
            dragha_engine_servecast_curve: log_and_default(
                try_bool("DRAGHAENGINE_SERVECAST_CURVE", false),
                false,
            ),
            dragha_engine_servecast_admission_tpot_ms: env("DRAGHAENGINE_SERVECAST_ADMISSION_TPOT_MS")
                .map(|_| {
                    log_and_default(try_float("DRAGHAENGINE_SERVECAST_ADMISSION_TPOT_MS", 0.0), 0.0)
                }),
            dragha_engine_servecast_gpu_sku: env("DRAGHAENGINE_SERVECAST_GPU_SKU"),
            dragha_engine_servecast_precision: env("DRAGHAENGINE_SERVECAST_PRECISION"),
            dragha_engine_servecast_weight_precision: env("DRAGHAENGINE_SERVECAST_WEIGHT_PRECISION"),
            dragha_engine_servecast_kv_precision: env("DRAGHAENGINE_SERVECAST_KV_PRECISION"),
            dragha_engine_servecast_clock_mhz: env("DRAGHAENGINE_SERVECAST_CLOCK_MHZ")
                .map(|_| log_and_default(try_float("DRAGHAENGINE_SERVECAST_CLOCK_MHZ", 0.0), 0.0)),
            dragha_engine_servecast_graph_batches: env("DRAGHAENGINE_SERVECAST_GRAPH_BATCHES"),
            dragha_engine_servecast_eta_c: env("DRAGHAENGINE_SERVECAST_ETA_C")
                .map(|_| log_and_default(try_float("DRAGHAENGINE_SERVECAST_ETA_C", 0.0), 0.0)),
            dragha_engine_servecast_c0_cycles: env("DRAGHAENGINE_SERVECAST_C0_CYCLES")
                .map(|_| log_and_default(try_float("DRAGHAENGINE_SERVECAST_C0_CYCLES", 0.0), 0.0)),
            dragha_engine_servecast_cd_cycles: env("DRAGHAENGINE_SERVECAST_CD_CYCLES")
                .map(|_| log_and_default(try_float("DRAGHAENGINE_SERVECAST_CD_CYCLES", 0.0), 0.0)),
            dragha_engine_servecast_curve_context_tokens: env(
                "DRAGHAENGINE_SERVECAST_CURVE_CONTEXT_TOKENS",
            )
            .and_then(|value| value.trim().parse::<u64>().ok()),
            dragha_engine_fastmm: log_and_default(try_bool("DRAGHAENGINE_FASTMM", false), false),
            dragha_engine_fastmm_calib_path: env("DRAGHAENGINE_FASTMM_CALIB_PATH"),
            dragha_engine_fastmm_max_growth: log_and_default(
                try_float("DRAGHAENGINE_FASTMM_MAX_GROWTH", 1.0),
                1.0,
            ),
            dragha_engine_fastmm_workspace_mb: log_and_default(
                try_int("DRAGHAENGINE_FASTMM_WORKSPACE_MB", 512),
                512,
            ),
            dragha_engine_fastmm_prescale: log_and_default(
                try_bool("DRAGHAENGINE_FASTMM_PRESCALE", false),
                false,
            ),
            dragha_engine_enable_vram_offload: log_and_default(
                try_bool("DRAGHAENGINE_ENABLE_VRAM_OFFLOAD", false),
                false,
            ),
            dragha_engine_offload_ram_budget_gb: env("DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB")
                .map(|_| log_and_default(try_float("DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB", 0.0), 0.0)),
            dragha_engine_offload_disk_dir: env("DRAGHAENGINE_OFFLOAD_DISK_DIR"),
            dragha_engine_low_vram_profile: match env("DRAGHAENGINE_LOW_VRAM_PROFILE") {
                Some(_) => log_and_default(
                    try_choice(
                        "DRAGHAENGINE_LOW_VRAM_PROFILE",
                        "off",
                        &["off", "advisory", "auto"],
                    ),
                    "off".to_string(),
                ),
                None => "off".to_string(),
            },
            dragha_engine_dflash2_path: env("DRAGHAENGINE_DFLASH2_PATH")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            dragha_engine_mtp_spec_steps: log_and_default(try_mtp_spec_steps(), 0),
            dragha_engine_kv_fp4_rotate: log_and_default(
                try_bool("DRAGHAENGINE_KV_FP4_ROTATE", false),
                false,
            ),
            dragha_engine_qsa_skip_softmax_thresh: log_and_default(
                try_qsa_skip_softmax_thresh(),
                0.0,
            ),
            dragha_engine_shared_expert_nvfp4: log_and_default(
                try_bool("DRAGHAENGINE_SHARED_EXPERT_NVFP4", false),
                false,
            ),
            dragha_engine_gdn_ab_bf16: log_and_default(
                try_bool("DRAGHAENGINE_GDN_AB_BF16", true),
                true,
            ),
            dragha_engine_nvfp4_quant_mode: log_and_default(
                try_nvfp4_quant_mode(),
                "rtn".to_string(),
            ),
            dragha_engine_dflash2_fp8: log_and_default(
                try_bool("DRAGHAENGINE_DFLASH2_FP8", false),
                false,
            ),
            dragha_engine_mtp_adaptive_k: log_and_default(
                try_bool("DRAGHAENGINE_MTP_ADAPTIVE_K", false),
                false,
            ),
            dragha_engine_draft_vocab_path: env("DRAGHAENGINE_DRAFT_VOCAB_PATH")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        };
        snap.apply_deployment_profile_lenient()
    }
}

static CACHE: AtomicPtr<EnvsSnapshot> = AtomicPtr::new(ptr::null_mut());
static REFRESH_LOCK: Mutex<()> = Mutex::new(());

/// Centralized `envs` object backed by a lock-free cached [`EnvsSnapshot`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Envs;

impl Envs {
    fn init_or_refresh(force: bool) -> &'static EnvsSnapshot {
        let _guard = REFRESH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        if !force {
            let existing = CACHE.load(Ordering::Acquire);
            if !existing.is_null() {
                // SAFETY: `CACHE` only ever stores non-null leaked `Box<EnvsSnapshot>` pointers.
                return unsafe { &*existing };
            }
        }
        let leaked: &'static EnvsSnapshot = Box::leak(Box::new(EnvsSnapshot::capture()));
        CACHE.store(
            leaked as *const EnvsSnapshot as *mut EnvsSnapshot,
            Ordering::Release,
        );
        leaked
    }

    /// Return the current process-wide cached [`EnvsSnapshot`] (~1 ns lock-free load).
    #[inline]
    pub fn snapshot() -> &'static EnvsSnapshot {
        let ptr = CACHE.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: `CACHE` only ever stores non-null leaked `Box<EnvsSnapshot>` pointers
            // published with `Ordering::Release`.
            return unsafe { &*ptr };
        }
        Self::init_or_refresh(false)
    }

    /// Re-capture all `DRAGHAENGINE_*` environment variables and publish a fresh snapshot.
    pub fn refresh_cache() {
        let _ = Self::init_or_refresh(true);
    }

    // -- Platform --
    /// `DRAGHAENGINE_ACCELERATOR` (default `"nvidia"`).
    pub fn dragha_engine_accelerator() -> String {
        Self::snapshot().dragha_engine_accelerator.clone()
    }

    // -- Runtime --
    /// `DRAGHAENGINE_COMPUTE_SUM_SMALLER_PROBS` (default `false`).
    #[inline]
    pub fn dragha_engine_compute_sum_smaller_probs() -> bool {
        Self::snapshot().dragha_engine_compute_sum_smaller_probs
    }
    /// `DRAGHAENGINE_JIT_CACHE_DIR` (default `None`).
    pub fn dragha_engine_jit_cache_dir() -> Option<String> {
        Self::snapshot().dragha_engine_jit_cache_dir.clone()
    }

    // -- Distributed Communication --
    /// `DRAGHAENGINE_NCCL_NUM_SMS` (default `32`).
    #[inline]
    pub fn dragha_engine_nccl_num_sms() -> i64 {
        Self::snapshot().dragha_engine_nccl_num_sms
    }
    /// `DRAGHAENGINE_REARRANGE_P2P_GROUPS` (default `1`).
    #[inline]
    pub fn dragha_engine_rearrange_p2p_groups() -> i64 {
        Self::snapshot().dragha_engine_rearrange_p2p_groups
    }

    // -- Opt-in paper performance extensions --
    pub fn dragha_engine_servecast_calib_path() -> Option<String> {
        Self::snapshot().dragha_engine_servecast_calib_path.clone()
    }
    pub fn dragha_engine_servecast_curve() -> bool {
        Self::snapshot().dragha_engine_servecast_curve
    }
    pub fn dragha_engine_servecast_admission_tpot_ms() -> Option<f64> {
        Self::snapshot().dragha_engine_servecast_admission_tpot_ms
    }
    pub fn dragha_engine_servecast_gpu_sku() -> Option<String> {
        Self::snapshot().dragha_engine_servecast_gpu_sku.clone()
    }
    pub fn dragha_engine_servecast_precision() -> Option<String> {
        Self::snapshot().dragha_engine_servecast_precision.clone()
    }
    pub fn dragha_engine_servecast_weight_precision() -> Option<String> {
        Self::snapshot()
            .dragha_engine_servecast_weight_precision
            .clone()
    }
    pub fn dragha_engine_servecast_kv_precision() -> Option<String> {
        Self::snapshot().dragha_engine_servecast_kv_precision.clone()
    }
    pub fn dragha_engine_servecast_clock_mhz() -> Option<f64> {
        Self::snapshot().dragha_engine_servecast_clock_mhz
    }
    pub fn dragha_engine_servecast_graph_batches() -> Option<String> {
        Self::snapshot().dragha_engine_servecast_graph_batches.clone()
    }
    pub fn dragha_engine_servecast_eta_c() -> Option<f64> {
        Self::snapshot().dragha_engine_servecast_eta_c
    }
    pub fn dragha_engine_servecast_c0_cycles() -> Option<f64> {
        Self::snapshot().dragha_engine_servecast_c0_cycles
    }
    pub fn dragha_engine_servecast_cd_cycles() -> Option<f64> {
        Self::snapshot().dragha_engine_servecast_cd_cycles
    }
    pub fn dragha_engine_servecast_curve_context_tokens() -> Option<u64> {
        Self::snapshot().dragha_engine_servecast_curve_context_tokens
    }
    pub fn dragha_engine_fastmm_enabled() -> bool {
        Self::snapshot().dragha_engine_fastmm
    }
    /// `DRAGHAENGINE_LOW_VRAM_PROFILE` (default `"off"`).
    pub fn dragha_engine_low_vram_profile() -> String {
        Self::snapshot().dragha_engine_low_vram_profile.clone()
    }
    /// `DRAGHAENGINE_ENABLE_VRAM_OFFLOAD` (default `false`).
    pub fn dragha_engine_enable_vram_offload() -> bool {
        Self::snapshot().dragha_engine_enable_vram_offload
    }
    /// `DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB` (optional positive finite cap in GiB).
    pub fn dragha_engine_offload_ram_budget_gb() -> Option<f64> {
        Self::snapshot().dragha_engine_offload_ram_budget_gb
    }
    /// `DRAGHAENGINE_OFFLOAD_DISK_DIR` (optional backing directory for disk shard spill).
    pub fn dragha_engine_offload_disk_dir() -> Option<String> {
        Self::snapshot().dragha_engine_offload_disk_dir.clone()
    }
    /// `DRAGHAENGINE_DFLASH2_PATH` (optional DFlash 2 drafter checkpoint directory;
    /// trimmed non-empty path, default `None`).
    pub fn dragha_engine_dflash2_path() -> Option<String> {
        Self::snapshot().dragha_engine_dflash2_path.clone()
    }
    /// `DRAGHAENGINE_MTP_SPEC_STEPS` (native Qwen4 MTP speculative steps, `0..=4`,
    /// default `0`; `DRAGHAENGINE_PROFILE=perf` implies `2`).
    #[inline]
    pub fn dragha_engine_mtp_spec_steps() -> i64 {
        Self::snapshot().dragha_engine_mtp_spec_steps
    }
    /// `DRAGHAENGINE_KV_FP4_ROTATE`: apply register-only 16-pt normalized
    /// Walsh-Hadamard rotation `H_16` to post-RoPE Q & K before FP4 KV packing
    /// (default `false`).
    #[inline]
    pub fn dragha_engine_kv_fp4_rotate() -> bool {
        Self::snapshot().dragha_engine_kv_fp4_rotate
    }
    /// `DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH`: online FlashSkipSoftmax threshold
    /// in `[0.0, 0.1]` (`0.0` = disabled, default `0.0`).
    #[inline]
    pub fn dragha_engine_qsa_skip_softmax_thresh() -> f64 {
        Self::snapshot().dragha_engine_qsa_skip_softmax_thresh
    }
    /// `DRAGHAENGINE_SHARED_EXPERT_NVFP4`: quantize shared expert MLP to NVFP4
    /// independently of Hyper-Connection mixers (default `false`).
    #[inline]
    pub fn dragha_engine_shared_expert_nvfp4() -> bool {
        Self::snapshot().dragha_engine_shared_expert_nvfp4
    }
    /// `DRAGHAENGINE_GDN_AB_BF16`: keep `linear_attn.in_proj_a` & `in_proj_b` in
    /// BF16 even when dense quantization is enabled (default `true`).
    #[inline]
    pub fn dragha_engine_gdn_ab_bf16() -> bool {
        Self::snapshot().dragha_engine_gdn_ab_bf16
    }
    /// `DRAGHAENGINE_NVFP4_QUANT_MODE`: load-time NVFP4 quantization algorithm
    /// (`rtn` | `4o6` | `mse_sweep`, default `rtn`). `rtn` is optimal for
    /// data-free load-time quantization; `4o6` and `mse_sweep` are opt-in or
    /// intended for AWQ-calibrated ModelOpt export.
    pub fn dragha_engine_nvfp4_quant_mode() -> String {
        Self::snapshot().dragha_engine_nvfp4_quant_mode.clone()
    }
    /// Numeric C-ABI mode code for `qwen_nvfp4_set_quant_mode`
    /// (`0 = rtn` [default], `1 = 4o6`, `2 = mse_sweep`).
    #[inline]
    pub fn dragha_engine_nvfp4_quant_mode_id() -> i32 {
        match Self::snapshot().dragha_engine_nvfp4_quant_mode.as_str() {
            "4o6" => 1,
            "mse_sweep" => 2,
            _ => 0,
        }
    }
    /// `DRAGHAENGINE_DFLASH2_FP8`: quantize 5-layer DFlash 2 draft attention/MLP
    /// weights to rowwise FP8 at load time (default `false`).
    #[inline]
    pub fn dragha_engine_dflash2_fp8() -> bool {
        Self::snapshot().dragha_engine_dflash2_fp8
    }
    /// `DRAGHAENGINE_MTP_ADAPTIVE_K`: enable EMA acceptance-gated adaptive
    /// speculation depth `K_eff in 0..=MTP_SPEC_STEPS` (default `false`).
    #[inline]
    pub fn dragha_engine_mtp_adaptive_k() -> bool {
        Self::snapshot().dragha_engine_mtp_adaptive_k
    }
    /// `DRAGHAENGINE_DRAFT_VOCAB_PATH`: optional path to frequency-calibrated
    /// `d2t.bin`/`d2t.json` hot-vocab draft `lm_head` map (default `None`).
    pub fn dragha_engine_draft_vocab_path() -> Option<String> {
        Self::snapshot().dragha_engine_draft_vocab_path.clone()
    }

    // -- MoE & Expert Parallelism --
    /// `DRAGHAENGINE_OVERRIDE_NUM_EXTRA_EXPERTS` (default `0`).
    #[inline]
    pub fn dragha_engine_override_num_extra_experts() -> i64 {
        Self::snapshot().dragha_engine_override_num_extra_experts
    }
    /// `DRAGHAENGINE_MOE_LB_STAT_INTERVAL` (default `128`).
    #[inline]
    pub fn dragha_engine_moe_lb_stat_interval() -> i64 {
        Self::snapshot().dragha_engine_moe_lb_stat_interval
    }

    // -- Attention --
    /// `DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K` (default `DEFAULT_PREFILL_MAX_SUM_SEQLEN_K`).
    #[inline]
    pub fn dragha_engine_prefill_max_sum_seqlen_k() -> i64 {
        Self::snapshot().dragha_engine_prefill_max_sum_seqlen_k
    }

    // -- MTP --
    /// `DRAGHAENGINE_USE_NEXTN_DECODE` (default `5`).
    #[inline]
    pub fn dragha_engine_use_nextn_decode() -> i64 {
        Self::snapshot().dragha_engine_use_nextn_decode
    }
    /// `DRAGHAENGINE_ENABLE_MTP_VARLEN` (default `false`).
    #[inline]
    pub fn dragha_engine_enable_mtp_varlen() -> bool {
        Self::snapshot().dragha_engine_enable_mtp_varlen
    }
    /// `DRAGHAENGINE_MTP_DP_SYNC_ALGORITHM` (default `"auto"`).
    pub fn dragha_engine_mtp_dp_sync_algorithm() -> String {
        Self::snapshot().dragha_engine_mtp_dp_sync_algorithm.clone()
    }
    /// `max(_int(v), DRAGHAENGINE_USE_NEXTN_DECODE + 1)`.
    #[inline]
    pub fn dragha_engine_max_backtracking_tokens() -> i64 {
        Self::snapshot().dragha_engine_max_backtracking_tokens
    }

    // -- Sampling --
    /// `DRAGHAENGINE_SAMPLER_FORCE_TOPK` (default `0`).
    #[inline]
    pub fn dragha_engine_sampler_force_topk() -> i64 {
        Self::snapshot().dragha_engine_sampler_force_topk
    }
    /// `DRAGHAENGINE_MAX_TOP_LOGPROBS` (default `1024`; if `k > 0`, rounded up to multiple of 8).
    #[inline]
    pub fn dragha_engine_max_top_logprobs() -> i64 {
        Self::snapshot().dragha_engine_max_top_logprobs
    }
    /// `DRAGHAENGINE_DECODE_TOKEN_BLACKLIST` (default `""`).
    pub fn dragha_engine_decode_token_blacklist() -> String {
        Self::snapshot().dragha_engine_decode_token_blacklist.clone()
    }

    // -- CUDA Graph --
    /// `DRAGHAENGINE_ENFORCE_EAGER` (default `false`).
    #[inline]
    pub fn dragha_engine_enforce_eager() -> bool {
        Self::snapshot().dragha_engine_enforce_eager
    }
    /// `DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL` (default `8`).
    #[inline]
    pub fn dragha_engine_cudagraph_batch_size_interval() -> i64 {
        Self::snapshot().dragha_engine_cudagraph_batch_size_interval
    }
    /// `DRAGHAENGINE_CUDA_GRAPH` (default `true`).
    #[inline]
    pub fn dragha_engine_cuda_graph() -> bool {
        Self::snapshot().dragha_engine_cuda_graph
    }
    /// `DRAGHAENGINE_DECODE_PERF_CACHE_DIR` (default `None`).
    pub fn dragha_engine_decode_perf_cache_dir() -> Option<String> {
        Self::snapshot().dragha_engine_decode_perf_cache_dir.clone()
    }
    /// `DRAGHAENGINE_DECODE_PERF_CACHE_TTL_SEC` (default `3600`).
    #[inline]
    pub fn dragha_engine_decode_perf_cache_ttl_sec() -> i64 {
        Self::snapshot().dragha_engine_decode_perf_cache_ttl_sec
    }
    /// `DRAGHAENGINE_KV_BLOCK_ALLOCATOR` (default `"freelist"`, choices: `"freelist"`, `"buddy"`, `"min_id"`).
    pub fn dragha_engine_kv_block_allocator() -> String {
        Self::snapshot().dragha_engine_kv_block_allocator.clone()
    }

    // -- KV Cache Store --
    /// `DRAGHAENGINE_NUM_STATE_SLOTS_RATIO` (default `1.2`).
    #[inline]
    pub fn dragha_engine_num_state_slots_ratio() -> f64 {
        Self::snapshot().dragha_engine_num_state_slots_ratio
    }
    /// `DRAGHAENGINE_PREFILL_STORE_EXTRA_STATE` (default `false`).
    #[inline]
    pub fn dragha_engine_prefill_store_extra_state() -> bool {
        Self::snapshot().dragha_engine_prefill_store_extra_state
    }
    /// `DRAGHAENGINE_PREFILL_STORE_EXTRA_SIZE` (default `128`).
    #[inline]
    pub fn dragha_engine_prefill_store_extra_size() -> i64 {
        Self::snapshot().dragha_engine_prefill_store_extra_size
    }

    // -- Structured Output --
    /// `DRAGHAENGINE_XGRAMMAR_DEBUG` (default `false`).
    #[inline]
    pub fn dragha_engine_xgrammar_debug() -> bool {
        Self::snapshot().dragha_engine_xgrammar_debug
    }
    /// `DRAGHAENGINE_XGRAMMAR_DISABLE_CACHE` (default `false`).
    #[inline]
    pub fn dragha_engine_xgrammar_disable_cache() -> bool {
        Self::snapshot().dragha_engine_xgrammar_disable_cache
    }
    /// `DRAGHAENGINE_XGRAMMAR_CACHE_LIMIT_BYTES` (default `10 GiB`).
    #[inline]
    pub fn dragha_engine_xgrammar_cache_limit_bytes() -> i64 {
        Self::snapshot().dragha_engine_xgrammar_cache_limit_bytes
    }

    // -- Scheduling --
    /// `DRAGHAENGINE_PREFILL_ATTEMPT_INTERVAL` (default `70`).
    #[inline]
    pub fn dragha_engine_prefill_attempt_interval() -> i64 {
        Self::snapshot().dragha_engine_prefill_attempt_interval
    }
    /// `DRAGHAENGINE_PREFILL_ANY_ATTEMPT_INTERVAL` (default `100`).
    #[inline]
    pub fn dragha_engine_prefill_any_attempt_interval() -> i64 {
        Self::snapshot().dragha_engine_prefill_any_attempt_interval
    }
    /// `DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING` (default `true`).
    #[inline]
    pub fn dragha_engine_zero_overhead_scheduling() -> bool {
        Self::snapshot().dragha_engine_zero_overhead_scheduling
    }
    /// `DRAGHAENGINE_MIXED_PREFILL_DECODE` (default `true`).
    #[inline]
    pub fn dragha_engine_mixed_prefill_decode() -> bool {
        Self::snapshot().dragha_engine_mixed_prefill_decode
    }

    // -- Logging --
    /// `DRAGHAENGINE_LOGGING_INTERVAL_STEP` (default `100`).
    #[inline]
    pub fn dragha_engine_logging_interval_step() -> i64 {
        Self::snapshot().dragha_engine_logging_interval_step
    }
    /// `DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL` (default `60`).
    #[inline]
    pub fn dragha_engine_ringbuffer_warning_interval() -> i64 {
        Self::snapshot().dragha_engine_ringbuffer_warning_interval
    }

    // -- YoCo --
    /// `DRAGHAENGINE_YOCO_PREFILL_TRUNCATION_MODE` (default `Off`).
    #[inline]
    pub fn dragha_engine_yoco_prefill_truncation_mode() -> YocoPrefillTruncationMode {
        Self::snapshot().dragha_engine_yoco_prefill_truncation_mode
    }
    /// `DRAGHAENGINE_YOCO_PREFILL_KEEP_TOKENS` (default `0`).
    #[inline]
    pub fn dragha_engine_yoco_prefill_keep_tokens() -> i64 {
        Self::snapshot().dragha_engine_yoco_prefill_keep_tokens
    }

    // -- Profiling & Debug --
    /// `DRAGHAENGINE_PROFILE_HTTP_ENABLE` (default `false`).
    #[inline]
    pub fn dragha_engine_profile_http_enable() -> bool {
        Self::snapshot().dragha_engine_profile_http_enable
    }
    /// `DRAGHAENGINE_PROFILE_HTTP_PORT_BASE` (default `6070`).
    #[inline]
    pub fn dragha_engine_profile_http_port_base() -> i64 {
        Self::snapshot().dragha_engine_profile_http_port_base
    }
    /// `DRAGHAENGINE_TORCH_PROFILER_DIR` (default `"/tmp"`).
    pub fn dragha_engine_torch_profiler_dir() -> String {
        Self::snapshot().dragha_engine_torch_profiler_dir.clone()
    }

    // -- SM100 / Blackwell & Qwen4 / FA4 performance recipes --
    /// `DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING`: pad batch to nearest captured graph batch size.
    #[inline]
    pub fn dragha_engine_sm100_cuda_graph_padding() -> bool {
        Self::snapshot().dragha_engine_sm100_cuda_graph_padding
    }
    /// `DRAGHAENGINE_SM100_MULTI_STREAM`: run independent small ops on parallel streams.
    #[inline]
    pub fn dragha_engine_sm100_multi_stream() -> bool {
        Self::snapshot().dragha_engine_sm100_multi_stream
    }
    /// `DRAGHAENGINE_SM100_PDL`: programmatic dependent launch for producer/consumer.
    #[inline]
    pub fn dragha_engine_sm100_pdl() -> bool {
        Self::snapshot().dragha_engine_sm100_pdl
    }
    /// `DRAGHAENGINE_MOE_BACKEND`: auto/trtllm/cutedsl/megamoe_cutedsl/deepgemm/marlin/cutlass.
    pub fn dragha_engine_moe_backend() -> String {
        Self::snapshot().dragha_engine_moe_backend.clone()
    }
    /// `DRAGHAENGINE_MTP_DECODE`: MTP depth for decode (0 = off).
    #[inline]
    pub fn dragha_engine_mtp_decode() -> i64 {
        Self::snapshot().dragha_engine_mtp_decode
    }
    /// `DRAGHAENGINE_ENABLE_MTP`: enable multi-token prediction speculative decode (default `false`).
    #[inline]
    pub fn dragha_engine_enable_mtp() -> bool {
        Self::snapshot().dragha_engine_enable_mtp
    }
    /// `DRAGHAENGINE_PLE_ON_GPU`: store PLE 128-shard FP8 table on GPU instead of pinned host RAM (default `false`).
    #[inline]
    pub fn dragha_engine_ple_on_gpu() -> bool {
        Self::snapshot().dragha_engine_ple_on_gpu
    }

    /// `ram` keeps the complete PLE table in host RAM, `disk` reads rows from
    /// the checkpoint, and `gpu` keeps the complete table in VRAM (default `ram`).
    pub fn dragha_engine_ple_storage_tier() -> String {
        Self::snapshot().dragha_engine_ple_storage_tier.clone()
    }
    /// `DRAGHAENGINE_PLE_DTYPE`: PLE n-gram table format (`fp8` | `nf4`, default `nf4`).
    /// `nf4` loads persisted NF4 block-32 + channel-norm sidecar shards when the
    /// checkpoint carries the `dragha_engine_ple_nf4_pack` marker (falls back to `fp8`
    /// on unconverted checkpoints).
    pub fn dragha_engine_ple_dtype() -> String {
        Self::snapshot().dragha_engine_ple_dtype.clone()
    }
    /// `DRAGHAENGINE_VRAM_HEADROOM_MB`: explicit VRAM headroom reserve in MiB before
    /// spilling overflow MoE layers to pinned system RAM (`0` = automatic).
    #[inline]
    pub fn dragha_engine_vram_headroom_mb() -> i64 {
        Self::snapshot().dragha_engine_vram_headroom_mb
    }
    /// `DRAGHAENGINE_ENABLE_PREFIX_CACHE`: opt-in hybrid multi-turn prefix cache (default `false`).
    #[inline]
    pub fn dragha_engine_enable_prefix_cache() -> bool {
        Self::snapshot().dragha_engine_enable_prefix_cache
    }
    /// `DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES`: optional positive capacity override for
    /// hybrid prefix cache entries (`None` = caller default).
    #[inline]
    pub fn dragha_engine_prefix_cache_max_entries() -> Option<usize> {
        Self::snapshot().dragha_engine_prefix_cache_max_entries
    }
    /// `DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS`: periodic mid-prefill prefix cache
    /// checkpoint cadence in tokens (default `8192`; `0` disables periodic checkpoints).
    #[inline]
    pub fn dragha_engine_prefix_cache_every_tokens() -> usize {
        Self::snapshot().dragha_engine_prefix_cache_every_tokens
    }
    /// `DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS`: GPU-resident Pool B prefix-cache
    /// snapshot slot count (`None` = auto, `Some(0)` = off, `Some(n)` = explicit).
    #[inline]
    pub fn dragha_engine_prefix_cache_gpu_slots() -> Option<usize> {
        Self::snapshot().dragha_engine_prefix_cache_gpu_slots
    }
    /// `DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH`: pre-size MTP verify workspaces to
    /// `max_num_seqs` on first capture to prevent mid-traffic graph evictions.
    #[inline]
    pub fn dragha_engine_mtp_prealloc_max_batch() -> bool {
        Self::snapshot().dragha_engine_mtp_prealloc_max_batch
    }
    /// `DRAGHAENGINE_DECODE_INTERLEAVE_STEPS`: decode steps interleaved between
    /// prefill steps/chunks while active decode sequences exist (default `8`; `0` disables).
    #[inline]
    pub fn dragha_engine_decode_interleave_steps() -> usize {
        Self::snapshot().dragha_engine_decode_interleave_steps
    }
    /// `DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS`: per-step prefill chunk token
    /// budget cap while active decode sequences exist (default `4096`; `0` keeps full `max_num_batched_tokens`).
    #[inline]
    pub fn dragha_engine_decode_interleave_chunk_tokens() -> usize {
        Self::snapshot().dragha_engine_decode_interleave_chunk_tokens
    }
    /// `DRAGHAENGINE_SSM_DTYPE`: Gated DeltaNet SSM recurrent state storage dtype (`fp32` | `bf16` | `fp8`, default `fp32`).
    pub fn dragha_engine_ssm_dtype() -> String {
        Self::snapshot().dragha_engine_ssm_dtype.clone()
    }
    /// `DRAGHAENGINE_KV_CACHE_DTYPE`: QSA Pool A KV cache storage dtype (`bf16` | `fp4` | `nvfp4` | `fp8` | `fp8k_fp4v`, default `fp8`).
    pub fn dragha_engine_kv_cache_dtype() -> String {
        Self::snapshot().dragha_engine_kv_cache_dtype.clone()
    }
    /// `DRAGHAENGINE_INDEX_KEY_DTYPE`: QSA compressed indexer key storage (`bf16` | `int8`, default `int8`). INT8 rows are per-row symmetric int8 + inline F32 scale; restart and rebuild caches when switching (no mid-run switching).
    pub fn dragha_engine_index_key_dtype() -> String {
        Self::snapshot().dragha_engine_index_key_dtype.clone()
    }
    /// `DRAGHAENGINE_MOE_WEIGHT_DTYPE`: routed MoE expert weight dtype (`fp8` | `nvfp4`, default `fp8`).
    pub fn dragha_engine_moe_weight_dtype() -> String {
        Self::snapshot().dragha_engine_moe_weight_dtype.clone()
    }
    /// `DRAGHAENGINE_DENSE_FP8`: quantize dense Qwen4 BF16 projections, HC, shared expert, and `lm_head` to rowwise FP8 E4M3 on GPU load (default `true`).
    #[inline]
    pub fn dragha_engine_dense_fp8() -> bool {
        Self::snapshot().dragha_engine_dense_fp8
    }
    /// `DRAGHAENGINE_DENSE_NVFP4`: quantize large dense projections (attn in/out, lm_head) to NVFP4 (block-16 E4M3 scales + per-row FP32 global scale) on GPU load, overriding FP8 for those weights (default `false`).
    #[inline]
    pub fn dragha_engine_dense_nvfp4() -> bool {
        Self::snapshot().dragha_engine_dense_nvfp4
    }
    /// `DRAGHAENGINE_PREFILL_DENSE_MXFP8`: build VRAM-cached SM120 MXFP8 (`VEC32_UE8M0`) shadow weights for heavy BF16 attention projections used only for prefill (`M >= 256`), keeping exact BF16 for decode, `lm_head`, and HC (default `false`; enabled on `perf`/`multi-gpu`).
    #[inline]
    pub fn dragha_engine_prefill_dense_mxfp8() -> bool {
        Self::snapshot().dragha_engine_prefill_dense_mxfp8
    }
    /// `DRAGHAENGINE_DENSE_FP8_PACK`: direct-upload persisted FP8 block-128 dense tensors (attn in/out projections + `lm_head`, F8_E4M3 + F32 [128,128] block scales) from a converted checkpoint pack instead of runtime BF16->FP8-rowwise quantization (default `false`). Requires `DRAGHAENGINE_DENSE_FP8=true`, `DRAGHAENGINE_DENSE_NVFP4=false`, and the pack marker in the checkpoint; otherwise the existing load path is unchanged.
    #[inline]
    pub fn dragha_engine_dense_fp8_pack() -> bool {
        Self::snapshot().dragha_engine_dense_fp8_pack
    }
    /// Effective dense FP8-pack gate (before checkpoint-marker detection):
    /// pack opt-in with dense FP8 on and dense NVFP4 off.
    #[inline]
    pub fn dragha_engine_dense_fp8_pack_effective() -> bool {
        let s = Self::snapshot();
        s.dragha_engine_dense_fp8_pack && s.dragha_engine_dense_fp8 && !s.dragha_engine_dense_nvfp4
    }
    /// `DRAGHAENGINE_PROFILE_DECODE_OPS`: emit aggregate per-op CUDA event timings during eager decode (default `false`).
    #[inline]
    pub fn dragha_engine_profile_decode_ops() -> bool {
        Self::snapshot().dragha_engine_profile_decode_ops
    }
    /// `DRAGHAENGINE_ATTN_BACKEND`: `auto` | `fa4` | `qsa` | `cpu_fa4` (default `auto`).
    pub fn dragha_engine_attn_backend() -> String {
        Self::snapshot().dragha_engine_attn_backend.clone()
    }
    /// `DRAGHAENGINE_FA4_RESCALE_THRESHOLD`: FlashAttention-4 conditional softmax rescale threshold in log2 units (default `8.0`).
    #[inline]
    pub fn dragha_engine_fa4_rescale_threshold() -> f64 {
        Self::snapshot().dragha_engine_fa4_rescale_threshold
    }

    // -- Multi-Modal --
    /// `DRAGHAENGINE_USE_MULTIMODAL_POOL` (default `false`).
    #[inline]
    pub fn dragha_engine_use_multimodal_pool() -> bool {
        Self::snapshot().dragha_engine_use_multimodal_pool
    }
    /// `DRAGHAENGINE_MULTIMODAL_POOL_SIZE_GB` (default `8`).
    #[inline]
    pub fn dragha_engine_multimodal_pool_size_gb() -> i64 {
        Self::snapshot().dragha_engine_multimodal_pool_size_gb
    }
    // -- Elastic KV, kernel levers, multi-GPU, deployment profiles --
    /// `DRAGHAENGINE_KV_ELASTIC_GROWTH`: back the paged KV pool with on-demand
    /// physical chunks instead of pre-allocating the full block budget
    /// (default `false`).
    #[inline]
    pub fn dragha_engine_kv_elastic_growth() -> bool {
        Self::snapshot().dragha_engine_kv_elastic_growth
    }
    /// `DRAGHAENGINE_KV_GROW_CHUNK_MB`: physical chunk size in MiB for elastic
    /// KV growth (default `512`).
    #[inline]
    pub fn dragha_engine_kv_grow_chunk_mb() -> i64 {
        Self::snapshot().dragha_engine_kv_grow_chunk_mb
    }
    /// `DRAGHAENGINE_KV_ELASTIC_RECLAIM`: automatically unmap unused elastic KV
    /// chunks back to the driver when idle (default `false`).
    #[inline]
    pub fn dragha_engine_kv_elastic_reclaim() -> bool {
        Self::snapshot().dragha_engine_kv_elastic_reclaim
    }
    /// `DRAGHAENGINE_QSA_TIERED_KV`: index-resident tiered QSA KV mode
    /// (`off` | `ram` | `disk` | `auto`; default `off`).
    #[inline]
    pub fn dragha_engine_qsa_tiered_kv() -> String {
        Self::snapshot().dragha_engine_qsa_tiered_kv.clone()
    }
    /// `DRAGHAENGINE_QSA_HOT_KV_MB`: HBM budget for hot K/V blocks in tiered QSA
    /// KV mode (default `768` MiB).
    #[inline]
    pub fn dragha_engine_qsa_hot_kv_mb() -> i64 {
        Self::snapshot().dragha_engine_qsa_hot_kv_mb
    }
    /// `DRAGHAENGINE_KV_DISK_BUDGET_MB`: disk budget for cold KV spill
    /// (default `16384` MiB).
    #[inline]
    pub fn dragha_engine_kv_disk_budget_mb() -> i64 {
        Self::snapshot().dragha_engine_kv_disk_budget_mb
    }
    /// `DRAGHAENGINE_HC_SHARED_NVFP4`: NVFP4 fused HC-mix and shared-expert
    /// decode kernels (default `false`).
    #[inline]
    pub fn dragha_engine_hc_shared_nvfp4() -> bool {
        Self::snapshot().dragha_engine_hc_shared_nvfp4
    }
    /// `DRAGHAENGINE_PREFILL_MOE_TILE`: routed-expert prefill TC tile family
    /// (`auto` | `64` | `128` | `256`; default `auto`).
    pub fn dragha_engine_prefill_moe_tile() -> String {
        Self::snapshot().dragha_engine_prefill_moe_tile.clone()
    }
    /// `DRAGHAENGINE_PREFILL_ATTN_TILE`: QSA/FA4 prefill attention tile family
    /// (`auto` | `64` | `128`; default `auto`).
    pub fn dragha_engine_prefill_attn_tile() -> String {
        Self::snapshot().dragha_engine_prefill_attn_tile.clone()
    }
    /// `DRAGHAENGINE_PREFILL_TC_OVERLAP`: overlap activation quantization with
    /// MoE TC prefill compute (default `false`).
    #[inline]
    pub fn dragha_engine_prefill_tc_overlap() -> bool {
        Self::snapshot().dragha_engine_prefill_tc_overlap
    }
    /// `DRAGHAENGINE_MULTI_GPU`: multi-GPU fleet mode (`off` | `auto` | `<n>`;
    /// default `off`).
    pub fn dragha_engine_multi_gpu() -> String {
        Self::snapshot().dragha_engine_multi_gpu.clone()
    }
    /// `DRAGHAENGINE_MULTI_GPU_STRATEGY`: mesh family override (default `auto`).
    pub fn dragha_engine_multi_gpu_strategy() -> String {
        Self::snapshot().dragha_engine_multi_gpu_strategy.clone()
    }
    /// `DRAGHAENGINE_EXPERT_RESIDENCY`: VRAM-resident routed-expert fraction in
    /// multi-GPU plans (0.0–1.0; default `1.0`).
    #[inline]
    pub fn dragha_engine_expert_residency() -> f64 {
        Self::snapshot().dragha_engine_expert_residency
    }

    /// One-line WS6 summary: resolved profile name + effective WS1–WS5
    /// knob values from the cached snapshot. Profile name/explicitness are
    /// re-probed from the live env (no snapshot field is stored); call
    /// after capture/refresh, e.g. once at engine startup.
    pub fn deployment_profile_summary() -> String {
        let s = Self::snapshot();
        let name = std::env::var("DRAGHAENGINE_PROFILE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "baseline".to_string());
        format!(
            "deployment profile={name} effective: moe_dtype={} dense_fp8={} dense_nvfp4={} \
             ple_dtype={} ssm_dtype={} kv_dtype={} idx_dtype={} zos={} mixed_prefill_decode={} \
             kv_elastic={} kv_elastic_reclaim={} qsa_tiered_kv={} hc_shared_nvfp4={} prefill_moe_tile={} prefill_attn_tile={} \
             prefill_tc_overlap={} multi_gpu={} low_vram={} expert_residency={} mtp_spec_steps={} \
             qsa_select_1pass={} qsa_score_async_k={} moe_prefill_bm64={} \
             (explicit env vars win over profile; profile fills unset knobs at capture)",
            s.dragha_engine_moe_weight_dtype,
            s.dragha_engine_dense_fp8,
            s.dragha_engine_dense_nvfp4,
            s.dragha_engine_ple_dtype,
            s.dragha_engine_ssm_dtype,
            s.dragha_engine_kv_cache_dtype,
            s.dragha_engine_index_key_dtype,
            s.dragha_engine_zero_overhead_scheduling,
            s.dragha_engine_mixed_prefill_decode,
            s.dragha_engine_kv_elastic_growth,
            s.dragha_engine_kv_elastic_reclaim,
            s.dragha_engine_qsa_tiered_kv,
            s.dragha_engine_hc_shared_nvfp4,
            s.dragha_engine_prefill_moe_tile,
            s.dragha_engine_prefill_attn_tile,
            s.dragha_engine_prefill_tc_overlap,
            s.dragha_engine_multi_gpu,
            s.dragha_engine_low_vram_profile,
            s.dragha_engine_expert_residency,
            s.dragha_engine_mtp_spec_steps,
            std::env::var("DRAGHAENGINE_QSA_SELECT_1PASS").unwrap_or_else(|_| "unset".into()),
            std::env::var("DRAGHAENGINE_QSA_SCORE_ASYNC_K").unwrap_or_else(|_| "unset".into()),
            std::env::var("DRAGHAENGINE_MOE_FP8_PREFILL_BM64").unwrap_or_else(|_| "unset".into()),
        )
    }
}

/// Reserve rollback history for two target rounds and one draft round at the model's maximum width.
pub fn get_runtime_backtracking_tokens(max_nextn: i64) -> i64 {
    let mtp_allowance = if Envs::dragha_engine_use_nextn_decode() > 0 {
        3i64.saturating_mul(max_nextn).saturating_add(1)
    } else {
        1
    };
    Envs::dragha_engine_max_backtracking_tokens().max(mtp_allowance)
}

/// Rearm environment descriptor cache (refreshes the cached [`EnvsSnapshot`]).
pub fn rearm(_name: &str) {
    Envs::refresh_cache();
}

/// Rearm all environment descriptors by refreshing the cached [`EnvsSnapshot`].
pub fn rearm_all() {
    Envs::refresh_cache();
}

/// Lowercase alias matching Python's `dragha_engine.environ.envs` module global.
#[allow(non_camel_case_types)]
pub type envs = Envs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bool_parsing() {
        assert!(!parse_bool(Some("0"), true).unwrap());
        assert!(!parse_bool(Some(""), true).unwrap());
        assert!(!parse_bool(Some("FALSE"), true).unwrap());
        assert!(parse_bool(Some("1"), false).unwrap());
        assert!(parse_bool(Some("TRUE"), false).unwrap());
        assert!(parse_bool(None, true).unwrap());
        assert!(!parse_bool(None, false).unwrap());
        assert!(parse_bool(Some("nope"), false).is_err());
    }

    #[test]
    fn max_backtracking_floor() {
        let _test_guard = environment_test_lock();
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_max_backtracking_tokens() > Envs::dragha_engine_use_nextn_decode());
    }

    #[test]
    fn snapshot_and_refresh_cache_observe_mutations() {
        let _test_guard = environment_test_lock();
        let prev = std::env::var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL").ok();

        std::env::set_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL", "123");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_ringbuffer_warning_interval(), 123);
        assert_eq!(Envs::snapshot().dragha_engine_ringbuffer_warning_interval, 123);

        // `rearm_all` also invalidates & refreshes cache.
        std::env::set_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL", "77");
        rearm_all();
        assert_eq!(Envs::dragha_engine_ringbuffer_warning_interval(), 77);

        // `try_capture` rejects invalid values without panicking.
        std::env::set_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL", "not_an_int");
        assert!(EnvsSnapshot::try_capture().is_err());
        // `capture()` falls back safely without panicking.
        let fallback = EnvsSnapshot::capture();
        assert_eq!(fallback.dragha_engine_ringbuffer_warning_interval, 60);

        match prev {
            Some(v) => std::env::set_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL", v),
            None => std::env::remove_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL"),
        }
        Envs::refresh_cache();
    }

    #[test]
    fn use_nextn_decode_i64_max_saturates_without_overflow() {
        let _test_guard = environment_test_lock();
        let prev_nextn = std::env::var("DRAGHAENGINE_USE_NEXTN_DECODE").ok();
        let prev_warn = std::env::var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL").ok();

        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "9223372036854775807");
        let snap = EnvsSnapshot::try_capture().expect("i64::MAX must saturate without overflow");
        assert_eq!(snap.dragha_engine_use_nextn_decode, i64::MAX);
        assert_eq!(snap.dragha_engine_max_backtracking_tokens, i64::MAX);

        // Also exercise the fallback `capture()` path when another env var is invalid.
        std::env::set_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL", "not_an_int");
        let fallback = EnvsSnapshot::capture();
        assert_eq!(fallback.dragha_engine_use_nextn_decode, i64::MAX);
        assert_eq!(fallback.dragha_engine_max_backtracking_tokens, i64::MAX);

        match prev_nextn {
            Some(v) => std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", v),
            None => std::env::remove_var("DRAGHAENGINE_USE_NEXTN_DECODE"),
        }
        match prev_warn {
            Some(v) => std::env::set_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL", v),
            None => std::env::remove_var("DRAGHAENGINE_RINGBUFFER_WARNING_INTERVAL"),
        }
        Envs::refresh_cache();
    }

    #[test]
    fn upstream_68f0edb_env_defaults_and_parsers() {
        let _test_guard = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K",
            "DRAGHAENGINE_KV_BLOCK_ALLOCATOR",
            "DRAGHAENGINE_MTP_DP_SYNC_ALGORITHM",
            "DRAGHAENGINE_MAX_TOP_LOGPROBS",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_MAX_BACKTRACKING_TOKENS",
        ]);
        for k in [
            "DRAGHAENGINE_PREFILL_MAX_SUM_SEQLEN_K",
            "DRAGHAENGINE_KV_BLOCK_ALLOCATOR",
            "DRAGHAENGINE_MTP_DP_SYNC_ALGORITHM",
            "DRAGHAENGINE_MAX_TOP_LOGPROBS",
            "DRAGHAENGINE_USE_NEXTN_DECODE",
            "DRAGHAENGINE_MAX_BACKTRACKING_TOKENS",
        ] {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();

        assert_eq!(DEFAULT_PREFILL_MAX_SUM_SEQLEN_K, 2 << 20);
        assert_eq!(Envs::dragha_engine_prefill_max_sum_seqlen_k(), 2 << 20);
        assert_eq!(Envs::dragha_engine_kv_block_allocator(), "freelist");
        assert_eq!(Envs::dragha_engine_mtp_dp_sync_algorithm(), "auto");
        assert_eq!(Envs::dragha_engine_max_top_logprobs(), 1024);
        assert_eq!(get_runtime_backtracking_tokens(8), 25);

        std::env::set_var("DRAGHAENGINE_MAX_TOP_LOGPROBS", "9");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_max_top_logprobs(), 16);

        std::env::set_var("DRAGHAENGINE_MAX_TOP_LOGPROBS", "0");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_max_top_logprobs(), 0);

        std::env::set_var("DRAGHAENGINE_MAX_TOP_LOGPROBS", "-3");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_max_top_logprobs(), -3);

        std::env::set_var("DRAGHAENGINE_KV_BLOCK_ALLOCATOR", "buddy");
        std::env::set_var("DRAGHAENGINE_MTP_DP_SYNC_ALGORITHM", "complex");
        std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_kv_block_allocator(), "buddy");
        assert_eq!(Envs::dragha_engine_mtp_dp_sync_algorithm(), "complex");
        assert_eq!(get_runtime_backtracking_tokens(8), 1);

        std::env::set_var("DRAGHAENGINE_KV_BLOCK_ALLOCATOR", "invalid_alloc");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(
            EnvsSnapshot::capture().dragha_engine_kv_block_allocator,
            "freelist"
        );

        std::env::remove_var("DRAGHAENGINE_KV_BLOCK_ALLOCATOR");
        std::env::set_var("DRAGHAENGINE_MTP_DP_SYNC_ALGORITHM", "invalid_algo");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(
            EnvsSnapshot::capture().dragha_engine_mtp_dp_sync_algorithm,
            "auto"
        );
    }

    #[test]
    fn qwen4_and_fa4_env_defaults_and_validation() {
        let _test_guard = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_PLE_ON_GPU",
            "DRAGHAENGINE_PLE_STORAGE_TIER",
            "DRAGHAENGINE_SSM_DTYPE",
            "DRAGHAENGINE_KV_CACHE_DTYPE",
            "DRAGHAENGINE_INDEX_KEY_DTYPE",
            "DRAGHAENGINE_MOE_WEIGHT_DTYPE",
            "DRAGHAENGINE_DENSE_FP8",
            "DRAGHAENGINE_DENSE_NVFP4",
            "DRAGHAENGINE_PREFILL_DENSE_MXFP8",
            "DRAGHAENGINE_DENSE_FP8_PACK",
            "DRAGHAENGINE_PROFILE_DECODE_OPS",
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_ENABLE_MTP",
            "DRAGHAENGINE_ATTN_BACKEND",
            "DRAGHAENGINE_FA4_RESCALE_THRESHOLD",
            "DRAGHAENGINE_SM100_PDL",
            "DRAGHAENGINE_ENABLE_VRAM_OFFLOAD",
            "DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB",
            "DRAGHAENGINE_OFFLOAD_DISK_DIR",
        ]);
        for k in [
            "DRAGHAENGINE_PLE_ON_GPU",
            "DRAGHAENGINE_PLE_STORAGE_TIER",
            "DRAGHAENGINE_SSM_DTYPE",
            "DRAGHAENGINE_KV_CACHE_DTYPE",
            "DRAGHAENGINE_INDEX_KEY_DTYPE",
            "DRAGHAENGINE_MOE_WEIGHT_DTYPE",
            "DRAGHAENGINE_DENSE_FP8",
            "DRAGHAENGINE_DENSE_NVFP4",
            "DRAGHAENGINE_PREFILL_DENSE_MXFP8",
            "DRAGHAENGINE_DENSE_FP8_PACK",
            "DRAGHAENGINE_PROFILE_DECODE_OPS",
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_ENABLE_MTP",
            "DRAGHAENGINE_ATTN_BACKEND",
            "DRAGHAENGINE_FA4_RESCALE_THRESHOLD",
            "DRAGHAENGINE_SM100_PDL",
            "DRAGHAENGINE_ENABLE_VRAM_OFFLOAD",
            "DRAGHAENGINE_OFFLOAD_RAM_BUDGET_GB",
            "DRAGHAENGINE_OFFLOAD_DISK_DIR",
        ] {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();

        assert!(!Envs::dragha_engine_ple_on_gpu());
        assert_eq!(Envs::dragha_engine_ple_storage_tier(), "ram");
        for choice in ["auto", "ram", "disk", "gpu"] {
            std::env::set_var("DRAGHAENGINE_PLE_STORAGE_TIER", choice);
            Envs::refresh_cache();
            assert_eq!(Envs::dragha_engine_ple_storage_tier(), choice);
        }
        std::env::remove_var("DRAGHAENGINE_PLE_STORAGE_TIER");
        assert_eq!(Envs::dragha_engine_ssm_dtype(), "fp32");
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp8");
        assert_eq!(Envs::dragha_engine_index_key_dtype(), "int8");
        assert_eq!(Envs::dragha_engine_ple_dtype(), "nf4");
        assert!(Envs::dragha_engine_zero_overhead_scheduling());
        assert_eq!(Envs::dragha_engine_moe_weight_dtype(), "fp8");
        assert!(Envs::dragha_engine_dense_fp8());
        assert!(!Envs::dragha_engine_dense_nvfp4());
        assert!(!Envs::dragha_engine_dense_fp8_pack());
        assert!(!Envs::dragha_engine_dense_fp8_pack_effective());
        assert!(!Envs::dragha_engine_profile_decode_ops());
        assert!(Envs::dragha_engine_cuda_graph());
        assert!(!Envs::dragha_engine_enable_mtp());
        assert_eq!(Envs::dragha_engine_attn_backend(), "auto");
        assert_eq!(Envs::dragha_engine_fa4_rescale_threshold(), 8.0);
        assert!(Envs::dragha_engine_sm100_pdl());
        assert!(!Envs::dragha_engine_enable_vram_offload());
        assert_eq!(Envs::dragha_engine_offload_ram_budget_gb(), None);
        assert_eq!(Envs::dragha_engine_offload_disk_dir(), None);

        std::env::set_var("DRAGHAENGINE_PLE_ON_GPU", "1");
        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", "bf16");
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "0");
        std::env::set_var("DRAGHAENGINE_ENABLE_MTP", "1");
        std::env::set_var("DRAGHAENGINE_SM100_PDL", "0");
        std::env::set_var("DRAGHAENGINE_FA4_RESCALE_THRESHOLD", "4.5");
        for choice in ["auto", "fa4", "qsa", "cpu_fa4"] {
            std::env::set_var("DRAGHAENGINE_ATTN_BACKEND", choice);
            Envs::refresh_cache();
            assert_eq!(Envs::dragha_engine_attn_backend(), choice);
        }
        assert!(Envs::dragha_engine_ple_on_gpu());
        assert_eq!(Envs::dragha_engine_ssm_dtype(), "bf16");
        assert!(!Envs::dragha_engine_cuda_graph());
        assert!(Envs::dragha_engine_enable_mtp());
        assert!(!Envs::dragha_engine_sm100_pdl());
        assert_eq!(Envs::dragha_engine_fa4_rescale_threshold(), 4.5);

        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", "fp16");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_ssm_dtype, "fp32");
        std::env::remove_var("DRAGHAENGINE_SSM_DTYPE");

        for choice in ["bf16", "fp4", "nvfp4", "fp8"] {
            std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", choice);
            Envs::refresh_cache();
            assert_eq!(Envs::dragha_engine_kv_cache_dtype(), choice);
        }
        std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", "int8");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_kv_cache_dtype, "fp8");
        std::env::remove_var("DRAGHAENGINE_KV_CACHE_DTYPE");

        for choice in ["fp8", "nvfp4"] {
            std::env::set_var("DRAGHAENGINE_MOE_WEIGHT_DTYPE", choice);
            Envs::refresh_cache();
            assert_eq!(Envs::dragha_engine_moe_weight_dtype(), choice);
        }
        std::env::set_var("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "int4");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_moe_weight_dtype, "fp8");
        std::env::remove_var("DRAGHAENGINE_MOE_WEIGHT_DTYPE");

        std::env::set_var("DRAGHAENGINE_ATTN_BACKEND", "invalid_backend");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_attn_backend, "auto");
        std::env::remove_var("DRAGHAENGINE_ATTN_BACKEND");

        std::env::set_var("DRAGHAENGINE_FA4_RESCALE_THRESHOLD", "-1.0");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_fa4_rescale_threshold, 8.0);

        std::env::set_var("DRAGHAENGINE_FA4_RESCALE_THRESHOLD", "64.0");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_fa4_rescale_threshold, 8.0);

        std::env::set_var("DRAGHAENGINE_DENSE_FP8", "0");
        std::env::set_var("DRAGHAENGINE_PROFILE_DECODE_OPS", "1");
        Envs::refresh_cache();
        assert!(!Envs::dragha_engine_dense_fp8());
        assert!(Envs::dragha_engine_profile_decode_ops());

        std::env::set_var("DRAGHAENGINE_DENSE_FP8_PACK", "1");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_dense_fp8_pack());
        // Pack stays ineffective while dense FP8 itself is off.
        assert!(!Envs::dragha_engine_dense_fp8_pack_effective());
        std::env::set_var("DRAGHAENGINE_DENSE_FP8", "1");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_dense_fp8_pack_effective());
        std::env::set_var("DRAGHAENGINE_DENSE_NVFP4", "1");
        Envs::refresh_cache();
        assert!(!Envs::dragha_engine_dense_fp8_pack_effective());
        std::env::remove_var("DRAGHAENGINE_DENSE_NVFP4");

        std::env::set_var("DRAGHAENGINE_DENSE_FP8_PACK", "yes");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert!(!EnvsSnapshot::capture().dragha_engine_dense_fp8_pack);
    }

    #[test]
    fn index_key_dtype_capture_restore_and_invalid() {
        let _test_guard = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&["DRAGHAENGINE_INDEX_KEY_DTYPE"]);

        std::env::remove_var("DRAGHAENGINE_INDEX_KEY_DTYPE");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_index_key_dtype(), "int8");

        std::env::set_var("DRAGHAENGINE_INDEX_KEY_DTYPE", "bf16");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_index_key_dtype(), "bf16");
        assert_eq!(
            EnvsSnapshot::try_capture()
                .unwrap()
                .dragha_engine_index_key_dtype,
            "bf16"
        );

        std::env::set_var("DRAGHAENGINE_INDEX_KEY_DTYPE", " INT8 ");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_index_key_dtype(), "int8");

        std::env::set_var("DRAGHAENGINE_INDEX_KEY_DTYPE", "fp4");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_index_key_dtype, "int8");
        std::env::remove_var("DRAGHAENGINE_INDEX_KEY_DTYPE");
    }

    #[test]
    fn kv_cache_dtype_fp8_capture_restore_and_invalid() {
        let _test_guard = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&["DRAGHAENGINE_KV_CACHE_DTYPE"]);

        // Default is fp8 after broad G4 quality gate (10,782 tokens, dNLL=-0.000868).
        std::env::remove_var("DRAGHAENGINE_KV_CACHE_DTYPE");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp8");
        assert_eq!(
            EnvsSnapshot::try_capture()
                .unwrap()
                .dragha_engine_kv_cache_dtype,
            "fp8"
        );

        // fp8 is an independent choice alongside the retained fp4/nvfp4.
        std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", "fp8");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp8");
        assert_eq!(
            EnvsSnapshot::try_capture()
                .unwrap()
                .dragha_engine_kv_cache_dtype,
            "fp8"
        );
        assert_eq!(EnvsSnapshot::capture().dragha_engine_kv_cache_dtype, "fp8");

        std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", " FP8 ");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp8");
        std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", "bfloat16");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "bf16");

        for choice in ["bf16", "fp4", "nvfp4"] {
            std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", choice);
            Envs::refresh_cache();
            assert_eq!(Envs::dragha_engine_kv_cache_dtype(), choice);
        }

        // Invalid values fail strict capture and fall back to fp8 leniently.
        std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", "int8");
        let err = EnvsSnapshot::try_capture().unwrap_err();
        assert!(err.contains("DRAGHAENGINE_KV_CACHE_DTYPE"), "{err}");
        assert_eq!(EnvsSnapshot::capture().dragha_engine_kv_cache_dtype, "fp8");

        // Removing the override restores the default (guard restores the
        // process value captured above on drop).
        std::env::remove_var("DRAGHAENGINE_KV_CACHE_DTYPE");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp8");
    }

    #[test]
    fn elastic_kv_kernel_lever_and_multigpu_env_defaults_and_validation() {
        let _test_guard = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_KV_ELASTIC_GROWTH",
            "DRAGHAENGINE_KV_GROW_CHUNK_MB",
            "DRAGHAENGINE_HC_SHARED_NVFP4",
            "DRAGHAENGINE_PREFILL_MOE_TILE",
            "DRAGHAENGINE_PREFILL_ATTN_TILE",
            "DRAGHAENGINE_PREFILL_TC_OVERLAP",
            "DRAGHAENGINE_MULTI_GPU",
            "DRAGHAENGINE_MULTI_GPU_STRATEGY",
            "DRAGHAENGINE_EXPERT_RESIDENCY",
            "DRAGHAENGINE_LOW_VRAM_PROFILE",
            "DRAGHAENGINE_PROFILE",
        ]);
        for k in [
            "DRAGHAENGINE_KV_ELASTIC_GROWTH",
            "DRAGHAENGINE_KV_GROW_CHUNK_MB",
            "DRAGHAENGINE_HC_SHARED_NVFP4",
            "DRAGHAENGINE_PREFILL_MOE_TILE",
            "DRAGHAENGINE_PREFILL_ATTN_TILE",
            "DRAGHAENGINE_PREFILL_TC_OVERLAP",
            "DRAGHAENGINE_MULTI_GPU",
            "DRAGHAENGINE_MULTI_GPU_STRATEGY",
            "DRAGHAENGINE_EXPERT_RESIDENCY",
            "DRAGHAENGINE_LOW_VRAM_PROFILE",
            "DRAGHAENGINEESIDENCY",
            "DRAGHAENGINE_LOW_VRAM_PROFILE",
            "DRAGHAENGINE_PROFILE",
        ] {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();

        // Defaults preserve today's behavior: fixed pre-allocation, FP8
        // HC/shared kernels, single-GPU serving.
        assert!(!Envs::dragha_engine_kv_elastic_growth());
        assert_eq!(Envs::dragha_engine_kv_grow_chunk_mb(), 512);
        assert!(!Envs::dragha_engine_hc_shared_nvfp4());
        assert_eq!(Envs::dragha_engine_prefill_moe_tile(), "auto");
        assert_eq!(Envs::dragha_engine_prefill_attn_tile(), "auto");
        assert!(!Envs::dragha_engine_prefill_tc_overlap());
        assert_eq!(Envs::dragha_engine_multi_gpu(), "off");
        assert_eq!(Envs::dragha_engine_prefix_cache_gpu_slots(), None);
        assert!(!Envs::dragha_engine_mtp_prealloc_max_batch());
        assert_eq!(Envs::dragha_engine_multi_gpu_strategy(), "auto");
        assert_eq!(Envs::dragha_engine_expert_residency(), 1.0);
        assert_eq!(Envs::dragha_engine_low_vram_profile(), "off");

        std::env::set_var("DRAGHAENGINE_KV_ELASTIC_GROWTH", "1");
        std::env::set_var("DRAGHAENGINE_KV_GROW_CHUNK_MB", "256");
        std::env::set_var("DRAGHAENGINE_HC_SHARED_NVFP4", "true");
        std::env::set_var("DRAGHAENGINE_PREFILL_MOE_TILE", "128");
        std::env::set_var("DRAGHAENGINE_PREFILL_ATTN_TILE", "64");
        std::env::set_var("DRAGHAENGINE_PREFILL_TC_OVERLAP", "1");
        std::env::set_var("DRAGHAENGINE_MULTI_GPU", "auto");
        std::env::set_var("DRAGHAENGINE_MULTI_GPU_STRATEGY", "ppxep");
        std::env::set_var("DRAGHAENGINE_LOW_VRAM_PROFILE", "auto");
        std::env::set_var("DRAGHAENGINE_EXPERT_RESIDENCY", "0.75");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_kv_elastic_growth());
        assert_eq!(Envs::dragha_engine_kv_grow_chunk_mb(), 256);
        assert!(Envs::dragha_engine_hc_shared_nvfp4());
        assert_eq!(Envs::dragha_engine_prefill_moe_tile(), "128");
        assert_eq!(Envs::dragha_engine_prefill_attn_tile(), "64");
        assert!(Envs::dragha_engine_prefill_tc_overlap());
        assert_eq!(Envs::dragha_engine_multi_gpu(), "auto");
        assert_eq!(Envs::dragha_engine_multi_gpu_strategy(), "ppxep");
        assert_eq!(Envs::dragha_engine_expert_residency(), 0.75);
        assert_eq!(Envs::dragha_engine_low_vram_profile(), "auto");

        // Invalid values: strict capture rejects, lenient capture falls back.
        std::env::set_var("DRAGHAENGINE_MULTI_GPU_STRATEGY", "hybrid");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(
            EnvsSnapshot::capture().dragha_engine_multi_gpu_strategy,
            "auto"
        );
        std::env::remove_var("DRAGHAENGINE_MULTI_GPU_STRATEGY");

        std::env::set_var("DRAGHAENGINE_EXPERT_RESIDENCY", "1.5");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_expert_residency, 1.0);
        std::env::set_var("DRAGHAENGINE_EXPERT_RESIDENCY", "-0.1");
        assert!(EnvsSnapshot::try_capture().is_err());


        std::env::set_var("DRAGHAENGINE_LOW_VRAM_PROFILE", "sometimes");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_low_vram_profile, "off");
        std::env::set_var("DRAGHAENGINE_KV_GROW_CHUNK_MB", "0");
        assert!(EnvsSnapshot::try_capture().is_err());
    }

    #[test]
    fn qsa_tiered_kv_env_defaults_and_validation() {
        let _test_guard = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_QSA_TIERED_KV",
            "DRAGHAENGINE_QSA_HOT_KV_MB",
            "DRAGHAENGINE_KV_DISK_BUDGET_MB",
        ]);
        std::env::remove_var("DRAGHAENGINE_QSA_TIERED_KV");
        std::env::remove_var("DRAGHAENGINE_QSA_HOT_KV_MB");
        std::env::remove_var("DRAGHAENGINE_KV_DISK_BUDGET_MB");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_qsa_tiered_kv(), "off");
        assert_eq!(Envs::dragha_engine_qsa_hot_kv_mb(), 768);
        assert_eq!(Envs::dragha_engine_kv_disk_budget_mb(), 16_384);

        std::env::set_var("DRAGHAENGINE_QSA_TIERED_KV", " Auto ");
        std::env::set_var("DRAGHAENGINE_QSA_HOT_KV_MB", "1024");
        std::env::set_var("DRAGHAENGINE_KV_DISK_BUDGET_MB", "8192");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_qsa_tiered_kv(), "auto");
        assert_eq!(Envs::dragha_engine_qsa_hot_kv_mb(), 1024);
        assert_eq!(Envs::dragha_engine_kv_disk_budget_mb(), 8192);

        std::env::set_var("DRAGHAENGINE_QSA_TIERED_KV", "bogus");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_qsa_tiered_kv, "off");
    }

    #[test]
    fn deployment_profile_resolution_pure() {
        let none = |_: &str| None;
        let perf = resolve_profile("perf", &none).unwrap();
        assert!(perf.contains(&("DRAGHAENGINE_DENSE_FP8", "false")));
        assert!(perf.contains(&("DRAGHAENGINE_DENSE_NVFP4", "false")));
        assert!(perf.contains(&("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "fp8")));
        assert!(perf.contains(&("DRAGHAENGINE_PLE_DTYPE", "fp8")));
        assert!(perf.contains(&("DRAGHAENGINE_KV_CACHE_DTYPE", "fp4")));
        assert!(perf.contains(&("DRAGHAENGINE_INDEX_KEY_DTYPE", "int8")));
        assert!(perf.contains(&("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_MIXED_PREFILL_DECODE", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_CUDA_GRAPH", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_SM100_PDL", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_SM100_MULTI_STREAM", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_KV_ELASTIC_GROWTH", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_KV_ELASTIC_RECLAIM", "true")));
        assert!(perf.contains(&("DRAGHAENGINE_QSA_TIERED_KV", "off")));
        assert!(perf.contains(&("DRAGHAENGINE_MTP_SPEC_STEPS", "2")));
        assert!(perf.contains(&("DRAGHAENGINE_MOE_FP8_PREFILL_BM64", "1")));
        assert!(perf.contains(&("DRAGHAENGINE_QSA_SELECT_1PASS", "1")));
        assert!(perf.contains(&("DRAGHAENGINE_QSA_SCORE_ASYNC_K", "1")));
        assert!(!perf.contains(&("DRAGHAENGINE_HC_SHARED_NVFP4", "true")));
        let some = |k: &str| {
            if k == "DRAGHAENGINE_DENSE_NVFP4" {
                Some("0".to_string())
            } else {
                None
            }
        };
        assert!(!resolve_profile("perf", &some)
            .unwrap()
            .iter()
            .any(|(k, _)| *k == "DRAGHAENGINE_DENSE_NVFP4"));
        assert!(resolve_profile("bogus", &none).is_err());
        assert!(resolve_profile("", &none).unwrap().is_empty());
        assert!(resolve_profile("off", &none).unwrap().is_empty());
        let low = resolve_profile("low-vram", &none).unwrap();
        assert!(low.contains(&("DRAGHAENGINE_DENSE_NVFP4", "true")));
        assert!(low.contains(&("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "nvfp4")));
        assert!(low.contains(&("DRAGHAENGINE_PLE_DTYPE", "nf4")));
        assert!(low.contains(&("DRAGHAENGINE_LOW_VRAM_PROFILE", "auto")));
        assert!(low.contains(&("DRAGHAENGINE_EXPERT_RESIDENCY", "0.75")));
        assert!(low.contains(&("DRAGHAENGINE_KV_CACHE_DTYPE", "fp4")));
        assert!(low.contains(&("DRAGHAENGINE_KV_ELASTIC_RECLAIM", "true")));
        assert!(low.contains(&("DRAGHAENGINE_QSA_TIERED_KV", "auto")));
        assert!(low.contains(&("DRAGHAENGINE_ENABLE_VRAM_OFFLOAD", "true")));
        let mg = resolve_profile("multi-gpu", &none).unwrap();
        assert!(mg.contains(&("DRAGHAENGINE_MULTI_GPU", "auto")));
        assert!(mg.contains(&("DRAGHAENGINE_LOW_VRAM_PROFILE", "advisory")));
        assert!(mg.contains(&("DRAGHAENGINE_KV_ELASTIC_GROWTH", "true")));
        assert!(mg.contains(&("DRAGHAENGINE_KV_ELASTIC_RECLAIM", "true")));
        assert!(mg.contains(&("DRAGHAENGINE_MOE_WEIGHT_DTYPE", "fp8")));
        assert!(mg.contains(&("DRAGHAENGINE_KV_CACHE_DTYPE", "fp4")));
        assert!(mg.contains(&("DRAGHAENGINE_INDEX_KEY_DTYPE", "int8")));
        assert!(mg.contains(&("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", "true")));
        assert!(mg.contains(&("DRAGHAENGINE_MIXED_PREFILL_DECODE", "true")));
        assert!(mg.contains(&("DRAGHAENGINE_CUDA_GRAPH", "true")));
        assert!(mg.contains(&("DRAGHAENGINE_QSA_TIERED_KV", "off")));
        assert!(mg.contains(&("DRAGHAENGINE_MTP_SPEC_STEPS", "2")));
        assert!(mg.contains(&("DRAGHAENGINE_MOE_FP8_PREFILL_BM64", "1")));
        assert!(mg.contains(&("DRAGHAENGINE_QSA_SELECT_1PASS", "1")));
        assert!(mg.contains(&("DRAGHAENGINE_QSA_SCORE_ASYNC_K", "1")));
        assert!(!mg.contains(&("DRAGHAENGINE_HC_SHARED_NVFP4", "true")));

        // `multi-gpu` must carry the full `perf` quality/speed stack, differing
        // only in the fleet-mode keys.
        for (key, value) in perf {
            if matches!(key, "DRAGHAENGINE_MULTI_GPU" | "DRAGHAENGINE_LOW_VRAM_PROFILE") {
                continue;
            }
            assert!(
                mg.contains(&(key, value)),
                "multi-gpu missing perf knob {key}={value}"
            );
        }

        // Explicit-env precedence is uniform across every implied key of every
        // profile: an explicit value removes that key from the resolution.
        for profile in [
            DeploymentProfile::Perf,
            DeploymentProfile::LowVram,
            DeploymentProfile::MultiGpu,
        ] {
            let mut seen = std::collections::BTreeSet::new();
            for (key, _) in profile.implied() {
                assert!(seen.insert(*key), "duplicate implied knob {key}");
                let explicit = |k: &str| {
                    if k == *key {
                        Some("explicit".to_string())
                    } else {
                        None
                    }
                };
                let resolved = resolve_profile(profile.as_str(), &explicit).unwrap();
                assert!(
                    !resolved.iter().any(|(k, _)| k == key),
                    "{key} must be filtered when explicit for {}",
                    profile.as_str()
                );
            }
        }
    }

    #[test]
    fn deployment_profile_capture_and_explicit_wins() {
        let _test_guard = environment_test_lock();
        let keys = [
            "DRAGHAENGINE_PROFILE",
            "DRAGHAENGINE_DENSE_FP8",
            "DRAGHAENGINE_DENSE_NVFP4",
            "DRAGHAENGINE_PREFILL_DENSE_MXFP8",
            "DRAGHAENGINE_MOE_WEIGHT_DTYPE",
            "DRAGHAENGINE_PLE_DTYPE",
            "DRAGHAENGINE_SSM_DTYPE",
            "DRAGHAENGINE_KV_CACHE_DTYPE",
            "DRAGHAENGINE_INDEX_KEY_DTYPE",
            "DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING",
            "DRAGHAENGINE_MIXED_PREFILL_DECODE",
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_SM100_PDL",
            "DRAGHAENGINE_SM100_MULTI_STREAM",
            "DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING",
            "DRAGHAENGINE_KV_ELASTIC_GROWTH",
            "DRAGHAENGINE_KV_GROW_CHUNK_MB",
            "DRAGHAENGINE_MULTI_GPU",
            "DRAGHAENGINE_LOW_VRAM_PROFILE",
            "DRAGHAENGINE_EXPERT_RESIDENCY",
            "DRAGHAENGINE_MTP_SPEC_STEPS",
            "DRAGHAENGINE_MTP_PREALLOC_MAX_BATCH",
            "DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4",
            "DRAGHAENGINE_PREFIX_CACHE_GPU_SLOTS",
            "DRAGHAENGINE_MOE_FP8_PREFILL_BM64",
            "DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT",
            "DRAGHAENGINE_QSA_SELECT_1PASS",
            "DRAGHAENGINE_QSA_SCORE_ASYNC_K",
            "DRAGHAENGINE_QSA_SCORE_INT8_TC",
        ];
        let _restore = EnvironmentRestore::capture(&keys);
        for k in keys {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();
        // Unset profile == baseline defaults.
        assert!(!Envs::dragha_engine_dense_nvfp4());
        assert!(Envs::dragha_engine_mixed_prefill_decode());
        assert!(!Envs::dragha_engine_kv_elastic_growth());
        assert_eq!(Envs::dragha_engine_low_vram_profile(), "off");
        assert_eq!(Envs::dragha_engine_expert_residency(), 1.0);
        assert_eq!(Envs::dragha_engine_multi_gpu(), "off");
        assert_eq!(Envs::dragha_engine_prefix_cache_gpu_slots(), None);
        assert!(!Envs::dragha_engine_mtp_prealloc_max_batch());
        assert!(Envs::deployment_profile_summary().contains("profile=baseline"));

        std::env::set_var("DRAGHAENGINE_PROFILE", "perf");
        Envs::refresh_cache();
        assert!(!Envs::dragha_engine_dense_fp8());
        assert!(!Envs::dragha_engine_dense_nvfp4());
        assert!(Envs::dragha_engine_prefill_dense_mxfp8());
        assert_eq!(Envs::dragha_engine_moe_weight_dtype(), "fp8");
        assert_eq!(Envs::dragha_engine_ple_dtype(), "fp8");
        assert_eq!(Envs::dragha_engine_ssm_dtype(), "bf16");
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp4");
        assert_eq!(Envs::dragha_engine_index_key_dtype(), "int8");
        assert!(Envs::dragha_engine_zero_overhead_scheduling());
        assert!(Envs::dragha_engine_mixed_prefill_decode());
        assert!(Envs::dragha_engine_cuda_graph());
        assert!(Envs::dragha_engine_sm100_pdl());
        assert!(Envs::dragha_engine_sm100_multi_stream());
        assert!(Envs::dragha_engine_sm100_cuda_graph_padding());
        assert!(Envs::dragha_engine_kv_elastic_growth());
        assert!(Envs::dragha_engine_kv_elastic_reclaim());
        assert_eq!(Envs::dragha_engine_qsa_tiered_kv(), "off");
        assert!(!Envs::dragha_engine_hc_shared_nvfp4());
        assert_eq!(Envs::dragha_engine_mtp_spec_steps(), 2);
        assert!(Envs::dragha_engine_mtp_prealloc_max_batch());
        assert_eq!(Envs::dragha_engine_kv_grow_chunk_mb(), 2048);
        assert_eq!(Envs::dragha_engine_prefix_cache_gpu_slots(), None);
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SCORE_INT8_TC").as_deref(), Ok("1"));
        assert!(Envs::deployment_profile_summary().contains("profile=perf"));
        assert!(Envs::deployment_profile_summary().contains("dense_nvfp4=false"));
        assert!(Envs::deployment_profile_summary().contains("moe_dtype=fp8"));
        assert!(Envs::deployment_profile_summary().contains("mtp_spec_steps=2"));
        assert!(Envs::deployment_profile_summary().contains("qsa_select_1pass=1"));
        assert!(Envs::deployment_profile_summary().contains("qsa_score_async_k=1"));
        assert!(Envs::deployment_profile_summary().contains("moe_prefill_bm64=1"));
        // Native C++ getenv knobs are visible to shims when implied by profile.
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SELECT_1PASS").as_deref(), Ok("1"));
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SCORE_ASYNC_K").as_deref(), Ok("1"));
        assert_eq!(std::env::var("DRAGHAENGINE_MOE_FP8_PREFILL_BM64").as_deref(), Ok("1"));
        assert_eq!(std::env::var("DRAGHAENGINE_PREFILL_MOE_TILE").as_deref(), Ok("auto"));
        assert_eq!(std::env::var("DRAGHAENGINE_PREFILL_TC_OVERLAP").as_deref(), Ok("false"));

        // Explicit per-flag env always wins over perf profile.
        std::env::set_var("DRAGHAENGINE_DENSE_NVFP4", "1");
        std::env::set_var("DRAGHAENGINE_MIXED_PREFILL_DECODE", "0");
        std::env::set_var("DRAGHAENGINE_MTP_SPEC_STEPS", "0");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_dense_nvfp4());
        assert!(!Envs::dragha_engine_mixed_prefill_decode());
        assert_eq!(Envs::dragha_engine_mtp_spec_steps(), 0);
        std::env::remove_var("DRAGHAENGINE_DENSE_NVFP4");
        std::env::remove_var("DRAGHAENGINE_MIXED_PREFILL_DECODE");
        std::env::remove_var("DRAGHAENGINE_MTP_SPEC_STEPS");

        std::env::set_var("DRAGHAENGINE_PROFILE", "low-vram");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_dense_nvfp4());
        assert_eq!(Envs::dragha_engine_moe_weight_dtype(), "nvfp4");
        assert_eq!(Envs::dragha_engine_ple_dtype(), "nf4");
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp4");
        assert!(Envs::dragha_engine_kv_elastic_growth());
        assert!(Envs::dragha_engine_kv_elastic_reclaim());
        assert_eq!(Envs::dragha_engine_qsa_tiered_kv(), "auto");
        assert_eq!(Envs::dragha_engine_low_vram_profile(), "auto");
        assert_eq!(Envs::dragha_engine_expert_residency(), 0.75);
        assert_eq!(Envs::dragha_engine_multi_gpu(), "off");
        assert_eq!(Envs::dragha_engine_prefix_cache_gpu_slots(), Some(0));
        assert!(!Envs::dragha_engine_mtp_prealloc_max_batch());

        // Explicit per-flag env always wins over the profile.
        std::env::set_var("DRAGHAENGINE_KV_ELASTIC_GROWTH", "0");
        std::env::set_var("DRAGHAENGINE_EXPERT_RESIDENCY", "0.5");
        Envs::refresh_cache();
        assert!(!Envs::dragha_engine_kv_elastic_growth());
        assert_eq!(Envs::dragha_engine_expert_residency(), 0.5);
        std::env::remove_var("DRAGHAENGINE_KV_ELASTIC_GROWTH");
        std::env::remove_var("DRAGHAENGINE_EXPERT_RESIDENCY");

        std::env::set_var("DRAGHAENGINE_PROFILE", "multi-gpu");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_multi_gpu(), "auto");
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp4");
        assert!(Envs::dragha_engine_kv_elastic_growth());
        assert!(Envs::dragha_engine_kv_elastic_reclaim());
        assert_eq!(Envs::dragha_engine_qsa_tiered_kv(), "off");
        assert_eq!(Envs::dragha_engine_low_vram_profile(), "advisory");
        assert_eq!(Envs::dragha_engine_mtp_spec_steps(), 2);
        assert!(Envs::dragha_engine_mtp_prealloc_max_batch());
        assert_eq!(Envs::dragha_engine_kv_grow_chunk_mb(), 2048);
        assert_eq!(Envs::dragha_engine_prefix_cache_gpu_slots(), None);
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SCORE_INT8_TC").as_deref(), Ok("1"));
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SELECT_1PASS").as_deref(), Ok("1"));
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SCORE_ASYNC_K").as_deref(), Ok("1"));
        assert_eq!(std::env::var("DRAGHAENGINE_MOE_FP8_PREFILL_BM64").as_deref(), Ok("1"));
        assert!(Envs::deployment_profile_summary().contains("profile=multi-gpu"));
        assert!(Envs::deployment_profile_summary().contains("multi_gpu=auto"));

        // Invalid profile: strict rejects, lenient falls back to defaults.
        std::env::set_var("DRAGHAENGINE_PROFILE", "bogus");
        assert!(EnvsSnapshot::try_capture().is_err());
        let fallback = EnvsSnapshot::capture();
        assert!(!fallback.dragha_engine_kv_elastic_growth);
        assert_eq!(fallback.dragha_engine_multi_gpu, "off");
    }

    #[test]
    fn prefix_cache_and_decode_interleave_env_defaults_and_validation() {
        let _test_guard = environment_test_lock();
        let keys = [
            "DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES",
            "DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS",
            "DRAGHAENGINE_DECODE_INTERLEAVE_STEPS",
            "DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS",
        ];
        let _restore = EnvironmentRestore::capture(&keys);
        for k in keys {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();

        assert_eq!(Envs::dragha_engine_prefix_cache_max_entries(), None);
        assert_eq!(Envs::dragha_engine_prefix_cache_every_tokens(), 8192);
        assert_eq!(Envs::dragha_engine_decode_interleave_steps(), 8);
        assert_eq!(Envs::dragha_engine_decode_interleave_chunk_tokens(), 4096);

        std::env::set_var("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES", "64");
        std::env::set_var("DRAGHAENGINE_PREFIX_CACHE_EVERY_TOKENS", "0");
        std::env::set_var("DRAGHAENGINE_DECODE_INTERLEAVE_STEPS", "0");
        std::env::set_var("DRAGHAENGINE_DECODE_INTERLEAVE_CHUNK_TOKENS", "2048");
        Envs::refresh_cache();

        assert_eq!(Envs::dragha_engine_prefix_cache_max_entries(), Some(64));
        assert_eq!(Envs::dragha_engine_prefix_cache_every_tokens(), 0);
        assert_eq!(Envs::dragha_engine_decode_interleave_steps(), 0);
        assert_eq!(Envs::dragha_engine_decode_interleave_chunk_tokens(), 2048);

        // Zero or invalid max_entries is rejected by strict capture and falls back to None.
        std::env::set_var("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES", "0");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_prefix_cache_max_entries, None);

        std::env::set_var("DRAGHAENGINE_PREFIX_CACHE_MAX_ENTRIES", "not-a-number");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_prefix_cache_max_entries, None);
    }

    #[test]
    fn dflash2_path_env_trims_and_ignores_blank() {
        let _test_guard = environment_test_lock();
        let keys = ["DRAGHAENGINE_DFLASH2_PATH"];
        let _restore = EnvironmentRestore::capture(&keys);
        std::env::remove_var("DRAGHAENGINE_DFLASH2_PATH");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_dflash2_path(), None);

        std::env::set_var("DRAGHAENGINE_DFLASH2_PATH", "   ");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_dflash2_path(), None);

        std::env::set_var("DRAGHAENGINE_DFLASH2_PATH", " /content/models/Qwen4-35B-A3B-Dflash2 ");
        Envs::refresh_cache();
        assert_eq!(
            Envs::dragha_engine_dflash2_path().as_deref(),
            Some("/content/models/Qwen4-35B-A3B-Dflash2")
        );
    }

    #[test]
    fn ple_dtype_capture_restore_and_invalid() {
        let _test_guard = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&["DRAGHAENGINE_PLE_DTYPE"]);
        std::env::remove_var("DRAGHAENGINE_PLE_DTYPE");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_ple_dtype(), "nf4");

        std::env::set_var("DRAGHAENGINE_PLE_DTYPE", "fp8");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_ple_dtype(), "fp8");

        std::env::set_var("DRAGHAENGINE_PLE_DTYPE", " NF4 ");
        assert_eq!(EnvsSnapshot::try_capture().unwrap().dragha_engine_ple_dtype, "nf4");

        std::env::set_var("DRAGHAENGINE_PLE_DTYPE", "fp4");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_ple_dtype, "nf4");
        std::env::remove_var("DRAGHAENGINE_PLE_DTYPE");
    }

    #[test]
    fn mtp_spec_steps_env_defaults_profile_override_and_bounds() {
        let _test_guard = environment_test_lock();
        let keys = ["DRAGHAENGINE_MTP_SPEC_STEPS", "DRAGHAENGINE_PROFILE"];
        let _restore = EnvironmentRestore::capture(&keys);
        for k in keys {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_mtp_spec_steps(), 0);

        for valid in 0..=4 {
            std::env::set_var("DRAGHAENGINE_MTP_SPEC_STEPS", valid.to_string());
            assert_eq!(
                EnvsSnapshot::try_capture()
                    .unwrap()
                    .dragha_engine_mtp_spec_steps,
                valid
            );
        }

        // Out-of-range values fail strict capture and fall back to 0 on lenient capture.
        for invalid in ["-1", "5", "abc"] {
            std::env::set_var("DRAGHAENGINE_MTP_SPEC_STEPS", invalid);
            let err = EnvsSnapshot::try_capture().unwrap_err();
            assert!(
                err.contains("DRAGHAENGINE_MTP_SPEC_STEPS"),
                "error should mention DRAGHAENGINE_MTP_SPEC_STEPS: {err}"
            );
            assert_eq!(EnvsSnapshot::capture().dragha_engine_mtp_spec_steps, 0);
        }

        // Perf profile implies 2 when unset, explicit 0 disables it, explicit 3 overrides it.
        std::env::remove_var("DRAGHAENGINE_MTP_SPEC_STEPS");
        std::env::set_var("DRAGHAENGINE_PROFILE", "perf");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_mtp_spec_steps(), 2);
        assert!(Envs::dragha_engine_mtp_prealloc_max_batch());
        assert_eq!(Envs::dragha_engine_kv_grow_chunk_mb(), 2048);
        assert_eq!(Envs::dragha_engine_prefix_cache_gpu_slots(), None);
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SCORE_INT8_TC").as_deref(), Ok("1"));

        std::env::set_var("DRAGHAENGINE_MTP_SPEC_STEPS", "0");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_mtp_spec_steps(), 0);

        std::env::set_var("DRAGHAENGINE_MTP_SPEC_STEPS", "3");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_mtp_spec_steps(), 3);
    }

    #[test]
    fn modelopt_env_vars_defaults_validation_and_perf_parity() {
        let _test_guard = environment_test_lock();
        let keys = [
            "DRAGHAENGINE_PROFILE",
            "DRAGHAENGINE_SSM_DTYPE",
            "DRAGHAENGINE_KV_FP4_ROTATE",
            "DRAGHAENGINE_KV_CACHE_DTYPE",
            "DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH",
            "DRAGHAENGINE_SHARED_EXPERT_NVFP4",
            "DRAGHAENGINE_GDN_AB_BF16",
            "DRAGHAENGINE_NVFP4_QUANT_MODE",
            "DRAGHAENGINE_DFLASH2_FP8",
            "DRAGHAENGINE_MTP_ADAPTIVE_K",
            "DRAGHAENGINE_DRAFT_VOCAB_PATH",
            "DRAGHAENGINE_KV_BLOCK_ALLOCATOR",
        ];
        let _restore = EnvironmentRestore::capture(&keys);
        for k in keys {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();

        // All defaults keep parity unchanged.
        assert_eq!(Envs::dragha_engine_ssm_dtype(), "fp32");
        assert!(!Envs::dragha_engine_kv_fp4_rotate());
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp8");
        assert_eq!(Envs::dragha_engine_qsa_skip_softmax_thresh(), 0.0);
        assert!(!Envs::dragha_engine_shared_expert_nvfp4());
        assert!(Envs::dragha_engine_gdn_ab_bf16());
        assert_eq!(Envs::dragha_engine_nvfp4_quant_mode(), "rtn");
        assert_eq!(Envs::dragha_engine_nvfp4_quant_mode_id(), 0);
        assert!(!Envs::dragha_engine_dflash2_fp8());
        assert!(!Envs::dragha_engine_mtp_adaptive_k());
        assert_eq!(Envs::dragha_engine_draft_vocab_path(), None);

        // Perf profile leaves all opt-in ModelOpt runtime knobs OFF / unchanged.
        std::env::set_var("DRAGHAENGINE_PROFILE", "perf");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_ssm_dtype(), "bf16");
        assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp4");
        assert!(!Envs::dragha_engine_kv_fp4_rotate());
        assert_eq!(Envs::dragha_engine_qsa_skip_softmax_thresh(), 0.0);
        assert!(!Envs::dragha_engine_shared_expert_nvfp4());
        assert!(Envs::dragha_engine_gdn_ab_bf16());
        assert!(!Envs::dragha_engine_dflash2_fp8());
        assert!(!Envs::dragha_engine_mtp_adaptive_k());
        assert_eq!(Envs::dragha_engine_draft_vocab_path(), None);
        std::env::remove_var("DRAGHAENGINE_PROFILE");

        // A1: SSM_DTYPE=fp8
        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", " FP8 ");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_ssm_dtype(), "fp8");
        std::env::set_var("DRAGHAENGINE_SSM_DTYPE", "fp16");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_ssm_dtype, "fp32");
        std::env::remove_var("DRAGHAENGINE_SSM_DTYPE");

        // A2: KV_FP4_ROTATE
        std::env::set_var("DRAGHAENGINE_KV_FP4_ROTATE", "1");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_kv_fp4_rotate());
        std::env::remove_var("DRAGHAENGINE_KV_FP4_ROTATE");

        // A3: KV_CACHE_DTYPE=fp8k_fp4v (+ alias)
        for val in ["fp8k_fp4v", "FP8_K_FP4_V", "FP8_K_NVFP4_V"] {
            std::env::set_var("DRAGHAENGINE_KV_CACHE_DTYPE", val);
            Envs::refresh_cache();
            assert_eq!(Envs::dragha_engine_kv_cache_dtype(), "fp8k_fp4v");
        }
        std::env::remove_var("DRAGHAENGINE_KV_CACHE_DTYPE");

        // A4: QSA_SKIP_SOFTMAX_THRESH bounds [0.0, 0.1]
        std::env::set_var("DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH", "1e-4");
        Envs::refresh_cache();
        assert!((Envs::dragha_engine_qsa_skip_softmax_thresh() - 1e-4).abs() < 1e-12);
        for bad in ["-0.001", "0.11", "nan", "inf"] {
            std::env::set_var("DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH", bad);
            let err = EnvsSnapshot::try_capture().unwrap_err();
            assert!(err.contains("DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH"), "{err}");
            assert_eq!(EnvsSnapshot::capture().dragha_engine_qsa_skip_softmax_thresh, 0.0);
        }
        std::env::remove_var("DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH");

        // B1: SHARED_EXPERT_NVFP4 + GDN_AB_BF16
        std::env::set_var("DRAGHAENGINE_SHARED_EXPERT_NVFP4", "1");
        std::env::set_var("DRAGHAENGINE_GDN_AB_BF16", "0");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_shared_expert_nvfp4());
        assert!(!Envs::dragha_engine_gdn_ab_bf16());
        std::env::remove_var("DRAGHAENGINE_SHARED_EXPERT_NVFP4");
        std::env::remove_var("DRAGHAENGINE_GDN_AB_BF16");

        // B2: NVFP4_QUANT_MODE
        for (raw, norm, id) in [
            ("rtn", "rtn", 0),
            ("4o6", "4o6", 1),
            ("mse_sweep", "mse_sweep", 2),
        ] {
            std::env::set_var("DRAGHAENGINE_NVFP4_QUANT_MODE", raw);
            Envs::refresh_cache();
            assert_eq!(Envs::dragha_engine_nvfp4_quant_mode(), norm);
            assert_eq!(Envs::dragha_engine_nvfp4_quant_mode_id(), id);
        }
        std::env::set_var("DRAGHAENGINE_NVFP4_QUANT_MODE", "bad_mode");
        assert!(EnvsSnapshot::try_capture().is_err());
        assert_eq!(EnvsSnapshot::capture().dragha_engine_nvfp4_quant_mode, "rtn");
        std::env::remove_var("DRAGHAENGINE_NVFP4_QUANT_MODE");

        // C1, C3, C4
        std::env::set_var("DRAGHAENGINE_DFLASH2_FP8", "1");
        std::env::set_var("DRAGHAENGINE_MTP_ADAPTIVE_K", "1");
        std::env::set_var("DRAGHAENGINE_DRAFT_VOCAB_PATH", "  /tmp/d2t.bin  ");
        Envs::refresh_cache();
        assert!(Envs::dragha_engine_dflash2_fp8());
        assert!(Envs::dragha_engine_mtp_adaptive_k());
        assert_eq!(Envs::dragha_engine_draft_vocab_path().as_deref(), Some("/tmp/d2t.bin"));
        std::env::set_var("DRAGHAENGINE_DRAFT_VOCAB_PATH", "   ");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_draft_vocab_path(), None);

        // min_id allocator accepted
        std::env::set_var("DRAGHAENGINE_KV_BLOCK_ALLOCATOR", "min_id");
        Envs::refresh_cache();
        assert_eq!(Envs::dragha_engine_kv_block_allocator(), "min_id");
    }

    #[test]
    fn deployment_profile_native_getenv_flags_injection_precedence_and_cleanup() {
        let _test_guard = environment_test_lock();
        let keys = [
            "DRAGHAENGINE_PROFILE",
            "DRAGHAENGINE_SM100_PDL",
            "DRAGHAENGINE_PREFILL_MOE_TILE",
            "DRAGHAENGINE_PREFILL_ATTN_TILE",
            "DRAGHAENGINE_PREFILL_TC_OVERLAP",
            "DRAGHAENGINE_MOE_FP8_PREFILL_BM64",
            "DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT",
            "DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4",
            "DRAGHAENGINE_QSA_SELECT_1PASS",
            "DRAGHAENGINE_QSA_SCORE_ASYNC_K",
            "DRAGHAENGINE_QSA_SCORE_INT8_TC",
            "DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH",
            "DRAGHAENGINE_KV_FP4_ROTATE",
        ];
        let _restore = EnvironmentRestore::capture(&keys);
        for k in keys {
            std::env::remove_var(k);
        }
        Envs::refresh_cache();
        for k in &keys[1..] {
            assert!(std::env::var_os(k).is_none(), "{k} should start unset");
        }

        // Perf-only: native shims see the profile values via std::getenv.
        std::env::set_var("DRAGHAENGINE_PROFILE", "perf");
        Envs::refresh_cache();
        for (k, expected) in [
            ("DRAGHAENGINE_SM100_PDL", "true"),
            ("DRAGHAENGINE_PREFILL_MOE_TILE", "auto"),
            ("DRAGHAENGINE_PREFILL_ATTN_TILE", "auto"),
            ("DRAGHAENGINE_PREFILL_TC_OVERLAP", "false"),
            ("DRAGHAENGINE_MOE_FP8_PREFILL_BM64", "1"),
            ("DRAGHAENGINE_MOE_FP8_BK128_FUSED_QUANT", "3"),
            ("DRAGHAENGINE_MTP_DRAFT_LM_HEAD_NVFP4", "1"),
            ("DRAGHAENGINE_QSA_SELECT_1PASS", "1"),
            ("DRAGHAENGINE_QSA_SCORE_ASYNC_K", "1"),
            ("DRAGHAENGINE_QSA_SCORE_INT8_TC", "1"),
        ] {
            assert_eq!(std::env::var(k).as_deref(), Ok(expected), "{k}");
        }
        // Opt-in levers not implied by perf must stay unset.
        assert!(std::env::var_os("DRAGHAENGINE_QSA_SKIP_SOFTMAX_THRESH").is_none());
        assert!(std::env::var_os("DRAGHAENGINE_KV_FP4_ROTATE").is_none());

        // Repeated refresh while the profile is unchanged keeps the values.
        Envs::refresh_cache();
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SELECT_1PASS").as_deref(), Ok("1"));

        // Explicit env wins over profile and is not overwritten/removed.
        std::env::set_var("DRAGHAENGINE_QSA_SELECT_1PASS", "0");
        std::env::set_var("DRAGHAENGINE_MOE_FP8_PREFILL_BM64", "0");
        Envs::refresh_cache();
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SELECT_1PASS").as_deref(), Ok("0"));
        assert_eq!(std::env::var("DRAGHAENGINE_MOE_FP8_PREFILL_BM64").as_deref(), Ok("0"));
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SCORE_ASYNC_K").as_deref(), Ok("1"));

        // Removing the explicit override lets the profile apply again.
        std::env::remove_var("DRAGHAENGINE_QSA_SELECT_1PASS");
        std::env::remove_var("DRAGHAENGINE_MOE_FP8_PREFILL_BM64");
        Envs::refresh_cache();
        assert_eq!(std::env::var("DRAGHAENGINE_QSA_SELECT_1PASS").as_deref(), Ok("1"));
        assert_eq!(std::env::var("DRAGHAENGINE_MOE_FP8_PREFILL_BM64").as_deref(), Ok("1"));

        // Switching profile removes stale native flags.
        std::env::set_var("DRAGHAENGINE_PROFILE", "low-vram");
        Envs::refresh_cache();
        for k in [
            "DRAGHAENGINE_QSA_SELECT_1PASS",
            "DRAGHAENGINE_QSA_SCORE_ASYNC_K",
            "DRAGHAENGINE_QSA_SCORE_INT8_TC",
            "DRAGHAENGINE_MOE_FP8_PREFILL_BM64",
            "DRAGHAENGINE_PREFILL_MOE_TILE",
            "DRAGHAENGINE_SM100_PDL",
        ] {
            assert!(std::env::var_os(k).is_none(), "{k} should be cleared");
        }

        // Unsetting the profile removes all injected native flags.
        std::env::set_var("DRAGHAENGINE_PROFILE", "perf");
        Envs::refresh_cache();
        assert!(std::env::var_os("DRAGHAENGINE_QSA_SELECT_1PASS").is_some());
        std::env::remove_var("DRAGHAENGINE_PROFILE");
        Envs::refresh_cache();
        assert!(std::env::var_os("DRAGHAENGINE_QSA_SELECT_1PASS").is_none());
        assert!(std::env::var_os("DRAGHAENGINE_MOE_FP8_PREFILL_BM64").is_none());

        // Invalid profile: strict rejects, lenient falls back, no stale flags.
        std::env::set_var("DRAGHAENGINE_PROFILE", "perf");
        Envs::refresh_cache();
        std::env::set_var("DRAGHAENGINE_PROFILE", "bogus");
        assert!(EnvsSnapshot::try_capture().is_err());
        let fallback = EnvsSnapshot::capture();
        assert!(!fallback.dragha_engine_kv_elastic_growth);
        assert!(std::env::var_os("DRAGHAENGINE_QSA_SELECT_1PASS").is_none());
        assert!(std::env::var_os("DRAGHAENGINE_MOE_FP8_PREFILL_BM64").is_none());
    }
}
