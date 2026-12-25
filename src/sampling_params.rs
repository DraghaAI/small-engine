//! Sampling parameters for text generation.
//!
//! Port of `dragha_engine/sampling_params.py`. Follows the OpenAI text-completion
//! API. Validation mirrors `_verify_args`; greedy conversion when
//! `temperature < SAMPLING_EPS` sets `temperature=SAMPLING_EPS, top_p=1, top_k=-1`.

use serde_json::Value;

/// `SAMPLING_EPS`.
pub const SAMPLING_EPS: f64 = 1e-5;

/// `int32` max (`torch.iinfo(torch.int32).max`).
pub const INT32_MAX: i32 = i32::MAX;

/// Structured-output arguments (`so_args`). `schema_type` is `"json" | "regex" | "ebnf"`.
/// Optional `trigger_token_ids` (list of non-negative ints) and `bound_token_id`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SoArgs {
    /// Grammar format (`"json"`, `"regex"`, or `"ebnf"`).
    pub schema_type: String,
    /// Serialized schema or pattern body.
    pub schema: String,
    /// Optional non-negative trigger token ids.
    pub trigger_token_ids: Option<Vec<i64>>,
    /// Optional bound token id.
    pub bound_token_id: Option<i64>,
    /// Raw original object for fields not modeled.
    pub raw: Option<Value>,
}

impl SoArgs {
    /// Parse from a `serde_json::Value` object. Returns `None` for null.
    pub fn from_value(v: &Value) -> Option<SoArgs> {
        if v.is_null() {
            return None;
        }
        let obj = v.as_object()?;
        let schema_type = obj
            .get("schema_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let schema = obj
            .get("schema")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let trigger_token_ids = obj
            .get("trigger_token_ids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_i64).collect());
        let bound_token_id = obj.get("bound_token_id").and_then(Value::as_i64);
        Some(SoArgs {
            schema_type,
            schema,
            trigger_token_ids,
            bound_token_id,
            raw: Some(v.clone()),
        })
    }
}

/// Sampling parameters. `seq_seed` is a uint64 random seed; `None` in Python
/// becomes a random 64-bit value.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature (`>= 0.0`, finite). Values `< SAMPLING_EPS` switch to greedy.
    pub temperature: f64,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f64,
    /// Top-k token filter (`-1` to disable, or `>= 1`).
    pub top_k: i32,
    /// Whether to continue generating past `eos_id`.
    pub ignore_eos: bool,
    /// Maximum number of generated tokens (`>= 1`).
    pub max_tokens: i32,
    /// Minimum number of generated tokens before EOS stopping is allowed (`>= 0`).
    pub min_tokens: i32,
    /// Whether to collect prompt token log-probabilities.
    pub prompt_logprobs: bool,
    /// Number of top log-probabilities to return per generated token (`0..=DRAGHAENGINE_MAX_TOP_LOGPROBS`).
    pub top_logprobs: i32,
    /// Must be 0 (disabled) or 1 (suppress EOS only before any output token has been generated).
    pub first_n_token_no_eos: i32,
    /// End-of-sequence token id.
    pub eos_id: i64,
    /// Optional structured-output constraint specification.
    pub so_args: Option<SoArgs>,
    /// Optional golden token ids for deterministic verification/replay.
    pub golden_token_ids: Option<Vec<i64>>,
    /// Per-sequence 64-bit PRNG seed.
    pub seq_seed: u64,
    /// Optional thinking token budget. When `Some(b)` with `b > 0` and
    /// `close_think_token_id` is `Some(id)`, once `output_len >= b` and `id`
    /// has not yet appeared in `output_token_ids`, force the sampled token to `id`.
    pub think_budget_tokens: Option<i32>,
    /// Token ID of `</think>` paired with `think_budget_tokens`.
    pub close_think_token_id: Option<i32>,
    /// OpenAI presence penalty in `[-2.0, 2.0]` (default `0.0`).
    pub presence_penalty: f64,
    /// OpenAI frequency penalty in `[-2.0, 2.0]` (default `0.0`).
    pub frequency_penalty: f64,
    /// Multiplicative repetition penalty (`> 0.0`, default `1.0`).
    pub repetition_penalty: f64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams::new()
    }
}

impl SamplingParams {
    /// All-default params (`temperature=1.0`, `top_p=1.0`, `top_k=-1`, `max_tokens=16`).
    pub fn new() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            ignore_eos: false,
            max_tokens: 16,
            min_tokens: 0,
            prompt_logprobs: false,
            top_logprobs: 0,
            first_n_token_no_eos: 0,
            eos_id: 0,
            so_args: None,
            golden_token_ids: None,
            seq_seed: 0,
            think_budget_tokens: None,
            close_think_token_id: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }

    /// True when any presence, frequency, or repetition penalty is active.
    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }

    /// Create a [`SamplingParamsBuilder`] initialized with defaults.
    pub fn builder() -> SamplingParamsBuilder {
        SamplingParamsBuilder::default()
    }

    fn verify_args(&self) -> Result<(), String> {
        if self.first_n_token_no_eos != 0 && self.first_n_token_no_eos != 1 {
            return Err(format!(
                "first_n_token_no_eos must be 0 or 1, got {}.",
                self.first_n_token_no_eos
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "temperature must be finite and non-negative, got {}.",
                self.temperature
            ));
        }
        if !(0.0 < self.top_p && self.top_p <= 1.0) {
            return Err(format!("top_p must be in (0, 1], got {}.", self.top_p));
        }
        if self.top_k < -1 || self.top_k == 0 {
            return Err(format!(
                "top_k must be -1 (disable), or between 1 and int32 max, got {}.",
                self.top_k
            ));
        }
        if self.max_tokens < 1 {
            return Err(format!(
                "max_tokens must be >= 1 and in range of int32, got {}.",
                self.max_tokens
            ));
        }
        if self.min_tokens < 0 {
            return Err(format!(
                "min_tokens must be >= 0 and in range of int32, got {}.",
                self.min_tokens
            ));
        }
        let max_top_logprobs = crate::environ::Envs::dragha_engine_max_top_logprobs();
        if (self.top_logprobs as i64) < 0 || (self.top_logprobs as i64) > max_top_logprobs {
            return Err(format!(
                "top_logprobs must be in [0, {max_top_logprobs}], got {}.",
                self.top_logprobs
            ));
        }
        if !self.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&self.presence_penalty) {
            return Err(format!(
                "presence_penalty must be finite and in [-2.0, 2.0], got {}.",
                self.presence_penalty
            ));
        }
        if !self.frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return Err(format!(
                "frequency_penalty must be finite and in [-2.0, 2.0], got {}.",
                self.frequency_penalty
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(format!(
                "repetition_penalty must be finite and > 0.0, got {}.",
                self.repetition_penalty
            ));
        }
        Ok(())
    }

    /// Capture the scalars the scheduler needs (`SamplingScalars::capture`).
    pub fn sampling_scalars(&self) -> SamplingScalars {
        SamplingScalars {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            seq_seed: self.seq_seed,
            top_logprobs: self.top_logprobs,
            need_prompt_logprobs: self.prompt_logprobs,
            first_n_token_no_eos: self.first_n_token_no_eos,
            eos_id: self.eos_id,
            ignore_eos: self.ignore_eos,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
        }
    }
}

/// `_make_seed`: `None -> random_bits_64`, `Some(seed) -> seed`.
#[inline]
pub fn make_seed(seed: Option<u64>, random_bits_64: u64) -> u64 {
    match seed {
        Some(s) => s,
        None => random_bits_64,
    }
}

/// Scalars copied into `SequenceMetadata` each step. Mirrors C++ `SamplingScalars`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingScalars {
    /// Sampling temperature.
    pub temperature: f64,
    /// Nucleus probability threshold.
    pub top_p: f64,
    /// Top-k cutoff.
    pub top_k: i32,
    /// 64-bit random seed.
    pub seq_seed: u64,
    /// Top-k logprobs count.
    pub top_logprobs: i32,
    /// Whether prompt logprobs are requested.
    pub need_prompt_logprobs: bool,
    /// Suppress EOS for first N generated tokens.
    pub first_n_token_no_eos: i32,
    /// EOS token id.
    pub eos_id: i64,
    /// Whether EOS stopping is ignored.
    pub ignore_eos: bool,
    /// OpenAI presence penalty (`0.0` = disabled).
    pub presence_penalty: f64,
    /// OpenAI frequency penalty (`0.0` = disabled).
    pub frequency_penalty: f64,
    /// Repetition penalty (`1.0` = disabled).
    pub repetition_penalty: f64,
}

impl Default for SamplingScalars {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.0,
            top_k: 0,
            seq_seed: 0,
            top_logprobs: 0,
            need_prompt_logprobs: false,
            first_n_token_no_eos: 0,
            eos_id: 0,
            ignore_eos: false,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }
}

impl SamplingScalars {
    /// True when any presence, frequency, or repetition penalty is active.
    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }
}

/// Builder for [`SamplingParams`] mirroring the Python constructor keyword args.
/// `logprobs` is accepted for compatibility and ignored.
#[derive(Clone, Debug)]
pub struct SamplingParamsBuilder {
    temperature: f64,
    top_p: f64,
    top_k: i32,
    ignore_eos: bool,
    max_tokens: i32,
    min_tokens: i32,
    // `logprobs` accepted but ignored
    prompt_logprobs: bool,
    top_logprobs: i32,
    first_n_token_no_eos: i32,
    eos_id: i64,
    so_args: Option<SoArgs>,
    golden_token_ids: Option<Vec<i64>>,
    seq_seed: Option<u64>,
    think_budget_tokens: Option<i32>,
    close_think_token_id: Option<i32>,
    presence_penalty: f64,
    frequency_penalty: f64,
    repetition_penalty: f64,
}

impl Default for SamplingParamsBuilder {
    fn default() -> Self {
        SamplingParamsBuilder {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            ignore_eos: false,
            max_tokens: 16,
            min_tokens: 0,
            prompt_logprobs: false,
            top_logprobs: 0,
            first_n_token_no_eos: 0,
            eos_id: 0,
            so_args: None,
            golden_token_ids: None,
            seq_seed: None,
            think_budget_tokens: None,
            close_think_token_id: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }
}

impl SamplingParamsBuilder {
    /// Set sampling `temperature`.
    pub fn temperature(mut self, v: f64) -> Self {
        self.temperature = v;
        self
    }
    /// Set nucleus `top_p`.
    pub fn top_p(mut self, v: f64) -> Self {
        self.top_p = v;
        self
    }
    /// Set `top_k` (`-1` to disable).
    pub fn top_k(mut self, v: i32) -> Self {
        self.top_k = v;
        self
    }
    /// Set `ignore_eos`.
    pub fn ignore_eos(mut self, v: bool) -> Self {
        self.ignore_eos = v;
        self
    }
    /// Set `max_tokens`.
    pub fn max_tokens(mut self, v: i32) -> Self {
        self.max_tokens = v;
        self
    }
    /// Set `min_tokens`.
    pub fn min_tokens(mut self, v: i32) -> Self {
        self.min_tokens = v;
        self
    }
    /// Compatibility parameter; ignored.
    pub fn logprobs(self, _v: bool) -> Self {
        self
    }
    /// Set `prompt_logprobs`.
    pub fn prompt_logprobs(mut self, v: bool) -> Self {
        self.prompt_logprobs = v;
        self
    }
    /// Set `top_logprobs`.
    pub fn top_logprobs(mut self, v: i32) -> Self {
        self.top_logprobs = v;
        self
    }
    /// Set `first_n_token_no_eos`.
    pub fn first_n_token_no_eos(mut self, v: i32) -> Self {
        self.first_n_token_no_eos = v;
        self
    }
    /// Set `eos_id`.
    pub fn eos_id(mut self, v: i64) -> Self {
        self.eos_id = v;
        self
    }
    /// Set structured-output constraints `so_args`.
    pub fn so_args(mut self, v: Option<SoArgs>) -> Self {
        self.so_args = v;
        self
    }
    /// Set `golden_token_ids`.
    pub fn golden_token_ids(mut self, v: Option<Vec<i64>>) -> Self {
        self.golden_token_ids = v;
        self
    }
    /// Set `seq_seed`.
    pub fn seq_seed(mut self, v: Option<u64>) -> Self {
        self.seq_seed = v;
        self
    }
    /// Set `think_budget_tokens`.
    pub fn think_budget_tokens(mut self, v: Option<i32>) -> Self {
        self.think_budget_tokens = v;
        self
    }
    /// Set `close_think_token_id`.
    pub fn close_think_token_id(mut self, v: Option<i32>) -> Self {
        self.close_think_token_id = v;
        self
    }
    /// Set `presence_penalty` in `[-2.0, 2.0]` (`0.0` = disabled).
    pub fn presence_penalty(mut self, v: f64) -> Self {
        self.presence_penalty = v;
        self
    }
    /// Set `frequency_penalty` in `[-2.0, 2.0]` (`0.0` = disabled).
    pub fn frequency_penalty(mut self, v: f64) -> Self {
        self.frequency_penalty = v;
        self
    }
    /// Set `repetition_penalty` (`> 0.0`, `1.0` = disabled).
    pub fn repetition_penalty(mut self, v: f64) -> Self {
        self.repetition_penalty = v;
        self
    }

    /// Build, applying `_make_seed`, `max_tokens==0 -> 1`, validation, and
    /// greedy conversion when `temperature < SAMPLING_EPS`.
    /// `random_bits_64` is used when `seq_seed` is `None` (Python `random.getrandbits(64)`).
    pub fn build_with_seed_randomness(
        mut self,
        random_bits_64: u64,
    ) -> Result<SamplingParams, String> {
        let mut max_tokens = self.max_tokens;
        if max_tokens == 0 {
            max_tokens = 1;
        }
        let seq_seed = make_seed(self.seq_seed, random_bits_64);
        let mut params = SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            ignore_eos: self.ignore_eos,
            max_tokens,
            min_tokens: self.min_tokens,
            prompt_logprobs: self.prompt_logprobs,
            top_logprobs: self.top_logprobs,
            first_n_token_no_eos: self.first_n_token_no_eos,
            eos_id: self.eos_id,
            so_args: self.so_args.take(),
            golden_token_ids: self.golden_token_ids.take(),
            seq_seed,
            think_budget_tokens: self.think_budget_tokens,
            close_think_token_id: self.close_think_token_id,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
        };
        params.verify_args()?;
        if params.temperature < SAMPLING_EPS {
            params.temperature = SAMPLING_EPS;
            params.top_p = 1.0;
            params.top_k = -1;
        }
        Ok(params)
    }

    /// Build with `seq_seed=0` when not provided (deterministic; no RNG).
    pub fn build(self) -> Result<SamplingParams, String> {
        self.build_with_seed_randomness(0)
    }
}

impl std::fmt::Display for SamplingParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SamplingParams(temperature={}, top_p={}, top_k={}, ignore_eos={}, max_tokens={}, min_tokens={}, prompt_logprobs={}, top_logprobs={}, so_args={:?}, seq_seed={})",
            self.temperature,
            self.top_p,
            self.top_k,
            self.ignore_eos,
            self.max_tokens,
            self.min_tokens,
            self.prompt_logprobs,
            self.top_logprobs,
            self.so_args,
            self.seq_seed
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let p = SamplingParams::new();
        assert_eq!(p.temperature, 1.0);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.top_k, -1);
        assert_eq!(p.max_tokens, 16);
        assert!(!p.ignore_eos);
    }

    #[test]
    fn max_tokens_zero_becomes_one() {
        let p = SamplingParams::builder().max_tokens(0).build().unwrap();
        assert_eq!(p.max_tokens, 1);
    }

    #[test]
    fn greedy_when_temperature_below_eps() {
        let p = SamplingParams::builder()
            .temperature(0.0)
            .top_p(0.5)
            .top_k(10)
            .build()
            .unwrap();
        assert_eq!(p.temperature, SAMPLING_EPS);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.top_k, -1);
    }

    #[test]
    fn validation() {
        assert!(SamplingParams::builder().temperature(-1.0).build().is_err());
        assert!(SamplingParams::builder()
            .temperature(f64::NAN)
            .build()
            .is_err());
        assert!(SamplingParams::builder()
            .temperature(f64::INFINITY)
            .build()
            .is_err());
        assert!(SamplingParams::builder()
            .temperature(f64::NEG_INFINITY)
            .build()
            .is_err());
        assert!(SamplingParams::builder().top_p(0.0).build().is_err());
        assert!(SamplingParams::builder().top_p(1.5).build().is_err());
        assert!(SamplingParams::builder().top_k(0).build().is_err());
        assert!(SamplingParams::builder().top_k(-2).build().is_err());
        assert!(SamplingParams::builder().max_tokens(0).build().is_ok()); // ->1
        assert!(SamplingParams::builder()
            .first_n_token_no_eos(0)
            .build()
            .is_ok());
        assert!(SamplingParams::builder()
            .first_n_token_no_eos(1)
            .build()
            .is_ok());
        assert!(SamplingParams::builder()
            .first_n_token_no_eos(-1)
            .build()
            .is_err());
        assert!(SamplingParams::builder()
            .first_n_token_no_eos(2)
            .build()
            .is_err());
        assert!(SamplingParams::builder()
            .top_logprobs(-1)
            .build()
            .is_err());
        {
            let _lock = crate::environ::environment_test_lock();
            let _restore =
                crate::environ::EnvironmentRestore::capture(&["DRAGHAENGINE_MAX_TOP_LOGPROBS"]);
            std::env::remove_var("DRAGHAENGINE_MAX_TOP_LOGPROBS");
            crate::environ::Envs::refresh_cache();
            assert!(SamplingParams::builder()
                .top_logprobs(1024)
                .build()
                .is_ok());
            assert!(SamplingParams::builder()
                .top_logprobs(1025)
                .build()
                .is_err());

            std::env::set_var("DRAGHAENGINE_MAX_TOP_LOGPROBS", "9"); // rounds up to 16
            crate::environ::Envs::refresh_cache();
            assert!(SamplingParams::builder().top_logprobs(16).build().is_ok());
            assert!(SamplingParams::builder().top_logprobs(17).build().is_err());
        }
    }

    #[test]
    fn seed_masking() {
        assert_eq!(make_seed(Some(u64::MAX), 0), u64::MAX);
        assert_eq!(make_seed(None, 42), 42);
    }

    #[test]
    fn think_budget_fields_default_none_and_builder_sets_them() {
        let def = SamplingParams::new();
        assert_eq!(def.think_budget_tokens, None);
        assert_eq!(def.close_think_token_id, None);

        let built = SamplingParams::builder()
            .think_budget_tokens(Some(1024))
            .close_think_token_id(Some(151668))
            .build()
            .unwrap();
        assert_eq!(built.think_budget_tokens, Some(1024));
        assert_eq!(built.close_think_token_id, Some(151668));
    }

    #[test]
    fn min_tokens_validation_and_greedy_preservation() {
        assert_eq!(SamplingParams::new().min_tokens, 0);
        let p = SamplingParams::builder()
            .temperature(0.0)
            .max_tokens(256)
            .min_tokens(128)
            .build()
            .unwrap();
        assert_eq!(p.min_tokens, 128);
        assert_eq!(p.max_tokens, 256);
        assert!(SamplingParams::builder().min_tokens(-1).build().is_err());
    }

    #[test]
    fn penalties_defaults_validation_and_scalars() {
        let def = SamplingParams::new();
        assert_eq!(def.presence_penalty, 0.0);
        assert_eq!(def.frequency_penalty, 0.0);
        assert_eq!(def.repetition_penalty, 1.0);
        assert!(!def.has_penalties());
        assert!(!def.sampling_scalars().has_penalties());
        assert!(!SamplingScalars::default().has_penalties());

        let p = SamplingParams::builder()
            .temperature(0.0)
            .presence_penalty(1.5)
            .frequency_penalty(0.25)
            .repetition_penalty(1.1)
            .build()
            .unwrap();
        assert!(p.has_penalties());
        let s = p.sampling_scalars();
        assert!(s.has_penalties());
        assert_eq!(s.presence_penalty, 1.5);
        assert_eq!(s.frequency_penalty, 0.25);
        assert_eq!(s.repetition_penalty, 1.1);

        assert!(SamplingParams::builder().presence_penalty(-2.1).build().is_err());
        assert!(SamplingParams::builder().presence_penalty(2.1).build().is_err());
        assert!(SamplingParams::builder().presence_penalty(f64::NAN).build().is_err());
        assert!(SamplingParams::builder().frequency_penalty(-2.1).build().is_err());
        assert!(SamplingParams::builder().frequency_penalty(2.1).build().is_err());
        assert!(SamplingParams::builder().repetition_penalty(0.0).build().is_err());
        assert!(SamplingParams::builder().repetition_penalty(-1.0).build().is_err());
        assert!(SamplingParams::builder().repetition_penalty(f64::INFINITY).build().is_err());
    }
}
