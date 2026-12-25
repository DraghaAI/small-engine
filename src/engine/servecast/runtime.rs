//! Opt-in prediction loading and scheduling policy.
//!
//! The advisory API may use a transferred predictor, but scheduling mutations
//! require target-model/hardware identity and a measured held-out MAPE < 15%.

use serde::{Deserialize, Serialize};

use super::advisor::{
    estimate_workload, hardware_from_sku, model_from_attrdict, PrecisionConfig, StoragePrecision,
    WorkloadShape,
};
use super::fit::MeasuredFitResult;
use super::{CoefficientSource, HardwareParams, ModelParams, ServeCast, TimingCoefficients};
use crate::engine::profile_server::{KvCapacity, Reply};
use crate::environ::Envs;

/// Opt-in inputs for one engine. Missing calibration remains usable for
/// prediction only; it can never activate admission or a predicted MTP curve.
#[derive(Clone, Debug, PartialEq)]
pub struct ServeCastRuntimeConfig {
    pub calibration_path: Option<std::path::PathBuf>,
    pub enable_predicted_curve: bool,
    pub admission_tpot_seconds: Option<f64>,
    pub gpu_sku: Option<String>,
    pub weight_precision: Option<StoragePrecision>,
    pub kv_cache_precision: Option<StoragePrecision>,
    pub core_clock_hz: Option<f64>,
    pub graph_batch_sizes: Option<Vec<u64>>,
    pub coefficients: Option<TimingCoefficients>,
    pub curve_context_tokens: Option<u64>,
}

impl Default for ServeCastRuntimeConfig {
    fn default() -> Self {
        Self {
            calibration_path: None,
            enable_predicted_curve: false,
            admission_tpot_seconds: None,
            gpu_sku: None,
            weight_precision: None,
            kv_cache_precision: None,
            core_clock_hz: None,
            graph_batch_sizes: None,
            coefficients: None,
            curve_context_tokens: None,
        }
    }
}

impl ServeCastRuntimeConfig {
    /// Read explicit target inputs without detecting a GPU or inferring its
    /// resident weight/cache precision from checkpoint metadata.
    pub fn from_environment() -> Result<Self, String> {
        let slo = Envs::dragha_engine_servecast_admission_tpot_ms();
        if slo.is_some_and(|ms| !ms.is_finite() || ms <= 0.0) {
            return Err("DRAGHAENGINE_SERVECAST_ADMISSION_TPOT_MS must be positive and finite".into());
        }
        if Envs::dragha_engine_servecast_clock_mhz().is_some_and(|mhz| !mhz.is_finite() || mhz <= 0.0) {
            return Err("DRAGHAENGINE_SERVECAST_CLOCK_MHZ must be positive and finite".into());
        }
        if Envs::dragha_engine_servecast_curve_context_tokens() == Some(0) {
            return Err("DRAGHAENGINE_SERVECAST_CURVE_CONTEXT_TOKENS must be positive".into());
        }
        let weight_precision = Envs::dragha_engine_servecast_weight_precision()
            .or_else(|| Envs::dragha_engine_servecast_precision())
            .map(|precision| StoragePrecision::parse(&precision))
            .transpose()?;
        let kv_cache_precision = Envs::dragha_engine_servecast_kv_precision()
            .or_else(|| Envs::dragha_engine_servecast_precision())
            .map(|precision| StoragePrecision::parse(&precision))
            .transpose()?;
        let graph_batch_sizes = Envs::dragha_engine_servecast_graph_batches()
            .map(|batches| parse_graph_batches(&batches))
            .transpose()?;
        let coefficients = Envs::dragha_engine_servecast_eta_c()
            .map(|eta| {
                if !eta.is_finite() {
                    return Err("DRAGHAENGINE_SERVECAST_ETA_C must be finite".to_owned());
                }
                Ok(TimingCoefficients {
                    eta_c: eta,
                    c0_cycles: Envs::dragha_engine_servecast_c0_cycles().unwrap_or(0.0),
                    cd_cycles_per_decode: Envs::dragha_engine_servecast_cd_cycles().unwrap_or(0.0),
                })
            })
            .transpose()?;
        coefficients
            .as_ref()
            .map_or(Ok(()), TimingCoefficients::validate)?;
        Ok(Self {
            calibration_path: Envs::dragha_engine_servecast_calib_path()
                .filter(|path| !path.trim().is_empty())
                .map(std::path::PathBuf::from),
            enable_predicted_curve: Envs::dragha_engine_servecast_curve(),
            admission_tpot_seconds: slo.map(|ms| ms / 1000.0),
            gpu_sku: Envs::dragha_engine_servecast_gpu_sku().filter(|sku| !sku.trim().is_empty()),
            weight_precision,
            kv_cache_precision,
            core_clock_hz: Envs::dragha_engine_servecast_clock_mhz().map(|mhz| mhz * 1e6),
            graph_batch_sizes,
            coefficients,
            curve_context_tokens: Envs::dragha_engine_servecast_curve_context_tokens(),
        })
    }

    pub fn enabled(&self) -> bool {
        self.calibration_path.is_some() || self.coefficients.is_some()
    }

    pub fn precision(&self) -> PrecisionConfig {
        PrecisionConfig {
            weight_bytes_per_parameter: self
                .weight_precision
                .unwrap_or(StoragePrecision::Bf16)
                .bytes(),
            kv_cache_bytes_per_element: self
                .kv_cache_precision
                .unwrap_or(StoragePrecision::Bf16)
                .bytes(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled() {
            if self.enable_predicted_curve || self.admission_tpot_seconds.is_some() {
                return Err("ServeCast scheduling requires a calibration artifact".into());
            }
            return Ok(());
        }
        if let Some(timing) = self.coefficients {
            timing.validate()?;
        }
        if self
            .admission_tpot_seconds
            .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
        {
            return Err("ServeCast admission TPOT must be finite and positive".into());
        }
        if self
            .core_clock_hz
            .is_some_and(|hz| !hz.is_finite() || hz <= 0.0)
        {
            return Err("ServeCast core clock must be finite and positive".into());
        }
        if self.curve_context_tokens == Some(0) {
            return Err("ServeCast curve context must be positive".into());
        }
        if self
            .graph_batch_sizes
            .as_ref()
            .is_some_and(|sizes| sizes.is_empty() || sizes.contains(&0))
        {
            return Err("ServeCast graph batches must be nonempty and positive".into());
        }
        if self.calibration_path.is_some() && self.coefficients.is_some() {
            return Err(
                "ServeCast calibration and manual coefficients are mutually exclusive".into(),
            );
        }
        if !self.enabled() || self.calibration_path.is_none() {
            return Ok(());
        }
        self.gpu_sku.as_ref().ok_or_else(|| {
            "ServeCast scheduling calibration requires DRAGHAENGINE_SERVECAST_GPU_SKU".to_owned()
        })?;
        Ok(())
    }
}

fn parse_graph_batches(value: &str) -> Result<Vec<u64>, String> {
    let sizes = value
        .split(',')
        .map(|entry| {
            entry.trim().parse().map_err(|_| {
                "DRAGHAENGINE_SERVECAST_GRAPH_BATCHES must be comma-separated positive integers"
                    .to_owned()
            })
        })
        .collect::<Result<Vec<u64>, String>>()?;
    if sizes.is_empty() || sizes.contains(&0) {
        return Err("DRAGHAENGINE_SERVECAST_GRAPH_BATCHES requires positive sizes".into());
    }
    Ok(sizes)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationArtifact {
    pub schema_version: u32,
    pub model: ModelParams,
    pub hardware: HardwareParams,
    pub fit: MeasuredFitResult,
}

impl CalibrationArtifact {
    pub const SCHEMA_VERSION: u32 = 1;

    pub fn new(fit: MeasuredFitResult) -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            model: fit.predictor.model.clone(),
            hardware: fit.predictor.hardware.clone(),
            fit,
        }
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|error| format!("ServeCast calibration read {:?}: {error}", path.as_ref()))?;
        let result: Self = serde_json::from_slice(&bytes)
            .map_err(|error| format!("ServeCast calibration parse: {error}"))?;
        result.validate()?;
        Ok(result)
    }

    pub fn validate(&self) -> Result<(), String> {
        let result = self;
        if result.schema_version != Self::SCHEMA_VERSION {
            return Err(format!(
                "ServeCast calibration schema {} is unsupported",
                result.schema_version
            ));
        }
        result.model.validate()?;
        result.hardware.validate()?;
        result.fit.coefficients.validate()?;
        result.fit.training_quality.validate()?;
        if result.fit.predictor.model != result.model
            || result.fit.predictor.hardware != result.hardware
            || result.fit.predictor.timing != result.fit.coefficients
        {
            return Err(
                "ServeCast calibration model/hardware/coefficient identity is inconsistent".into(),
            );
        }
        if result.fit.training_quality.observations < 3 {
            return Err("ServeCast calibration has fewer than three training observations".into());
        }
        match (result.fit.holdout_mape, result.fit.predictor.fit_mape) {
            (Some(mape), Some(predictor_mape))
                if mape == predictor_mape
                    && mape.is_finite()
                    && mape >= 0.0
                    && result.fit.holdout_observations > 0 => {}
            (None, None) if result.fit.holdout_observations == 0 => {}
            _ => return Err("ServeCast calibration held-out quality is inconsistent".into()),
        }
        Ok(())
    }

    pub fn predictor(&self) -> ServeCast {
        self.fit.predictor.clone()
    }

    pub fn matches(&self, model: &ModelParams, hardware: &HardwareParams) -> bool {
        self.model == *model && self.hardware == *hardware
    }

    pub fn eligible_for_scheduling(&self) -> bool {
        self.fit.predictor.source == CoefficientSource::Target
            && self.fit.holdout_observations > 0
            && self.fit.predictor.fit_mape == self.fit.holdout_mape
            && self
                .fit
                .holdout_mape
                .is_some_and(|mape| mape.is_finite() && mape >= 0.0 && mape < 0.15)
    }
}

pub fn load_runtime_predictor(config: ServeCastRuntimeConfig) -> Result<Option<ServeCast>, String> {
    config
        .calibration_path
        .as_ref()
        .map(CalibrationArtifact::load)
        .transpose()
        .map(|artifact| artifact.map(|artifact| artifact.predictor()))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulingActivation {
    /// No hooks were explicitly requested.
    #[default]
    Disabled,
    /// Hooks were requested but the calibration did not meet all requirements.
    PredictionOnly,
    /// At least one requested hook was activated on the target artifact.
    Enabled,
}

/// The exact predictor used by both the advisor and HTTP API. Scheduling
/// mutations are additional, independently auditable opt-in actions.
#[derive(Clone, Debug, PartialEq)]
pub struct ServeCastRuntime {
    pub predictor: ServeCast,
    pub calibration_path: Option<std::path::PathBuf>,
    pub scheduling: SchedulingActivation,
    pub admission_enabled: bool,
    pub predicted_curve_enabled: bool,
    pub curve_context_tokens: u64,
    pub rejection_reason: Option<String>,
}

impl ServeCastRuntime {
    pub fn prediction_only(predictor: ServeCast, config: &ServeCastRuntimeConfig) -> Self {
        Self {
            predictor,
            calibration_path: config.calibration_path.clone(),
            scheduling: SchedulingActivation::PredictionOnly,
            admission_enabled: false,
            predicted_curve_enabled: false,
            curve_context_tokens: 0,
            rejection_reason: Some(
                "scheduling requires an exact target artifact with held-out iteration MAPE < 15%"
                    .into(),
            ),
        }
    }

    /// Construct an immutable read-only predictor without scheduling mutations.
    pub fn for_prediction(predictor: ServeCast) -> Self {
        Self {
            predictor,
            calibration_path: None,
            scheduling: SchedulingActivation::Disabled,
            admission_enabled: false,
            predicted_curve_enabled: false,
            curve_context_tokens: 0,
            rejection_reason: None,
        }
    }
}

/// Derive the engine's model and graph ladder from the same configurations
/// used by its worker. SKU and clock remain operator-supplied because this API
/// intentionally does not probe or alter the GPU clock.
pub fn resolve_engine_target(
    engine: &crate::engine::llm_engine::LLMEngine,
    config: &ServeCastRuntimeConfig,
) -> Result<(ModelParams, HardwareParams), String> {
    config.validate()?;
    let model = model_from_attrdict(&engine.model_cfg, config.precision())?;
    let sku = config.gpu_sku.as_deref().ok_or_else(|| {
        "ServeCast requires DRAGHAENGINE_SERVECAST_GPU_SKU for target configuration".to_owned()
    })?;
    let actual_graphs = engine
        .driver_worker
        .model_runner
        .cuda_graph_runner
        .as_ref()
        .map(|runner| {
            runner
                .batch_sizes
                .iter()
                .map(|&size| size as u64)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if let Some(configured) = &config.graph_batch_sizes {
        if configured != &actual_graphs {
            return Err(format!(
                "ServeCast graph sizes {configured:?} do not match engine CUDA graph ladder {actual_graphs:?}"
            ));
        }
    }
    let hardware = hardware_from_sku(
        sku,
        config.weight_precision.unwrap_or(StoragePrecision::Bf16),
        config.core_clock_hz,
        actual_graphs,
    )?;
    Ok((model.params, hardware))
}

pub fn configure_engine(
    engine: &mut crate::engine::llm_engine::LLMEngine,
    config: ServeCastRuntimeConfig,
) -> Result<Option<ServeCastRuntime>, String> {
    if !config.enabled() {
        config.validate()?;
        return Ok(None);
    }
    let (model, hardware) = resolve_engine_target(engine, &config)?;
    configure_engine_with_parameters(engine, config, model, hardware)
}

/// Configure from validated target-model and target-GPU parameters. Exact
/// target model, hardware (including reference and operating clocks and the
/// graph ladder), and coefficient provenance are mandatory for activation.
pub fn configure_engine_with_parameters(
    engine: &mut crate::engine::llm_engine::LLMEngine,
    config: ServeCastRuntimeConfig,
    model: ModelParams,
    hardware: HardwareParams,
) -> Result<Option<ServeCastRuntime>, String> {
    config.validate()?;
    if !config.enabled() {
        return Ok(None);
    }
    let mut rejection_reason = None;
    let Some(artifact) = config
        .calibration_path
        .as_ref()
        .map(CalibrationArtifact::load)
        .transpose()?
    else {
        let predictor = ServeCast::new(
            model,
            hardware,
            config.coefficients.ok_or_else(|| {
                "ServeCast requires calibration or explicit coefficients".to_owned()
            })?,
            None,
        )?;
        let mut runtime = ServeCastRuntime::prediction_only(predictor, &config);
        runtime.predictor.source = CoefficientSource::OperatorDeclared;
        engine.set_servecast_runtime(Some(runtime.clone()));
        return Ok(Some(runtime));
    };
    if !artifact.matches(&model, &hardware) {
        return Err("ServeCast calibration does not match the active model and GPU".into());
    }
    let predictor = artifact.predictor();
    let eligible = artifact.eligible_for_scheduling();
    let wants_scheduling = config.enable_predicted_curve || config.admission_tpot_seconds.is_some();
    if !eligible {
        rejection_reason = Some(match (&predictor.source, artifact.fit.holdout_mape) {
            (CoefficientSource::Target, Some(mape)) => {
                format!("held-out iteration MAPE {mape:.6} is not below 0.15; hooks disabled")
            }
            (CoefficientSource::Target, None) => {
                "calibration has no measured held-out iteration MAPE; hooks disabled".into()
            }
            _ => "calibration is not a target-model artifact; hooks disabled".into(),
        });
    }
    let context_tokens = config.curve_context_tokens.unwrap_or_else(|| {
        std::cmp::max(
            1,
            (engine.scheduler.runtime_max_model_len.max(1) as u64) / 2,
        )
    });
    let mut predicted_curve = None;
    if eligible && config.enable_predicted_curve {
        if hardware.graph_batch_sizes.is_empty() {
            rejection_reason =
                Some("engine has no CUDA graph ladder; predicted curve disabled".into());
        } else {
            predicted_curve =
                Some(predictor.decode_perf_curve(&hardware.graph_batch_sizes, context_tokens)?);
        }
    }
    let mut predicted_curve_enabled = false;
    if let Some(curve) = predicted_curve.as_ref() {
        predicted_curve_enabled = crate::engine::mtp_varlen::MTPVarlen::validate_predicted_curve(
            &curve,
            artifact.fit.holdout_mape.unwrap_or(1.0),
        );
        if !predicted_curve_enabled {
            rejection_reason =
                Some("predicted MTP curve failed its validation; curve disabled".into());
        }
    }
    let admission_enabled = eligible && config.admission_tpot_seconds.is_some();
    if let Some(max_decode_seconds) = config.admission_tpot_seconds.filter(|_| eligible) {
        engine
            .scheduler
            .configure_servecast_admission(predictor.clone(), max_decode_seconds)?;
    }
    if let Some(curve) = predicted_curve.filter(|_| predicted_curve_enabled) {
        let applied = engine
            .scheduler
            .set_servecast_decode_curve(curve, artifact.fit.holdout_mape.unwrap_or(1.0));
        debug_assert!(applied);
    }
    let scheduling = if !wants_scheduling {
        SchedulingActivation::Disabled
    } else if admission_enabled || predicted_curve_enabled {
        SchedulingActivation::Enabled
    } else {
        SchedulingActivation::PredictionOnly
    };
    let runtime = ServeCastRuntime {
        predictor,
        calibration_path: config.calibration_path.clone(),
        scheduling,
        admission_enabled,
        predicted_curve_enabled,
        curve_context_tokens: if predicted_curve_enabled {
            context_tokens
        } else {
            0
        },
        rejection_reason,
    };
    engine.set_servecast_runtime(Some(runtime.clone()));
    Ok(Some(runtime))
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct IterationTiming {
    pub stage: &'static str,
    pub prediction: super::Prediction,
}

#[derive(Serialize)]
pub struct PredictionReport<'a> {
    pub prediction: super::advisor::AdvisorEstimate,
    pub timing_breakdown: Vec<IterationTiming>,
    pub model: &'a ModelParams,
    pub hardware: &'a HardwareParams,
    pub coefficients: TimingCoefficients,
    pub coefficient_source: &'a CoefficientSource,
    pub heldout_iteration_mape: Option<f64>,
    pub calibration_path: Option<&'a std::path::Path>,
    pub scheduling: SchedulingActivation,
    pub admission_enabled: bool,
    pub predicted_curve_enabled: bool,
    pub policy_notice: &'a str,
    pub kv_capacity: &'a Option<KvCapacity>,
}

pub fn prediction_report<'a>(
    runtime: &'a ServeCastRuntime,
    workload: WorkloadShape,
    kv_capacity: &'a Option<KvCapacity>,
) -> Result<PredictionReport<'a>, String> {
    let prediction = estimate_workload(&runtime.predictor, &workload)?;
    let timing_breakdown = vec![
        IterationTiming {
            stage: "first_prefill",
            prediction: prediction.first_prefill_prediction.clone(),
        },
        IterationTiming {
            stage: "last_iteration",
            prediction: prediction.last_prediction.clone(),
        },
    ];
    let policy_notice = runtime.rejection_reason.as_deref().unwrap_or(
        "all requested scheduling hooks require exact target calibration and held-out MAPE < 15%",
    );
    Ok(PredictionReport {
        prediction,
        timing_breakdown,
        model: &runtime.predictor.model,
        hardware: &runtime.predictor.hardware,
        coefficients: runtime.predictor.timing,
        coefficient_source: &runtime.predictor.source,
        heldout_iteration_mape: runtime.predictor.fit_mape,
        calibration_path: runtime.calibration_path.as_deref(),
        scheduling: runtime.scheduling,
        admission_enabled: runtime.admission_enabled,
        predicted_curve_enabled: runtime.predicted_curve_enabled,
        policy_notice,
        kv_capacity,
    })
}

pub fn prediction_reply(
    runtime: &ServeCastRuntime,
    body: &[u8],
    kv_capacity: &Option<KvCapacity>,
) -> Reply {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct PredictRequest {
        requests: u64,
        input_tokens: u64,
        #[serde(default)]
        cached_tokens: u64,
        output_tokens: u64,
        prefill_chunk_tokens: u64,
        #[serde(default)]
        mixed_decode_batch: Option<u64>,
    }
    let workload = serde_json::from_slice::<PredictRequest>(body)
        .map(|request| WorkloadShape {
            requests: request.requests,
            input_tokens: request.input_tokens,
            cached_tokens: request.cached_tokens,
            output_tokens: request.output_tokens,
            prefill_chunk_tokens: request.prefill_chunk_tokens,
            mixed_decode_batch: request.mixed_decode_batch,
        })
        .map_err(|error| format!("invalid /predict body: {error}"));
    match workload.and_then(|workload| prediction_report(runtime, workload, kv_capacity)) {
        Ok(report) => Reply::ok(
            "ServeCast analytical prediction; not a measured benchmark",
            &[(
                "prediction",
                serde_json::to_value(report).unwrap_or_default(),
            )],
        ),
        Err(error) => Reply::error(400, &error),
    }
}

/// Fixture constructor restricted to host-side HTTP policy tests.
#[cfg(test)]
pub fn servecast_test_runtime() -> crate::engine::profile_server::ServeCastHttpState {
    let model = ModelParams {
        hidden_size: 16,
        num_layers: 3,
        num_query_heads: 4,
        num_kv_heads: 2,
        vocab_size: 32,
        ffn_intermediate_size: 32,
        weight_bytes_per_parameter: 2.0,
        kv_cache_bytes_per_element: 2.0,
        moe: None,
    };
    let hardware = HardwareParams {
        memory_bandwidth_bytes_per_sec: 1e12,
        peak_flops_per_sec: 1e12,
        reference_clock_hz: 1e9,
        core_clock_hz: 1e9,
        graph_batch_sizes: vec![1, 2],
    };
    let predictor = ServeCast::new(model, hardware, TimingCoefficients::default(), Some(0.1))
        .expect("fixed host-side fixture");
    crate::engine::profile_server::ServeCastHttpState {
        runtime: Some(ServeCastRuntime::for_prediction(predictor)),
        kv_capacity: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::servecast::fit::FitQuality;

    fn artifact() -> CalibrationArtifact {
        let model = ModelParams {
            hidden_size: 16,
            num_layers: 3,
            num_query_heads: 4,
            num_kv_heads: 2,
            vocab_size: 32,
            ffn_intermediate_size: 32,
            weight_bytes_per_parameter: 2.0,
            kv_cache_bytes_per_element: 2.0,
            moe: None,
        };
        let hardware = HardwareParams {
            memory_bandwidth_bytes_per_sec: 1e12,
            peak_flops_per_sec: 1e12,
            reference_clock_hz: 1e9,
            core_clock_hz: 1e9,
            graph_batch_sizes: vec![1, 2, 4],
        };
        let timing = TimingCoefficients {
            eta_c: 0.75,
            c0_cycles: 1e3,
            cd_cycles_per_decode: 10.0,
        };
        let predictor = ServeCast::new(model, hardware, timing, Some(0.1)).unwrap();
        let fit = MeasuredFitResult {
            coefficients: timing,
            training_quality: FitQuality {
                weighted_mape: 0.01,
                observations: 3,
                iterations: 1,
                converged: true,
            },
            holdout_mape: Some(0.1),
            holdout_observations: 1,
            predictor,
            prepared: Vec::new(),
        };
        CalibrationArtifact::new(fit)
    }

    #[test]
    fn target_artifact_quality_is_a_strict_activation_boundary() {
        let mut artifact = artifact();
        assert!(artifact.validate().is_ok());
        assert!(artifact.eligible_for_scheduling());
        artifact.fit.holdout_mape = Some(0.15);
        artifact.fit.predictor.fit_mape = Some(0.15);
        assert!(!artifact.eligible_for_scheduling());
        artifact.fit.holdout_mape = None;
        assert!(!artifact.validate().is_ok());
        artifact.fit.holdout_mape = Some(0.1);
        artifact.fit.predictor.fit_mape = None;
        assert!(!artifact.validate().is_ok());
        artifact.fit.predictor.fit_mape = Some(0.1);
        artifact.fit.holdout_observations = 0;
        assert!(!artifact.validate().is_ok());
        artifact.fit.holdout_observations = 1;
        artifact.fit.predictor.source = CoefficientSource::Transferred {
            from_model: "fixture".into(),
        };
        assert!(!artifact.eligible_for_scheduling());
    }

    #[test]
    fn target_identity_includes_model_clock_and_graph_ladder() {
        let artifact = artifact();
        let predictor = artifact.predictor();
        assert!(artifact.matches(&predictor.model, &predictor.hardware));
        let mut different_clock = predictor.hardware.clone();
        different_clock.core_clock_hz *= 0.9;
        assert!(!artifact.matches(&predictor.model, &different_clock));
        let mut different_graphs = predictor.hardware.clone();
        different_graphs.graph_batch_sizes = vec![1, 2];
        assert!(!artifact.matches(&predictor.model, &different_graphs));
    }

    #[test]
    fn prediction_route_returns_advisor_identity_breakdown_and_capacity() {
        let runtime = ServeCastRuntime::for_prediction(artifact().predictor());
        let capacity = Some(KvCapacity {
            configured_blocks: 8,
            tokens_per_block: 16,
            configured_token_capacity: 128,
            full_attention_bytes: 24576,
        });
        let body = br#"{"requests":2,"input_tokens":4,"output_tokens":2,"prefill_chunk_tokens":3}"#;
        let reply = prediction_reply(&runtime, body, &capacity);
        let expected = estimate_workload(
            &runtime.predictor,
            &serde_json::from_slice::<WorkloadShape>(body).unwrap(),
        )
        .unwrap();
        assert_eq!(reply.status, 200);
        assert_eq!(
            reply.body["prediction"]["prediction"]["estimate"],
            serde_json::to_value(expected.estimate).unwrap()
        );
        assert_eq!(
            reply.body["prediction"]["timing_breakdown"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            reply.body["prediction"]["coefficients"]["eta_c"],
            serde_json::json!(0.75)
        );
        assert_eq!(
            reply.body["prediction"]["heldout_iteration_mape"],
            serde_json::json!(0.1)
        );
        assert_eq!(
            reply.body["prediction"]["kv_capacity"]["configured_token_capacity"],
            serde_json::json!(128)
        );
        assert_eq!(
            prediction_reply(&runtime, br#"{"requests":0}"#, &capacity).status,
            400
        );
        assert_eq!(prediction_reply(&runtime, b"[]", &capacity).status, 400);
        let extra_field =
            br#"{"requests":1,"input_tokens":2,"output_tokens":1,"prefill_chunk_tokens":2,"unknown":1}"#;
        assert_eq!(
            prediction_reply(&runtime, extra_field, &capacity).status,
            400
        );
    }

    #[test]
    fn environment_delivers_clock_storage_and_coefficients() {
        let _guard = crate::environ::environment_test_lock();
        let keys = [
            "DRAGHAENGINE_SERVECAST_GPU_SKU",
            "DRAGHAENGINE_SERVECAST_WEIGHT_PRECISION",
            "DRAGHAENGINE_SERVECAST_KV_PRECISION",
            "DRAGHAENGINE_SERVECAST_PRECISION",
            "DRAGHAENGINE_SERVECAST_CLOCK_MHZ",
            "DRAGHAENGINE_SERVECAST_GRAPH_BATCHES",
            "DRAGHAENGINE_SERVECAST_ETA_C",
            "DRAGHAENGINE_SERVECAST_C0_CYCLES",
            "DRAGHAENGINE_SERVECAST_CD_CYCLES",
            "DRAGHAENGINE_SERVECAST_CURVE_CONTEXT_TOKENS",
            "DRAGHAENGINE_SERVECAST_CALIB_PATH",
            "DRAGHAENGINE_SERVECAST_CURVE",
            "DRAGHAENGINE_SERVECAST_ADMISSION_TPOT_MS",
        ];
        let _restore = crate::environ::EnvironmentRestore::capture(&keys);
        for key in keys {
            std::env::remove_var(key);
        }
        std::env::set_var("DRAGHAENGINE_SERVECAST_GPU_SKU", "h100-sxm");
        std::env::set_var("DRAGHAENGINE_SERVECAST_WEIGHT_PRECISION", "fp32");
        std::env::set_var("DRAGHAENGINE_SERVECAST_KV_PRECISION", "fp16");
        std::env::set_var("DRAGHAENGINE_SERVECAST_CLOCK_MHZ", "1740");
        std::env::set_var("DRAGHAENGINE_SERVECAST_GRAPH_BATCHES", "1,2,4");
        std::env::set_var("DRAGHAENGINE_SERVECAST_ETA_C", "0.8");
        std::env::set_var("DRAGHAENGINE_SERVECAST_C0_CYCLES", "100");
        std::env::set_var("DRAGHAENGINE_SERVECAST_CD_CYCLES", "3");
        std::env::set_var("DRAGHAENGINE_SERVECAST_CURVE_CONTEXT_TOKENS", "512");
        Envs::refresh_cache();
        let config = ServeCastRuntimeConfig::from_environment().unwrap();
        assert_eq!(config.gpu_sku.as_deref(), Some("h100-sxm"));
        assert_eq!(config.weight_precision, Some(StoragePrecision::Fp32));
        assert_eq!(config.kv_cache_precision, Some(StoragePrecision::Fp16));
        assert_eq!(config.core_clock_hz, Some(1.74e9));
        assert_eq!(config.graph_batch_sizes, Some(vec![1, 2, 4]));
        assert_eq!(config.curve_context_tokens, Some(512));
        assert_eq!(config.coefficients.unwrap().eta_c, 0.8);
        assert_eq!(config.coefficients.unwrap().c0_cycles, 100.0);
        std::env::set_var("DRAGHAENGINE_SERVECAST_KV_PRECISION", "int8");
        Envs::refresh_cache();
        assert!(ServeCastRuntimeConfig::from_environment().is_err());
    }

    #[test]
    fn scheduling_flags_do_not_create_a_predictor_or_override_coefficients() {
        let config = ServeCastRuntimeConfig {
            enable_predicted_curve: true,
            ..Default::default()
        };
        assert!(config.validate().is_err());
        assert_eq!(parse_graph_batches("1, 2, 8").unwrap(), vec![1, 2, 8]);
        assert!(parse_graph_batches("1,0").is_err());
        let both = ServeCastRuntimeConfig {
            calibration_path: Some("calibration.json".into()),
            coefficients: Some(TimingCoefficients::default()),
            gpu_sku: Some("h100-sxm".into()),
            ..Default::default()
        };
        assert!(both.validate().is_err());
    }
}
