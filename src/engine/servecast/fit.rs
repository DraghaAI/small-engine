//! Bounded weighted least-squares fit for ServeCast timing coefficients.
//!
//! The main paper's roofline branch assignment makes the model linear in
//! `[1/eta_c, c0, cd]`. This module expects branch attribution from each
//! measured probe, fixes its initial branch assignment and uses a 3×3 weighted solve, and
//! applies the paper's physical parameter bounds.

use serde::{Deserialize, Serialize};

use super::{BatchComposition, HardwareParams, ModelParams, ServeCast, TimingCoefficients};

/// One microbenchmark probe with its fixed roofline branch assignment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitObservation {
    /// Clock-adjusted peak-side seconds before division by compute efficiency.
    pub compute_flops_over_peak: f64,
    /// Sum of memory-side time expressions for all memory-bound terms.
    pub memory_seconds: f64,
    /// Number of decode requests (`n_d`).
    pub decode_requests: u64,
    /// Observed mean iteration duration in seconds.
    pub measured_seconds: f64,
    /// Fit weight (the paper uses relative-error weighting, proportional to 1/T²).
    pub weight: f64,
}

/// Fit diagnostics.
impl FitQuality {
    pub fn validate(&self) -> Result<(), String> {
        if !self.weighted_mape.is_finite()
            || self.weighted_mape < 0.0
            || self.observations == 0
            || !self.converged
            || self.iterations == 0
        {
            return Err("ServeCast training quality is invalid".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitQuality {
    /// Weighted mean absolute relative error.
    pub weighted_mape: f64,
    /// Number of accepted observations.
    pub observations: usize,
    /// Number of branch-fixed weighted sweeps (one in the current solver).
    pub iterations: usize,
    /// Whether the bounded solve succeeded; this is not validation quality.
    pub converged: bool,
}

/// Coefficients and diagnostics from the calibration solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitResult {
    /// Fitted ServeCast coefficients.
    pub coefficients: TimingCoefficients,
    /// Summary of the fit quality.
    pub quality: FitQuality,
}

/// A positive measured duration paired with its exact predictor batch.
/// The tool cannot verify GPU provenance; callers must supply genuine GPU
/// samples and nonempty run identifiers rather than predicted/synthetic data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeasuredIteration {
    /// Stable external identifier for the real measured run.
    pub measurement_id: String,
    /// Optional profiler/exporter source.
    #[serde(default)]
    pub source: Option<String>,
    /// Scheduled work used in the corresponding `predict_iteration` call.
    pub batch: BatchComposition,
    /// Positive observed mean GPU iteration duration in seconds (not a rate).
    pub measured_seconds: f64,
    /// Optional positive row weight. Defaults to relative-error `1/T²`.
    #[serde(default)]
    pub weight: Option<f64>,
}

impl MeasuredIteration {
    /// Reject missing provenance, zero/nonfinite durations/weights, and empty batches.
    pub fn validate(&self) -> Result<(), String> {
        if self.measurement_id.trim().is_empty() {
            return Err("each real GPU measurement requires a nonempty measurement_id".into());
        }
        if !self.measured_seconds.is_finite() || self.measured_seconds <= 0.0 {
            return Err(format!(
                "measurement {:?} measured_seconds must be finite and positive",
                self.measurement_id
            ));
        }
        if self
            .weight
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(format!(
                "measurement {:?} weight must be finite and positive",
                self.measurement_id
            ));
        }
        self.batch.validate()?;
        if self.batch.prefill_chunks.is_empty() && self.batch.decode_requests.is_empty() {
            return Err(format!(
                "measurement {:?} has no batch work; durations cannot be inferred",
                self.measurement_id
            ));
        }
        Ok(())
    }
}

/// Details preserved before applying a fitter to real measured batches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreparedFitObservation {
    /// Original measured run, retained for traceability.
    pub measurement: MeasuredIteration,
    /// Row supplying physical model terms to the branch-fixed weighted fitter.
    pub observation: FitObservation,
    /// Original predictor branch selection, including default-eta peak terms.
    pub prediction: super::Prediction,
    /// Model-derived memory-side durations for each roofline term.
    pub dense_memory_seconds: f64,
    /// Memory-side vocabulary duration.
    pub vocabulary_memory_seconds: f64,
    /// Memory-side attention duration.
    pub attention_memory_seconds: f64,
    /// Compute-side seconds divided by default efficiency: this is consumed as
    /// `compute_flops_over_peak / eta_c` by [`fit_coefficients`].
    pub compute_flops_over_peak: f64,
}

/// Derive one fitter row from a measured batch; no duration is synthesized.
pub fn prepare_fit_observation(
    model: &ModelParams,
    hardware: &HardwareParams,
    measurement: &MeasuredIteration,
) -> Result<PreparedFitObservation, String> {
    measurement.validate()?;
    let default_eta = TimingCoefficients::default().eta_c;
    let prediction = super::predict_iteration(
        model,
        hardware,
        &TimingCoefficients::default(),
        &measurement.batch,
    )?;
    let dense_memory_seconds =
        super::model_weight_bytes(model)? / hardware.memory_bandwidth_bytes_per_sec;
    let vocabulary_memory_seconds =
        super::model_vocabulary_projection_bytes(model)? / hardware.memory_bandwidth_bytes_per_sec;
    let attention_memory_seconds = if prediction.attention_compute_bound {
        0.0
    } else {
        prediction.attention_seconds
    };
    let mut compute_flops_over_peak = 0.0;
    let mut memory_seconds = 0.0;
    for (compute_bound, compute_seconds, memory_seconds_component) in [
        (
            prediction.dense_compute_bound,
            prediction.dense_compute_seconds,
            dense_memory_seconds,
        ),
        (
            prediction.vocabulary_compute_bound,
            prediction.vocabulary_compute_seconds,
            vocabulary_memory_seconds,
        ),
        (
            prediction.attention_compute_bound,
            prediction.attention_compute_seconds,
            attention_memory_seconds,
        ),
    ] {
        if compute_bound {
            compute_flops_over_peak += compute_seconds * default_eta;
        } else {
            memory_seconds += memory_seconds_component;
        }
    }
    let weight = measurement
        .weight
        .unwrap_or_else(|| 1.0 / measurement.measured_seconds.powi(2));
    if !weight.is_finite() || weight <= 0.0 {
        return Err(format!(
            "measurement {:?} produces a nonfinite/zero fitting weight",
            measurement.measurement_id
        ));
    }
    let observation = FitObservation {
        compute_flops_over_peak,
        memory_seconds,
        decode_requests: prediction.decode_requests,
        measured_seconds: measurement.measured_seconds,
        weight,
    };
    Ok(PreparedFitObservation {
        measurement: measurement.clone(),
        observation,
        prediction,
        dense_memory_seconds,
        vocabulary_memory_seconds,
        attention_memory_seconds,
        compute_flops_over_peak,
    })
}

/// Evaluate an untouched measurement without changing branch selection.
pub fn predict_prepared_observation(
    prepared: &PreparedFitObservation,
    hardware: &HardwareParams,
    timing: &TimingCoefficients,
) -> Result<f64, String> {
    timing.validate()?;
    let default_eta = TimingCoefficients::default().eta_c;
    let compute = if prepared.prediction.dense_compute_bound {
        prepared.prediction.dense_compute_seconds * default_eta / timing.eta_c
    } else {
        prepared.dense_memory_seconds
    } + if prepared.prediction.vocabulary_compute_bound {
        prepared.prediction.vocabulary_compute_seconds * default_eta / timing.eta_c
    } else {
        prepared.vocabulary_memory_seconds
    } + if prepared.prediction.attention_compute_bound {
        prepared.prediction.attention_compute_seconds * default_eta / timing.eta_c
    } else {
        prepared.attention_memory_seconds
    };
    let decode_requests = prepared.prediction.decode_requests;
    let seconds = compute
        + (timing.c0_cycles + timing.cd_cycles_per_decode * decode_requests as f64)
            / hardware.core_clock_hz;
    if seconds.is_finite() && seconds > 0.0 {
        Ok(seconds)
    } else {
        Err("predicted calibration duration is nonfinite or zero".into())
    }
}

/// Output from fitting a train split of genuine measured iterations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeasuredFitResult {
    /// Fit coefficients.
    pub coefficients: TimingCoefficients,
    /// Training diagnostics returned by the branch-fixed solver.
    pub training_quality: FitQuality,
    /// Unweighted held-out MAPE; absent if no held-out measurements were given.
    pub holdout_mape: Option<f64>,
    /// Number of untouched held-out measurements.
    pub holdout_observations: usize,
    /// Fitted predictor. Its `fit_mape` describes the held-out split only.
    pub predictor: ServeCast,
    /// Prepared training/held-out rows for reproducibility and inspection.
    pub prepared: Vec<PreparedFitObservation>,
}

/// Fit at least three real measurements and optionally assess a disjoint,
/// explicitly supplied holdout split. No train/holdout split or sample is made up.
pub fn fit_measured_iterations(
    model: &ModelParams,
    hardware: &HardwareParams,
    training: &[MeasuredIteration],
    holdout: &[MeasuredIteration],
) -> Result<MeasuredFitResult, String> {
    if training.len() < 3 {
        return Err(format!(
            "at least three real GPU training measurements are required; got {}",
            training.len()
        ));
    }
    let training_prepared = training
        .iter()
        .map(|measurement| prepare_fit_observation(model, hardware, measurement))
        .collect::<Result<Vec<_>, _>>()?;
    let holdout_prepared = holdout
        .iter()
        .map(|measurement| prepare_fit_observation(model, hardware, measurement))
        .collect::<Result<Vec<_>, _>>()?;
    let observations = training_prepared
        .iter()
        .map(|prepared| prepared.observation)
        .collect::<Vec<_>>();
    let fit = fit_coefficients(&observations, hardware)?;
    let holdout_mape = if holdout_prepared.is_empty() {
        None
    } else {
        let sum = holdout_prepared
            .iter()
            .map(|prepared| {
                let predicted =
                    predict_prepared_observation(prepared, hardware, &fit.coefficients)?;
                let measured = prepared.measurement.measured_seconds;
                Ok(((predicted - measured) / measured).abs())
            })
            .collect::<Result<Vec<f64>, String>>()?
            .iter()
            .sum::<f64>();
        let value = sum / holdout_prepared.len() as f64;
        if value.is_finite() {
            Some(value)
        } else {
            return Err("held-out MAPE is nonfinite".into());
        }
    };
    let predictor = ServeCast::new(
        model.clone(),
        hardware.clone(),
        fit.coefficients,
        holdout_mape,
    )?;
    let prepared = training_prepared
        .into_iter()
        .chain(holdout_prepared)
        .collect();
    Ok(MeasuredFitResult {
        coefficients: fit.coefficients,
        training_quality: fit.quality,
        holdout_mape,
        holdout_observations: holdout.len(),
        predictor,
        prepared,
    })
}

/// Fit coefficients to observations that already carry a branch assignment.
///
/// Each row models `T = x_compute / eta_c + memory + c0/f + cd*n_d/f`.
/// This function solves the weighted normal equations using a pivoted 3×3
/// Gaussian elimination, then clamps parameters to the supported ranges.
pub fn fit_coefficients(
    observations: &[FitObservation],
    hardware: &HardwareParams,
) -> Result<FitResult, String> {
    hardware.validate()?;
    if observations.len() < 3 {
        return Err("ServeCast fitting needs at least three observations".into());
    }
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    let mut valid = Vec::with_capacity(observations.len());
    for obs in observations {
        if !obs.compute_flops_over_peak.is_finite()
            || obs.compute_flops_over_peak < 0.0
            || !obs.memory_seconds.is_finite()
            || obs.memory_seconds < 0.0
            || !obs.measured_seconds.is_finite()
            || obs.measured_seconds <= 0.0
            || !obs.weight.is_finite()
            || obs.weight <= 0.0
        {
            return Err("ServeCast fit observation contains invalid values".into());
        }
        let f = hardware.core_clock_hz;
        let x = [
            obs.compute_flops_over_peak,
            1.0 / f,
            obs.decode_requests as f64 / f,
        ];
        let y = obs.measured_seconds - obs.memory_seconds;
        for i in 0..3 {
            atb[i] += obs.weight * x[i] * y;
            for j in 0..3 {
                ata[i][j] += obs.weight * x[i] * x[j];
            }
        }
        valid.push((obs, x));
    }
    let mut theta = solve_3x3(ata, atb)?;
    let ref_clock = hardware.reference_clock_hz;
    theta[0] = theta[0].clamp(1.0, 20.0);
    theta[1] = theta[1].clamp(0.0, 20e-3 * ref_clock);
    theta[2] = theta[2].clamp(0.0, 1e-3 * ref_clock);
    let coefficients = TimingCoefficients {
        eta_c: (1.0 / theta[0]).clamp(0.05, 1.0),
        c0_cycles: theta[1],
        cd_cycles_per_decode: theta[2],
    };
    coefficients.validate()?;
    let weighted_mape = valid
        .iter()
        .map(|(obs, x)| {
            let predicted = x[0] / coefficients.eta_c
                + obs.memory_seconds
                + coefficients.c0_cycles / hardware.core_clock_hz
                + coefficients.cd_cycles_per_decode * obs.decode_requests as f64
                    / hardware.core_clock_hz;
            obs.weight * (predicted - obs.measured_seconds).abs() / obs.measured_seconds
        })
        .sum::<f64>()
        / valid.iter().map(|(obs, _)| obs.weight).sum::<f64>();
    if !weighted_mape.is_finite() {
        return Err("ServeCast fit quality is nonfinite".into());
    }
    Ok(FitResult {
        coefficients,
        quality: FitQuality {
            weighted_mape,
            observations: valid.len(),
            iterations: 1,
            converged: true,
        },
    })
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Result<[f64; 3], String> {
    for pivot in 0..3 {
        let mut best = pivot;
        for row in (pivot + 1)..3 {
            if a[row][pivot].abs() > a[best][pivot].abs() {
                best = row;
            }
        }
        if !a[best][pivot].is_finite() || a[best][pivot].abs() <= f64::EPSILON {
            return Err("ServeCast fit observations do not identify all three coefficients".into());
        }
        if best != pivot {
            a.swap(best, pivot);
            b.swap(best, pivot);
        }
        let divisor = a[pivot][pivot];
        for col in pivot..3 {
            a[pivot][col] /= divisor;
        }
        b[pivot] /= divisor;
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = a[row][pivot];
            for col in pivot..3 {
                a[row][col] -= factor * a[pivot][col];
            }
            b[row] -= factor * b[pivot];
        }
    }
    if b.iter().all(|v| v.is_finite()) {
        Ok(b)
    } else {
        Err("ServeCast fit solver produced non-finite coefficients".into())
    }
}
