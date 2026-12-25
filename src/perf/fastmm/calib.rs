//! Calibration artifact schema for FastMM, based on arXiv:2611.38484 §7.
//!
//! This module stores GPU timing and error-model data. Calibration must run on
//! the target GPU; missing or stale calibration always means a vendor-leaf
//! fallback, not a guessed Strassen plan.

use super::error_model::ErrorModel;
use super::planner::PlanCalibration;
use serde::{Deserialize, Serialize};

/// Calibration artifact identity. The scheme and kernel fingerprints prevent
/// stale timings from being used after code or source-program updates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationKey {
    /// GPU SKU/name.
    pub machine: String,
    /// CUDA driver/runtime string.
    pub driver: String,
    /// Rust compiler identity.
    pub rustc: String,
    /// Factor padding in elements (paper's x86-friendly default: 260 f32).
    pub padding_elements: usize,
    /// CRC/hash of the exact SLP programs.
    pub scheme_crc: u64,
    /// Internal executor implementation revision.
    pub kernel_revision: u32,
}

/// Full timing and numerical calibration for one GPU and leaf precision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FastmmCalibration {
    /// Artifact schema version.
    pub schema_version: u32,
    /// Calibration identity.
    pub key: CalibrationKey,
    /// Planner-visible exact shape and stream entries.
    pub plan: PlanCalibration,
    /// Error model, duplicated for straightforward standalone tooling.
    pub error: ErrorModel,
    /// Held-out numerical errors for exact measured prefixes at exact shapes.
    pub prefix_errors: Vec<super::error_model::MeasuredPrefixError>,
    /// Schemes whose complete CUDA transform/GEMM path was compared with the
    /// strict-FP32 leaf on the target device.
    pub gpu_verified_schemes: Vec<super::scheme::SchemeId>,
    /// Timestamp/build tag for the calibration run.
    pub created_by: String,
}

impl FastmmCalibration {
    /// Current schema version.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Validate that the artifact applies to the current GPU and scheme source.
    pub fn validate_for(&self, key: &CalibrationKey, require_fp32: bool) -> Result<(), String> {
        if self.schema_version != Self::SCHEMA_VERSION {
            return Err(format!(
                "unsupported FastMM calibration schema {}, expected {}",
                self.schema_version,
                Self::SCHEMA_VERSION
            ));
        }
        if &self.key != key {
            return Err("FastMM calibration key mismatch".into());
        }
        if require_fp32 && !self.plan.fp32_leaf {
            return Err("FastMM requires a calibrated true-FP32 vendor leaf".into());
        }
        let verified: std::collections::HashSet<_> =
            self.gpu_verified_schemes.iter().copied().collect();
        if verified.len() != self.gpu_verified_schemes.len()
            || verified.len() != super::scheme::all_schemes().len()
            || super::scheme::all_schemes()
                .iter()
                .any(|id| !verified.contains(id))
        {
            return Err("FastMM calibration lacks target-GPU identity verification".into());
        }
        if self.prefix_errors.iter().any(|prefix| {
            prefix.levels.is_empty()
                || prefix.shape.0 == 0
                || prefix.shape.1 == 0
                || prefix.shape.2 == 0
                || !prefix.growth.is_finite()
                || prefix.growth < 0.0
                || !prefix.classical_c.is_finite()
                || prefix.classical_c <= 0.0
        }) {
            return Err("FastMM contains an invalid measured prefix error".into());
        }
        if !self.error.c.is_finite()
            || self.error.c <= 0.0
            || !self.error.beta.is_finite()
            || self.error.beta < 0.0
            || self
                .error
                .pi
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err("FastMM calibration has invalid measured error coefficients".into());
        }
        if self.plan.id == 0
            || !self.plan.memory_bandwidth_bytes_s.is_finite()
            || self.plan.memory_bandwidth_bytes_s <= 0.0
        {
            return Err("FastMM calibration has invalid timing identity or bandwidth".into());
        }
        Ok(())
    }

    /// Serialize the artifact as readable JSON.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| e.to_string())
    }

    /// Parse an artifact and verify its schema.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let result: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if result.schema_version != Self::SCHEMA_VERSION {
            return Err(format!(
                "unsupported FastMM calibration schema {}",
                result.schema_version
            ));
        }
        Ok(result)
    }
}
