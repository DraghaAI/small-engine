//! Fast-matmul plan and execution limits.

use super::scheme::SchemeId;
use serde::{Deserialize, Serialize};

/// Leaf implementation for the planned products.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LeafPlan {
    /// One vendor GEMM call per product (the planner picks calibrated stream count).
    Vendor { streams: u8 },
}

/// One recursive scheme level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastmmPlanLevel {
    /// Scheme used at this level.
    pub scheme: SchemeId,
    /// Number of threads dedicated to its fused L/R/P passes.
    pub pass_threads: u8,
}

/// A complete mixed-scheme plan ending in a vendor GEMM leaf.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FastmmPlan {
    /// Top-to-bottom scheme sequence.
    pub levels: Vec<FastmmPlanLevel>,
    /// Vendor GEMM leaf strategy.
    pub leaf: Option<LeafPlan>,
    /// Predicted wall time in seconds.
    pub time_s: f64,
    /// Predicted error relative to the classical GEMM error model.
    pub error_growth: f64,
    /// Maximum live scratch/workspace in bytes.
    pub workspace_bytes: usize,
    /// Original shape `(m,k,n)`.
    pub shape: (usize, usize, usize),
    /// Shape used by the plan after optional zero padding.
    pub padded_shape: Option<(usize, usize, usize)>,
}

impl FastmmPlan {
    /// A plan with no recursive levels, which must use the existing GEMM path.
    pub fn is_leaf_only(&self) -> bool {
        self.levels.is_empty()
    }
}

/// Hard limits and accuracy policy for planner search.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanCaps {
    /// Maximum recursive scheme levels.
    pub max_depth: usize,
    /// Maximum temporary bytes allowed by the plan.
    pub max_workspace_bytes: usize,
    /// Maximum predicted error growth. Negative means no limit.
    pub max_error_growth: f64,
    /// Whether search may pad dimensions to satisfy scheme divisibility.
    pub allow_padding: bool,
    /// Whether only a true FP32 vendor leaf is allowed.
    pub require_fp32_leaf: bool,
}

impl Default for PlanCaps {
    fn default() -> Self {
        Self {
            max_depth: 3,
            max_workspace_bytes: 512 << 20,
            max_error_growth: 1.0,
            allow_padding: false,
            require_fp32_leaf: true,
        }
    }
}

/// Opt-in FastMM execution parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FastmmConfig {
    /// Enable the calibrated FastMM dispatch.
    pub enabled: bool,
    /// Calibration identity currently loaded in memory.
    pub calibration_id: u64,
    /// Search caps.
    pub caps: PlanCaps,
}

impl Default for FastmmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            calibration_id: 0,
            caps: PlanCaps::default(),
        }
    }
}
