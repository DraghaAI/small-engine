//! Calibrated mixed fast matrix multiplication over a vendor GEMM.
//!
//! Implements the scheme/operator layer of arXiv:2611.38484. This module is
//! intentionally separate from the CPU reference GEMM dispatcher; callers must
//! provide a vendor GEMM backend and a calibration artifact before executing a
//! non-classical plan.

pub mod calib;
pub mod error_model;
pub mod exec;
pub mod plan;
pub mod planner;
pub mod prescale;
pub mod scheme;
pub mod slp;

pub use plan::{FastmmConfig, FastmmPlan, FastmmPlanLevel, LeafPlan, PlanCaps};
pub use planner::{FastmmPlanner, PlanCalibration};
pub use scheme::{all_schemes, scheme, try_scheme, Scheme, SchemeId};
