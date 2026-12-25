//! Errors for the standalone multi-GPU module.

use std::fmt;

/// Result type used across this crate. Errors are plain strings so the
/// module can be dropped into the engine without a new error hierarchy.
pub type Result<T> = std::result::Result<T, MultiGpuError>;

/// Structured error for topology, planning and execution failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MultiGpuError {
    /// Caller supplied an invalid topology, model spec or plan request.
    InvalidInput(String),
    /// No strategy satisfied the VRAM / context / divisibility constraints.
    NoFeasibleStrategy(String),
    /// A required CUDA library or device probe failed.
    Probe(String),
    /// A collective was requested with mismatched ranks or shapes.
    Collective(String),
    /// Execution was requested before a plan was built/initialised.
    NotInitialized(String),
    /// A placement references a device outside the selected topology.
    UnknownDevice(String),
}

impl fmt::Display for MultiGpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Self::NoFeasibleStrategy(m) => write!(f, "no feasible strategy: {m}"),
            Self::Probe(m) => write!(f, "device probe failed: {m}"),
            Self::Collective(m) => write!(f, "collective failed: {m}"),
            Self::NotInitialized(m) => write!(f, "not initialized: {m}"),
            Self::UnknownDevice(m) => write!(f, "unknown device: {m}"),
        }
    }
}

impl std::error::Error for MultiGpuError {}

impl From<String> for MultiGpuError {
    fn from(value: String) -> Self {
        Self::InvalidInput(value)
    }
}

impl From<&str> for MultiGpuError {
    fn from(value: &str) -> Self {
        Self::InvalidInput(value.to_string())
    }
}
