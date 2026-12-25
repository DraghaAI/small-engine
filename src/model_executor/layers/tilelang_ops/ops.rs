//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/ops.py
//!
//! Python dynamically imports the backend package selected by
//! PLATFORM.tilelang_ops_backend and re-exports every factory whose name ends
//! in _tl. Rust has no runtime import, so Ops holds the selected backend and
//! exposes the same factory names, dispatching to the CPU reference modules.
//! FIXME(gpu): CUDA/CANN TileLang kernels are unavailable; a GPU backend or a
//! non-cpu backend string raises KernelUnavailableError (Python: __getattr__).
//! KernelUnavailableError cannot subclass AttributeError in Rust; it mirrors
//! the name/backend fields and message instead.

#[cfg(test)]
use crate::device::AcceleratorCompute;
use crate::device::{ComputeBackend, CpuCompute, DeviceKind, DeviceTensor};
use crate::platform::get_platform;

use super::outlier_detection::detect_outlier_and_abort_tl as outlier_factory;
use super::outlier_detection::{DType, DetectOutlierKernel, MAX_ABS};

/// Factory names re-exported by the Python module.
pub const KERNEL_FACTORIES: [&str; 1] = ["detect_outlier_and_abort_tl"];

/// Python KernelUnavailableError(AttributeError).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelUnavailableError {
    pub name: String,
    pub backend: String,
}

impl std::fmt::Display for KernelUnavailableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "tilelang_ops backend '{}' has no kernel '{}'",
            self.backend, self.name
        )
    }
}

impl std::error::Error for KernelUnavailableError {}

/// Backend dispatcher: the tuple (compute backend, backend name) replaces
/// PLATFORM.tilelang_ops_backend plus the dynamic package import.
#[derive(Clone, Debug)]
pub struct Ops<B: ComputeBackend> {
    compute: B,
    backend: String,
}

impl Ops<CpuCompute> {
    /// CPU reference backend (the only backend available in this crate).
    pub fn cpu() -> Self {
        Self::new(CpuCompute, "cpu")
    }

    /// Use the active platform's backend name (CpuPlatform -> "cpu").
    pub fn from_platform() -> Self {
        Self::with_platform(CpuCompute)
    }
}

impl<B: ComputeBackend> Ops<B> {
    pub fn new(compute: B, backend: &str) -> Self {
        Self {
            compute,
            backend: backend.to_string(),
        }
    }

    pub fn with_platform(compute: B) -> Self {
        let backend = get_platform().tilelang_ops_backend().to_string();
        Self::new(compute, &backend)
    }

    pub fn backend(&self) -> &str {
        &self.backend
    }

    pub fn kind(&self) -> DeviceKind {
        self.compute.kind()
    }

    /// Python module __getattr__ / symbol-collision check for a kernel name.
    fn ensure(&self, name: &str) -> Result<(), KernelUnavailableError> {
        if !KERNEL_FACTORIES.contains(&name)
            || self.backend != "cpu"
            || self.compute.kind().is_gpu()
        {
            return Err(KernelUnavailableError {
                name: name.to_string(),
                backend: self.backend.clone(),
            });
        }
        Ok(())
    }

    pub fn has_kernel(&self, name: &str) -> bool {
        self.ensure(name).is_ok()
    }

    /// ops.detect_outlier_and_abort_tl(dtype, max_abs).
    pub fn detect_outlier_and_abort_tl(
        &self,
        dtype: DType,
        max_abs: f32,
    ) -> Result<DetectOutlierKernel, KernelUnavailableError> {
        self.ensure("detect_outlier_and_abort_tl")?;
        Ok(outlier_factory(dtype, max_abs))
    }

    /// Convenience wrapper over the detector using a crate::device tensor.
    pub fn detect_outlier_and_abort(&self, data: &DeviceTensor, id: i64) -> Result<(), String> {
        let kernel = self
            .detect_outlier_and_abort_tl(DType::F32, MAX_ABS)
            .map_err(|e| e.to_string())?;
        kernel.call_tensor(data, id).map_err(|e| e.to_string())
    }
}

/// Module-level re-export of detect_outlier_and_abort_tl (CPU fast path,
/// bypassing backend selection). Prefer Ops for platform-aware dispatch.
pub fn detect_outlier_and_abort_tl(dtype: DType, max_abs: f32) -> DetectOutlierKernel {
    outlier_factory(dtype, max_abs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_backend_exposes_all_factories() {
        let ops = Ops::cpu();
        assert_eq!(ops.backend(), "cpu");
        assert_eq!(ops.kind(), DeviceKind::Cpu);
        for name in KERNEL_FACTORIES {
            assert!(ops.has_kernel(name), "{name}");
        }
        assert!(ops.detect_outlier_and_abort_tl(DType::F32, MAX_ABS).is_ok());
    }

    #[test]
    fn unknown_kernel_raises_unavailable_error() {
        let ops = Ops::cpu();
        assert!(!ops.has_kernel("missing_tl"));
        let err = ops.ensure("missing_tl").unwrap_err();
        assert_eq!(err.name, "missing_tl");
        assert_eq!(err.backend, "cpu");
        assert_eq!(
            err.to_string(),
            "tilelang_ops backend 'cpu' has no kernel 'missing_tl'"
        );
    }

    #[test]
    fn gpu_backend_has_no_tilelang_kernels() {
        let ops = Ops::new(AcceleratorCompute(DeviceKind::Cuda), "cuda");
        assert_eq!(ops.kind(), DeviceKind::Cuda);
        let err = ops.detect_outlier_and_abort_tl(DType::F32, MAX_ABS).unwrap_err();
        assert_eq!(err.backend, "cuda");
        assert!(err.to_string().contains("detect_outlier_and_abort_tl"));
        assert!(ops
            .detect_outlier_and_abort(&DeviceTensor::from_vec(vec![1.0]), 0)
            .is_err());
    }

    #[test]
    fn platform_dispatch_uses_cpu() {
        let ops = Ops::<CpuCompute>::from_platform();
        assert_eq!(ops.backend(), "cpu");
        assert!(ops.has_kernel("detect_outlier_and_abort_tl"));
    }

    #[test]
    fn module_level_reexports_dispatch_to_cpu_kernels() {
        assert!(detect_outlier_and_abort_tl(DType::F32, 1.0)
            .call(&[0.5], 0)
            .is_ok());
    }
}
