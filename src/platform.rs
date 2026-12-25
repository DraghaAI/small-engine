//! Ported from Python: `dragha_engine/platform.py`.
//!
//! The Python `Platform` base class becomes the [`Platform`] trait. `PlatformGPU`
//! and `PlatformNPU` are **not** ported: they wire up `torch`, `torch_npu`,
//! `torch.distributed`, `libascendcl.so`, CUDA host-register and Ascend env
//! vars, none of which exist in this crate. Instead a CPU-only [`CpuPlatform`]
//! is provided, and [`get_platform`] returns it (cached, like Python's
//! `functools.cache`).
//!
//! Torch-typed pieces adapt as follows:
//! * `fp8_sf_type: torch.dtype` -> [`Fp8SfType`] (`Int32`/`Int16`; CPU uses
//!   `Int32`, matching `PlatformGPU`, since there is no `torch.dtype`).
//! * `pin_host_memory(tensor)` / `unpin_host_memory(ptr)` -> raw `ptr`/`nbytes`
//!   (`usize`); Python `tensor` -> `(data_ptr, nbytes)`, `ptr: int` -> `usize`.
//!   Both keep the Python default **no-op** (a platform without host-register
//!   support falls back to pageable copies; only called for pointers previously
//!   pinned). [`CpuPlatform`] does not pin host memory.
//! * `get_distributed_options()` -> [`DistributedOptions`]; Python raises
//!   `NotImplementedError` on the base class. There is no `torch.distributed`
//!   here, so [`CpuPlatform`] returns `Err(PlatformError::NotImplemented)`.
//! * `PlatformEnum` keeps `Gpu`/`Npu` and adds `Cpu`. `is_gpu`/`is_npu` default
//!   from `platform_enum`; for [`CpuPlatform`] both are `false`.
//!
//! `PlatformNPU`'s env-var setup (`CUDA_VISIBLE_DEVICES`, `ASCEND_*`, `HCCL_*`,
//! `PYTORCH_NPU_ALLOC_CONF`, `TASK_QUEUE_ENABLE`, `TORCH_NPU_DEVICE_CAPABILITY`,
//! `TILELANG_DEFAULT_TARGET`, ACL `aclrtHostRegisterV2`/`aclrtHostUnregister`
//! via `ctypes`) is not applicable to a CPU platform and is not ported.

use std::fmt;
use std::sync::OnceLock;

/// `PlatformEnum`. Python has `GPU`/`NPU`; `Cpu` is added for this CPU port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlatformEnum {
    /// `PlatformEnum.GPU`.
    Gpu,
    /// `PlatformEnum.NPU`.
    Npu,
    /// CPU-only platform (this port).
    Cpu,
}

/// Type of the FP8 scaling-factor ("sf") tensor. Python uses `torch.dtype`;
/// `PlatformGPU` uses `torch.int32`, `PlatformNPU` uses `torch.int16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp8SfType {
    /// `torch.int16`.
    Int16,
    /// `torch.int32`.
    Int32,
}

/// `get_distributed_options()` result. No `torch.distributed` in this crate;
/// fields mirror NCCL `ProcessGroupNCCL.Options.config` `max_ctas`/`min_ctas`
/// for a future backend. [`Platform::get_distributed_options`] returns
/// `Err(PlatformError::NotImplemented)` by default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DistributedOptions {
    /// NCCL `max_ctas` (Python `DRAGHAENGINE_NCCL_NUM_SMS`); `None` if unset.
    pub max_ctas: Option<u32>,
    /// NCCL `min_ctas`; `None` if unset.
    pub min_ctas: Option<u32>,
}

/// Platform error. Python `NotImplementedError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlatformError {
    /// Python `raise NotImplementedError`.
    NotImplemented,
}

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlatformError::NotImplemented => write!(f, "not implemented"),
        }
    }
}

impl std::error::Error for PlatformError {}

/// `Platform`. Torch-typed members are adapted as documented at module level.
pub trait Platform: Send + Sync {
    /// `enum`.
    fn platform_enum(&self) -> PlatformEnum;

    /// `tilelang_ops_backend`: directory name of Tilelang ops.
    fn tilelang_ops_backend(&self) -> &str;

    /// `distributed_backend`: `torch.distributed` backend name.
    fn distributed_backend(&self) -> &str;

    /// `fp8_sf_type`: type of FP8 scaling factors.
    fn fp8_sf_type(&self) -> Fp8SfType;

    /// `is_gpu`.
    fn is_gpu(&self) -> bool {
        self.platform_enum() == PlatformEnum::Gpu
    }

    /// `is_npu`.
    fn is_npu(&self) -> bool {
        self.platform_enum() == PlatformEnum::Npu
    }

    /// `pin_host_memory(tensor)`. Pin host memory so async H2D/D2H copies can
    /// use the DMA fast path. Default no-op: platforms without host-register
    /// support fall back to pageable copies. `ptr`/`nbytes` replace
    /// `tensor.data_ptr()`/`tensor.nbytes`.
    fn pin_host_memory(&self, _ptr: usize, _nbytes: usize) {}

    /// `unpin_host_memory(ptr)`. Unpin host memory previously pinned by
    /// [`Platform::pin_host_memory`]. Only called for recorded pointers, so a
    /// no-op platform is safe to ignore every call. `ptr` replaces `ptr: int`.
    fn unpin_host_memory(&self, _ptr: usize) {}

    /// `get_distributed_options()`. Default `Err(NotImplemented)`, matching
    /// Python `raise NotImplementedError`.
    fn get_distributed_options(&self) -> Result<DistributedOptions, PlatformError> {
        Err(PlatformError::NotImplemented)
    }
}

/// CPU-only platform. Not present in Python (which has `PlatformGPU` /
/// `PlatformNPU`); provided because this crate has no accelerator backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuPlatform;

impl CpuPlatform {
    /// Construct a CPU-only platform descriptor.
    pub fn new() -> Self {
        CpuPlatform
    }
}

impl Platform for CpuPlatform {
    fn platform_enum(&self) -> PlatformEnum {
        PlatformEnum::Cpu
    }

    /// No Tilelang accelerator backend; CPU target name.
    fn tilelang_ops_backend(&self) -> &str {
        "cpu"
    }

    /// CPU `torch.distributed` backend name.
    fn distributed_backend(&self) -> &str {
        "gloo"
    }

    /// No accelerator; `Int32`, matching `PlatformGPU`.
    fn fp8_sf_type(&self) -> Fp8SfType {
        Fp8SfType::Int32
    }

    // `pin_host_memory` / `unpin_host_memory`: default no-ops.
    // `get_distributed_options`: default `Err(NotImplemented)`.
}

/// `get_platform() -> Platform`. Cached singleton (`functools.cache` in
/// Python). This CPU port always returns [`CpuPlatform`]; Python selects
/// `PlatformNPU` if `deep_cluster.hardware.accelerator_kind() == "ascend"`
/// else `PlatformGPU`, which needs accelerator detection not present here.
pub fn get_platform() -> &'static dyn Platform {
    static PLATFORM: OnceLock<CpuPlatform> = OnceLock::new();
    PLATFORM.get_or_init(CpuPlatform::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_platform_values() {
        let p = CpuPlatform::new();
        assert_eq!(p.platform_enum(), PlatformEnum::Cpu);
        assert!(!p.is_gpu());
        assert!(!p.is_npu());
        assert_eq!(p.tilelang_ops_backend(), "cpu");
        assert_eq!(p.distributed_backend(), "gloo");
        assert_eq!(p.fp8_sf_type(), Fp8SfType::Int32);
    }

    #[test]
    fn pin_unpin_are_noops() {
        let p = CpuPlatform::new();
        p.pin_host_memory(0xdead_beef, 4096); // no-op, must not panic
        p.unpin_host_memory(0xdead_beef); // no-op
        p.pin_host_memory(0, 0);
    }

    #[test]
    fn distributed_options_not_implemented() {
        let p = CpuPlatform::new();
        assert_eq!(
            p.get_distributed_options(),
            Err(PlatformError::NotImplemented)
        );
    }

    #[test]
    fn get_platform_is_cached_cpu() {
        let a = get_platform();
        let b = get_platform();
        assert!(std::ptr::eq(a, b));
        assert_eq!(a.platform_enum(), PlatformEnum::Cpu);
        assert!(!a.is_gpu() && !a.is_npu());
    }

    #[test]
    fn enum_variants() {
        assert_eq!(PlatformEnum::Gpu, PlatformEnum::Gpu);
        assert_ne!(PlatformEnum::Gpu, PlatformEnum::Npu);
        assert_ne!(PlatformEnum::Cpu, PlatformEnum::Gpu);
    }
}
