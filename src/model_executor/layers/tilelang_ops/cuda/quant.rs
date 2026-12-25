//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/quant.py
//!
//! `quant.ue8m0_exp_scale(scale) @T.macro (shared by norm / fused_transform / store_kv_cache)`
//!
//! Compile-time specialization parameters are kept verbatim, the Python
//! factory's assertions are enforced in [`Kernel::validate`], and the launch is
//! marshalled to `dragha_engine_tl_launch` (one CTA per output row/tile).

use super::{launch, TlArg, TlLaunchDesc};

/// Upstream factory name (`ops.ue8m0_exp_scale_tl`).
pub const FACTORY: &str = "ue8m0_exp_scale_tl";

/// Typed stand-in for the JIT kernel returned by `ue8m0_exp_scale_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// `num_per_channels` specialization parameter.
    pub num_per_channels: usize,
}

impl Kernel {
    /// Build the specialization, applying every assertion the Python factory
    /// performs before JIT compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(num_per_channels: usize) -> Result<Self, String> {
        let kernel = Self { num_per_channels };
        kernel.validate()?;
        Ok(kernel)
    }

    /// Upstream compile-time assertions.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_per_channels != 0 && (self.num_per_channels & (self.num_per_channels - 1)) != 0
        {
            return Err("num_per_channels must be a power of two".into());
        }
        Ok(())
    }

    /// `T.Kernel(.., threads=..)` block shape.
    pub fn block(&self) -> (u32, u32) {
        (32, 1)
    }

    /// Grid size for the current problem shape.
    pub fn grid(&self) -> u32 {
        (1u32).max(1)
    }

    /// Launch through the CUDA shim.
    pub fn launch(&self, args: &[TlArg]) -> Result<(), String> {
        let (bx, by) = self.block();
        let mut desc = TlLaunchDesc::new([self.grid(), by, 1], [bx, by, 1], 0);
        for arg in args {
            desc.push(*arg)?;
        }
        launch(FACTORY, &mut desc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> Kernel {
        Kernel::new(32).expect("default specialization must validate")
    }

    #[test]
    fn factory_name_block_and_grid() {
        let k = build();
        assert_eq!(FACTORY, "ue8m0_exp_scale_tl");
        assert!(FACTORY.ends_with("_tl"));
        let (bx, _) = k.block();
        assert!(bx >= 32, "block must cover at least one warp");
        assert!(k.grid() >= 1);
    }

    #[test]
    fn validation_rejects_bad_specialization() {
        assert!(Kernel::new(48).is_err());
    }

    #[test]
    fn launch_without_shim_reports_typed_backend_error() {
        if crate::device::cuda::ffi::cuda_available() {
            return;
        }
        let err = build().launch(&[TlArg::i32(0)]).unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
    }
}
