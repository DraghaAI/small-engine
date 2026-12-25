//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/random_sampling.py
//!
//! `random_sampling_tl(vocab_size, is_nextn_predict)`
//!
//! Compile-time specialization parameters are kept verbatim, the Python
//! factory's assertions are enforced in [`Kernel::validate`], and the launch is
//! marshalled to `dragha_engine_tl_launch` (one CTA per output row/tile).

use super::{launch, TlArg, TlLaunchDesc};
use crate::model_executor::layers::tilelang_ops::random_sampling::{
    sampling_config_tl, SamplingDebugConfig, SamplingMode,
};

/// Upstream factory name (`ops.random_sampling_tl`).
pub const FACTORY: &str = "random_sampling_tl";
/// Upstream factory name (`ops.rejection_sampling_tl`).
pub const REJECTION_FACTORY: &str = "rejection_sampling_tl";

/// Typed stand-in for the JIT kernel returned by `random_sampling_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// `vocab_size` specialization parameter.
    pub vocab_size: usize,
    /// `is_nextn_predict` specialization parameter.
    pub is_nextn_predict: bool,
    /// `num_rows` specialization parameter.
    pub num_rows: usize,
}

impl Kernel {
    /// Build the specialization, applying every assertion the Python factory
    /// performs before JIT compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(vocab_size: usize, is_nextn_predict: bool, num_rows: usize) -> Result<Self, String> {
        let kernel = Self {
            vocab_size,
            is_nextn_predict,
            num_rows,
        };
        kernel.validate()?;
        Ok(kernel)
    }

    /// Upstream compile-time assertions.
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 {
            return Err("vocab_size must be > 0".into());
        }
        Ok(())
    }

    /// `T.Kernel(.., threads=..)` block shape.
    pub fn block(&self) -> (u32, u32) {
        (256, 1)
    }

    /// Grid size for the current problem shape.
    pub fn grid(&self) -> u32 {
        (self.num_rows as u32).max(1)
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

/// Typed stand-in for the JIT kernel returned by `rejection_sampling_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RejectionSamplingKernel {
    /// `vocab_size` specialization parameter.
    pub vocab_size: usize,
    /// `has_outside_mass` specialization parameter.
    pub has_outside_mass: bool,
    /// `mode` specialization parameter (`Seed` or `Rng`).
    pub mode: SamplingMode,
    /// Optional debug config (`sampling_debug_config_tl`).
    pub debug_config: Option<SamplingDebugConfig>,
    /// `num_rows` specialization parameter.
    pub num_rows: usize,
}

impl RejectionSamplingKernel {
    pub fn new(
        vocab_size: usize,
        has_outside_mass: bool,
        mode: SamplingMode,
        debug_config: Option<SamplingDebugConfig>,
        num_rows: usize,
    ) -> Result<Self, String> {
        let kernel = Self {
            vocab_size,
            has_outside_mass,
            mode,
            debug_config,
            num_rows,
        };
        kernel.validate()?;
        Ok(kernel)
    }

    pub fn validate(&self) -> Result<(), String> {
        let _ = sampling_config_tl(self.vocab_size, self.debug_config.as_ref())?;
        Ok(())
    }

    pub fn block(&self) -> (u32, u32) {
        let cfg = sampling_config_tl(self.vocab_size, self.debug_config.as_ref())
            .expect("validated kernel");
        (cfg.threads as u32, 1)
    }

    pub fn grid(&self) -> u32 {
        (self.num_rows as u32).max(1)
    }

    pub fn launch(&self, args: &[TlArg]) -> Result<(), String> {
        let (bx, by) = self.block();
        let mut desc = TlLaunchDesc::new([self.grid(), by, 1], [bx, by, 1], 0);
        for arg in args {
            desc.push(*arg)?;
        }
        launch(REJECTION_FACTORY, &mut desc)
    }
}

/// Factory matching `ops.rejection_sampling_tl`.
pub fn rejection_sampling_tl(
    vocab_size: usize,
    has_outside_mass: bool,
    mode: SamplingMode,
    debug_config: Option<SamplingDebugConfig>,
    num_rows: usize,
) -> Result<RejectionSamplingKernel, String> {
    RejectionSamplingKernel::new(vocab_size, has_outside_mass, mode, debug_config, num_rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> Kernel {
        Kernel::new(128256, false, 1).expect("default specialization must validate")
    }

    #[test]
    fn factory_name_block_and_grid() {
        let k = build();
        assert_eq!(FACTORY, "random_sampling_tl");
        assert!(FACTORY.ends_with("_tl"));
        let (bx, _) = k.block();
        assert!(bx >= 32, "block must cover at least one warp");
        assert!(k.grid() >= 1);
    }

    #[test]
    fn validation_rejects_bad_specialization() {
        assert!(Kernel::new(0, false, 1).is_err());
        assert!(rejection_sampling_tl(0, false, SamplingMode::Seed, None, 1).is_err());
        let dbg = SamplingDebugConfig::default();
        assert!(rejection_sampling_tl(128, false, SamplingMode::Rng, Some(dbg), 1).is_err());
        let rej = rejection_sampling_tl(512, true, SamplingMode::Rng, Some(dbg), 4).unwrap();
        assert_eq!(REJECTION_FACTORY, "rejection_sampling_tl");
        assert_eq!(rej.block(), (64, 1));
        assert_eq!(rej.grid(), 4);
    }

    #[test]
    fn launch_without_shim_reports_typed_backend_error() {
        if crate::device::cuda::ffi::cuda_available() {
            return;
        }
        let err = build().launch(&[TlArg::i32(0)]).unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
        let rej = rejection_sampling_tl(1024, false, SamplingMode::Seed, None, 2).unwrap();
        let err2 = rej.launch(&[TlArg::i32(0)]).unwrap_err();
        assert!(err2.contains("Cuda backend requires"), "{err2}");
    }
}
