//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/structure_output.py
//!
//! `apply_token_bitmask_by_step_inplace_tl(vocab_size, has_ftp)`
//!
//! Compile-time specialization parameters are kept verbatim, the Python
//! factory's assertions are enforced in [`Kernel::validate`], and the launch is
//! marshalled to `dragha_engine_tl_launch` (one CTA per output row/tile).

use super::{launch, TlArg, TlLaunchDesc};

/// Upstream factory name (`ops.apply_token_bitmask_by_step_inplace_tl`).
pub const FACTORY: &str = "apply_token_bitmask_by_step_inplace_tl";
/// Upstream factory name (`ops.apply_token_bitmask_tl`).
pub const APPLY_BITMASK_FACTORY: &str = "apply_token_bitmask_tl";

/// Typed stand-in for the JIT kernel returned by `apply_token_bitmask_by_step_inplace_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// `vocab_size` specialization parameter.
    pub vocab_size: usize,
    /// `has_ftp` specialization parameter.
    pub has_ftp: bool,
    /// `num_rows` specialization parameter.
    pub num_rows: usize,
}

impl Kernel {
    /// Build the specialization, applying every assertion the Python factory
    /// performs before JIT compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(vocab_size: usize, has_ftp: bool, num_rows: usize) -> Result<Self, String> {
        let kernel = Self {
            vocab_size,
            has_ftp,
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
        (128, 1)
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

/// Typed stand-in for the JIT kernel returned by `apply_token_bitmask_tl(vocab_size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApplyTokenBitmaskKernel {
    pub vocab_size: usize,
    pub num_rows: usize,
}

impl ApplyTokenBitmaskKernel {
    pub const BLOCK_SIZE: usize = 8192;

    pub fn new(vocab_size: usize, num_rows: usize) -> Result<Self, String> {
        let kernel = Self {
            vocab_size,
            num_rows,
        };
        kernel.validate()?;
        Ok(kernel)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 {
            return Err("vocab_size must be > 0".into());
        }
        Ok(())
    }

    pub fn block(&self) -> (u32, u32) {
        (128, 1)
    }

    pub fn grid(&self) -> (u32, u32) {
        (
            (self.num_rows as u32).max(1),
            self.vocab_size.div_ceil(Self::BLOCK_SIZE) as u32,
        )
    }

    pub fn launch(&self, args: &[TlArg]) -> Result<(), String> {
        let (bx, by) = self.block();
        let (gx, gy) = self.grid();
        let mut desc = TlLaunchDesc::new([gx, gy, 1], [bx, by, 1], 0);
        for arg in args {
            desc.push(*arg)?;
        }
        launch(APPLY_BITMASK_FACTORY, &mut desc)
    }
}

/// Factory matching `ops.apply_token_bitmask_tl(vocab_size)`.
pub fn apply_token_bitmask_tl(
    vocab_size: usize,
    num_rows: usize,
) -> Result<ApplyTokenBitmaskKernel, String> {
    ApplyTokenBitmaskKernel::new(vocab_size, num_rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> Kernel {
        Kernel::new(128256, true, 1).expect("default specialization must validate")
    }

    #[test]
    fn factory_name_block_and_grid() {
        let k = build();
        assert_eq!(FACTORY, "apply_token_bitmask_by_step_inplace_tl");
        assert!(FACTORY.ends_with("_tl"));
        let (bx, _) = k.block();
        assert!(bx >= 32, "block must cover at least one warp");
        assert!(k.grid() >= 1);
    }

    #[test]
    fn validation_rejects_bad_specialization() {
        assert!(Kernel::new(0, true, 1).is_err());
        assert!(apply_token_bitmask_tl(0, 1).is_err());
        let k = apply_token_bitmask_tl(128256, 4).unwrap();
        assert_eq!(APPLY_BITMASK_FACTORY, "apply_token_bitmask_tl");
        assert_eq!(k.block(), (128, 1));
        assert_eq!(k.grid(), (4, 16));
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
