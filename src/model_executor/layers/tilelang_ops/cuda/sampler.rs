//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/sampler.py
//!
//! `prepare_verification_metadata_tl(num_steps) / expand_sampling_params_tl() / map_lookup_tl(force_topk, mode, value_dtype) / remap_draft_topk_tl() / get_accept_result_tl(has_golden) / finalize_verification_tl()`
//!
//! Compile-time specialization parameters are kept verbatim, the Python
//! factory's assertions are enforced in [`Kernel::validate`], and the launch is
//! marshalled to `dragha_engine_tl_launch` (one CTA per output row/tile).

use super::{launch, TlArg, TlLaunchDesc};

/// Upstream factory name (`ops.prepare_verification_metadata_tl`).
pub const FACTORY: &str = "prepare_verification_metadata_tl";

/// Typed stand-in for the JIT kernel returned by `prepare_verification_metadata_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// `num_steps` specialization parameter.
    pub num_steps: usize,
    /// `force_topk` specialization parameter.
    pub force_topk: usize,
    /// `has_golden` specialization parameter.
    pub has_golden: bool,
    /// `req_cnt` specialization parameter.
    pub req_cnt: usize,
}

impl Kernel {
    /// Build the specialization, applying every assertion the Python factory
    /// performs before JIT compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_steps: usize,
        force_topk: usize,
        has_golden: bool,
        req_cnt: usize,
    ) -> Result<Self, String> {
        let kernel = Self {
            num_steps,
            force_topk,
            has_golden,
            req_cnt,
        };
        kernel.validate()?;
        Ok(kernel)
    }

    /// Upstream compile-time assertions.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_steps == 0 {
            return Err("num_steps must be > 0".into());
        }
        if self.force_topk > 4096 {
            return Err("force_topk must be <= 4096".into());
        }
        Ok(())
    }

    /// `T.Kernel(.., threads=..)` block shape.
    pub fn block(&self) -> (u32, u32) {
        (32, 1)
    }

    /// Grid size for the current problem shape.
    pub fn grid(&self) -> u32 {
        (self.req_cnt as u32).max(1)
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
        Kernel::new(1, 1, false, 1).expect("default specialization must validate")
    }

    #[test]
    fn factory_name_block_and_grid() {
        let k = build();
        assert_eq!(FACTORY, "prepare_verification_metadata_tl");
        assert!(FACTORY.ends_with("_tl"));
        let (bx, _) = k.block();
        assert!(bx >= 32, "block must cover at least one warp");
        assert!(k.grid() >= 1);
    }

    #[test]
    fn validation_rejects_bad_specialization() {
        assert!(Kernel::new(0, 1, false, 1).is_err());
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
