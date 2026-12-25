//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/norm.py
//!
//! `norm_tl(d, dtype, return_dtype, reduce_dtype, has_residual, eps, out_scale, do_fp8_cast, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0, return_origin_out, xdim, shared_sf_block_m, x_stride_s, y_stride_s, residual_stride_s, residual_out_stride_s, y_origin_stride_s, sf_stride_s)`
//!
//! Compile-time specialization parameters are kept verbatim, the Python
//! factory's assertions are enforced in [`Kernel::validate`], and the launch is
//! marshalled to `dragha_engine_tl_launch` (one CTA per output row/tile).

use super::{launch, TlArg, TlLaunchDesc};

/// Upstream factory name (`ops.norm_tl`).
pub const FACTORY: &str = "norm_tl";

/// Typed stand-in for the JIT kernel returned by `norm_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// `d` specialization parameter.
    pub d: usize,
    /// `has_residual` specialization parameter.
    pub has_residual: bool,
    /// `eps` specialization parameter.
    pub eps: f32,
    /// `out_scale` specialization parameter.
    pub out_scale: f32,
    /// `do_fp8_cast` specialization parameter.
    pub do_fp8_cast: bool,
    /// `num_per_channels` specialization parameter.
    pub num_per_channels: usize,
    /// `use_tma_aligned_col_major_sf` specialization parameter.
    pub use_tma_aligned_col_major_sf: bool,
    /// `round_sf` specialization parameter.
    pub round_sf: bool,
    /// `use_packed_ue8m0` specialization parameter.
    pub use_packed_ue8m0: bool,
    /// `return_origin_out` specialization parameter.
    pub return_origin_out: bool,
    /// `xdim` specialization parameter.
    pub xdim: usize,
    /// `shared_sf_block_m` specialization parameter.
    pub shared_sf_block_m: usize,
    /// `batch` specialization parameter.
    pub batch: usize,
}

impl Kernel {
    /// Build the specialization, applying every assertion the Python factory
    /// performs before JIT compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: usize,
        has_residual: bool,
        eps: f32,
        out_scale: f32,
        do_fp8_cast: bool,
        num_per_channels: usize,
        use_tma_aligned_col_major_sf: bool,
        round_sf: bool,
        use_packed_ue8m0: bool,
        return_origin_out: bool,
        xdim: usize,
        shared_sf_block_m: usize,
        batch: usize,
    ) -> Result<Self, String> {
        let kernel = Self {
            d,
            has_residual,
            eps,
            out_scale,
            do_fp8_cast,
            num_per_channels,
            use_tma_aligned_col_major_sf,
            round_sf,
            use_packed_ue8m0,
            return_origin_out,
            xdim,
            shared_sf_block_m,
            batch,
        };
        kernel.validate()?;
        Ok(kernel)
    }

    /// Upstream compile-time assertions.
    pub fn validate(&self) -> Result<(), String> {
        if self.d == 0 || self.d > 8192 {
            return Err("d must be in (0, 8192]".into());
        }
        if self.xdim != 2 && self.xdim != 3 {
            return Err("xdim must be 2 or 3".into());
        }
        if self.use_packed_ue8m0 && !self.round_sf {
            return Err("use_packed_ue8m0 requires round_sf".into());
        }
        if self.shared_sf_block_m != 0
            && !(self.do_fp8_cast && self.round_sf && self.num_per_channels == 32)
        {
            return Err(
                "shared_sf_block_m requires do_fp8_cast with num_per_channels=32 and round_sf"
                    .into(),
            );
        }
        Ok(())
    }

    /// `T.Kernel(.., threads=..)` block shape (adaptive 256/512 threads based on `d`).
    pub fn block(&self) -> (u32, u32) {
        if self.d > 2048 {
            (512, 1)
        } else {
            (256, 1)
        }
    }

    /// Grid size for the current problem shape.
    pub fn grid(&self) -> u32 {
        (self.batch as u32).max(1)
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
        Kernel::new(
            512, true, 1e-6, 1.0, true, 32, true, true, true, false, 3, 0, 1,
        )
        .expect("default specialization must validate")
    }

    #[test]
    fn factory_name_block_and_grid() {
        let k = build();
        assert_eq!(FACTORY, "norm_tl");
        assert!(FACTORY.ends_with("_tl"));
        let (bx, _) = k.block();
        assert_eq!(bx, 256, "d=512 should select 256-thread CTA");
        assert!(k.grid() >= 1);

        let k_large = Kernel::new(
            5120, false, 1e-6, 1.0, false, 0, false, false, false, false, 2, 0, 4,
        )
        .expect("d=5120 specialization must validate");
        assert_eq!(k_large.block(), (512, 1));
        assert_eq!(k_large.grid(), 4);
    }

    #[test]
    fn validation_rejects_bad_specialization() {
        assert!(
            Kernel::new(0, true, 1e-6, 1.0, true, 32, true, true, true, false, 3, 0, 1).is_err()
        );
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
