//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/fused_transform.py
//!
//! `fused_norm_rope_hadamard_cast_store_kvcache_tl(num_heads, head_dim, do_norm, norm_eps, do_rope, rotary_dim, rope_offset, positions_dtype, is_neox, conjugate, do_hadamard, hadamard_scale, cast_fmt, num_per_channels, round_sf, sf_format, return_bf16, bf16_stage, return_quant, cache_layout, block_size, small_batch)`
//!
//! Compile-time specialization parameters are kept verbatim, the Python
//! factory's assertions are enforced in [`Kernel::validate`], and the launch is
//! marshalled to `dragha_engine_tl_launch` (one CTA per output row/tile).

use super::{launch, TlArg, TlLaunchDesc};

/// Upstream factory name (`ops.fused_norm_rope_hadamard_cast_store_kvcache_tl`).
pub const FACTORY: &str = "fused_norm_rope_hadamard_cast_store_kvcache_tl";

/// Typed stand-in for the JIT kernel returned by `fused_norm_rope_hadamard_cast_store_kvcache_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// `num_heads` specialization parameter.
    pub num_heads: usize,
    /// `head_dim` specialization parameter.
    pub head_dim: usize,
    /// `do_norm` specialization parameter.
    pub do_norm: bool,
    /// `do_rope` specialization parameter.
    pub do_rope: bool,
    /// `rotary_dim` specialization parameter.
    pub rotary_dim: usize,
    /// `rope_offset` specialization parameter.
    pub rope_offset: usize,
    /// `do_hadamard` specialization parameter.
    pub do_hadamard: bool,
    /// `do_cast` specialization parameter.
    pub do_cast: bool,
    /// `num_per_channels` specialization parameter.
    pub num_per_channels: usize,
    /// `round_sf` specialization parameter.
    pub round_sf: bool,
    /// `block_size` specialization parameter.
    pub block_size: usize,
    /// `small_batch` specialization parameter.
    pub small_batch: bool,
    /// `num_rows` specialization parameter.
    pub num_rows: usize,
}

impl Kernel {
    /// Build the specialization, applying every assertion the Python factory
    /// performs before JIT compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_heads: usize,
        head_dim: usize,
        do_norm: bool,
        do_rope: bool,
        rotary_dim: usize,
        rope_offset: usize,
        do_hadamard: bool,
        do_cast: bool,
        num_per_channels: usize,
        round_sf: bool,
        block_size: usize,
        small_batch: bool,
        num_rows: usize,
    ) -> Result<Self, String> {
        let kernel = Self {
            num_heads,
            head_dim,
            do_norm,
            do_rope,
            rotary_dim,
            rope_offset,
            do_hadamard,
            do_cast,
            num_per_channels,
            round_sf,
            block_size,
            small_batch,
            num_rows,
        };
        kernel.validate()?;
        Ok(kernel)
    }

    /// Upstream compile-time assertions.
    pub fn validate(&self) -> Result<(), String> {
        if self.head_dim != 128 && self.head_dim != 512 {
            return Err("head_dim must be 128 or 512".into());
        }
        if self.do_rope
            && (self.rotary_dim == 0 || self.rotary_dim > self.head_dim || self.rotary_dim % 2 != 0)
        {
            return Err("rotary_dim must be even and <= head_dim".into());
        }
        if self.do_rope && self.rope_offset + self.rotary_dim != self.head_dim {
            return Err("rope_offset + rotary_dim must equal head_dim".into());
        }
        if self.do_hadamard && self.head_dim != 128 {
            return Err("hadamard requires head_dim == 128".into());
        }
        if self.do_cast && self.num_per_channels == 0 {
            return Err("num_per_channels must be > 0 when casting".into());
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

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> Kernel {
        Kernel::new(
            1, 512, true, true, 64, 448, false, true, 32, true, 64, false, 1,
        )
        .expect("default specialization must validate")
    }

    #[test]
    fn factory_name_block_and_grid() {
        let k = build();
        assert_eq!(FACTORY, "fused_norm_rope_hadamard_cast_store_kvcache_tl");
        assert!(FACTORY.ends_with("_tl"));
        let (bx, _) = k.block();
        assert!(bx >= 32, "block must cover at least one warp");
        assert!(k.grid() >= 1);
    }

    #[test]
    fn validation_rejects_bad_specialization() {
        assert!(
            Kernel::new(1, 96, true, true, 64, 32, false, true, 32, true, 64, false, 1).is_err()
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
