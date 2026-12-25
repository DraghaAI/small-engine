//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py
//!
//! `store_kv_cache_tl(layout, block_size, fp4_value_block_stride=0, fp4_value_stride=0, fp4_scale_stride=0)`
//!
//! Compile-time specialization parameters are kept verbatim, the Python
//! factory's assertions are enforced in [`Kernel::validate`], and the launch is
//! marshalled to `dragha_engine_tl_launch` (one CTA per output row/tile).

use super::{launch, TlArg, TlLaunchDesc};

/// Upstream factory name (`ops.store_kv_cache_tl`).
pub const FACTORY: &str = "store_kv_cache_tl";

/// Typed stand-in for the JIT kernel returned by `store_kv_cache_tl(..)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// `block_size` specialization parameter.
    pub block_size: usize,
    /// `quantized` specialization parameter.
    pub quantized: bool,
    /// `quantized_elements` specialization parameter.
    pub quantized_elements: usize,
    /// `elements_per_sf` specialization parameter.
    pub elements_per_sf: usize,
    /// `bf16_elements` specialization parameter.
    pub bf16_elements: usize,
    /// `do_cast` specialization parameter.
    pub do_cast: bool,
    /// `token_interleaved` specialization parameter.
    pub token_interleaved: bool,
    /// `n` specialization parameter.
    pub n: usize,
}

impl Kernel {
    /// Build the specialization, applying every assertion the Python factory
    /// performs before JIT compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        block_size: usize,
        quantized: bool,
        quantized_elements: usize,
        elements_per_sf: usize,
        bf16_elements: usize,
        do_cast: bool,
        token_interleaved: bool,
        n: usize,
    ) -> Result<Self, String> {
        let kernel = Self {
            block_size,
            quantized,
            quantized_elements,
            elements_per_sf,
            bf16_elements,
            do_cast,
            token_interleaved,
            n,
        };
        kernel.validate()?;
        Ok(kernel)
    }

    /// Upstream compile-time assertions.
    pub fn validate(&self) -> Result<(), String> {
        if self.block_size == 0 {
            return Err("block_size must be > 0".into());
        }
        if self.quantized {
            if self.quantized_elements == 0 || self.elements_per_sf == 0 {
                return Err("inconsistent quantized layout".into());
            }
            if self.bf16_elements != 0 {
                return Err("Mixed quantized/BF16 KV caches are not supported".into());
            }
            if self.do_cast && !self.token_interleaved {
                return Err("Main/SWA KV caches must be token-interleaved".into());
            }
        } else if self.quantized_elements != 0 || self.elements_per_sf != 0 {
            return Err("inconsistent unquantized layout".into());
        }
        Ok(())
    }

    /// `T.Kernel(.., threads=..)` block shape.
    pub fn block(&self) -> (u32, u32) {
        (64, 1)
    }

    /// Grid size for the current problem shape.
    pub fn grid(&self) -> u32 {
        (self.n as u32).max(1)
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
        Kernel::new(64, true, 512, 32, 0, true, true, 1)
            .expect("default specialization must validate")
    }

    #[test]
    fn factory_name_block_and_grid() {
        let k = build();
        assert_eq!(FACTORY, "store_kv_cache_tl");
        assert!(FACTORY.ends_with("_tl"));
        let (bx, _) = k.block();
        assert!(bx >= 32, "block must cover at least one warp");
        assert!(k.grid() >= 1);
    }

    #[test]
    fn validation_rejects_bad_specialization() {
        assert!(Kernel::new(0, true, 512, 32, 0, true, true, 1).is_err());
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
