//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/
//!
//! Typed CPU reference wrappers for the shared TileLang op layer. Device-only
//! kernels remain `FIXME(gpu)` and dispatch through `crate::device`.

pub mod common;
pub mod fused_sample;
pub mod fused_transform;
pub mod gather;
pub mod norm;
pub mod ops;
pub mod outlier_detection;
pub mod random_sampling;
pub mod sampler;
pub mod store_kv_cache;
pub mod structure_output;
pub mod sum_smaller_probs;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(test)]
mod tests {
    use super::ops::KERNEL_FACTORIES;
    use super::sampler::SAMPLER_KERNEL_FACTORIES;

    #[test]
    fn placeholder_declares_ported_kernel_factories() {
        assert_eq!(
            KERNEL_FACTORIES,
            ["detect_outlier_and_abort_tl"]
        );
        assert_eq!(
            SAMPLER_KERNEL_FACTORIES,
            [
                "prepare_verification_metadata_tl",
                "expand_sampling_params_tl",
                "map_lookup_tl",
                "remap_draft_topk_tl",
                "get_accept_result_tl",
                "finalize_verification_tl"
            ]
        );
    }
}
