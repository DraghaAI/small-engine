//! Ported from C++/Python: `vendor/{DeepGEMM,DeepEP}`.
//!
//! NVIDIA/CUDA-only kernel bindings. Every submodule is a typed,
//! `#[repr(C)]` ABI layer over the matching C-ABI shim in `csrc/cuda_shims/`;
//! the shims are loaded dynamically so a CPU-only host still compiles.
//!
//! | Submodule | Upstream | Shim |
//! | --- | --- | --- |
//! | [`deep_gemm`] | `DeepGEMM` @ `1fc9c669` | `libdragha_engine_deep_gemm` |
//! | [`deep_ep`] | `DeepEP` @ `f6aa38fe` | `libdragha_engine_deep_ep` |
//! | [`qwen_shims`] | Native Qwen4 shims | `libdragha_engine_{gdn,gemm_moe,attn_qsa,ops,ep}` |

pub mod deep_ep;
pub mod deep_gemm;
pub mod qwen_shims;

/// Vendor library identities reported by the report and by `DeviceRuntime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VendorLibrary {
    pub name: &'static str,
    pub upstream_repo: &'static str,
    pub commit: &'static str,
    pub shim: &'static str,
}

/// Every vendor kernel backend this crate can dispatch to.
pub const VENDOR_LIBRARIES: [VendorLibrary; 2] = [
    VendorLibrary {
        name: "deep_gemm",
        upstream_repo: "https://github.com/qwen4-ai/DeepGEMM",
        commit: "1fc9c66975ee322d628b3288534ca0e9ce12a64d",
        shim: "libdragha_engine_deep_gemm",
    },
    VendorLibrary {
        name: "deep_ep",
        upstream_repo: "https://github.com/qwen4-ai/DeepEP",
        commit: "f6aa38fe06cd4a0489e7730365d4e0114970a2f3",
        shim: "libdragha_engine_deep_ep",
    },
];

/// Which vendor shims are loadable at runtime (empty on a CPU-only host).
pub fn available_vendors() -> Vec<&'static str> {
    let mut out = Vec::new();
    if deep_gemm::shim_library().is_ok() {
        out.push("deep_gemm");
    }
    if deep_ep::shim_library().is_ok() {
        out.push("deep_ep");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendor_manifest_matches_pinned_commits() {
        assert_eq!(VENDOR_LIBRARIES.len(), 2);
        assert_eq!(
            VENDOR_LIBRARIES[0].commit,
            "1fc9c66975ee322d628b3288534ca0e9ce12a64d"
        );
        assert_eq!(
            VENDOR_LIBRARIES[1].commit,
            "f6aa38fe06cd4a0489e7730365d4e0114970a2f3"
        );
        for lib in VENDOR_LIBRARIES {
            assert!(lib.shim.starts_with("libdragha_engine_"));
            assert!(lib
                .upstream_repo
                .starts_with("https://github.com/qwen4-ai/"));
        }
    }

    #[test]
    fn available_vendors_is_empty_without_shims() {
        if crate::device::cuda::ffi::cuda_available() {
            return;
        }
        // No shim is installed on a CPU-only build host.
        assert!(available_vendors().is_empty());
    }
}
