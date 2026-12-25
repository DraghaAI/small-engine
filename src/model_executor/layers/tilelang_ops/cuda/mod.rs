//! Ported from Python: `dragha_engine/model_executor/layers/tilelang_ops/cuda/`
//! (`__init__.py` and the 29 `*_tl` kernel factories) plus `common.py`,
//! `cache_common.py`.
//!
//! NVIDIA/CUDA TileLang kernel layer. Every upstream `@tilelang.jit` factory is
//! reproduced as a typed Rust specialization struct carrying its compile-time
//! parameters, shape/alignment validation and tiling heuristics; launches are
//! marshalled into [`TlLaunchDesc`] and dispatched to the C-ABI shim
//! (`csrc/cuda_shims/tilelang_cuda_kernels.{hpp,cu}`) which owns the CUDA
//! kernel bodies.
//!
//! Compiles with `--features cuda` on CPU-only hosts; when the shim is absent
//! every launch returns a typed [`DeviceBackendError`] instead of panicking.

use std::os::raw::{c_char, c_int};

use crate::device::cuda::ffi::{cached_library, CudaStreamT, DynLib};
use crate::device::{DeviceBackendError, DeviceKind};








pub mod fused_sample;
pub mod fused_transform;
pub mod gather;







pub mod norm;
pub mod outlier_detection;


pub mod quant;
pub mod random_sampling;
pub mod sampler;


pub mod store_kv_cache;

pub mod structure_output;
pub mod sum_smaller_probs;


/// `quant.ue8m0_exp_scale`: round a scale up to a power of two and return
/// `-ceil(log2(scale))`.
pub fn ue8m0_exp_scale(scale: f32) -> Result<i32, String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "ue8m0_exp_scale: scale must be finite and > 0, got {scale}"
        ));
    }
    let bits = scale.to_bits();
    Ok(-((((bits - 1) >> 23) as i32) + 1 - 127))
}

/// The power-of-two dequantization multiplier `2^exp_scale`.
pub fn ue8m0_scale_to_f32(exp_scale: i32) -> f32 {
    f32::from_bits(((exp_scale + 127) as u32) << 23)
}

/// The ue8m0 storage byte (`-exp_scale + 127`).
pub fn ue8m0_byte(exp_scale: i32) -> u8 {
    (127 - exp_scale) as u8
}

/// Kernel argument kinds carried by [`TlArg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlArgKind {
    I32,
    I64,
    F32,
    Ptr,
}

impl TlArgKind {
    pub const fn as_abi(self) -> u32 {
        match self {
            TlArgKind::I32 => 0,
            TlArgKind::I64 => 1,
            TlArgKind::F32 => 2,
            TlArgKind::Ptr => 3,
        }
    }
}

/// One marshalled kernel argument (kind + 64-bit payload).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlArg {
    pub kind: u32,
    pub _pad: u32,
    pub bits: u64,
}

impl TlArg {
    pub fn i32(v: i32) -> Self {
        Self {
            kind: TlArgKind::I32.as_abi(),
            _pad: 0,
            bits: v as u32 as u64,
        }
    }
    pub fn i64(v: i64) -> Self {
        Self {
            kind: TlArgKind::I64.as_abi(),
            _pad: 0,
            bits: v as u64,
        }
    }
    pub fn f32(v: f32) -> Self {
        Self {
            kind: TlArgKind::F32.as_abi(),
            _pad: 0,
            bits: v.to_bits() as u64,
        }
    }
    pub fn ptr(v: u64) -> Self {
        Self {
            kind: TlArgKind::Ptr.as_abi(),
            _pad: 0,
            bits: v,
        }
    }
}

/// Maximum number of kernel arguments marshalled in one launch.
pub const MAX_TL_ARGS: usize = 32;

/// `#[repr(C)]` launch descriptor consumed by `dragha_engine_tl_launch`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TlLaunchDesc {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub num_args: u32,
    pub stream: CudaStreamT,
    pub args: [TlArg; MAX_TL_ARGS],
}

impl Default for TlLaunchDesc {
    fn default() -> Self {
        Self {
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
            num_args: 0,
            stream: std::ptr::null_mut(),
            args: [TlArg::default(); MAX_TL_ARGS],
        }
    }
}

impl TlLaunchDesc {
    pub fn new(grid: [u32; 3], block: [u32; 3], shared_mem_bytes: u32) -> Self {
        Self {
            grid,
            block,
            shared_mem_bytes,
            ..Default::default()
        }
    }

    /// Append one argument; fails when more than [`MAX_TL_ARGS`] are supplied.
    pub fn push(&mut self, arg: TlArg) -> Result<(), String> {
        if self.num_args as usize >= MAX_TL_ARGS {
            return Err(format!(
                "TileLang launch exceeds the {MAX_TL_ARGS}-argument descriptor limit"
            ));
        }
        self.args[self.num_args as usize] = arg;
        self.num_args += 1;
        Ok(())
    }

    pub fn args(&self) -> &[TlArg] {
        &self.args[..self.num_args as usize]
    }
}

/// `DRAGHAENGINE_TL_*` status codes returned by the shim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlStatus {
    Ok,
    InvalidArg,
    NotAvailable,
    Unimplemented,
    UnsupportedArch,
    Cuda,
    Internal,
}

impl TlStatus {
    pub fn from_abi(code: i32) -> Self {
        match code {
            0 => TlStatus::Ok,
            1 => TlStatus::InvalidArg,
            3 => TlStatus::NotAvailable,
            4 => TlStatus::Unimplemented,
            5 => TlStatus::UnsupportedArch,
            6 => TlStatus::Cuda,
            _ => TlStatus::Internal,
        }
    }

    pub const fn as_abi(self) -> i32 {
        match self {
            TlStatus::Ok => 0,
            TlStatus::InvalidArg => 1,
            TlStatus::NotAvailable => 3,
            TlStatus::Unimplemented => 4,
            TlStatus::UnsupportedArch => 5,
            TlStatus::Cuda => 6,
            TlStatus::Internal => 7,
        }
    }

    pub fn is_ok(self) -> bool {
        matches!(self, TlStatus::Ok)
    }
}

/// Load the TileLang CUDA kernel shim (`libdragha_engine_tilelang_cuda`).
pub fn shim_library() -> Result<&'static DynLib, String> {
    cached_library(
        "dragha_engine_tilelang_cuda",
        &[
            "libdragha_engine_tilelang_cuda.so",
            "libdragha_engine_tilelang_cuda.dylib",
            "dragha_engine_tilelang_cuda.dll",
        ],
    )
}

/// Launch one TileLang CUDA kernel by its upstream `*_tl` factory name.
pub fn launch(factory: &str, desc: &mut TlLaunchDesc) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const c_char, *const TlLaunchDesc, *mut c_char, usize) -> c_int =
        unsafe { lib.symbol("dragha_engine_tl_launch")? };
    let name = std::ffi::CString::new(factory)
        .map_err(|e| format!("invalid TileLang kernel name {factory}: {e}"))?;
    let mut err = [0 as c_char; 512];
    let code = unsafe { f(name.as_ptr(), desc, err.as_mut_ptr(), err.len()) };
    let st = TlStatus::from_abi(code);
    if st.is_ok() {
        return Ok(());
    }
    let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if msg.is_empty() {
        Err(format!("{factory} failed: {st:?}"))
    } else {
        Err(format!("{factory} failed: {st:?}: {}", message_or(msg)))
    }
}

fn message_or(msg: String) -> String {
    if msg.is_empty() {
        "<no detail>".to_string()
    } else {
        msg
    }
}

/// The `tilelang` target string every CUDA factory specializes on.
pub const CUDA_TARGET: &str = "cuda";

/// `dtype` names accepted by the CUDA factories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TlDtype {
    Bf16,
    Fp16,
    Fp32,
    Fp8E4M3,
    Fp4E2M1,
    Int32,
    Int64,
    Uint8,
    Bool,
    Ue8m0,
}

impl TlDtype {
    pub fn name(self) -> &'static str {
        match self {
            TlDtype::Bf16 => "bfloat16",
            TlDtype::Fp16 => "float16",
            TlDtype::Fp32 => "float32",
            TlDtype::Fp8E4M3 => "float8_e4m3fn",
            TlDtype::Fp4E2M1 => "float4_e2m1fn",
            TlDtype::Int32 => "int32",
            TlDtype::Int64 => "int64",
            TlDtype::Uint8 => "uint8",
            TlDtype::Bool => "bool",
            TlDtype::Ue8m0 => "float8_e8m0",
        }
    }

    /// `T.dtype(dtype).bytes`
    pub fn bytes(self) -> usize {
        match self {
            TlDtype::Bf16 | TlDtype::Fp16 => 2,
            TlDtype::Fp32 | TlDtype::Int32 => 4,
            TlDtype::Int64 => 8,
            TlDtype::Fp8E4M3 | TlDtype::Uint8 | TlDtype::Bool | TlDtype::Ue8m0 => 1,
            TlDtype::Fp4E2M1 => 1, // packed 2-per-byte; `bytes()` is the storage width
        }
    }
}

/// `cache_common.KVCacheFormat`'s `quantized_dtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantizedDtype {
    E2M1,
    E4M3,
}

impl QuantizedDtype {
    pub fn name(self) -> &'static str {
        match self {
            QuantizedDtype::E2M1 => "e2m1",
            QuantizedDtype::E4M3 => "e4m3",
        }
    }
}

/// `cache_common.ScaleFactorFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaleFactorFormat {
    Ue8m0,
    E4M3,
    Fp32,
}

impl ScaleFactorFormat {
    pub fn name(self) -> &'static str {
        match self {
            ScaleFactorFormat::Ue8m0 => "ue8m0",
            ScaleFactorFormat::E4M3 => "e4m3",
            ScaleFactorFormat::Fp32 => "fp32",
        }
    }

    /// `layout.sf_storage_elements` element size in bytes.
    pub fn element_size(self) -> usize {
        match self {
            ScaleFactorFormat::Ue8m0 | ScaleFactorFormat::E4M3 => 1,
            ScaleFactorFormat::Fp32 => 4,
        }
    }
}

/// The upstream `*_tl` factory names exported by the CUDA backend package.
pub const CUDA_KERNEL_FACTORIES: &[&str] = &[
    "candidate_block_max_tl",
    "get_candidate_compact_lens_tl",
    "restore_candidate_indices_inplace_tl",
    "compress_and_update_state_prefill_tl",
    "compress_and_update_state_decode_tl",
    "compute_seqlens_k_zos_tl",
    "confidence_head_fused_tl",
    "dflash_input_store_tl",
    "copy_dflash_decode_input_tl",
    "convert_kv_index_tl",
    "fused_sample_tl",
    "fused_norm_rope_hadamard_cast_store_kvcache_tl",
    "gather_tl",
    "gather_engram_tokens_zos_tl",
    "gather_input_ids_zos_tl",
    "load_kv_index_tl",
    "get_fused_dflash_get_input_tl",
    "replace_input_embeds_tl",
    "rgb_pad_to_patches_tl",
    "batch_downsample_tl",
    "kv_index_cat_tl",
    "load_paged_kv_cache_tl",
    "norm_tl",
    "detect_outlier_and_abort_tl",
    "prepare_cp_mirror_tl",
    "yoco_cp_boundary_fused_tl",
    "prepare_v4_decode_metadata_tl",
    "copy_block_tables_tl",
    "random_sampling_tl",
    "prepare_verification_metadata_tl",
    "expand_sampling_params_tl",
    "map_lookup_tl",
    "remap_draft_topk_tl",
    "get_accept_result_tl",
    "finalize_verification_tl",
    "compute_seqlens_q_by_confidence_rates_tl",
    "select_state_slice_tl",
    "load_state_to_cache_tl",
    "store_kv_cache_tl",
    "store_mtp_info_tl",
    "apply_token_bitmask_by_step_inplace_tl",
    "sum_smaller_probs_tl",
    "expand_swa_index_tl",
];

/// Whether `name` is an exported CUDA factory.
pub fn has_factory(name: &str) -> bool {
    CUDA_KERNEL_FACTORIES.contains(&name)
}

/// Error text used by every module when the shim is not installed.
pub fn backend_unavailable() -> String {
    DeviceBackendError(DeviceKind::Cuda).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue8m0_scale_matches_kernel_macro() {
        // scale = 1.0 -> exp_scale 0 -> multiplier 1.0, byte 127
        let e = ue8m0_exp_scale(1.0).unwrap();
        assert_eq!(e, 0);
        assert!((ue8m0_scale_to_f32(e) - 1.0).abs() < 1e-6);
        assert_eq!(ue8m0_byte(e), 127);
        // scale = 3.0 rounds up to 4.0 -> exp_scale -2
        let e = ue8m0_exp_scale(3.0).unwrap();
        assert_eq!(e, -2);
        assert!((ue8m0_scale_to_f32(e) - 0.25).abs() < 1e-6);
        assert!(ue8m0_exp_scale(0.0).is_err());
    }

    #[test]
    fn launch_descriptor_round_trips_arguments() {
        let mut desc = TlLaunchDesc::new([4, 1, 1], [128, 1, 1], 1024);
        desc.push(TlArg::i32(-7)).unwrap();
        desc.push(TlArg::f32(0.5)).unwrap();
        desc.push(TlArg::ptr(0xdead_beef)).unwrap();
        assert_eq!(desc.args().len(), 3);
        assert_eq!(desc.args()[0].kind, TlArgKind::I32.as_abi());
        assert_eq!(desc.args()[0].bits as u32 as i32, -7);
        assert_eq!(desc.args()[1].bits as u32, 0.5f32.to_bits());
        assert_eq!(desc.args()[2].bits, 0xdead_beef);

        let mut big = TlLaunchDesc::default();
        for _ in 0..MAX_TL_ARGS {
            big.push(TlArg::i32(0)).unwrap();
        }
        assert!(big.push(TlArg::i32(0)).is_err());
    }

    #[test]
    fn factory_registry_is_unique_and_named_tl() {
        assert!(CUDA_KERNEL_FACTORIES.iter().all(|n| n.ends_with("_tl")));
        assert!(has_factory("norm_tl"));
        assert!(!has_factory("norm"));
        let mut sorted = CUDA_KERNEL_FACTORIES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), CUDA_KERNEL_FACTORIES.len());
        assert!(CUDA_KERNEL_FACTORIES.len() >= 40);
    }

    #[test]
    fn missing_shim_reports_typed_backend_error() {
        if crate::device::cuda::ffi::cuda_available() {
            return;
        }
        let mut desc = TlLaunchDesc::default();
        let err = launch("norm_tl", &mut desc).unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
        assert!(backend_unavailable().contains("Cuda backend requires"));
    }
}

