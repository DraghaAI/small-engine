//! Ported from C++/Python: `vendor/DeepGEMM` @
//! `1fc9c66975ee322d628b3288534ca0e9ce12a64d`
//! (`csrc/apis/*.hpp`, `csrc/python_api.cpp`, `deep_gemm/__init__.py`).
//!
//! NVIDIA/CUDA-only typed ABI layer for DeepGEMM: FP8/FP4 and BF16 GEMMs,
//! grouped GEMMs, einsum, MQA logits + scheduling metadata, MegaMoE / MegaMHC /
//! MegaGate, `transform_sf_into_required_layout`, TF32 HC prenorm GEMM and the
//! locality-domain helpers. Descriptors are `#[repr(C)]` mirrors of
//! `csrc/cuda_shims/deep_gemm_shim.hpp` and are dispatched dynamically.

use std::os::raw::c_int;

use crate::device::cuda::ffi::{cached_library, CudaStreamT, DynLib};

/// `deep_gemm.get_num_sms()` fallback when no device is probed.
pub const DEFAULT_NUM_SMS: usize = 132;
/// `deep_gemm.get_fp8_casting_granularity()`.
pub const FP8_CASTING_GRANULARITY: usize = 32;
/// `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()`.
pub const THEORETICAL_MK_ALIGNMENT: usize = 128;
/// FP8 `amax` margin used by `transform_sf_into_required_layout` callers.
pub const FP8_AMAX_MARGIN: f32 = 1e-4;
/// `FLOAT8E4M3_MAX`.
pub const FLOAT8_E4M3_MAX: f32 = 448.0;
/// `FLOAT4_E2M1_MAX`.
pub const FLOAT4_E2M1_MAX: f32 = 6.0;

/// `DgStatus` from the shim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DgStatus {
    Ok,
    InvalidArg,
    NotInitialized,
    UnsupportedArch,
    Cuda,
    Cublaslt,
    Jit,
    NotAvailable,
    Internal,
}

impl DgStatus {
    pub fn from_abi(code: i32) -> Self {
        match code {
            0 => DgStatus::Ok,
            1 => DgStatus::InvalidArg,
            2 => DgStatus::NotInitialized,
            3 => DgStatus::UnsupportedArch,
            4 => DgStatus::Cuda,
            5 => DgStatus::Cublaslt,
            6 => DgStatus::Jit,
            7 => DgStatus::NotAvailable,
            _ => DgStatus::Internal,
        }
    }

    pub fn is_ok(self) -> bool {
        matches!(self, DgStatus::Ok)
    }
}

/// `DgDtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DgDtype {
    Bf16,
    Fp32,
    Fp8E4M3,
    PackedFp4,
    Int32,
    Int64,
    Uint8,
    Bool,
    Ue4M3,
    Fp16,
}

impl DgDtype {
    pub const fn as_abi(self) -> i32 {
        match self {
            DgDtype::Bf16 => 0,
            DgDtype::Fp32 => 1,
            DgDtype::Fp8E4M3 => 2,
            DgDtype::PackedFp4 => 3,
            DgDtype::Int32 => 4,
            DgDtype::Int64 => 5,
            DgDtype::Uint8 => 6,
            DgDtype::Bool => 7,
            DgDtype::Ue4M3 => 8,
            DgDtype::Fp16 => 9,
        }
    }

    /// Element (or packed-element) byte size.
    pub const fn itemsize(self) -> usize {
        match self {
            DgDtype::Bf16 | DgDtype::Fp16 => 2,
            DgDtype::Fp32 | DgDtype::Int32 => 4,
            DgDtype::Int64 => 8,
            DgDtype::Fp8E4M3
            | DgDtype::PackedFp4
            | DgDtype::Uint8
            | DgDtype::Bool
            | DgDtype::Ue4M3 => 1,
        }
    }
}

/// `DgMajorType` (`cute::UMMA::Major`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MajorType {
    K,
    Mn,
}

impl MajorType {
    pub const fn as_abi(self) -> i32 {
        match self {
            MajorType::K => 0,
            MajorType::Mn => 1,
        }
    }
}

/// `DgGemmType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmType {
    Normal,
    MGroupedContiguous,
    MGroupedMasked,
    KGroupedContiguous,
    Batched,
    MGroupedContiguousWithPsumLayout,
    KGroupedContiguousWithPsumLayout,
}

impl GemmType {
    pub const fn as_abi(self) -> i32 {
        match self {
            GemmType::Normal => 0,
            GemmType::MGroupedContiguous => 1,
            GemmType::MGroupedMasked => 2,
            GemmType::KGroupedContiguous => 3,
            GemmType::Batched => 4,
            GemmType::MGroupedContiguousWithPsumLayout => 5,
            GemmType::KGroupedContiguousWithPsumLayout => 6,
        }
    }
}

/// `DgKernelType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelType {
    OneDOneD,
    OneDTwoD,
    NoSf,
}

impl KernelType {
    pub const fn as_abi(self) -> i32 {
        match self {
            KernelType::OneDOneD => 0,
            KernelType::OneDTwoD => 1,
            KernelType::NoSf => 2,
        }
    }
}

/// `DgMmaKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MmaKind {
    Bf16,
    MxFp8Fp4,
    MxF4,
}

impl MmaKind {
    pub const fn as_abi(self) -> i32 {
        match self {
            MmaKind::Bf16 => 0,
            MmaKind::MxFp8Fp4 => 1,
            MmaKind::MxF4 => 2,
        }
    }
}

/// `DgEinsumExpr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumExpr {
    BmkBnkMn,
    BhrHdrBhd,
    BhdHdrBhr,
    BhdBhrHdr,
}

impl EinsumExpr {
    pub const fn as_abi(self) -> i32 {
        match self {
            EinsumExpr::BmkBnkMn => 0,
            EinsumExpr::BhrHdrBhd => 1,
            EinsumExpr::BhdHdrBhr => 2,
            EinsumExpr::BhdBhrHdr => 3,
        }
    }
}

/// `DgGemmRecipe` = `(gran_m, gran_n, gran_k_a, gran_k_b)` from
/// `deep_gemm`'s `recipe=` kwarg.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GemmRecipe {
    pub gran_m: i32,
    pub gran_n: i32,
    pub gran_k_a: i32,
    pub gran_k_b: i32,
    pub disable_ue8m0_cast: u8,
    pub _pad: [u8; 3],
}

impl GemmRecipe {
    /// `recipe=(1, 1, g)` used by DraghaEngine `linear.apply_weight_fp8`.
    pub const fn per_channel(g: usize) -> Self {
        Self {
            gran_m: 1,
            gran_n: 1,
            gran_k_a: g as i32,
            gran_k_b: g as i32,
            disable_ue8m0_cast: 0,
            _pad: [0; 3],
        }
    }

    /// `recipe=(1, g, g)` as used by `ReplicatedLinear` weight `sf` transforms.
    pub const fn weight(g: usize) -> Self {
        Self {
            gran_m: 1,
            gran_n: g as i32,
            gran_k_a: g as i32,
            gran_k_b: g as i32,
            disable_ue8m0_cast: 0,
            _pad: [0; 3],
        }
    }

    /// `recipe=(1, 1, 1)` (no per-block scaling).
    pub const fn identity() -> Self {
        Self::per_channel(1)
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("gran_m", self.gran_m),
            ("gran_n", self.gran_n),
            ("gran_k_a", self.gran_k_a),
            ("gran_k_b", self.gran_k_b),
        ] {
            if v <= 0 {
                return Err(format!("GemmRecipe::{name} must be positive, got {v}"));
            }
        }
        Ok(())
    }
}

/// `DgEpilogueParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EpilogueParams {
    pub kind: i32,
    pub _pad0: i32,
    pub alpha: f32,
    pub clamp_value: f32,
    pub sfd_ptr: u64,
    pub sfd_stride: u32,
    pub shape_m: u32,
    pub shape_n: u32,
    pub _pad1: u32,
    pub clamped_count_ptr: u64,
}

/// `DgGemmDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GemmDesc {
    pub gemm_type: i32,
    pub kernel_type: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub num_groups: i32,
    pub a_dtype: i32,
    pub b_dtype: i32,
    pub cd_dtype: i32,
    pub major_a: i32,
    pub major_b: i32,
    pub num_sms: i32,
    pub tc_util: i32,
    pub with_accumulation: u8,
    pub ensure_zero_padding: u8,
    pub compiled_dims_mode: u8,
    pub _pad0: u8,
    pub expected_m: i32,
    pub expected_n: i32,
    pub expected_k: i32,
    pub expected_num_groups: i32,
    pub a_stride0: i64,
    pub a_stride1: i64,
    pub b_stride0: i64,
    pub b_stride1: i64,
    pub d_stride0: i64,
    pub c_stride0: i64,
    pub sfa_stride0: i64,
    pub sfa_stride1: i64,
    pub sfb_stride0: i64,
    pub sfb_stride1: i64,
    pub a_ptr: u64,
    pub sfa_ptr: u64,
    pub b_ptr: u64,
    pub sfb_ptr: u64,
    pub d_ptr: u64,
    pub c_ptr: u64,
    pub recipe: GemmRecipe,
    pub _pad1: i32,
    pub epilogue: EpilogueParams,
}

/// `DgGroupedGemmDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupedGemmDesc {
    pub base: GemmDesc,
    pub layout_ptr: u64,
    pub ks_cpu_ptr: u64,
    pub ks_cpu_len: i32,
    pub expected_m_for_psum_layout: i32,
    pub a_batch_stride: i64,
    pub b_batch_stride: i64,
    pub d_batch_stride: i64,
    pub sfa_batch_stride: i64,
    pub sfb_batch_stride: i64,
    pub use_psum_layout: u8,
    pub _pad: [u8; 7],
}

/// `DgMqaLogitsMetaDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MqaLogitsMetaDesc {
    pub cu_seq_len_k_start_ptr: u64,
    pub cu_seq_len_k_end_ptr: u64,
    pub context_lens_ptr: u64,
    pub block_table_ptr: u64,
    pub indices_ptr: u64,
    pub sparse_kv_block_indices_ptr: u64,
    pub out_metadata_ptr: u64,
    pub out_metadata_bytes: i64,
    pub block_table_stride: i64,
    pub num_q_tokens: i32,
    pub batch_size: i32,
    pub next_n: i32,
    pub num_kv_tokens: i32,
    pub num_heads: i32,
    pub block_kv: i32,
    pub page_kv: i32,
    pub sparse_block_kv: i32,
    pub num_max_sparse_blocks: i32,
    pub qk_dtype: i32,
    pub num_sms: i32,
    pub use_unaligned_ks: u8,
    pub _pad: [u8; 3],
}

/// `DgMqaLogitsDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MqaLogitsDesc {
    pub q_ptr: u64,
    pub q_sf_ptr: u64,
    pub kv_ptr: u64,
    pub kv_sf_ptr: u64,
    pub weights_ptr: u64,
    pub cu_seq_len_k_start_ptr: u64,
    pub cu_seq_len_k_end_ptr: u64,
    pub context_lens_ptr: u64,
    pub block_table_ptr: u64,
    pub indices_ptr: u64,
    pub schedule_meta_ptr: u64,
    pub out_logits_ptr: u64,
    pub q_stride0: i64,
    pub q_stride1: i64,
    pub q_sf_stride0: i64,
    pub kv_stride0: i64,
    pub weights_stride0: i64,
    pub block_table_stride: i64,
    pub out_logits_stride0: i64,
    pub batch_size: i32,
    pub next_n: i32,
    pub num_q_tokens: i32,
    pub num_kv_tokens: i32,
    pub block_kv: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub max_seqlen_k: i32,
    pub num_max_sparse_blocks: i32,
    pub sparse_block_kv: i32,
    pub qk_dtype: i32,
    pub out_dtype: i32,
    pub is_paged: u8,
    pub is_sparse: u8,
    pub use_unaligned_ks: u8,
    pub has_schedule_meta: u8,
    pub _pad0: i32,
}

/// `DgEinsumDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EinsumDesc {
    pub expr: i32,
    pub a_dtype: i32,
    pub b_dtype: i32,
    pub cd_dtype: i32,
    pub dim0: i32,
    pub dim1: i32,
    pub dim2: i32,
    pub dim3: i32,
    pub a_ptr: u64,
    pub a_sf_ptr: u64,
    pub b_ptr: u64,
    pub b_sf_ptr: u64,
    pub d_ptr: u64,
    pub c_ptr: u64,
    pub a_stride0: i64,
    pub a_stride1: i64,
    pub b_stride0: i64,
    pub b_stride1: i64,
    pub d_stride0: i64,
    pub d_stride1: i64,
    pub c_stride0: i64,
    pub c_stride1: i64,
    pub recipe: GemmRecipe,
    pub _pad0: i32,
    pub epilogue: EpilogueParams,
}

/// `DgMegaMoeDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MegaMoeDesc {
    pub y_ptr: u64,
    pub l1_weights_ptr: u64,
    pub l1_weights_sf_ptr: u64,
    pub l2_weights_ptr: u64,
    pub l2_weights_sf_ptr: u64,
    pub shared_l1_weights_ptr: u64,
    pub shared_l1_weights_sf_ptr: u64,
    pub shared_l2_weights_ptr: u64,
    pub shared_l2_weights_sf_ptr: u64,
    pub cumulative_local_expert_recv_stats_ptr: u64,
    pub sym_buffer_ptr: u64,
    pub sym_buffer_ptrs_ptr: u64,
    pub sym_buffer_bytes: u64,
    pub l1_sf_stride: i64,
    pub l2_sf_stride: i64,
    pub shared_l1_sf_stride: i64,
    pub shared_l2_sf_stride: i64,
    pub num_ranks: i32,
    pub rank_idx: i32,
    pub num_max_tokens_per_rank: i32,
    pub num_experts: i32,
    pub num_topk: i32,
    pub num_tokens: i32,
    pub hidden: i32,
    pub intermediate_hidden: i32,
    pub num_shared_experts: i32,
    pub weight_dtype: i32,
    pub l1_localized: u8,
    pub l2_localized: u8,
    pub fast_math: u8,
    pub has_shared_experts: u8,
    pub activation_clamp: f32,
    pub recipe: GemmRecipe,
    pub _pad0: i32,
}

/// `DgMegaMhcDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MegaMhcDesc {
    pub x_ptr: u64,
    pub residual_ptr: u64,
    pub shifted_prev_mix_ptr: u64,
    pub post_mix_ptr: u64,
    pub comb_res_mix_ptr: u64,
    pub fn_ptr: u64,
    pub mix_scales_ptr: u64,
    pub mix_bases_ptr: u64,
    pub rmsnorm_weight_ptr: u64,
    pub new_residual_ptr: u64,
    pub new_prev_mix_ptr: u64,
    pub new_post_mix_ptr: u64,
    pub new_comb_res_mix_ptr: u64,
    pub y_bf16_ptr: u64,
    pub y_fp8_ptr: u64,
    pub y_gemm_sf_ptr: u64,
    pub y_routed_sf_ptr: u64,
    pub y_shared_sf_ptr: u64,
    pub y_gemm_sf_stride_word: i64,
    pub y_shared_sf_stride_word: i64,
    pub y_shared_sf_storage_bytes: u64,
    pub num_tokens: i32,
    pub hidden: i32,
    pub hc_mult: i32,
    pub num_sinkhorn_iters: i32,
    pub shared_sf_block_m: i32,
    pub hc_norm_eps: f32,
    pub hc_pre_eps: f32,
    pub hc_post_scale: f32,
    pub sinkhorn_eps: f32,
    pub rmsnorm_eps: f32,
    pub rmsnorm_scale: f32,
    pub _pad0: i32,
}

/// `DgTf32HcPrenormDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Tf32HcPrenormDesc {
    pub a_ptr: u64,
    pub b_ptr: u64,
    pub d_ptr: u64,
    pub sqr_sum_ptr: u64,
    pub a_stride0: i64,
    pub b_stride0: i64,
    pub d_stride_split: i64,
    pub d_stride_m: i64,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub num_splits: i32,
}

/// `DgMegaGateDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MegaGateDesc {
    pub x_ptr: u64,
    pub weight_ptr: u64,
    pub mask_ptr: u64,
    pub bias_ptr: u64,
    pub image_bias_ptr: u64,
    pub image_token_mask_ptr: u64,
    pub fix_routing_mask_ptr: u64,
    pub to_physical_map_ptr: u64,
    pub logical_count_ptr: u64,
    pub unmapped_topk_idx_ptr: u64,
    pub force_random_ptr: u64,
    pub topk_idx_ptr: u64,
    pub topk_weights_ptr: u64,
    pub unmapped_topk_idx_stride: i64,
    pub num_tokens: i32,
    pub hidden: i32,
    pub num_routed_experts: i32,
    pub num_topk: i32,
    pub num_shared_experts: i32,
    pub num_duplicate_experts: i32,
    pub ep_rank: i32,
    pub scoring_func: i32,
    pub routed_scaling_factor: f32,
    pub use_shared_as_routed: u8,
    pub _pad: [u8; 3],
}

/// `DgTransformSfDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TransformSfDesc {
    pub sf_ptr: u64,
    pub out_ptr: u64,
    pub psum_layout_ptr: u64,
    pub sf_stride0: i64,
    pub sf_stride1: i64,
    pub sf_stride2: i64,
    pub out_stride0: i64,
    pub out_stride1: i64,
    pub out_stride2: i64,
    pub mn: i32,
    pub k: i32,
    pub num_groups: i32,
    pub sf_dtype: i32,
    pub gran_mn: i32,
    pub gran_k: i32,
    pub is_sfa: u8,
    pub use_3_tuple: u8,
    pub disable_ue8m0_cast: u8,
    pub _pad0: u8,
    pub _pad1: i32,
}

/// `DgTransformMegaMoeWeightsDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TransformMegaMoeWeightsDesc {
    pub l1_weights_ptr: u64,
    pub l1_weights_sf_ptr: u64,
    pub l2_weights_ptr: u64,
    pub l2_weights_sf_ptr: u64,
    pub out_l1_weights_ptr: u64,
    pub out_l1_weights_sf_ptr: u64,
    pub out_l2_weights_ptr: u64,
    pub out_l2_weights_sf_ptr: u64,
    pub num_groups: i32,
    pub hidden: i32,
    pub intermediate_hidden: i32,
    pub weight_dtype: i32,
    pub packed_sf_k_l1: i32,
    pub packed_sf_k_l2: i32,
    pub is_2d: u8,
    pub has_sf: u8,
    pub _pad: [u8; 6],
}

/// `DgSymBufferLayout`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SymBufferLayout {
    pub total_bytes: u64,
    pub x_offset: u64,
    pub x_sf_offset: u64,
    pub topk_idx_offset: u64,
    pub topk_weights_offset: u64,
    pub shared_l1_acts_offset: u64,
    pub shared_l1_acts_sf_offset: u64,
    pub shared_l2_acts_offset: u64,
    pub shared_l2_acts_sf_offset: u64,
    pub l1_acts_offset: u64,
    pub l1_acts_sf_offset: u64,
    pub l2_acts_offset: u64,
    pub l2_acts_sf_offset: u64,
    pub aligned_num_max_tokens_per_rank: i32,
    pub num_ring_tokens: i32,
    pub num_sf_ring_tokens: i32,
    pub num_max_shared_sf_tokens: i32,
    pub with_sf: u8,
    pub _pad: [u8; 7],
}

/// `DgLocalityDomainConfig`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalityDomainConfig {
    pub num_domains: i32,
    pub sm_count: i32,
    pub granularity_bytes: u64,
    pub is_available: u8,
    pub _pad: [u8; 7],
}

/// Ported `_SymBufferSpec` identity from `parallel_utils/userbuffer.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SymBufferSpec {
    /// Number of EP ranks in the symmetric buffer group (`num_ranks` in the C-ABI).
    pub num_ranks: usize,
    pub num_experts: usize,
    pub num_max_tokens_per_rank: usize,
    pub num_topk: usize,
    pub hidden: usize,
    pub intermediate_hidden: usize,
    pub num_shared_experts: usize,
    pub mma_kind: MmaKind,
}

impl SymBufferSpec {
    /// `get_symm_buffer_for_mega_moe(...)` layout query.
    pub fn layout(&self) -> Result<SymBufferLayout, String> {
        if self.num_ranks == 0 || self.num_ranks > i32::MAX as usize {
            return Err(format!(
                "SymBufferSpec.num_ranks must be in 1..={}, got {}",
                i32::MAX,
                self.num_ranks
            ));
        }
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            *mut SymBufferLayout,
        ) -> c_int = unsafe { lib.symbol("dg_shim_get_symm_buffer_layout_for_mega_moe")? };
        let mut out = SymBufferLayout::default();
        let code = unsafe {
            f(
                self.num_ranks as i32,
                self.num_experts as i32,
                self.num_max_tokens_per_rank as i32,
                self.num_topk as i32,
                self.hidden as i32,
                self.intermediate_hidden as i32,
                self.num_shared_experts as i32,
                self.mma_kind.as_abi(),
                &mut out,
            )
        };
        match DgStatus::from_abi(code) {
            DgStatus::Ok => Ok(out),
            other => Err(format!(
                "get_symm_buffer_layout_for_mega_moe failed: {other:?}"
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------

/// Load the DeepGEMM C-ABI shim (`libdragha_engine_deep_gemm`).
pub fn shim_library() -> Result<&'static DynLib, String> {
    cached_library(
        "dragha_engine_deep_gemm",
        &[
            "libdragha_engine_deep_gemm.so",
            "libdragha_engine_deep_gemm.dylib",
            "dragha_engine_deep_gemm.dll",
        ],
    )
}

/// Convert a shim status into `Result`, surfacing the shim's last error.
pub fn check_status(op: &str, code: i32) -> Result<(), String> {
    let st = DgStatus::from_abi(code);
    if st.is_ok() {
        return Ok(());
    }
    let detail = shim_library()
        .ok()
        .and_then(|lib| unsafe {
            lib.symbol::<unsafe extern "C" fn() -> *const std::os::raw::c_char>(
                "dg_shim_last_error",
            )
            .ok()
        })
        .map(|f| unsafe {
            let ptr = f();
            if ptr.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        })
        .unwrap_or_default();
    if detail.is_empty() {
        Err(format!("{op} failed: {st:?}"))
    } else {
        Err(format!("{op} failed: {st:?}: {detail}"))
    }
}

macro_rules! shim_out_i32 {
    ($name:literal) => {{
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*mut i32) -> i32 = unsafe { lib.symbol($name)? };
        let mut out: i32 = 0;
        check_status($name, unsafe { f(&mut out) })?;
        Ok::<i32, String>(out)
    }};
}

/// `dg_shim_init(library_root_path)`.
pub fn init(library_root_path: Option<&str>) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const std::os::raw::c_char) -> i32 =
        unsafe { lib.symbol("dg_shim_init")? };
    let path = library_root_path.map(|p| std::ffi::CString::new(p).unwrap_or_default());
    let ptr = path
        .as_ref()
        .map(|c| c.as_ptr())
        .unwrap_or(std::ptr::null());
    check_status("dg_shim_init", unsafe { f(ptr) })
}

pub fn shutdown() -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn() -> i32 = unsafe { lib.symbol("dg_shim_shutdown")? };
    check_status("dg_shim_shutdown", unsafe { f() })
}

pub fn set_num_sms(num_sms: usize) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.symbol("dg_shim_set_num_sms")? };
    check_status("dg_shim_set_num_sms", unsafe { f(num_sms as i32) })
}

pub fn get_num_sms() -> Result<usize, String> {
    let v: i32 = shim_out_i32!("dg_shim_get_num_sms")?;
    Ok(v.max(0) as usize)
}

pub fn set_tc_util(tc_util: usize) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.symbol("dg_shim_set_tc_util")? };
    check_status("dg_shim_set_tc_util", unsafe { f(tc_util as i32) })
}

pub fn get_tc_util() -> Result<usize, String> {
    let v: i32 = shim_out_i32!("dg_shim_get_tc_util")?;
    Ok(v.max(0) as usize)
}

pub fn set_pdl(enable: bool) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(u8) -> i32 = unsafe { lib.symbol("dg_shim_set_pdl")? };
    check_status("dg_shim_set_pdl", unsafe { f(enable as u8) })
}

pub fn get_pdl() -> Result<bool, String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*mut u8) -> i32 = unsafe { lib.symbol("dg_shim_get_pdl")? };
    let mut out: u8 = 0;
    check_status("dg_shim_get_pdl", unsafe { f(&mut out) })?;
    Ok(out != 0)
}

pub fn use_deterministic_algorithms(enabled: bool) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(u8) -> i32 =
        unsafe { lib.symbol("dg_shim_use_deterministic_algorithms")? };
    check_status("dg_shim_use_deterministic_algorithms", unsafe {
        f(enabled as u8)
    })
}

pub fn set_ignore_compile_dims(enabled: bool) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(u8) -> i32 =
        unsafe { lib.symbol("dg_shim_set_ignore_compile_dims")? };
    check_status("dg_shim_set_ignore_compile_dims", unsafe {
        f(enabled as u8)
    })
}

pub fn set_block_size_multiple_of(block_m: usize, block_n: usize) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(i32, i32) -> i32 =
        unsafe { lib.symbol("dg_shim_set_block_size_multiple_of")? };
    check_status("dg_shim_set_block_size_multiple_of", unsafe {
        f(block_m as i32, block_n as i32)
    })
}

pub fn get_mk_alignment_for_contiguous_layout() -> Result<usize, String> {
    let v: i32 = shim_out_i32!("dg_shim_get_mk_alignment_for_contiguous_layout")?;
    Ok(v.max(0) as usize)
}

pub fn set_mk_alignment_for_contiguous_layout(alignment: usize) -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(i32) -> i32 =
        unsafe { lib.symbol("dg_shim_set_mk_alignment_for_contiguous_layout")? };
    check_status("dg_shim_set_mk_alignment_for_contiguous_layout", unsafe {
        f(alignment as i32)
    })
}

/// `get_theoretical_mk_alignment_for_contiguous_layout(expected_m)`.
pub fn get_theoretical_mk_alignment_for_contiguous_layout(
    expected_m: usize,
) -> Result<usize, String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(i32, *mut i32) -> i32 =
        unsafe { lib.symbol("dg_shim_get_theoretical_mk_alignment_for_contiguous_layout")? };
    let mut out: i32 = 0;
    check_status(
        "dg_shim_get_theoretical_mk_alignment_for_contiguous_layout",
        unsafe { f(expected_m as i32, &mut out) },
    )?;
    Ok(out.max(0) as usize)
}

/// `get_block_m_for_mega_moe(...)`.
pub fn get_block_m_for_mega_moe(
    num_ranks: usize,
    num_experts: usize,
    num_max_tokens_per_rank: usize,
    num_tokens: usize,
    num_topk: usize,
    mma_kind: MmaKind,
) -> Result<usize, String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, *mut i32) -> i32 =
        unsafe { lib.symbol("dg_shim_get_block_m_for_mega_moe")? };
    let mut out: i32 = 0;
    check_status("dg_shim_get_block_m_for_mega_moe", unsafe {
        f(
            num_ranks as i32,
            num_experts as i32,
            num_max_tokens_per_rank as i32,
            num_tokens as i32,
            num_topk as i32,
            mma_kind.as_abi(),
            &mut out,
        )
    })?;
    Ok(out.max(0) as usize)
}

/// `get_tma_aligned_size(x, element_size)` (host-only math when the shim is
/// unavailable, so callers keep working on a CPU-only build host).
pub fn get_tma_aligned_size(x: usize, element_size: usize) -> usize {
    // Upstream: align(x, 16 / element_size) with element_size in {1,2,4}.
    let per = (16 / element_size.max(1)).max(1);
    x.div_ceil(per) * per
}

/// BF16 GEMM (`bf16_gemm_{nt,nn,tn,tt}` via `gemm_type`/`major_*`).
pub fn bf16_gemm(desc: &GemmDesc, _stream: CudaStreamT) -> Result<(), String> {
    validate_gemm(desc)?;
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const GemmDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_bf16_gemm")? };
    check_status("dg_shim_bf16_gemm", unsafe { f(desc, _stream) })
}

/// cuBLASLt GEMM (the `torch.addmm`-equivalent dense path).
pub fn cublaslt_gemm(desc: &GemmDesc, _stream: CudaStreamT) -> Result<(), String> {
    validate_gemm(desc)?;
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const GemmDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_cublaslt_gemm")? };
    check_status("dg_shim_cublaslt_gemm", unsafe { f(desc, _stream) })
}

/// Strict-FP32 cuBLASLt GEMM over row-major `A[m,k]` and `B[n,k]`.
/// Unlike the generic vendor entry point, TF32 cannot be selected.
pub fn fp32_gemm_nt(desc: &GemmDesc, stream: CudaStreamT) -> Result<(), String> {
    validate_gemm(desc)?;
    if desc.a_dtype != DgDtype::Fp32.as_abi()
        || desc.b_dtype != DgDtype::Fp32.as_abi()
        || desc.cd_dtype != DgDtype::Fp32.as_abi()
        || desc.major_a != MajorType::K.as_abi()
        || desc.major_b != MajorType::K.as_abi()
        || desc.gemm_type != GemmType::Normal.as_abi()
        || desc.num_groups != 1
        || desc.sfa_ptr != 0
        || desc.sfb_ptr != 0
    {
        return Err("strict-FP32 GEMM requires unscaled, one-group FP32 NT inputs".into());
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const GemmDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_fp32_gemm_nt")? };
    check_status("dg_shim_fp32_gemm_nt", unsafe { f(desc, stream) })
}

pub(crate) fn call_with_oom_retry<F>(mut op: F) -> Result<(), String>
where
    F: FnMut() -> Result<(), String>,
{
    match op() {
        Ok(()) => Ok(()),
        Err(err) if err.to_ascii_lowercase().contains("out of memory") => {
            crate::device::cuda::CudaBuffer::empty_global_cache();
            op()
        }
        Err(err) => Err(err),
    }
}

/// FP8/FP4 GEMM (`fp8_fp4_gemm_{nt,nn,tn,tt}`).
/// For MXFP8, specify both scale row strides for row-major UE8M0 bytes, or
/// leave all scale strides zero for cuBLASLt's pre-tiled layout.
pub fn fp8_fp4_gemm(desc: &GemmDesc, _stream: CudaStreamT) -> Result<(), String> {
    validate_gemm(desc)?;
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const GemmDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_fp8_fp4_gemm")? };
    call_with_oom_retry(|| check_status("dg_shim_fp8_fp4_gemm", unsafe { f(desc, _stream) }))
}

/// `m_grouped_{fp8_fp4,bf16}_gemm_nt_contiguous`.
pub fn m_grouped_gemm_contiguous(
    desc: &GroupedGemmDesc,
    fp8_fp4: bool,
    _stream: CudaStreamT,
) -> Result<(), String> {
    validate_gemm(&desc.base)?;
    if desc.base.num_groups <= 0 {
        return Err("grouped GEMM requires num_groups > 0".to_string());
    }
    let name = if fp8_fp4 {
        "dg_shim_m_grouped_fp8_fp4_gemm_contiguous"
    } else {
        "dg_shim_m_grouped_bf16_gemm_contiguous"
    };
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const GroupedGemmDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol(name)? };
    check_status(name, unsafe { f(desc, _stream) })
}

/// `m_grouped_*_gemm_nt_masked`.
pub fn m_grouped_gemm_masked(
    desc: &GroupedGemmDesc,
    fp8_fp4: bool,
    _stream: CudaStreamT,
) -> Result<(), String> {
    validate_gemm(&desc.base)?;
    if desc.base.num_groups <= 0 {
        return Err("masked grouped GEMM requires num_groups > 0".to_string());
    }
    let name = if fp8_fp4 {
        "dg_shim_m_grouped_fp8_fp4_gemm_masked"
    } else {
        "dg_shim_m_grouped_bf16_gemm_masked"
    };
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const GroupedGemmDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol(name)? };
    check_status(name, unsafe { f(desc, _stream) })
}

/// `k_grouped_gemm`.
pub fn k_grouped_gemm(desc: &GroupedGemmDesc, _stream: CudaStreamT) -> Result<(), String> {
    validate_gemm(&desc.base)?;
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const GroupedGemmDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_k_grouped_gemm")? };
    check_status("dg_shim_k_grouped_gemm", unsafe { f(desc, _stream) })
}

/// `einsum` / `fp8_einsum`.
pub fn einsum(desc: &EinsumDesc, fp8: bool, _stream: CudaStreamT) -> Result<(), String> {
    desc.recipe.validate()?;
    if desc.dim0 <= 0 || desc.dim1 <= 0 || desc.dim2 <= 0 {
        return Err("einsum dims must be positive".to_string());
    }
    let name = if fp8 {
        "dg_shim_fp8_einsum"
    } else {
        "dg_shim_einsum"
    };
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const EinsumDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol(name)? };
    check_status(name, unsafe { f(desc, _stream) })
}

/// MQA logits metadata (`get_{sparse_,paged_,paged_sparse_,}mqa_logits_metadata`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MqaLogitsKind {
    Dense,
    Sparse,
    Paged,
    PagedSparse,
}

impl MqaLogitsKind {
    /// `dg_shim_get_*mqa_logits_metadata` symbol.
    pub const fn metadata_symbol(self) -> &'static str {
        match self {
            MqaLogitsKind::Dense => "dg_shim_get_mqa_logits_metadata",
            MqaLogitsKind::Sparse => "dg_shim_get_sparse_mqa_logits_metadata",
            MqaLogitsKind::Paged => "dg_shim_get_paged_mqa_logits_metadata",
            MqaLogitsKind::PagedSparse => "dg_shim_get_paged_sparse_mqa_logits_metadata",
        }
    }

    /// `dg_shim_fp8_fp4_*mqa_logits` symbol.
    pub const fn logits_symbol(self) -> &'static str {
        match self {
            MqaLogitsKind::Dense => "dg_shim_fp8_fp4_mqa_logits",
            MqaLogitsKind::Sparse => "dg_shim_fp8_fp4_sparse_mqa_logits",
            MqaLogitsKind::Paged => "dg_shim_fp8_fp4_paged_mqa_logits",
            MqaLogitsKind::PagedSparse => "dg_shim_fp8_fp4_paged_sparse_mqa_logits",
        }
    }
}

pub fn get_mqa_logits_metadata(
    kind: MqaLogitsKind,
    desc: &MqaLogitsMetaDesc,
    _stream: CudaStreamT,
) -> Result<(), String> {
    if desc.num_q_tokens <= 0 || desc.batch_size <= 0 {
        return Err("MQA metadata requires num_q_tokens > 0 and batch_size > 0".to_string());
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const MqaLogitsMetaDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol(kind.metadata_symbol())? };
    check_status(kind.metadata_symbol(), unsafe { f(desc, _stream) })
}

pub fn fp8_fp4_mqa_logits(
    kind: MqaLogitsKind,
    desc: &MqaLogitsDesc,
    _stream: CudaStreamT,
) -> Result<(), String> {
    if desc.num_q_tokens <= 0 || desc.num_heads <= 0 || desc.head_dim <= 0 {
        return Err("MQA logits requires positive num_q_tokens/num_heads/head_dim".to_string());
    }
    if desc.is_sparse != 0 && desc.num_max_sparse_blocks <= 0 {
        return Err("sparse MQA logits requires num_max_sparse_blocks > 0".to_string());
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const MqaLogitsDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol(kind.logits_symbol())? };
    check_status(kind.logits_symbol(), unsafe { f(desc, _stream) })
}

/// `transform_sf_into_required_layout`.
pub fn transform_sf_into_required_layout(
    desc: &TransformSfDesc,
    _stream: CudaStreamT,
) -> Result<(), String> {
    if desc.gran_mn <= 0 || desc.gran_k <= 0 {
        return Err("transform_sf: gran_mn and gran_k must be positive".to_string());
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const TransformSfDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_transform_sf_into_required_layout")? };
    check_status("dg_shim_transform_sf_into_required_layout", unsafe {
        f(desc, _stream)
    })
}

/// `transform_weights_for_mega_moe`.
pub fn transform_weights_for_mega_moe(
    desc: &TransformMegaMoeWeightsDesc,
    _stream: CudaStreamT,
) -> Result<(), String> {
    if desc.num_groups <= 0 {
        return Err("transform_weights_for_mega_moe requires num_groups > 0".to_string());
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const TransformMegaMoeWeightsDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_transform_weights_for_mega_moe")? };
    check_status("dg_shim_transform_weights_for_mega_moe", unsafe {
        f(desc, _stream)
    })
}

/// `deep_gemm.mega_mhc`.
pub fn mega_mhc(desc: &MegaMhcDesc, _stream: CudaStreamT) -> Result<(), String> {
    if desc.num_tokens <= 0 || desc.hc_mult <= 0 {
        return Err("mega_mhc requires num_tokens > 0 and hc_mult > 0".to_string());
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const MegaMhcDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_mega_mhc")? };
    check_status("dg_shim_mega_mhc", unsafe { f(desc, _stream) })
}

/// `deep_gemm.tf32_hc_prenorm_gemm`.
pub fn tf32_hc_prenorm_gemm(desc: &Tf32HcPrenormDesc, _stream: CudaStreamT) -> Result<(), String> {
    if desc.n <= 0 || desc.k <= 0 || desc.num_splits <= 0 {
        return Err("tf32_hc_prenorm_gemm requires n>0, k>0 and num_splits>0".to_string());
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const Tf32HcPrenormDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_tf32_hc_prenorm_gemm")? };
    check_status("dg_shim_tf32_hc_prenorm_gemm", unsafe { f(desc, _stream) })
}

/// `deep_gemm.bf16_mega_gate`.
pub fn bf16_mega_gate(desc: &MegaGateDesc, _stream: CudaStreamT) -> Result<(), String> {
    if desc.num_tokens <= 0 || desc.num_topk <= 0 || desc.num_routed_experts <= 0 {
        return Err("bf16_mega_gate requires positive tokens/topk/routed experts".to_string());
    }
    if desc.num_topk > desc.num_routed_experts {
        return Err(format!(
            "num_topk ({}) exceeds num_routed_experts ({})",
            desc.num_topk, desc.num_routed_experts
        ));
    }
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const MegaGateDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol("dg_shim_bf16_mega_gate")? };
    check_status("dg_shim_bf16_mega_gate", unsafe { f(desc, _stream) })
}

/// `deep_gemm.{fp8_fp4,bf16}_mega_moe`.
pub fn mega_moe(desc: &MegaMoeDesc, use_fp8_act: bool, _stream: CudaStreamT) -> Result<(), String> {
    desc.recipe.validate()?;
    if desc.num_experts <= 0 || desc.num_topk <= 0 || desc.hidden <= 0 {
        return Err("mega_moe requires positive num_experts/num_topk/hidden".to_string());
    }
    if desc.num_ranks <= 0 || desc.rank_idx >= desc.num_ranks {
        return Err(format!(
            "invalid rank {} for num_ranks {}",
            desc.rank_idx, desc.num_ranks
        ));
    }
    let name = if use_fp8_act {
        "dg_shim_fp8_fp4_mega_moe"
    } else {
        "dg_shim_bf16_mega_moe"
    };
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*const MegaMoeDesc, CudaStreamT) -> i32 =
        unsafe { lib.symbol(name)? };
    call_with_oom_retry(|| check_status(name, unsafe { f(desc, _stream) }))
}

/// Single-rank input rows and routes for the reference MXFP8 x MXFP4 kernel.
pub struct PackedRoutedMoeInput<'a> {
    pub activations: &'a [u8],
    pub activation_scales: &'a [u8],
    pub expert_ids: &'a [i64],
    pub route_weights: &'a [f32],
    pub activation_clamp: f32,
}

/// Encode row-major activations as E4M3 with a raw UE8M0 scale per 32 values.
pub fn quantize_mxfp8_rows(rows: &[f32], width: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    if width == 0 || width % FP8_CASTING_GRANULARITY != 0 || rows.len() % width != 0 {
        return Err("invalid MXFP8 row geometry".into());
    }
    let mut activations = Vec::with_capacity(rows.len());
    let mut scales = Vec::with_capacity(rows.len() / FP8_CASTING_GRANULARITY);
    for block in rows.chunks_exact(FP8_CASTING_GRANULARITY) {
        if block.iter().any(|value| !value.is_finite()) {
            return Err("MXFP8 activations must be finite".into());
        }
        let amax = block
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        let scale = (f64::from(amax.max(FP8_AMAX_MARGIN)) / f64::from(FLOAT8_E4M3_MAX)) as f32;
        let scale_bits = scale.to_bits();
        let exponent = ((scale_bits >> 23) & 0xff) + u32::from(scale_bits & 0x7f_ffff != 0);
        let rounded_scale = f32::from_bits(exponent << 23);
        scales.push(exponent as u8);
        activations.extend(
            block
                .iter()
                .map(|value| crate::dtype::f32_to_fp8_e4m3(value / rounded_scale)),
        );
    }
    Ok((activations, scales))
}

/// Run the routed branch and return device-resident BF16 output.
///
/// # Safety
/// Both `(weights, scales)` pairs must hold live allocations on the current
/// device with truthful pointer and length fields, and must be ready to read
/// on the default stream. Use raw row-major UE8M0 scales and packed E2M1
/// weights with gate rows followed by up rows in each expert's first matrix.
pub unsafe fn packed_routed_moe(
    spec: &SymBufferSpec,
    gate_up: (
        &crate::device::cuda::CudaBuffer,
        &crate::device::cuda::CudaBuffer,
    ),
    down: (
        &crate::device::cuda::CudaBuffer,
        &crate::device::cuda::CudaBuffer,
    ),
    input: PackedRoutedMoeInput<'_>,
) -> Result<crate::device::cuda::CudaBuffer, String> {
    use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
    use crate::device::cuda::CudaBuffer;

    let hidden = spec.hidden;
    let intermediate = spec.intermediate_hidden;
    let experts = spec.num_experts;
    let topk = spec.num_topk;
    let capacity = spec.num_max_tokens_per_rank;
    if spec.num_ranks != 1 || spec.num_shared_experts != 0 || spec.mma_kind != MmaKind::MxFp8Fp4 {
        return Err(
            "packed MegaMoE requires one rank, MXFP8/FP4 and no fused shared experts".into(),
        );
    }
    if hidden == 0
        || hidden % 256 != 0
        || intermediate == 0
        || intermediate % 128 != 0
        || topk == 0
        || topk > experts
        || capacity == 0
        || [hidden, intermediate, experts, topk, capacity]
            .iter()
            .any(|&dim| dim > i32::MAX as usize / 2)
        || !input.activation_clamp.is_finite()
        || input.activation_clamp < 0.0
    {
        return Err("invalid packed MegaMoE geometry or activation clamp".into());
    }
    let tokens = input.activations.len() / hidden;
    if tokens == 0
        || tokens > capacity
        || input.activations.len() % hidden != 0
        || input.activation_scales.len() != input.activations.len() / 32
        || tokens.checked_mul(topk) != Some(input.expert_ids.len())
        || input.expert_ids.len() != input.route_weights.len()
        || input.expert_ids.len() > 65_535
        || input
            .expert_ids
            .iter()
            .any(|&id| id < -1 || id >= experts as i64)
        || input.route_weights.iter().any(|weight| !weight.is_finite())
    {
        return Err("invalid packed MegaMoE activations or routes".into());
    }
    let elements = experts
        .checked_mul(hidden)
        .and_then(|size| size.checked_mul(intermediate))
        .ok_or("packed MegaMoE weight size overflow")?;
    for (buffer, bytes) in [
        (gate_up.0, elements),
        (gate_up.1, elements / 16),
        (down.0, elements / 2),
        (down.1, elements / 32),
    ] {
        if buffer.ptr == 0 || buffer.byte_len != bytes {
            return Err(format!(
                "invalid packed MegaMoE weight buffer: expected {bytes} bytes, got {}",
                buffer.byte_len
            ));
        }
    }
    let layout = spec.layout()?;
    let buffer_bytes =
        usize::try_from(layout.total_bytes).map_err(|_| "MegaMoE buffer size overflow")?;
    let runtime = CudaRuntimeApi::load()?;
    let stream = std::ptr::null_mut();
    let symmetric = CudaBuffer::alloc_bytes(buffer_bytes)?;
    let output = CudaBuffer::alloc_bytes(
        input
            .activations
            .len()
            .checked_mul(2)
            .ok_or("MegaMoE output size overflow")?,
    )?;
    let ids = input
        .expert_ids
        .iter()
        .flat_map(|id| id.to_ne_bytes())
        .collect::<Vec<_>>();
    let weights = input
        .route_weights
        .iter()
        .flat_map(|weight| weight.to_ne_bytes())
        .collect::<Vec<_>>();
    let uploaded = [
        (layout.x_offset, input.activations),
        (layout.x_sf_offset, input.activation_scales),
        (layout.topk_idx_offset, ids.as_slice()),
        (layout.topk_weights_offset, weights.as_slice()),
    ]
    .into_iter()
    .try_for_each(|(offset, bytes)| {
        let end = usize::try_from(offset)
            .ok()
            .and_then(|start| start.checked_add(bytes.len()));
        if end.is_none_or(|end| end > buffer_bytes) {
            return Err("invalid MegaMoE staging offset".into());
        }
        let status = unsafe {
            (runtime.cuda_memcpy_async)(
                (symmetric.ptr + offset) as *mut _,
                bytes.as_ptr().cast(),
                bytes.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        runtime.check(status, "cudaMemcpyAsync(MegaMoE input)")
    });
    let desc = MegaMoeDesc {
        y_ptr: output.ptr,
        l1_weights_ptr: gate_up.0.ptr,
        l1_weights_sf_ptr: gate_up.1.ptr,
        l2_weights_ptr: down.0.ptr,
        l2_weights_sf_ptr: down.1.ptr,
        sym_buffer_ptr: symmetric.ptr,
        sym_buffer_bytes: layout.total_bytes,
        num_ranks: 1,
        num_max_tokens_per_rank: capacity as i32,
        num_experts: experts as i32,
        num_topk: topk as i32,
        num_tokens: tokens as i32,
        hidden: hidden as i32,
        intermediate_hidden: intermediate as i32,
        activation_clamp: input.activation_clamp,
        recipe: GemmRecipe {
            gran_m: 1,
            gran_n: 1,
            gran_k_a: 32,
            gran_k_b: 32,
            ..Default::default()
        },
        ..Default::default()
    };
    let launched = uploaded.and_then(|()| mega_moe(&desc, true, stream));
    let synced = runtime.check(
        unsafe { (runtime.cuda_stream_synchronize)(stream) },
        "synchronize packed MegaMoE",
    );
    launched.and(synced)?;
    Ok(output)
}

/// `deep_gemm.locality_domain.get_num_locality_domains()`.
pub fn locality_domain_num_domains() -> Result<usize, String> {
    let v: i32 = shim_out_i32!("dg_shim_locality_domain_get_num_domains")?;
    Ok(v.max(0) as usize)
}

/// `deep_gemm.locality_domain.get_config()`.
pub fn locality_domain_config() -> Result<LocalityDomainConfig, String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*mut LocalityDomainConfig) -> i32 =
        unsafe { lib.symbol("dg_shim_locality_domain_get_config")? };
    let mut cfg = LocalityDomainConfig::default();
    check_status("dg_shim_locality_domain_get_config", unsafe { f(&mut cfg) })?;
    Ok(cfg)
}

/// `deep_gemm.locality_domain.is_localization_available()`.
pub fn locality_domain_is_available() -> Result<bool, String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn(*mut u8) -> i32 =
        unsafe { lib.symbol("dg_shim_locality_domain_is_available")? };
    let mut out: u8 = 0;
    check_status("dg_shim_locality_domain_is_available", unsafe {
        f(&mut out)
    })?;
    Ok(out != 0)
}

/// `deep_gemm.locality_domain.destroy_localizer()`.
pub fn locality_domain_destroy_localizer() -> Result<(), String> {
    let lib = shim_library()?;
    let f: unsafe extern "C" fn() -> i32 =
        unsafe { lib.symbol("dg_shim_locality_domain_destroy_localizer")? };
    check_status("dg_shim_locality_domain_destroy_localizer", unsafe { f() })
}

fn validate_gemm(desc: &GemmDesc) -> Result<(), String> {
    desc.recipe.validate()?;
    if desc.m < 0 || desc.n <= 0 || desc.k <= 0 {
        return Err(format!(
            "invalid GEMM shape m={} n={} k={}",
            desc.m, desc.n, desc.k
        ));
    }
    Ok(())
}

/// Contiguous packed MXFP4/UE8M0 weights of occupied expert slots.
#[derive(Clone, Copy, Debug)]
pub struct MegaMoeSlotWeights {
    pub gate_up: u64,
    pub gate_up_scales: u64,
    pub down: u64,
    pub down_scales: u64,
}

impl MegaMoeSlotWeights {
    pub fn from_contiguous(
        pool: &crate::device::cuda::ExpertSlotPool,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self, String> {
        pool.contiguous_slot_weights(hidden, intermediate)
    }
}

/// Pinned submission records retained by the caller until its compute stream
/// completes. Each owns independent storage so an asynchronous submission
/// cannot free or reuse a host allocation while a copy engine still reads it.
pub struct MegaMoeSlotSubmission {
    pub symmetric: crate::device::cuda::CudaBuffer,
    pub output: crate::device::cuda::CudaBuffer,
    activations: crate::device::cuda::PinnedHostBuffer,
    activation_scales: crate::device::cuda::PinnedHostBuffer,
    expert_ids: crate::device::cuda::PinnedHostBuffer,
    route_weights: crate::device::cuda::PinnedHostBuffer,
    spec: SymBufferSpec,
    layout: SymBufferLayout,
}

impl MegaMoeSlotSubmission {
    pub fn new(
        spec: SymBufferSpec,
        num_tokens: usize,
        occupied_slots: usize,
    ) -> Result<Self, String> {
        if spec.num_experts != occupied_slots {
            return Err("MegaMoE spec must describe occupied slots, not physical experts".into());
        }
        validate_subset_spec(&spec)?;
        if num_tokens == 0 || num_tokens > spec.num_max_tokens_per_rank {
            return Err("subset MegaMoE num_tokens is outside its declared capacity".into());
        }
        let layout = spec.layout()?;
        let arena_bytes =
            usize::try_from(layout.total_bytes).map_err(|_| "MegaMoE arena overflow")?;
        Ok(Self {
            symmetric: crate::device::cuda::CudaBuffer::alloc_bytes(arena_bytes)?,
            output: crate::device::cuda::CudaBuffer::alloc_bytes(num_tokens * spec.hidden * 2)?,
            activations: crate::device::cuda::PinnedHostBuffer::new_zeroed(
                num_tokens * spec.hidden,
            )?,
            activation_scales: crate::device::cuda::PinnedHostBuffer::new_zeroed(
                num_tokens * spec.hidden / 32,
            )?,
            expert_ids: crate::device::cuda::PinnedHostBuffer::new_zeroed(
                num_tokens * spec.num_topk * 8,
            )?,
            route_weights: crate::device::cuda::PinnedHostBuffer::new_zeroed(
                num_tokens * spec.num_topk * 4,
            )?,
            spec,
            layout,
        })
    }

    pub fn write_inputs(
        &mut self,
        activations: &[u8],
        activation_scales: &[u8],
        expert_ids: &[i64],
        route_weights: &[f32],
    ) -> Result<(), String> {
        let pairs = expert_ids.len() * 8;
        if self.activations.as_slice().len() != activations.len()
            || self.activation_scales.as_slice().len() != activation_scales.len()
            || self.expert_ids.as_slice().len() != pairs
            || self.route_weights.as_slice().len() != route_weights.len() * 4
            || expert_ids
                .iter()
                .any(|id| *id < -1 || *id >= self.spec.num_experts as i64)
            || route_weights.iter().any(|weight| !weight.is_finite())
        {
            return Err(
                "invalid subset MegaMoE activations, routes or pinned input geometry".into(),
            );
        }
        self.activations.as_mut_slice().copy_from_slice(activations);
        self.activation_scales
            .as_mut_slice()
            .copy_from_slice(activation_scales);
        for (index, id) in expert_ids.iter().enumerate() {
            self.expert_ids.as_mut_slice()[index * 8..index * 8 + 8]
                .copy_from_slice(&id.to_ne_bytes());
        }
        for (index, weight) in route_weights.iter().enumerate() {
            self.route_weights.as_mut_slice()[index * 4..index * 4 + 4]
                .copy_from_slice(&weight.to_ne_bytes());
        }
        Ok(())
    }

    /// Download the BF16 `[num_tokens, hidden]` output buffer to host `f32`.
    pub fn read_output_bf16_as_f32(&self) -> Result<Vec<f32>, String> {
        let bytes = self.output.to_host_bytes()?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            out.push(f32::from_bits(u32::from(bits) << 16));
        }
        Ok(out)
    }

    pub fn tokens(&self) -> usize {
        self.activations.len() / self.spec.hidden
    }

    /// No sync, no allocation: all destination arena/output and source pinned
    /// storage already belong to this submission. The caller adds all necessary
    /// events before, between and after submissions on separate streams.
    pub fn enqueue(
        &self,
        weights: MegaMoeSlotWeights,
        activation_clamp: f32,
        stream: crate::device::cuda::ffi::CudaStreamT,
    ) -> Result<(), String> {
        if !activation_clamp.is_finite() || activation_clamp < 0.0 {
            return Err("invalid subset MegaMoE activation clamp".into());
        }
        if [
            weights.gate_up,
            weights.gate_up_scales,
            weights.down,
            weights.down_scales,
        ]
        .contains(&0)
            && self.spec.num_experts > 0
        {
            return Err("null occupied slot weight arrays".into());
        }
        let runtime = crate::device::cuda::ffi::CudaRuntimeApi::load()?;
        let copies = [
            (self.layout.x_offset, self.activations.as_slice()),
            (self.layout.x_sf_offset, self.activation_scales.as_slice()),
            (self.layout.topk_idx_offset, self.expert_ids.as_slice()),
            (
                self.layout.topk_weights_offset,
                self.route_weights.as_slice(),
            ),
        ];
        for (offset, bytes) in copies {
            let end = usize::try_from(offset)
                .ok()
                .and_then(|start| start.checked_add(bytes.len()))
                .filter(|end| *end <= self.symmetric.byte_len)
                .ok_or("MegaMoE input extent overflow")?;
            let _ = end;
            runtime.check(
                unsafe {
                    (runtime.cuda_memcpy_async)(
                        (self.symmetric.ptr + offset) as *mut _,
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        crate::device::cuda::ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                },
                "MegaMoE subset H2D",
            )?;
        }
        let desc = MegaMoeDesc {
            y_ptr: self.output.ptr,
            l1_weights_ptr: weights.gate_up,
            l1_weights_sf_ptr: weights.gate_up_scales,
            l2_weights_ptr: weights.down,
            l2_weights_sf_ptr: weights.down_scales,
            sym_buffer_ptr: self.symmetric.ptr,
            sym_buffer_bytes: self.layout.total_bytes,
            l1_sf_stride: (self.spec.hidden / 32) as i64,
            l2_sf_stride: (self.spec.intermediate_hidden / 32) as i64,
            num_ranks: 1,
            num_max_tokens_per_rank: self.spec.num_max_tokens_per_rank as i32,
            num_experts: self.spec.num_experts as i32,
            num_topk: self.spec.num_topk as i32,
            num_tokens: self.activations.len() as i32 / self.spec.hidden as i32,
            hidden: self.spec.hidden as i32,
            intermediate_hidden: self.spec.intermediate_hidden as i32,
            activation_clamp,
            recipe: GemmRecipe {
                gran_m: 1,
                gran_n: 1,
                gran_k_a: 32,
                gran_k_b: 32,
                ..Default::default()
            },
            ..Default::default()
        };
        mega_moe(&desc, true, stream)
    }
}

fn validate_subset_spec(spec: &SymBufferSpec) -> Result<(), String> {
    if spec.num_ranks != 1 || spec.num_shared_experts != 0 || spec.mma_kind != MmaKind::MxFp8Fp4 {
        return Err(
            "subset MegaMoE requires one rank, packed MXFP4 scales, and no shared experts".into(),
        );
    }
    if spec.hidden == 0
        || spec.hidden % 256 != 0
        || spec.intermediate_hidden == 0
        || spec.intermediate_hidden % 128 != 0
        || spec.num_topk == 0
        || spec.num_experts == 0
        || spec.num_experts > i32::MAX as usize / 2
        || spec.num_max_tokens_per_rank == 0
        || spec.num_max_tokens_per_rank > i32::MAX as usize / 2
        || spec.hidden > i32::MAX as usize / 2
        || spec.intermediate_hidden > i32::MAX as usize / 2
        || spec.num_topk > i32::MAX as usize / 2
    {
        return Err("invalid subset MegaMoE dimensions".into());
    }
    Ok(())
}

/// Typed stand-in for `deep_gemm.mega.MegaMoeFunc` selection.
pub fn mega_moe_func_symbol(use_fp8_act: bool) -> &'static str {
    if use_fp8_act {
        "dg_shim_fp8_fp4_mega_moe"
    } else {
        "dg_shim_bf16_mega_moe"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_and_alignment_math() {
        assert!(GemmRecipe::weight(32).validate().is_ok());
        let bad = GemmRecipe {
            gran_m: 0,
            ..GemmRecipe::identity()
        };
        assert!(bad.validate().unwrap_err().contains("gran_m"));
        assert_eq!(get_tma_aligned_size(1, 4), 4);
        assert_eq!(get_tma_aligned_size(5, 2), 8);
        assert_eq!(get_tma_aligned_size(32, 1), 32);
        assert_eq!(THEORETICAL_MK_ALIGNMENT, 128);
        assert_eq!(FP8_CASTING_GRANULARITY, 32);
    }

    #[test]
    fn status_mapping_matches_shim_enum() {
        assert!(DgStatus::from_abi(0).is_ok());
        assert_eq!(DgStatus::from_abi(1), DgStatus::InvalidArg);
        assert_eq!(DgStatus::from_abi(3), DgStatus::UnsupportedArch);
        assert_eq!(DgStatus::from_abi(99), DgStatus::Internal);
    }

    #[test]
    fn mqa_logits_symbols_are_kind_specific() {
        assert_eq!(
            MqaLogitsKind::Dense.metadata_symbol(),
            "dg_shim_get_mqa_logits_metadata"
        );
        assert_eq!(
            MqaLogitsKind::PagedSparse.metadata_symbol(),
            "dg_shim_get_paged_sparse_mqa_logits_metadata"
        );
        assert_eq!(
            MqaLogitsKind::Sparse.logits_symbol(),
            "dg_shim_fp8_fp4_sparse_mqa_logits"
        );
        assert_eq!(mega_moe_func_symbol(true), "dg_shim_fp8_fp4_mega_moe");
    }

    #[test]
    fn gemm_validation_rejects_bad_shapes() {
        let mut d = GemmDesc {
            m: 4,
            n: 8,
            k: 16,
            recipe: GemmRecipe::identity(),
            ..Default::default()
        };
        assert!(validate_gemm(&d).is_ok());
        d.k = 0;
        assert!(validate_gemm(&d).unwrap_err().contains("k=0"));
    }

    #[test]
    fn missing_shim_reports_typed_backend_error() {
        if crate::device::cuda::ffi::cuda_available() {
            return;
        }
        let err = get_num_sms().unwrap_err();
        assert!(err.contains("Cuda backend requires"), "{err}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn mega_moe_two_regime_sm120_parity() {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};
        use crate::device::cuda::CudaBuffer;

        const E: usize = 16;
        const H: usize = 512;
        const I: usize = 256;
        const TK: usize = 4;
        const CLAMP: f32 = 6.0;
        const E2M1_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];

        fn decode_fp8_e4m3(b: u8) -> f32 {
            let sign = ((b & 0x80) as u32) << 24;
            let exp = ((b >> 3) & 0xF) as u32;
            let man = (b & 0x7) as u32;
            if exp == 0xF && man == 0x7 {
                return f32::NAN;
            }
            let mag = if exp == 0 {
                (man as f32) * 0.001953125
            } else {
                f32::from_bits(((exp + 120) << 23) | (man << 20))
            };
            f32::from_bits(mag.to_bits() | sign)
        }

        fn decode_ue8m0(s: u8) -> f32 {
            f32::from_bits((s as u32) << 23)
        }

        // Deterministic LCG PRNG for reproducible test weights/activations.
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        // Build packed E2M1 weights [E, 2*I, H/2] & [E, H, I/2] and UE8M0 scales.
        let l1_w_bytes: Vec<u8> = (0..(E * 2 * I * (H / 2)))
            .map(|_| {
                let lo = (next_u32() & 0xF) as u8;
                let hi = (next_u32() & 0xF) as u8;
                lo | (hi << 4)
            })
            .collect();
        let l1_sf_bytes: Vec<u8> = (0..(E * 2 * I * (H / 32)))
            .map(|_| 124 + (next_u32() % 5) as u8)
            .collect();
        let l2_w_bytes: Vec<u8> = (0..(E * H * (I / 2)))
            .map(|_| {
                let lo = (next_u32() & 0xF) as u8;
                let hi = (next_u32() & 0xF) as u8;
                lo | (hi << 4)
            })
            .collect();
        let l2_sf_bytes: Vec<u8> = (0..(E * H * (I / 32)))
            .map(|_| 124 + (next_u32() % 5) as u8)
            .collect();

        let d_l1_w = CudaBuffer::from_host_bytes(&l1_w_bytes).unwrap();
        let d_l1_sf = CudaBuffer::from_host_bytes(&l1_sf_bytes).unwrap();
        let d_l2_w = CudaBuffer::from_host_bytes(&l2_w_bytes).unwrap();
        let d_l2_sf = CudaBuffer::from_host_bytes(&l2_sf_bytes).unwrap();

        let mut expected_stats = vec![10i32; E];
        let stats_init_bytes: Vec<u8> = expected_stats
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let d_stats = CudaBuffer::from_host_bytes(&stats_init_bytes).unwrap();

        let cpu_reference = |x_fp8: &[u8],
                             x_sf: &[u8],
                             ids: &[i64],
                             rws: &[f32],
                             tokens: usize,
                             topk: usize|
         -> Vec<f32> {
            let kb_h = H / 32;
            let kb_i = I / 32;
            let mut out = vec![0.0f32; tokens * H];
            for t in 0..tokens {
                let mut x_f32 = vec![0.0f32; H];
                for k in 0..H {
                    x_f32[k] = decode_fp8_e4m3(x_fp8[t * H + k])
                        * decode_ue8m0(x_sf[t * kb_h + k / 32]);
                }
                for s in 0..topk {
                    let e = ids[t * topk + s];
                    let rw = rws[t * topk + s];
                    if e < 0 || e >= E as i64 || rw == 0.0 {
                        continue;
                    }
                    let eu = e as usize;
                    let mut mid = vec![0.0f32; I];
                    for col in 0..I {
                        let g_row = eu * 2 * I + col;
                        let u_row = g_row + I;
                        let mut g = 0.0f32;
                        let mut u = 0.0f32;
                        for kb in 0..kb_h {
                            let sg = decode_ue8m0(l1_sf_bytes[g_row * kb_h + kb]);
                            let su = decode_ue8m0(l1_sf_bytes[u_row * kb_h + kb]);
                            let mut dg = 0.0f32;
                            let mut du = 0.0f32;
                            for j in 0..16 {
                                let pg = l1_w_bytes[g_row * (H / 2) + kb * 16 + j];
                                let pu = l1_w_bytes[u_row * (H / 2) + kb * 16 + j];
                                let x0 = x_f32[kb * 32 + j * 2];
                                let x1 = x_f32[kb * 32 + j * 2 + 1];
                                dg += E2M1_LUT[(pg & 0xF) as usize] * x0
                                    + E2M1_LUT[(pg >> 4) as usize] * x1;
                                du += E2M1_LUT[(pu & 0xF) as usize] * x0
                                    + E2M1_LUT[(pu >> 4) as usize] * x1;
                            }
                            g += dg * sg;
                            u += du * su;
                        }
                        g = g.clamp(-CLAMP, CLAMP);
                        u = u.clamp(-CLAMP, CLAMP);
                        mid[col] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for col in 0..H {
                        let row = eu * H + col;
                        let mut part = 0.0f32;
                        for kb in 0..kb_i {
                            let s2 = decode_ue8m0(l2_sf_bytes[row * kb_i + kb]);
                            let mut d2 = 0.0f32;
                            for j in 0..16 {
                                let p2 = l2_w_bytes[row * (I / 2) + kb * 16 + j];
                                let m0 = mid[kb * 32 + j * 2];
                                let m1 = mid[kb * 32 + j * 2 + 1];
                                d2 += E2M1_LUT[(p2 & 0xF) as usize] * m0
                                    + E2M1_LUT[(p2 >> 4) as usize] * m1;
                            }
                            part += d2 * s2;
                        }
                        out[t * H + col] += rw * part;
                    }
                }
            }
            out
        };

        let runtime = CudaRuntimeApi::load().unwrap();
        let stream = std::ptr::null_mut();

        // Test Regime A (T=16, TK=4), Regime B kBM=32 (T=140, TK=2), and Regime B kBM=64 (T=256, TK=4).
        for &(tokens, topk, max_rel_l2, min_cos) in &[
            (16usize, TK, 0.015f64, 0.9995f64),
            (140usize, 2usize, 0.05f64, 0.995f64),
            (256usize, TK, 0.05f64, 0.995f64),
        ] {
            let mut x_host = vec![0.0f32; tokens * H];
            for v in &mut x_host {
                *v = ((next_u32() % 201) as f32 - 100.0) * 0.02;
            }
            let (x_fp8, x_sf) = quantize_mxfp8_rows(&x_host, H).unwrap();

            let mut expert_ids = vec![0i64; tokens * topk];
            let mut route_weights = vec![0.0f32; tokens * topk];
            for t in 0..tokens {
                for s in 0..topk {
                    let idx = t * topk + s;
                    if t == tokens - 1 {
                        // Last token has all-invalid / zero-weight slots to verify 0.0 output.
                        expert_ids[idx] = if s % 2 == 0 { -1 } else { (next_u32() % E as u32) as i64 };
                        route_weights[idx] = 0.0;
                    } else if s == topk - 1 && t % 5 == 0 {
                        expert_ids[idx] = -1;
                        route_weights[idx] = 0.5;
                    } else if s == topk - 1 && t % 7 == 0 {
                        expert_ids[idx] = (next_u32() % E as u32) as i64;
                        route_weights[idx] = 0.0;
                    } else {
                        let e = (next_u32() % E as u32) as i64;
                        let rw = 0.25 + ((next_u32() % 10) as f32) * 0.1;
                        expert_ids[idx] = e;
                        route_weights[idx] = rw;
                        expected_stats[e as usize] += 1;
                    }
                }
            }

            let spec = SymBufferSpec {
                num_ranks: 1,
                num_experts: E,
                num_max_tokens_per_rank: tokens,
                num_topk: topk,
                hidden: H,
                intermediate_hidden: I,
                num_shared_experts: 0,
                mma_kind: MmaKind::MxFp8Fp4,
            };
            let layout = spec.layout().unwrap();
            let sym = CudaBuffer::alloc_bytes(layout.total_bytes as usize).unwrap();
            let output = CudaBuffer::alloc_bytes(tokens * H * 2).unwrap();

            let id_bytes: Vec<u8> = expert_ids.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let rw_bytes: Vec<u8> = route_weights.iter().flat_map(|v| v.to_ne_bytes()).collect();
            for (offset, bytes) in [
                (layout.x_offset, x_fp8.as_slice()),
                (layout.x_sf_offset, x_sf.as_slice()),
                (layout.topk_idx_offset, id_bytes.as_slice()),
                (layout.topk_weights_offset, rw_bytes.as_slice()),
            ] {
                let st = unsafe {
                    (runtime.cuda_memcpy_async)(
                        (sym.ptr + offset) as *mut _,
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                };
                runtime.check(st, "memcpy test input").unwrap();
            }

            let desc = MegaMoeDesc {
                y_ptr: output.ptr,
                l1_weights_ptr: d_l1_w.ptr,
                l1_weights_sf_ptr: d_l1_sf.ptr,
                l2_weights_ptr: d_l2_w.ptr,
                l2_weights_sf_ptr: d_l2_sf.ptr,
                cumulative_local_expert_recv_stats_ptr: d_stats.ptr,
                sym_buffer_ptr: sym.ptr,
                sym_buffer_bytes: layout.total_bytes,
                l1_sf_stride: (H / 32) as i64,
                l2_sf_stride: (I / 32) as i64,
                num_ranks: 1,
                num_max_tokens_per_rank: tokens as i32,
                num_experts: E as i32,
                num_topk: topk as i32,
                num_tokens: tokens as i32,
                hidden: H as i32,
                intermediate_hidden: I as i32,
                activation_clamp: CLAMP,
                recipe: GemmRecipe::per_channel(32),
                ..Default::default()
            };
            mega_moe(&desc, true, stream).unwrap();
            runtime
                .check(unsafe { (runtime.cuda_stream_synchronize)(stream) }, "sync")
                .unwrap();

            let gpu_bytes = output.to_host_bytes().unwrap();
            let gpu_f32: Vec<f32> = gpu_bytes
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect();
            let cpu_f32 = cpu_reference(&x_fp8, &x_sf, &expert_ids, &route_weights, tokens, topk);

            // Last token has zero weight / invalid experts -> exact 0.0.
            let last_start = (tokens - 1) * H;
            assert!(
                gpu_f32[last_start..].iter().all(|&v| v == 0.0),
                "expected exact zero output for masked token (T={tokens})"
            );

            let mut dot = 0.0f64;
            let mut norm_g = 0.0f64;
            let mut norm_c = 0.0f64;
            let mut diff_sq = 0.0f64;
            for (&g, &c) in gpu_f32.iter().zip(cpu_f32.iter()) {
                let gf = f64::from(g);
                let cf = f64::from(c);
                dot += gf * cf;
                norm_g += gf * gf;
                norm_c += cf * cf;
                diff_sq += (gf - cf) * (gf - cf);
            }
            let cos = dot / (norm_g.sqrt() * norm_c.sqrt()).max(1e-12);
            let rel_l2 = (diff_sq / norm_c.max(1e-12)).sqrt();
            assert!(
                cos >= min_cos && rel_l2 <= max_rel_l2,
                "parity failed for T={tokens}, topk={topk}: cos={cos:.6}, rel_l2={rel_l2:.6}"
            );

            let stats_bytes = d_stats.to_host_bytes().unwrap();
            let got_stats: Vec<i32> = stats_bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(got_stats, expected_stats, "recv_stats mismatch at T={tokens}");
        }
    }
}
