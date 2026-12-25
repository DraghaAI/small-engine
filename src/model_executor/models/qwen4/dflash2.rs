//! Native CUDA DFlash 2 block speculative drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! Binds `libdragha_engine_dflash2.so` (`csrc/cuda_shims/qwen_dflash2.{hpp,cu}`), loads
//! the 81 BF16 draft weights from a HuggingFace safetensors directory, maintains
//! per-slot sliding-window ring KV caches across the 5 draft layers, and runs the
//! full 5-layer `DFlash2DraftModel` + fused `lm_head` top-16 + `CandidateSelector`
//! greedy lattice walk directly on GPU.

use std::path::Path;

/// Configuration for `DFlash2DraftModel` (parsed from `config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub block_size: usize,
    pub sliding_window: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: i32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub is_causal: bool,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 5,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            block_size: 8,
            sliding_window: 2048,
            target_layer_ids: vec![19, 23, 27, 31, 35],
            mask_token_id: 248_077,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            is_causal: false,
        }
    }
}

/// Host-side snapshot of one slot's DFlash 2 sliding-window KV ring across all draft layers.
#[derive(Clone, Debug)]
pub struct DFlash2RingSnapshot {
    pub prefix_len: i32,
    pub valid_start: i32,
    /// Per-layer `(k_bytes, v_bytes)` for one slot (`ring_cap * kv_heads * head_dim * 2` bytes each).
    pub layers: Vec<(Vec<u8>, Vec<u8>)>,
}

impl DFlash2Config {
    /// Load and validate `config.json` from a DFlash 2 checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        Self::from_json_str(&text)
            .map_err(|e| format!("invalid {}: {e}", cfg_path.display()))
    }

    /// Parse and validate `DFlash2Config` from JSON text.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("JSON parse error: {e}"))?;
        let dflash = v.get("dflash_config");
        let def = Self::default();

        let get_usize = |key: &str, default_val: usize| -> usize {
            dflash
                .and_then(|d| d.get(key))
                .or_else(|| v.get(key))
                .and_then(serde_json::Value::as_u64)
                .map(|n| n as usize)
                .unwrap_or(default_val)
        };
        let get_i32 = |key: &str, default_val: i32| -> i32 {
            dflash
                .and_then(|d| d.get(key))
                .or_else(|| v.get(key))
                .and_then(serde_json::Value::as_i64)
                .map(|n| n as i32)
                .unwrap_or(default_val)
        };

        let hidden_size = v
            .get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(def.hidden_size);
        let intermediate_size = v
            .get("intermediate_size")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(def.intermediate_size);
        let num_hidden_layers = v
            .get("num_hidden_layers")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(def.num_hidden_layers);
        let num_attention_heads = v
            .get("num_attention_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(def.num_attention_heads);
        let num_key_value_heads = v
            .get("num_key_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(def.num_key_value_heads);
        let head_dim = v
            .get("head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or_else(|| {
                if num_attention_heads > 0 {
                    hidden_size / num_attention_heads
                } else {
                    def.head_dim
                }
            });
        let vocab_size = v
            .get("vocab_size")
            .or_else(|| v.get("draft_vocab_size"))
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(def.vocab_size);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .map(|f| f as f32)
            .unwrap_or(def.rms_norm_eps);
        let rope_theta = v
            .get("rope_theta")
            .or_else(|| v.get("rope_scaling").and_then(|r| r.get("rope_theta")))
            .or_else(|| v.get("rope_parameters").and_then(|r| r.get("rope_theta")))
            .and_then(serde_json::Value::as_f64)
            .map(|f| f as f32)
            .unwrap_or(def.rope_theta);
        let sliding_window = v
            .get("sliding_window")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(def.sliding_window);

        let block_size = get_usize("block_size", def.block_size);
        let mask_token_id = get_i32("mask_token_id", def.mask_token_id);
        let conv_kernel_size = get_usize("conv_kernel_size", def.conv_kernel_size);
        let conv_group_size = get_usize("conv_group_size", def.conv_group_size);
        let selector_rank = get_usize("selector_rank", def.selector_rank);
        let selector_top_k = get_usize("selector_top_k", def.selector_top_k);
        // DFlash 2 block diffusion uses bidirectional intra-block self-attention
        // (`is_causal = false`) by default, ignoring the HF Qwen3 base config's
        // top-level `"is_causal": true` and `"layer_types"`. Only honor an explicit
        // `dflash_config.is_causal` override in JSON (or `DRAGHAENGINE_DFLASH2_IS_CAUSAL`
        // at runtime for ablation testing).
        let is_causal = dflash
            .and_then(|d| d.get("is_causal"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(def.is_causal);

        let target_layer_ids = dflash
            .and_then(|d| d.get("target_layer_ids"))
            .or_else(|| v.get("target_layer_ids"))
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|x| {
                        x.as_u64()
                            .map(|n| n as usize)
                            .ok_or_else(|| "target_layer_ids must contain non-negative integers".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or(def.target_layer_ids);

        let cfg = Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            block_size,
            sliding_window,
            target_layer_ids,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            is_causal,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate structural invariants required by the DFlash 2 CUDA kernels.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.intermediate_size == 0 {
            return Err("hidden_size and intermediate_size must be positive".into());
        }
        if self.num_hidden_layers == 0 {
            return Err("num_hidden_layers must be positive".into());
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.head_dim == 0 || self.vocab_size == 0 {
            return Err("head_dim and vocab_size must be positive".into());
        }
        if self.block_size < 2 {
            return Err(format!("block_size ({}) must be >= 2", self.block_size));
        }
        if self.sliding_window == 0 {
            return Err("sliding_window must be positive".into());
        }
        if self.target_layer_ids.is_empty() {
            return Err("target_layer_ids must be non-empty".into());
        }
        if self.conv_kernel_size == 0
            || self.conv_group_size == 0
            || !self.hidden_size.is_multiple_of(self.conv_group_size)
        {
            return Err(format!(
                "hidden_size ({}) must be divisible by conv_group_size ({}) and conv_kernel_size ({}) > 0",
                self.hidden_size, self.conv_group_size, self.conv_kernel_size
            ));
        }
        if self.selector_rank == 0 || self.selector_top_k == 0 || self.selector_top_k > 16 {
            return Err(format!(
                "selector_rank ({}) must be > 0 and selector_top_k ({}) in 1..=16",
                self.selector_rank, self.selector_top_k
            ));
        }
        Ok(())
    }
}

/// Canonical C-ABI symbol manifest exported by `libdragha_engine_dflash2.so`.
pub const DFLASH2_SHIM_SYMBOLS: &[&str] = &[
    "qwen_dflash2_init",
    "qwen_dflash2_last_error",
    "qwen_dflash2_rmsnorm_bf16",
    "qwen_dflash2_add_rmsnorm_bf16",
    "qwen_dflash2_swiglu_bf16",
    "qwen_dflash2_grouped_conv_prepare",
    "qwen_dflash2_grouped_conv_finish_add_rmsnorm",
    "qwen_dflash2_conv_proj_prepare_bf16",
    "qwen_dflash2_conv_proj_prepare_nvfp4",
    "qwen_dflash2_qk_norm_rope_bf16",
    "qwen_dflash2_qkv_norm_rope_split_bf16",
    "qwen_dflash2_kv_ring_append_bf16",
    "qwen_dflash2_kv_ring_append_strided_bf16",
    "qwen_dflash2_block_attn_workspace_bytes",
    "qwen_dflash2_block_attn_splitkv_bf16",
    "qwen_dflash2_selector_walk",
    "qwen_dflash2_lm_head_topk16_workspace_bytes",
    "qwen_dflash2_lm_head_nvfp4_topk16",
    "qwen_dflash2_lm_head_nvfp4_argmax",
    "qwen_dflash2_lm_head_fp8_topk16",
    "qwen_dflash2_lm_head_fp8_block128_topk16",
    "qwen_dflash2_lm_head_bf16_topk16",
    "qwen_dflash2_gemm_bf16_nt",
    "qwen_dflash2_quantize_bf16_to_nvfp4",
    "qwen_dflash2_gemm_nvfp4_nt",
    "qwen_dflash2_copy_aux_slot_bf16",
    "qwen_dflash2_conv1d_verify_bf16",
    "qwen_dflash2_gdn_verify_split8",
    "qwen_dflash2_commit_indexed_state",
    "qwen_dflash2_gather_bf16_rows",
    "qwen_dflash2_self_test",
];

// ============================================================================
// Native CUDA Execution (`#[cfg(feature = "cuda")]`)
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use crate::device::cuda::ffi::{
        cached_library, CudaRuntimeApi, CudaStreamT, CUDA_MEMCPY_DEVICE_TO_DEVICE,
        CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
    };
    use crate::device::cuda::{
        f16_bits_to_f32, f32_to_bf16_bits, CudaBuffer, PinnedHostBuffer, SafetensorsCheckpoint,
    };
    use std::ffi::CStr;
    use std::os::raw::{c_char, c_void};

    /// Chunk cap for `append_target_aux` so long prefills keep scratch VRAM bounded.
    const APPEND_CHUNK_TOKENS: usize = 4096;

    /// Reference to the target model's shared `lm_head` weights on GPU.
    #[derive(Clone, Copy, Debug)]
    pub enum DFlash2LmHeadRef {
        Nvfp4 {
            weight_fp4: u64,
            block_scales: u64,
            row_gs: u64,
            vocab_size: usize,
            hidden_size: usize,
        },
        Fp8Row {
            weight_fp8: u64,
            row_scales: u64,
            vocab_size: usize,
            hidden_size: usize,
        },
        Fp8Block128 {
            weight_fp8: u64,
            block_scales: u64,
            vocab_size: usize,
            hidden_size: usize,
        },
        Bf16 {
            weight_bf16: u64,
            vocab_size: usize,
            hidden_size: usize,
        },
    }

    // ------------------------------------------------------------------------
    // C-ABI Function Pointer Types (`csrc/cuda_shims/qwen_dflash2.hpp`)
    // ------------------------------------------------------------------------

    pub type DFlash2InitFn = unsafe extern "C" fn(i32) -> i32;
    pub type DFlash2LastErrorFn = unsafe extern "C" fn() -> *const c_char;

    pub type DFlash2RmsNormBf16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *mut u16,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2AddRmsNormBf16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        *mut u16,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2SwiGluBf16Fn =
        unsafe extern "C" fn(*const u16, *mut u16, i32, i32, CudaStreamT) -> i32;

    pub type DFlash2GroupedConvPrepareFn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2GroupedConvFinishAddRmsNormFn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2ConvProjPrepareBf16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2ConvProjPrepareNvfp4Fn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const u8,
        *const f32,
        *const u16,
        *mut u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2QkNormRopeBf16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const i32,
        *mut u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2QkvNormRopeSplitBf16Fn = unsafe extern "C" fn(
        *const u16,
        i32,
        *const u16,
        i32,
        *const u16,
        i32,
        *const u16,
        *const u16,
        *const i32,
        *mut u16,
        *mut u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2KvRingAppendBf16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const i32,
        *const i32,
        *const i32,
        *mut u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2KvRingAppendStridedBf16Fn = unsafe extern "C" fn(
        *const u16,
        i32,
        *const u16,
        i32,
        *const u16,
        *const i32,
        *const i32,
        *const i32,
        *mut u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2BlockAttnWorkspaceBytesFn =
        unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, *mut i64) -> i32;

    pub type DFlash2BlockAttnSplitKvBf16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const i32,
        *const i32,
        *const i32,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2SelectorWalkFn = unsafe extern "C" fn(
        *const i32,
        *const f32,
        *const u16,
        *const u16,
        *const u16,
        *const i32,
        *mut i32,
        *mut f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2LmHeadTopk16WorkspaceBytesFn =
        unsafe extern "C" fn(i32, i32, *mut i64) -> i32;

    pub type DFlash2LmHeadNvfp4Topk16Fn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const u8,
        *const f32,
        *mut i32,
        *mut f32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2LmHeadNvfp4ArgmaxFn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const u8,
        *const f32,
        *mut i32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2LmHeadFp8Topk16Fn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const f32,
        *mut i32,
        *mut f32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> i32;

    /// Sprint 35.1.2: identical ABI to `DFlash2LmHeadFp8Topk16Fn`, except the
    /// scale pointer is the F32 `[ceil(vocab/128), ceil(hidden/128)]`
    /// block-scale table instead of per-row scales.
    pub type DFlash2LmHeadFp8Block128Topk16Fn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const f32,
        *mut i32,
        *mut f32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2LmHeadBf16Topk16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *mut i32,
        *mut f32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2GemmBf16NtFn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2QuantizeBf16ToNvfp4Fn = unsafe extern "C" fn(
        *const u16,
        *mut u8,
        *mut u8,
        *mut f32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2GemmNvfp4NtFn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const u8,
        *const f32,
        *mut u16,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2CopyAuxSlotBf16Fn = unsafe extern "C" fn(
        *const u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2Conv1dVerifyBf16Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *mut f32,
        *const i32,
        *mut u16,
        *mut f32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2GdnVerifySplit8Fn = unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut c_void,
        *const i32,
        *mut u16,
        *mut c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2CommitIndexedStateFn = unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        *const i32,
        *const i32,
        i32,
        i32,
        i64,
        CudaStreamT,
    ) -> i32;

    #[repr(C)]
    pub(in crate::model_executor::models::qwen4) struct DFlash2LeanGdnLayer {
        pub replay_log: *const f32,
        pub ssm_pool: *mut c_void,
        pub conv_checkpoints: *const u8,
        pub conv_pool: *mut u8,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::model_executor::models::qwen4) struct DFlash2LeanGdnFns {
        pub log_bytes: unsafe extern "C" fn(i32, i32) -> i64,
        pub verify: DFlash2GdnVerifySplit8Fn,
        pub commit: unsafe extern "C" fn(
            *const DFlash2LeanGdnLayer,
            i32,
            *const i32,
            *const i32,
            i32,
            i32,
            i32,
            i32,
            i64,
            CudaStreamT,
        ) -> i32,
    }

    pub type DFlash2GatherBf16RowsFn = unsafe extern "C" fn(
        *const u16,
        *const i32,
        *mut u16,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    pub type DFlash2SelfTestFn = unsafe extern "C" fn(*mut f32, CudaStreamT) -> i32;

    /// C1 FP8 rowwise quantization (`libdragha_engine_gemm_moe.so`).
    pub type DFlash2QuantizeFp8RowFn =
        unsafe extern "C" fn(*const u16, *mut u8, *mut f32, i32, i32, CudaStreamT) -> i32;

    /// C1 FP8 rowwise GEMM (`libdragha_engine_gemm_moe.so`).
    pub type DFlash2GemmFp8RowNtFn = unsafe extern "C" fn(
        *const u16,
        *const u8,
        *const f32,
        *mut c_void,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> i32;

    /// C4 `d2t` ID remap (`libdragha_engine_ops.so`).
    pub type DFlash2RemapIdsI32Fn =
        unsafe extern "C" fn(*mut i32, *const i32, i32, CudaStreamT) -> i32;

    /// All resolved `libdragha_engine_dflash2.so` C-ABI function pointers.
    #[derive(Clone, Copy)]
    pub struct DFlash2ShimFns {
        pub init: DFlash2InitFn,
        pub last_error: DFlash2LastErrorFn,
        pub rmsnorm_bf16: DFlash2RmsNormBf16Fn,
        pub add_rmsnorm_bf16: DFlash2AddRmsNormBf16Fn,
        pub swiglu_bf16: DFlash2SwiGluBf16Fn,
        pub grouped_conv_prepare: DFlash2GroupedConvPrepareFn,
        pub grouped_conv_finish_add_rmsnorm: DFlash2GroupedConvFinishAddRmsNormFn,
        pub conv_proj_prepare_bf16: DFlash2ConvProjPrepareBf16Fn,
        pub conv_proj_prepare_nvfp4: DFlash2ConvProjPrepareNvfp4Fn,
        pub qk_norm_rope_bf16: DFlash2QkNormRopeBf16Fn,
        pub qkv_norm_rope_split_bf16: DFlash2QkvNormRopeSplitBf16Fn,
        pub kv_ring_append_bf16: DFlash2KvRingAppendBf16Fn,
        pub kv_ring_append_strided_bf16: DFlash2KvRingAppendStridedBf16Fn,
        pub block_attn_workspace_bytes: DFlash2BlockAttnWorkspaceBytesFn,
        pub block_attn_splitkv_bf16: DFlash2BlockAttnSplitKvBf16Fn,
        pub selector_walk: DFlash2SelectorWalkFn,
        pub lm_head_topk16_workspace_bytes: DFlash2LmHeadTopk16WorkspaceBytesFn,
        pub lm_head_nvfp4_topk16: DFlash2LmHeadNvfp4Topk16Fn,
        pub lm_head_nvfp4_argmax: DFlash2LmHeadNvfp4ArgmaxFn,
        pub lm_head_fp8_topk16: DFlash2LmHeadFp8Topk16Fn,
        pub lm_head_fp8_block128_topk16: Option<DFlash2LmHeadFp8Block128Topk16Fn>,
        pub lm_head_bf16_topk16: DFlash2LmHeadBf16Topk16Fn,
        pub gemm_bf16_nt: DFlash2GemmBf16NtFn,
        pub quantize_bf16_to_nvfp4: DFlash2QuantizeBf16ToNvfp4Fn,
        pub gemm_nvfp4_nt: DFlash2GemmNvfp4NtFn,
        pub quantize_bf16_to_fp8_rowwise: Option<DFlash2QuantizeFp8RowFn>,
        pub gemm_fp8_rowwise_nt: Option<DFlash2GemmFp8RowNtFn>,
        pub remap_ids_i32: Option<DFlash2RemapIdsI32Fn>,
        pub copy_aux_slot_bf16: DFlash2CopyAuxSlotBf16Fn,
        pub conv1d_verify_bf16: DFlash2Conv1dVerifyBf16Fn,
        pub gdn_verify_split8: DFlash2GdnVerifySplit8Fn,
        pub commit_indexed_state: DFlash2CommitIndexedStateFn,
        pub(in crate::model_executor::models::qwen4) lean_gdn: Option<DFlash2LeanGdnFns>,
        pub gather_bf16_rows: DFlash2GatherBf16RowsFn,
        pub self_test: DFlash2SelfTestFn,
    }

    impl DFlash2ShimFns {
        /// Dynamically load `libdragha_engine_dflash2.so` and bind every C-ABI symbol.
        pub fn load() -> Result<Self, String> {
            let lib = cached_library(
                "dragha_engine_dflash2",
                &[
                    "libdragha_engine_dflash2.so",
                    "libdragha_engine_dflash2.dylib",
                    "dragha_engine_dflash2.dll",
                ],
            )?;
            unsafe {
                // Lean verify and commit must be used together. Older shims expose
                // neither, so they continue to use the full checkpoint path.
                let lean_gdn = (|| {
                    Some(DFlash2LeanGdnFns {
                        log_bytes: lib.symbol("qwen_dflash2_gdn_lean_log_bytes").ok()?,
                        verify: lib.symbol("qwen_dflash2_gdn_verify_lean").ok()?,
                        commit: lib.symbol("qwen_dflash2_commit_lean_multi").ok()?,
                    })
                })();
                Ok(Self {
                    init: lib.symbol("qwen_dflash2_init")?,
                    last_error: lib.symbol("qwen_dflash2_last_error")?,
                    rmsnorm_bf16: lib.symbol("qwen_dflash2_rmsnorm_bf16")?,
                    add_rmsnorm_bf16: lib.symbol("qwen_dflash2_add_rmsnorm_bf16")?,
                    swiglu_bf16: lib.symbol("qwen_dflash2_swiglu_bf16")?,
                    grouped_conv_prepare: lib.symbol("qwen_dflash2_grouped_conv_prepare")?,
                    grouped_conv_finish_add_rmsnorm: lib
                        .symbol("qwen_dflash2_grouped_conv_finish_add_rmsnorm")?,
                    conv_proj_prepare_bf16: lib.symbol("qwen_dflash2_conv_proj_prepare_bf16")?,
                    conv_proj_prepare_nvfp4: lib.symbol("qwen_dflash2_conv_proj_prepare_nvfp4")?,
                    qk_norm_rope_bf16: lib.symbol("qwen_dflash2_qk_norm_rope_bf16")?,
                    qkv_norm_rope_split_bf16: lib
                        .symbol("qwen_dflash2_qkv_norm_rope_split_bf16")?,
                    kv_ring_append_bf16: lib.symbol("qwen_dflash2_kv_ring_append_bf16")?,
                    kv_ring_append_strided_bf16: lib
                        .symbol("qwen_dflash2_kv_ring_append_strided_bf16")?,
                    block_attn_workspace_bytes: lib
                        .symbol("qwen_dflash2_block_attn_workspace_bytes")?,
                    block_attn_splitkv_bf16: lib.symbol("qwen_dflash2_block_attn_splitkv_bf16")?,
                    selector_walk: lib.symbol("qwen_dflash2_selector_walk")?,
                    lm_head_topk16_workspace_bytes: lib
                        .symbol("qwen_dflash2_lm_head_topk16_workspace_bytes")?,
                    lm_head_nvfp4_topk16: lib.symbol("qwen_dflash2_lm_head_nvfp4_topk16")?,
                    lm_head_nvfp4_argmax: lib.symbol("qwen_dflash2_lm_head_nvfp4_argmax")?,
                    lm_head_fp8_topk16: lib.symbol("qwen_dflash2_lm_head_fp8_topk16")?,
                    // Optional (Sprint 35.1.2): older shims without the
                    // block-128 topk16 still load; a block-128 pack lm_head
                    // with a drafter fails clearly at draft time instead.
                    lm_head_fp8_block128_topk16: lib
                        .symbol("qwen_dflash2_lm_head_fp8_block128_topk16")
                        .ok(),
                    lm_head_bf16_topk16: lib.symbol("qwen_dflash2_lm_head_bf16_topk16")?,
                    gemm_bf16_nt: lib.symbol("qwen_dflash2_gemm_bf16_nt")?,
                    quantize_bf16_to_nvfp4: lib.symbol("qwen_dflash2_quantize_bf16_to_nvfp4")?,
                    gemm_nvfp4_nt: lib.symbol("qwen_dflash2_gemm_nvfp4_nt")?,
                    quantize_bf16_to_fp8_rowwise:
                        crate::device::cuda::vendor::qwen_shims::gemm_moe::optional_fn(
                            "qwen_quantize_bf16_to_fp8_rowwise",
                        )
                        .ok(),
                    gemm_fp8_rowwise_nt:
                        crate::device::cuda::vendor::qwen_shims::gemm_moe::optional_fn(
                            "qwen_gemm_fp8_rowwise_nt",
                        )
                        .ok(),
                    remap_ids_i32: crate::device::cuda::vendor::qwen_shims::ops::optional_fn(
                        "qwen_remap_ids_i32",
                    )
                    .ok(),
                    copy_aux_slot_bf16: lib.symbol("qwen_dflash2_copy_aux_slot_bf16")?,
                    conv1d_verify_bf16: lib.symbol("qwen_dflash2_conv1d_verify_bf16")?,
                    gdn_verify_split8: lib.symbol("qwen_dflash2_gdn_verify_split8")?,
                    commit_indexed_state: lib.symbol("qwen_dflash2_commit_indexed_state")?,
                    lean_gdn,
                    gather_bf16_rows: lib.symbol("qwen_dflash2_gather_bf16_rows")?,
                    self_test: lib.symbol("qwen_dflash2_self_test")?,
                })
            }
        }

        /// Check a C-ABI status code, formatting `qwen_dflash2_last_error()` on failure.
        pub fn check(&self, op: &str, status: i32) -> Result<(), String> {
            if status == 0 {
                return Ok(());
            }
            let ptr = unsafe { (self.last_error)() };
            let detail = if ptr.is_null() {
                "null error string".to_string()
            } else {
                unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            Err(format!("{op} failed (status {status}): {detail}"))
        }
    }

    /// Linear weight stored in BF16, load-time FP8 rowwise (ModelOpt C1), or load-time NVFP4.
    enum DFlash2Weight {
        Bf16(CudaBuffer),
        Fp8Row {
            fp8: CudaBuffer,
            scales: CudaBuffer,
        },
        Nvfp4 {
            fp4: CudaBuffer,
            bs: CudaBuffer,
            gs: CudaBuffer,
        },
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DFlash2QuantTarget {
        Bf16,
        Fp8Row,
        Nvfp4,
    }

    /// Attention Q/K/V projection storage with optional load-time fusion.
    enum DFlash2QkvWeights {
        /// Single contiguous `[q_dim + 2 * kv_dim, hidden]` (`[q_proj; k_proj; v_proj]`).
        /// `append_target_aux` slices `[k_proj; v_proj]` directly at row offset `q_dim` (zero extra VRAM).
        FusedQkv {
            weight: DFlash2Weight,
            q_dim: usize,
            hidden: usize,
        },
        /// Separate `q_proj` (`[q_dim, hidden]`) + fused `kv_proj` (`[2 * kv_dim, hidden]`).
        SplitQAndKv {
            q_proj: DFlash2Weight,
            kv_proj: DFlash2Weight,
        },
        /// Separate `q_proj`, `k_proj`, `v_proj` (`DRAGHAENGINE_DFLASH2_FUSE_QKV=0`).
        Unfused {
            q_proj: DFlash2Weight,
            k_proj: DFlash2Weight,
            v_proj: DFlash2Weight,
        },
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FuseQkvMode {
        Qkv,
        KvOnly,
        Off,
    }

    struct DFlash2LayerWeights {
        input_layernorm: CudaBuffer,
        post_attention_layernorm: CudaBuffer,
        attn_conv_base: CudaBuffer,
        attn_conv_proj: DFlash2Weight,
        mlp_conv_base: CudaBuffer,
        mlp_conv_proj: DFlash2Weight,
        qkv: DFlash2QkvWeights,
        o_proj: DFlash2Weight,
        q_norm: CudaBuffer,
        k_norm: CudaBuffer,
        /// Contiguous `[2 * intermediate_size, hidden_size]` (`[gate_proj; up_proj]`).
        gate_up_proj: DFlash2Weight,
        down_proj: DFlash2Weight,
    }

    struct DFlash2LayerKvRing {
        k_ring: CudaBuffer,
        v_ring: CudaBuffer,
    }

    #[derive(Default)]
    struct DFlash2Scratch {
        // append_target_aux buffers
        aux_fc_out: Option<CudaBuffer>,
        aux_kv: Option<CudaBuffer>,
        aux_k: Option<CudaBuffer>,
        aux_v: Option<CudaBuffer>,
        aux_positions: Option<CudaBuffer>,
        aux_seq_ids: Option<CudaBuffer>,
        aux_slot_ids: Option<CudaBuffer>,
        // draft_block_greedy metadata buffers
        block_token_ids: Option<CudaBuffer>,
        block_positions: Option<CudaBuffer>,
        prefix_lens: Option<CudaBuffer>,
        valid_starts: Option<CudaBuffer>,
        slot_ids: Option<CudaBuffer>,
        anchor_ids: Option<CudaBuffer>,
        // draft_block_greedy activation buffers
        residual: Option<CudaBuffer>,
        h: Option<CudaBuffer>,
        conv_proj: Option<CudaBuffer>,
        conv_in: Option<CudaBuffer>,
        qkv: Option<CudaBuffer>,
        q: Option<CudaBuffer>,
        k: Option<CudaBuffer>,
        v: Option<CudaBuffer>,
        attn_out: Option<CudaBuffer>,
        o: Option<CudaBuffer>,
        gate_up: Option<CudaBuffer>,
        mlp_mid: Option<CudaBuffer>,
        draft_h: Option<CudaBuffer>,
        cand_ids: Option<CudaBuffer>,
        cand_vals: Option<CudaBuffer>,
        h_proj: Option<CudaBuffer>,
        draft_out: Option<CudaBuffer>,
        // Explicit C++ kernel workspaces so captured CUDA graphs never rely on C++ static pools reallocating
        block_attn_ws: Option<CudaBuffer>,
        lm_head_ws: Option<CudaBuffer>,
        // Reusable page-locked host staging for draft metadata H2D + draft_out D2H
        draft_meta_host: Option<PinnedHostBuffer>,
        draft_out_host: Option<PinnedHostBuffer>,
        // Monotonic counter bumped on any decode scratch allocation/reallocation
        decode_gen: u64,
    }

    struct CapturedDraftGraph {
        exec: u64,
        key: (u64, u64, u64, u64),
        warm: bool,
    }

    fn ensure_buf(slot: &mut Option<CudaBuffer>, bytes: usize) -> Result<u64, String> {
        let need = bytes.max(16);
        let realloc = match slot {
            Some(buf) => buf.byte_len < need,
            None => true,
        };
        if realloc {
            *slot = Some(CudaBuffer::alloc_bytes(need)?);
        }
        Ok(slot.as_ref().unwrap().ptr)
    }

    fn ensure_buf_tracked(
        slot: &mut Option<CudaBuffer>,
        bytes: usize,
        gen: &mut u64,
    ) -> Result<(u64, usize), String> {
        let need = bytes.max(16);
        let realloc = match slot {
            Some(buf) => buf.byte_len < need,
            None => true,
        };
        if realloc {
            *slot = Some(CudaBuffer::alloc_bytes(need)?);
            *gen = gen.wrapping_add(1);
        }
        let b = slot.as_ref().unwrap();
        Ok((b.ptr, b.byte_len))
    }

    fn h2d_pinned_region(
        rt: &CudaRuntimeApi,
        dst_ptr: u64,
        src: &PinnedHostBuffer,
        src_off: usize,
        len: usize,
        stream: CudaStreamT,
        label: &str,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let host = src.as_slice();
        if src_off.checked_add(len).is_none_or(|end| end > host.len()) {
            return Err(format!(
                "{label}: pinned staging range {src_off}+{len} exceeds buffer {}",
                host.len()
            ));
        }
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                dst_ptr as *mut c_void,
                host.as_ptr().add(src_off) as *const c_void,
                len,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        rt.check(rc, label)
    }

    fn h2d_slice_async<T>(
        rt: &CudaRuntimeApi,
        dst_ptr: u64,
        src: &[T],
        stream: CudaStreamT,
        label: &str,
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let byte_len = std::mem::size_of_val(src);
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                dst_ptr as *mut c_void,
                src.as_ptr() as *const c_void,
                byte_len,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        rt.check(rc, label)
    }

    fn read_bf16_bytes(
        ckpt: &SafetensorsCheckpoint,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<u8>, String> {
        let resolved = if ckpt.read_raw(name).is_ok() {
            name.to_string()
        } else {
            let alt = format!("model.{name}");
            if ckpt.read_raw(&alt).is_ok() {
                alt
            } else {
                name.to_string()
            }
        };
        let (dtype, shape, bytes) = ckpt.read_raw(&resolved)?;
        if shape != expected_shape {
            return Err(format!(
                "DFlash2 tensor {resolved} shape mismatch: got {shape:?}, expected {expected_shape:?}"
            ));
        }
        match dtype.as_str() {
            "BF16" => Ok(bytes),
            "F32" => {
                if bytes.len() % 4 != 0 {
                    return Err(format!("tensor {resolved} F32 byte length not divisible by 4"));
                }
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(4) {
                    let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
                }
                Ok(out)
            }
            "F16" => {
                if bytes.len() % 2 != 0 {
                    return Err(format!("tensor {resolved} F16 byte length not divisible by 2"));
                }
                let mut out = Vec::with_capacity(bytes.len());
                for chunk in bytes.chunks_exact(2) {
                    let f = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
                }
                Ok(out)
            }
            other => Err(format!(
                "DFlash2 tensor {resolved} has unsupported dtype {other} (expected BF16/F16/F32)"
            )),
        }
    }

    fn upload_bf16_tensor(
        ckpt: &SafetensorsCheckpoint,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaBuffer, String> {
        let bytes = read_bf16_bytes(ckpt, name, expected_shape)?;
        CudaBuffer::from_host_bytes(&bytes)
    }

    fn use_nvfp4_weights() -> bool {
        match std::env::var("DRAGHAENGINE_DFLASH2_WEIGHT_DTYPE") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "bf16" | "bfloat16" | "0" | "false" | "no" | "off"
            ),
            Err(_) => true,
        }
    }

    /// When `DRAGHAENGINE_DFLASH2_WEIGHT_DTYPE` is NVFP4, controls whether the smaller drafter
    /// projections (`attn_conv_proj`, `mlp_conv_proj`, `k_proj`/`v_proj`, `selector_hidden_proj`)
    /// are also quantized to NVFP4 (`DRAGHAENGINE_DFLASH2_ALL_NVFP4`, default `1`).
    fn use_all_nvfp4_weights(nvfp4_weights: bool) -> bool {
        if !nvfp4_weights {
            return false;
        }
        match std::env::var("DRAGHAENGINE_DFLASH2_ALL_NVFP4") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
            Err(_) => true,
        }
    }

    /// QKV / KV fusion mode (`DRAGHAENGINE_DFLASH2_FUSE_QKV`, default `1` = fuse QKV when dtypes match, else KV).
    fn dflash2_fuse_qkv_mode() -> FuseQkvMode {
        match std::env::var("DRAGHAENGINE_DFLASH2_FUSE_QKV") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "no" | "off" => FuseQkvMode::Off,
                "kv" | "kv_only" => FuseQkvMode::KvOnly,
                _ => FuseQkvMode::Qkv,
            },
            Err(_) => FuseQkvMode::Qkv,
        }
    }

    /// Fused `conv_proj` GEMM + `grouped_conv_prepare` (`DRAGHAENGINE_DFLASH2_FUSE_CONV_PREPARE`, default `1`).
    fn dflash2_fuse_conv_prepare() -> bool {
        match std::env::var("DRAGHAENGINE_DFLASH2_FUSE_CONV_PREPARE") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
            Err(_) => true,
        }
    }

    /// Maximum batch size cached in the per-batch draft CUDA graph pool
    /// (`DRAGHAENGINE_DFLASH2_GRAPH_MAX_BATCH`, default `4`). Set to `0` to disable, `1` for batch-1 only.
    fn dflash2_graph_max_batch() -> usize {
        std::env::var("DRAGHAENGINE_DFLASH2_GRAPH_MAX_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
    }

    fn quantize_bf16_buf(
        rt: &CudaRuntimeApi,
        shims: &DFlash2ShimFns,
        bf16_buf: CudaBuffer,
        rows: usize,
        cols: usize,
        target: DFlash2QuantTarget,
    ) -> Result<DFlash2Weight, String> {
        match target {
            DFlash2QuantTarget::Bf16 => Ok(DFlash2Weight::Bf16(bf16_buf)),
            DFlash2QuantTarget::Fp8Row => {
                if !cols.is_multiple_of(16) {
                    return Ok(DFlash2Weight::Bf16(bf16_buf));
                }
                let qfn = shims.quantize_bf16_to_fp8_rowwise.ok_or_else(|| {
                    "DRAGHAENGINE_DFLASH2_FP8=1 requires qwen_quantize_bf16_to_fp8_rowwise in libdragha_engine_gemm_moe"
                        .to_string()
                })?;
                if shims.gemm_fp8_rowwise_nt.is_none() {
                    return Err(
                        "DRAGHAENGINE_DFLASH2_FP8=1 requires qwen_gemm_fp8_rowwise_nt in libdragha_engine_gemm_moe"
                            .to_string(),
                    );
                }
                let fp8 = CudaBuffer::alloc_bytes(rows * cols)?;
                let scales = CudaBuffer::alloc_bytes(rows * std::mem::size_of::<f32>())?;
                crate::device::cuda::vendor::qwen_shims::gemm_moe::run_with_oom_retry(
                    "qwen_quantize_bf16_to_fp8_rowwise(dflash2)",
                    || unsafe {
                        qfn(
                            bf16_buf.ptr as *const u16,
                            fp8.ptr as *mut u8,
                            scales.ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                            std::ptr::null_mut(),
                        )
                    },
                )?;
                let sync_rc = unsafe { (rt.cuda_stream_synchronize)(std::ptr::null_mut()) };
                rt.check(sync_rc, "cudaStreamSynchronize(dflash2 quantize_bf16_to_fp8_rowwise)")?;
                drop(bf16_buf);
                Ok(DFlash2Weight::Fp8Row { fp8, scales })
            }
            DFlash2QuantTarget::Nvfp4 => {
                if !cols.is_multiple_of(16) {
                    return Ok(DFlash2Weight::Bf16(bf16_buf));
                }
                let fp4 = CudaBuffer::alloc_bytes(rows * (cols / 2))?;
                let bs = CudaBuffer::alloc_bytes(rows * (cols / 16))?;
                let gs = CudaBuffer::alloc_bytes(rows * std::mem::size_of::<f32>())?;
                let st = unsafe {
                    (shims.quantize_bf16_to_nvfp4)(
                        bf16_buf.ptr as *const u16,
                        fp4.ptr as *mut u8,
                        bs.ptr as *mut u8,
                        gs.ptr as *mut f32,
                        rows as i32,
                        cols as i32,
                        std::ptr::null_mut(),
                    )
                };
                shims.check("qwen_dflash2_quantize_bf16_to_nvfp4", st)?;
                // Synchronize default stream before dropping the temporary BF16 staging buffer.
                let sync_rc = unsafe { (rt.cuda_stream_synchronize)(std::ptr::null_mut()) };
                rt.check(sync_rc, "cudaStreamSynchronize(dflash2 quantize_bf16_to_nvfp4)")?;
                drop(bf16_buf);
                Ok(DFlash2Weight::Nvfp4 { fp4, bs, gs })
            }
        }
    }

    fn upload_linear_weight(
        rt: &CudaRuntimeApi,
        shims: &DFlash2ShimFns,
        ckpt: &SafetensorsCheckpoint,
        name: &str,
        expected_shape: &[usize; 2],
        target: DFlash2QuantTarget,
    ) -> Result<DFlash2Weight, String> {
        let bf16_buf = upload_bf16_tensor(ckpt, name, expected_shape)?;
        quantize_bf16_buf(
            rt,
            shims,
            bf16_buf,
            expected_shape[0],
            expected_shape[1],
            target,
        )
    }

    #[allow(clippy::too_many_arguments)]
    /// Draft CUDA Graph gate: `DRAGHAENGINE_CUDA_GRAPH=1` and not opted out via
    /// `DRAGHAENGINE_DFLASH2_CUDA_GRAPH=0`. Cached after first read.
    fn dflash2_graph_env_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            let graph_on = std::env::var("DRAGHAENGINE_CUDA_GRAPH")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"));
            let df2_off = std::env::var("DRAGHAENGINE_DFLASH2_CUDA_GRAPH")
                .is_ok_and(|v| matches!(v.trim(), "0" | "false" | "FALSE" | "no" | "off"));
            graph_on && !df2_off
        })
    }

    /// Pointer/generation key for a captured draft graph: any change (decode scratch realloc,
    /// embedding/lm_head swap, ring swap) invalidates replay for that entry.
    fn draft_graph_key(
        embedding_ptr: u64,
        lm_head: &DFlash2LmHeadRef,
        ring0_k: u64,
        decode_gen: u64,
    ) -> (u64, u64, u64, u64) {
        let lm_w = match *lm_head {
            DFlash2LmHeadRef::Nvfp4 { weight_fp4, .. } => weight_fp4,
            DFlash2LmHeadRef::Fp8Row { weight_fp8, .. } => weight_fp8,
            DFlash2LmHeadRef::Fp8Block128 { weight_fp8, .. } => weight_fp8,
            DFlash2LmHeadRef::Bf16 { weight_bf16, .. } => weight_bf16,
        };
        (embedding_ptr, lm_w, ring0_k, decode_gen)
    }

    /// Debug dump support (env `DRAGHAENGINE_DFLASH2_DUMP_STEP=N`): on draft call N,
    /// write BF16 device buffers + host metadata to `/tmp/df2dump/` for PyTorch reference comparison.
    static DF2_DUMP_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn df2_dump_counter() -> usize {
        DF2_DUMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    fn df2_dump_peek() -> usize {
        DF2_DUMP_COUNTER.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn df2_dump_target_step() -> Option<usize> {
        static STEP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *STEP.get_or_init(|| std::env::var("DRAGHAENGINE_DFLASH2_DUMP_STEP").ok().and_then(|v| v.trim().parse::<usize>().ok()))
    }

    fn df2_dump_active(call_idx: usize) -> bool {
        df2_dump_target_step() == Some(call_idx)
    }

    fn df2_dump_bf16(rt: &CudaRuntimeApi, ptr: u64, elems: usize, tag: &str, stream: CudaStreamT) {
        let _ = std::fs::create_dir_all("/tmp/df2dump");
        let mut host = vec![0u8; elems * 2];
        let rc = unsafe { (rt.cuda_memcpy_async)(host.as_mut_ptr() as *mut c_void, ptr as *const c_void, host.len(), CUDA_MEMCPY_DEVICE_TO_HOST, stream) };
        if rt.check(rc, "df2_dump_bf16 memcpy_async").is_ok() {
            let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            if rt.check(rc, "df2_dump_bf16 sync").is_ok() {
                let _ = std::fs::write(format!("/tmp/df2dump/{tag}.bin"), &host);
            }
        }
    }
    fn gemm_linear(
        shims: &DFlash2ShimFns,
        x_ptr: u64,
        weight: &DFlash2Weight,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        stream: CudaStreamT,
        label: &str,
    ) -> Result<(), String> {
        match weight {
            DFlash2Weight::Bf16(w) => {
                let st = unsafe {
                    (shims.gemm_bf16_nt)(
                        x_ptr as *const u16,
                        w.ptr as *const u16,
                        std::ptr::null(),
                        out_ptr as *mut u16,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream,
                    )
                };
                shims.check(label, st)
            }
            DFlash2Weight::Fp8Row { fp8, scales } => {
                let gfn = shims.gemm_fp8_rowwise_nt.ok_or_else(|| {
                    "qwen_gemm_fp8_rowwise_nt missing from libdragha_engine_gemm_moe".to_string()
                })?;
                crate::device::cuda::vendor::qwen_shims::gemm_moe::run_with_oom_retry(
                    label,
                    || unsafe {
                        gfn(
                            x_ptr as *const u16,
                            fp8.ptr as *const u8,
                            scales.ptr as *const f32,
                            out_ptr as *mut c_void,
                            m as i32,
                            n as i32,
                            k as i32,
                            0, // BF16 output
                            stream,
                        )
                    },
                )
            }
            DFlash2Weight::Nvfp4 { fp4, bs, gs } => {
                let st = unsafe {
                    (shims.gemm_nvfp4_nt)(
                        x_ptr as *const u16,
                        fp4.ptr as *const u8,
                        bs.ptr as *const u8,
                        gs.ptr as *const f32,
                        out_ptr as *mut u16,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream,
                    )
                };
                shims.check(label, st)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_proj_prepare(
        shims: &DFlash2ShimFns,
        fuse_conv_prepare: bool,
        x_ptr: u64,
        proj_weight: &DFlash2Weight,
        base_kernel_ptr: u64,
        out_proj_ptr: u64,
        out_conv_ptr: u64,
        tokens: usize,
        hidden: usize,
        conv_proj_dim: usize,
        block_size: usize,
        taps: usize,
        group_size: usize,
        stream: CudaStreamT,
        label_tag: &str,
    ) -> Result<(), String> {
        if fuse_conv_prepare && !matches!(proj_weight, DFlash2Weight::Fp8Row { .. }) {
            match proj_weight {
                DFlash2Weight::Bf16(w) => {
                    let st = unsafe {
                        (shims.conv_proj_prepare_bf16)(
                            x_ptr as *const u16,
                            w.ptr as *const u16,
                            base_kernel_ptr as *const u16,
                            out_proj_ptr as *mut u16,
                            out_conv_ptr as *mut u16,
                            tokens as i32,
                            hidden as i32,
                            block_size as i32,
                            taps as i32,
                            group_size as i32,
                            stream,
                        )
                    };
                    shims.check(
                        &format!("qwen_dflash2_conv_proj_prepare_bf16({label_tag})"),
                        st,
                    )
                }
                DFlash2Weight::Nvfp4 { fp4, bs, gs } => {
                    let st = unsafe {
                        (shims.conv_proj_prepare_nvfp4)(
                            x_ptr as *const u16,
                            fp4.ptr as *const u8,
                            bs.ptr as *const u8,
                            gs.ptr as *const f32,
                            base_kernel_ptr as *const u16,
                            out_proj_ptr as *mut u16,
                            out_conv_ptr as *mut u16,
                            tokens as i32,
                            hidden as i32,
                            block_size as i32,
                            taps as i32,
                            group_size as i32,
                            stream,
                        )
                    };
                    shims.check(
                        &format!("qwen_dflash2_conv_proj_prepare_nvfp4({label_tag})"),
                        st,
                    )
                }
                DFlash2Weight::Fp8Row { .. } => unreachable!("handled by unfused branch"),
            }
        } else {
            gemm_linear(
                shims,
                x_ptr,
                proj_weight,
                out_proj_ptr,
                tokens,
                conv_proj_dim,
                hidden,
                stream,
                &format!("qwen_dflash2_gemm({label_tag}_conv_proj)"),
            )?;
            let st = unsafe {
                (shims.grouped_conv_prepare)(
                    x_ptr as *const u16,
                    out_proj_ptr as *const u16,
                    base_kernel_ptr as *const u16,
                    out_conv_ptr as *mut u16,
                    tokens as i32,
                    hidden as i32,
                    block_size as i32,
                    taps as i32,
                    group_size as i32,
                    stream,
                )
            };
            shims.check(
                &format!("qwen_dflash2_grouped_conv_prepare({label_tag})"),
                st,
            )
        }
    }

    /// Resident GPU DFlash 2 block speculative drafter.
    pub struct DFlash2CudaDrafter {
        pub config: DFlash2Config,
        pub shims: DFlash2ShimFns,
        num_state_slots: usize,
        fc_weight: DFlash2Weight,
        hidden_norm_weight: CudaBuffer,
        final_norm_weight: CudaBuffer,
        selector_hidden_proj: DFlash2Weight,
        selector_pred_codebook: CudaBuffer,
        selector_succ_codebook: CudaBuffer,
        layers: Vec<DFlash2LayerWeights>,
        kv_rings: Vec<DFlash2LayerKvRing>,
        slot_prefix_lens: Vec<i32>,
        slot_valid_starts: Vec<i32>,
        scratch: DFlash2Scratch,
        max_graph_batch: usize,
        fuse_conv_prepare: bool,
        draft_graphs: std::collections::HashMap<usize, CapturedDraftGraph>,
        draft_graph_disabled: bool,
        /// ModelOpt C4: Optional compact hot-vocab draft `lm_head` + `d2t` remap table.
        pub(in crate::model_executor::models::qwen4) hot_vocab: Option<crate::model_executor::models::qwen4::mtp::cuda_impl::MtpHotVocabHead>,
    }

    impl Drop for DFlash2CudaDrafter {
        fn drop(&mut self) {
            if self.draft_graphs.values().any(|g| g.exec != 0) {
                if let Ok(rt) = CudaRuntimeApi::load() {
                    for (_, g) in self.draft_graphs.drain() {
                        if g.exec != 0 {
                            let _ = unsafe {
                                (rt.cuda_graph_exec_destroy)(
                                    g.exec as crate::device::cuda::ffi::CudaGraphExecT,
                                )
                            };
                        }
                    }
                } else {
                    self.draft_graphs.clear();
                }
            }
        }
    }

    impl DFlash2CudaDrafter {
        /// Load `config.json` + `model.safetensors`, upload all 81 BF16 weights to GPU,
        /// and allocate per-layer sliding-window ring KV caches for `num_state_slots`.
        pub fn load(dir: &Path, device_id: i32, num_state_slots: usize) -> Result<Self, String> {
            if num_state_slots == 0 {
                return Err("DFlash2CudaDrafter num_state_slots must be positive".into());
            }
            let config = DFlash2Config::from_dir(dir)?;
            let rt = CudaRuntimeApi::load()?;
            let rc = unsafe { (rt.cuda_set_device)(device_id) };
            rt.check(rc, "cudaSetDevice(DFlash2CudaDrafter::load)")?;

            let shims = DFlash2ShimFns::load()?;
            let init_rc = unsafe { (shims.init)(device_id) };
            shims.check("qwen_dflash2_init", init_rc)?;

            let ckpt = SafetensorsCheckpoint::from_dir(dir)?;

            let h = config.hidden_size;
            let inter = config.intermediate_size;
            let q_dim = config.num_attention_heads * config.head_dim;
            let kv_dim = config.num_key_value_heads * config.head_dim;
            let aux_in_dim = config.target_layer_ids.len() * h;
            let num_groups = h / config.conv_group_size;
            let conv_proj_dim = 2 * config.conv_kernel_size * num_groups;

            let dflash2_fp8 = crate::environ::Envs::dragha_engine_dflash2_fp8();
            let nvfp4_weights = !dflash2_fp8 && use_nvfp4_weights();
            let all_nvfp4 = !dflash2_fp8 && use_all_nvfp4_weights(nvfp4_weights);
            // ModelOpt C1: when `DRAGHAENGINE_DFLASH2_FP8=1`, quantize the 5-layer QKV/O/MLP
            // projections (and `fc` when `aux_in_dim % 16 == 0`) to `Fp8Row`, while explicitly
            // keeping `attention_conv`, `mlp_conv`, `candidate_selector`, and `lm_head` BF16.
            let backbone_target = if dflash2_fp8 {
                DFlash2QuantTarget::Fp8Row
            } else if nvfp4_weights {
                DFlash2QuantTarget::Nvfp4
            } else {
                DFlash2QuantTarget::Bf16
            };
            let kv_target = if dflash2_fp8 {
                DFlash2QuantTarget::Fp8Row
            } else if all_nvfp4 {
                DFlash2QuantTarget::Nvfp4
            } else {
                DFlash2QuantTarget::Bf16
            };
            let aux_small_target = if dflash2_fp8 {
                DFlash2QuantTarget::Bf16
            } else if all_nvfp4 {
                DFlash2QuantTarget::Nvfp4
            } else {
                DFlash2QuantTarget::Bf16
            };
            if dflash2_fp8 {
                eprintln!(
                    "[qwen4-dflash2] C1 calibration-free FP8 backbone active: 5 layers QKV/O/MLP + fc in Fp8Row (conv, candidate_selector, lm_head kept BF16)"
                );
            }
            let fuse_qkv_mode = dflash2_fuse_qkv_mode();
            let fuse_conv_prepare = dflash2_fuse_conv_prepare();
            let max_graph_batch = dflash2_graph_max_batch();
            let fc_weight = upload_linear_weight(
                rt,
                &shims,
                &ckpt,
                "fc.weight",
                &[h, aux_in_dim],
                backbone_target,
            )?;
            let hidden_norm_weight = upload_bf16_tensor(&ckpt, "hidden_norm.weight", &[h])?;
            let final_norm_weight = upload_bf16_tensor(&ckpt, "norm.weight", &[h])?;
            let selector_hidden_proj = upload_linear_weight(
                rt,
                &shims,
                &ckpt,
                "candidate_selector.hidden_projection.weight",
                &[config.selector_rank, h],
                aux_small_target,
            )?;
            let selector_pred_codebook = upload_bf16_tensor(
                &ckpt,
                "candidate_selector.predecessor_codebook",
                &[config.vocab_size, config.selector_rank],
            )?;
            let selector_succ_codebook = upload_bf16_tensor(
                &ckpt,
                "candidate_selector.successor_codebook",
                &[config.vocab_size, config.selector_rank],
            )?;

            let mut layers = Vec::with_capacity(config.num_hidden_layers);
            let mut kv_rings = Vec::with_capacity(config.num_hidden_layers);
            let ring_bytes = num_state_slots
                .checked_mul(config.sliding_window)
                .and_then(|n| n.checked_mul(kv_dim))
                .and_then(|n| n.checked_mul(2))
                .ok_or("DFlash2 KV ring byte size overflow")?;

            for l in 0..config.num_hidden_layers {
                let pfx = format!("layers.{l}");
                let input_layernorm =
                    upload_bf16_tensor(&ckpt, &format!("{pfx}.input_layernorm.weight"), &[h])?;
                let post_attention_layernorm = upload_bf16_tensor(
                    &ckpt,
                    &format!("{pfx}.post_attention_layernorm.weight"),
                    &[h],
                )?;
                let attn_conv_base = upload_bf16_tensor(
                    &ckpt,
                    &format!("{pfx}.attention_conv.base_kernel"),
                    &[2, config.conv_kernel_size, h],
                )?;
                let attn_conv_proj = upload_linear_weight(
                    rt,
                    &shims,
                    &ckpt,
                    &format!("{pfx}.attention_conv.kernel_projection.weight"),
                    &[conv_proj_dim, h],
                    aux_small_target,
                )?;
                let mlp_conv_base = upload_bf16_tensor(
                    &ckpt,
                    &format!("{pfx}.mlp_conv.base_kernel"),
                    &[2, config.conv_kernel_size, h],
                )?;
                let mlp_conv_proj = upload_linear_weight(
                    rt,
                    &shims,
                    &ckpt,
                    &format!("{pfx}.mlp_conv.kernel_projection.weight"),
                    &[conv_proj_dim, h],
                    aux_small_target,
                )?;
                let eff_q_target = if h.is_multiple_of(16) {
                    backbone_target
                } else {
                    DFlash2QuantTarget::Bf16
                };
                let eff_kv_target = if h.is_multiple_of(16) {
                    kv_target
                } else {
                    DFlash2QuantTarget::Bf16
                };
                let qkv_aligned = eff_q_target != DFlash2QuantTarget::Nvfp4
                    || ((q_dim * (h / 2)).is_multiple_of(16)
                        && (q_dim * (h / 16)).is_multiple_of(2));
                let qkv = match fuse_qkv_mode {
                    FuseQkvMode::Qkv if eff_q_target == eff_kv_target && qkv_aligned => {
                        let mut qkv_bytes = read_bf16_bytes(
                            &ckpt,
                            &format!("{pfx}.self_attn.q_proj.weight"),
                            &[q_dim, h],
                        )?;
                        let k_bytes = read_bf16_bytes(
                            &ckpt,
                            &format!("{pfx}.self_attn.k_proj.weight"),
                            &[kv_dim, h],
                        )?;
                        let v_bytes = read_bf16_bytes(
                            &ckpt,
                            &format!("{pfx}.self_attn.v_proj.weight"),
                            &[kv_dim, h],
                        )?;
                        qkv_bytes.extend_from_slice(&k_bytes);
                        qkv_bytes.extend_from_slice(&v_bytes);
                        let qkv_bf16 = CudaBuffer::from_host_bytes(&qkv_bytes)?;
                        let weight = quantize_bf16_buf(
                            rt,
                            &shims,
                            qkv_bf16,
                            q_dim + 2 * kv_dim,
                            h,
                            eff_q_target,
                        )?;
                        DFlash2QkvWeights::FusedQkv {
                            weight,
                            q_dim,
                            hidden: h,
                        }
                    }
                    FuseQkvMode::Qkv | FuseQkvMode::KvOnly => {
                        let q_proj = upload_linear_weight(
                            rt,
                            &shims,
                            &ckpt,
                            &format!("{pfx}.self_attn.q_proj.weight"),
                            &[q_dim, h],
                            backbone_target,
                        )?;
                        let mut kv_bytes = read_bf16_bytes(
                            &ckpt,
                            &format!("{pfx}.self_attn.k_proj.weight"),
                            &[kv_dim, h],
                        )?;
                        let v_bytes = read_bf16_bytes(
                            &ckpt,
                            &format!("{pfx}.self_attn.v_proj.weight"),
                            &[kv_dim, h],
                        )?;
                        kv_bytes.extend_from_slice(&v_bytes);
                        let kv_bf16 = CudaBuffer::from_host_bytes(&kv_bytes)?;
                        let kv_proj = quantize_bf16_buf(
                            rt,
                            &shims,
                            kv_bf16,
                            2 * kv_dim,
                            h,
                            kv_target,
                        )?;
                        DFlash2QkvWeights::SplitQAndKv { q_proj, kv_proj }
                    }
                    FuseQkvMode::Off => {
                        let q_proj = upload_linear_weight(
                            rt,
                            &shims,
                            &ckpt,
                            &format!("{pfx}.self_attn.q_proj.weight"),
                            &[q_dim, h],
                            backbone_target,
                        )?;
                        let k_proj = upload_linear_weight(
                            rt,
                            &shims,
                            &ckpt,
                            &format!("{pfx}.self_attn.k_proj.weight"),
                            &[kv_dim, h],
                            kv_target,
                        )?;
                        let v_proj = upload_linear_weight(
                            rt,
                            &shims,
                            &ckpt,
                            &format!("{pfx}.self_attn.v_proj.weight"),
                            &[kv_dim, h],
                            kv_target,
                        )?;
                        DFlash2QkvWeights::Unfused {
                            q_proj,
                            k_proj,
                            v_proj,
                        }
                    }
                };
                let o_proj = upload_linear_weight(
                    rt,
                    &shims,
                    &ckpt,
                    &format!("{pfx}.self_attn.o_proj.weight"),
                    &[h, q_dim],
                    backbone_target,
                )?;
                let q_norm = upload_bf16_tensor(
                    &ckpt,
                    &format!("{pfx}.self_attn.q_norm.weight"),
                    &[config.head_dim],
                )?;
                let k_norm = upload_bf16_tensor(
                    &ckpt,
                    &format!("{pfx}.self_attn.k_norm.weight"),
                    &[config.head_dim],
                )?;

                // Concatenate gate_proj + up_proj into [2 * intermediate_size, hidden_size]
                // so a single GEMM feeds qwen_dflash2_swiglu_bf16 directly.
                let mut gate_up_bytes =
                    read_bf16_bytes(&ckpt, &format!("{pfx}.mlp.gate_proj.weight"), &[inter, h])?;
                let up_bytes =
                    read_bf16_bytes(&ckpt, &format!("{pfx}.mlp.up_proj.weight"), &[inter, h])?;
                gate_up_bytes.extend_from_slice(&up_bytes);
                let gate_up_bf16 = CudaBuffer::from_host_bytes(&gate_up_bytes)?;
                let gate_up_proj = quantize_bf16_buf(
                    rt,
                    &shims,
                    gate_up_bf16,
                    2 * inter,
                    h,
                    backbone_target,
                )?;

                let down_proj = upload_linear_weight(
                    rt,
                    &shims,
                    &ckpt,
                    &format!("{pfx}.mlp.down_proj.weight"),
                    &[h, inter],
                    backbone_target,
                )?;

                layers.push(DFlash2LayerWeights {
                    input_layernorm,
                    post_attention_layernorm,
                    attn_conv_base,
                    attn_conv_proj,
                    mlp_conv_base,
                    mlp_conv_proj,
                    qkv,
                    o_proj,
                    q_norm,
                    k_norm,
                    gate_up_proj,
                    down_proj,
                });

                kv_rings.push(DFlash2LayerKvRing {
                    k_ring: CudaBuffer::alloc_bytes(ring_bytes)?,
                    v_ring: CudaBuffer::alloc_bytes(ring_bytes)?,
                });
            }

            let mut drafter = Self {
                config,
                shims,
                num_state_slots,
                fc_weight,
                hidden_norm_weight,
                final_norm_weight,
                selector_hidden_proj,
                selector_pred_codebook,
                selector_succ_codebook,
                layers,
                kv_rings,
                slot_prefix_lens: vec![0; num_state_slots],
                slot_valid_starts: vec![-1; num_state_slots],
                scratch: DFlash2Scratch::default(),
                max_graph_batch,
                fuse_conv_prepare,
                draft_graphs: std::collections::HashMap::new(),
                draft_graph_disabled: false,
                hot_vocab: None,
            };
            drafter.prealloc_decode_scratch(max_graph_batch.max(1))?;
            Ok(drafter)
        }

        /// Attach a ModelOpt C4 frequency-calibrated compact draft `lm_head` (`d2t.bin` / `d2t.json`).
        pub(in crate::model_executor::models::qwen4) fn attach_hot_vocab(
            &mut self,
            path: &Path,
            target_lm_head: &crate::model_executor::models::qwen4::cuda_backend::cuda_impl::DeviceLinearWeight,
            cfg: &crate::model_executor::models::qwen4::config::Qwen4TextConfig,
            ckpt: &SafetensorsCheckpoint,
            shims: &crate::model_executor::models::qwen4::cuda_backend::cuda_impl::Qwen4CudaShimFns,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let map = match crate::model_executor::models::qwen4::mtp::load_draft_vocab_for_attach(
                path,
                self.config.vocab_size,
            ) {
                crate::model_executor::models::qwen4::mtp::DraftVocabLoadOutcome::Ready(map) => map,
                crate::model_executor::models::qwen4::mtp::DraftVocabLoadOutcome::Fallback(reason) => {
                    eprintln!(
                        "[qwen4-dflash2] WARN draft vocab unavailable at {} ({reason}); falling back to full-vocab draft lm_head/selector",
                        path.display()
                    );
                    return Ok(());
                }
            };
            if self.shims.remap_ids_i32.is_none() {
                eprintln!(
                    "[qwen4-dflash2] WARN qwen_remap_ids_i32 missing from libdragha_engine_ops; draft vocab {} disabled, falling back to full-vocab draft lm_head/selector",
                    path.display()
                );
                return Ok(());
            }
            let draft_v = map.draft_vocab_size;
            let head = match crate::model_executor::models::qwen4::mtp::cuda_impl::MtpHotVocabHead::build_from_target(
                map,
                target_lm_head,
                cfg.hidden_size,
                ckpt,
                shims,
                stream,
            ) {
                Ok(head) => head,
                Err(err)
                    if !crate::model_executor::models::qwen4::mtp::draft_vocab_attach_error_is_fatal(
                        &err,
                    ) =>
                {
                    eprintln!(
                        "[qwen4-dflash2] WARN draft vocab {} could not be attached ({err}); falling back to full-vocab draft lm_head/selector",
                        path.display()
                    );
                    return Ok(());
                }
                Err(err) => return Err(err),
            };
            let head_mib = head.lm_head.byte_len() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[qwen4-dflash2] C4 hot-vocab draft lm_head active: path={} draft_V={}/{} ({head_mib:.1} MiB)",
                path.display(),
                draft_v,
                self.config.vocab_size,
            );
            self.hot_vocab = Some(head);
            self.scratch.decode_gen = self.scratch.decode_gen.wrapping_add(1);
            Ok(())
        }

        fn block_attn_ws_bytes_for(&self, batch: usize) -> Result<usize, String> {
            let mut ws_i64 = 0i64;
            let st = unsafe {
                (self.shims.block_attn_workspace_bytes)(
                    batch as i32,
                    self.config.block_size as i32,
                    self.config.num_attention_heads as i32,
                    self.config.num_key_value_heads as i32,
                    self.config.head_dim as i32,
                    self.config.sliding_window as i32,
                    &mut ws_i64 as *mut i64,
                )
            };
            self.shims.check("qwen_dflash2_block_attn_workspace_bytes", st)?;
            Ok(ws_i64.max(16) as usize)
        }

        fn lm_head_ws_bytes_for(&self, total_draft: usize) -> Result<usize, String> {
            let mut ws_i64 = 0i64;
            let st = unsafe {
                (self.shims.lm_head_topk16_workspace_bytes)(
                    total_draft as i32,
                    self.config.vocab_size as i32,
                    &mut ws_i64 as *mut i64,
                )
            };
            self.shims
                .check("qwen_dflash2_lm_head_topk16_workspace_bytes", st)?;
            // Add 4 KiB headroom so argmax fallback tmp_ids/tmp_vals also fit without realloc.
            Ok((ws_i64.max(16) as usize) + 4096)
        }

        fn prealloc_decode_scratch(&mut self, max_batch: usize) -> Result<(), String> {
            let batch = max_batch.max(1);
            let h = self.config.hidden_size;
            let inter = self.config.intermediate_size;
            let q_dim = self.config.num_attention_heads * self.config.head_dim;
            let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
            let conv_proj_dim =
                2 * self.config.conv_kernel_size * (h / self.config.conv_group_size);
            let total_tokens = batch * self.config.block_size;
            let total_draft = batch * (self.config.block_size - 1);

            let mut max_attn_ws = 16usize;
            for b in 1..=batch {
                max_attn_ws = max_attn_ws.max(self.block_attn_ws_bytes_for(b)?);
            }
            let max_lm_ws = self.lm_head_ws_bytes_for(total_draft)?;

            let gen = &mut self.scratch.decode_gen;
            ensure_buf_tracked(&mut self.scratch.block_token_ids, total_tokens * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.block_positions, total_tokens * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.prefix_lens, batch * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.valid_starts, batch * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.slot_ids, batch * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.anchor_ids, batch * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.residual, total_tokens * h * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.h, total_tokens * h * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.conv_proj, total_tokens * conv_proj_dim * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.conv_in, total_tokens * h * 2, gen)?;
            ensure_buf_tracked(
                &mut self.scratch.qkv,
                total_tokens * (q_dim + 2 * kv_dim) * 2,
                gen,
            )?;
            ensure_buf_tracked(&mut self.scratch.q, total_tokens * q_dim * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.k, total_tokens * kv_dim * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.v, total_tokens * kv_dim * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.attn_out, total_tokens * q_dim * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.o, total_tokens * h * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.gate_up, total_tokens * 2 * inter * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.mlp_mid, total_tokens * inter * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.draft_h, total_draft * h * 2, gen)?;
            ensure_buf_tracked(&mut self.scratch.cand_ids, total_draft * 16 * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.cand_vals, total_draft * 16 * 4, gen)?;
            ensure_buf_tracked(
                &mut self.scratch.h_proj,
                total_draft * self.config.selector_rank * 2,
                gen,
            )?;
            ensure_buf_tracked(&mut self.scratch.draft_out, total_draft * 4, gen)?;
            ensure_buf_tracked(&mut self.scratch.block_attn_ws, max_attn_ws, gen)?;
            ensure_buf_tracked(&mut self.scratch.lm_head_ws, max_lm_ws, gen)?;
            Ok(())
        }

        pub fn target_layer_ids(&self) -> &[usize] {
            &self.config.target_layer_ids
        }

        pub fn block_size(&self) -> usize {
            self.config.block_size
        }

        pub fn reset_slot(&mut self, slot_id: usize) {
            if let Some(len) = self.slot_prefix_lens.get_mut(slot_id) {
                *len = 0;
            }
            if let Some(start) = self.slot_valid_starts.get_mut(slot_id) {
                *start = -1;
            }
        }

        pub fn set_slot_prefix_len(&mut self, slot_id: usize, len: i32) {
            if let Some(slot) = self.slot_prefix_lens.get_mut(slot_id) {
                *slot = len.max(0);
            }
        }

        pub fn slot_prefix_len(&self, slot_id: usize) -> i32 {
            self.slot_prefix_lens.get(slot_id).copied().unwrap_or(0)
        }

        pub fn slot_valid_start(&self, slot_id: usize) -> i32 {
            self.slot_valid_starts.get(slot_id).copied().unwrap_or(-1)
        }

        /// Snapshot one slot's DFlash 2 KV ring across all draft layers to host memory.
        pub fn snapshot_ring_slot(
            &self,
            slot_id: usize,
            stream: CudaStreamT,
        ) -> Result<Option<DFlash2RingSnapshot>, String> {
            if slot_id >= self.num_state_slots {
                return Ok(None);
            }
            let prefix_len = self.slot_prefix_lens[slot_id];
            let valid_start = self.slot_valid_starts[slot_id];
            if valid_start < 0 || prefix_len <= valid_start {
                return Ok(None);
            }
            let slot_bytes = self.config.sliding_window
                * self.config.num_key_value_heads
                * self.config.head_dim
                * 2;
            let byte_off = (slot_id * slot_bytes) as u64;
            let rt = CudaRuntimeApi::load()?;
            let mut layers = Vec::with_capacity(self.kv_rings.len());
            for ring in &self.kv_rings {
                let mut k_bytes = vec![0u8; slot_bytes];
                let mut v_bytes = vec![0u8; slot_bytes];
                let rc = unsafe {
                    (rt.cuda_memcpy_async)(
                        k_bytes.as_mut_ptr() as *mut c_void,
                        (ring.k_ring.ptr + byte_off) as *const c_void,
                        slot_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                };
                rt.check(rc, "dflash2 snapshot_ring_slot k_ring D2H")?;
                let rc = unsafe {
                    (rt.cuda_memcpy_async)(
                        v_bytes.as_mut_ptr() as *mut c_void,
                        (ring.v_ring.ptr + byte_off) as *const c_void,
                        slot_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                };
                rt.check(rc, "dflash2 snapshot_ring_slot v_ring D2H")?;
                layers.push((k_bytes, v_bytes));
            }
            let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(rc, "dflash2 snapshot_ring_slot stream sync")?;
            Ok(Some(DFlash2RingSnapshot {
                prefix_len,
                valid_start,
                layers,
            }))
        }

        /// Restore a previously snapshotted DFlash 2 KV ring into `slot_id`.
        pub fn restore_ring_slot(
            &mut self,
            slot_id: usize,
            snap: &DFlash2RingSnapshot,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            if slot_id >= self.num_state_slots {
                return Err(format!(
                    "restore_ring_slot slot_id ({slot_id}) >= num_state_slots ({})",
                    self.num_state_slots
                ));
            }
            if snap.layers.len() != self.kv_rings.len() {
                return Err(format!(
                    "restore_ring_slot layer count mismatch: got {}, expected {}",
                    snap.layers.len(),
                    self.kv_rings.len()
                ));
            }
            let slot_bytes = self.config.sliding_window
                * self.config.num_key_value_heads
                * self.config.head_dim
                * 2;
            for (l, (k_bytes, v_bytes)) in snap.layers.iter().enumerate() {
                if k_bytes.len() != slot_bytes || v_bytes.len() != slot_bytes {
                    return Err(format!(
                        "restore_ring_slot layer {l} byte len mismatch: k={}, v={}, expected {slot_bytes}",
                        k_bytes.len(),
                        v_bytes.len()
                    ));
                }
            }
            let byte_off = (slot_id * slot_bytes) as u64;
            let rt = CudaRuntimeApi::load()?;
            for (ring, (k_bytes, v_bytes)) in self.kv_rings.iter().zip(snap.layers.iter()) {
                h2d_slice_async(
                    rt,
                    ring.k_ring.ptr + byte_off,
                    k_bytes,
                    stream,
                    "dflash2 restore_ring_slot k_ring H2D",
                )?;
                h2d_slice_async(
                    rt,
                    ring.v_ring.ptr + byte_off,
                    v_bytes,
                    stream,
                    "dflash2 restore_ring_slot v_ring H2D",
                )?;
            }
            self.slot_prefix_lens[slot_id] = snap.prefix_len;
            self.slot_valid_starts[slot_id] = snap.valid_start;
            Ok(())
        }

        /// Copy target layer hidden states `[tokens, hidden]` into auxiliary capture
        /// buffer `[tokens, target_layer_ids.len() * hidden]` at `slot_idx`.
        pub fn copy_target_aux_slot(
            &self,
            src_hidden_ptr: u64,
            dst_aux_ptr: u64,
            tokens: usize,
            slot_idx: usize,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            if tokens == 0 {
                return Ok(());
            }
            let num_slots = self.config.target_layer_ids.len();
            if slot_idx >= num_slots {
                return Err(format!(
                    "copy_target_aux_slot slot_idx ({slot_idx}) >= target_layer_ids.len() ({num_slots})"
                ));
            }
            let status = unsafe {
                (self.shims.copy_aux_slot_bf16)(
                    src_hidden_ptr as *const u16,
                    dst_aux_ptr as *mut u16,
                    tokens as i32,
                    self.config.hidden_size as i32,
                    num_slots as i32,
                    slot_idx as i32,
                    stream,
                )
            };
            self.shims.check("qwen_dflash2_copy_aux_slot_bf16", status)
        }

        /// Project captured target auxiliary hidden states `[T, num_target_layers * hidden]`
        /// through `fc` + `hidden_norm`, compute per-layer K/V, and append into the
        /// sliding-window ring KV caches (fusing `k_norm` + NeoX RoPE).
        pub fn append_target_aux(
            &mut self,
            aux_hidden_ptr: u64,
            positions_host: &[i32],
            seq_ids_host: &[i32],
            slot_ids_host: &[i32],
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let total_tokens = positions_host.len();
            if total_tokens == 0 {
                return Ok(());
            }
            if !seq_ids_host.is_empty() && seq_ids_host.len() != total_tokens {
                return Err(format!(
                    "append_target_aux seq_ids_host len ({}) != positions_host len ({total_tokens})",
                    seq_ids_host.len()
                ));
            }
            // Validate slot IDs on host before launching GPU kernels.
            for t in 0..total_tokens {
                if positions_host[t] < 0 {
                    continue;
                }
                let s = if seq_ids_host.is_empty() {
                    0usize
                } else {
                    let sv = seq_ids_host[t];
                    if sv < 0 {
                        return Err(format!("append_target_aux negative seq_id {sv}"));
                    }
                    sv as usize
                };
                let slot = if slot_ids_host.is_empty() {
                    s
                } else {
                    let &sl = slot_ids_host.get(s).ok_or_else(|| {
                        format!(
                            "append_target_aux seq_id {s} out of range for slot_ids_host len {}",
                            slot_ids_host.len()
                        )
                    })?;
                    if sl < 0 {
                        return Err(format!("append_target_aux negative slot_id {sl}"));
                    }
                    sl as usize
                };
                if slot >= self.num_state_slots {
                    return Err(format!(
                        "append_target_aux slot {slot} >= num_state_slots {}",
                        self.num_state_slots
                    ));
                }
            }

            let rt = CudaRuntimeApi::load()?;
            let aux_dump_max = std::env::var("DRAGHAENGINE_DFLASH2_DUMP_AUX")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if aux_dump_max > 0 && total_tokens <= aux_dump_max && total_tokens > 0 {
                static AUX_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = AUX_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let aux_dim = self.config.target_layer_ids.len() * self.config.hidden_size;
                df2_dump_bf16(rt, aux_hidden_ptr, total_tokens * aux_dim, &format!("aux_{n}"), stream);
                let _ = std::fs::create_dir_all("/tmp/df2dump");
                let meta = format!("positions={positions_host:?}\nseq_ids={seq_ids_host:?}\nslot_ids={slot_ids_host:?}\n");
                let _ = std::fs::write(format!("/tmp/df2dump/aux_{n}.txt"), meta);
            }
            let h = self.config.hidden_size;
            let aux_in_dim = self.config.target_layer_ids.len() * h;
            let kv_heads = self.config.num_key_value_heads;
            let head_dim = self.config.head_dim;
            let kv_dim = kv_heads * head_dim;

            let d_slot_ids_ptr = if slot_ids_host.is_empty() {
                std::ptr::null()
            } else {
                let p = ensure_buf(&mut self.scratch.aux_slot_ids, slot_ids_host.len() * 4)?;
                h2d_slice_async(rt, p, slot_ids_host, stream, "dflash2 aux slot_ids H2D")?;
                p as *const i32
            };

            let chunk_cap = total_tokens.min(APPEND_CHUNK_TOKENS);
            let d_fc_out = ensure_buf(&mut self.scratch.aux_fc_out, chunk_cap * h * 2)?;
            let d_kv = ensure_buf(&mut self.scratch.aux_kv, chunk_cap * 2 * kv_dim * 2)?;
            let d_k = ensure_buf(&mut self.scratch.aux_k, chunk_cap * kv_dim * 2)?;
            let d_v = ensure_buf(&mut self.scratch.aux_v, chunk_cap * kv_dim * 2)?;
            let d_pos = ensure_buf(&mut self.scratch.aux_positions, chunk_cap * 4)?;
            let d_seq = if seq_ids_host.is_empty() {
                0u64
            } else {
                ensure_buf(&mut self.scratch.aux_seq_ids, chunk_cap * 4)?
            };

            let mut offset = 0usize;
            while offset < total_tokens {
                let chunk = (total_tokens - offset).min(APPEND_CHUNK_TOKENS);
                let aux_chunk_ptr = aux_hidden_ptr + (offset * aux_in_dim * 2) as u64;

                h2d_slice_async(
                    rt,
                    d_pos,
                    &positions_host[offset..offset + chunk],
                    stream,
                    "dflash2 aux positions H2D",
                )?;
                let d_seq_ptr = if seq_ids_host.is_empty() {
                    std::ptr::null()
                } else {
                    h2d_slice_async(
                        rt,
                        d_seq,
                        &seq_ids_host[offset..offset + chunk],
                        stream,
                        "dflash2 aux seq_ids H2D",
                    )?;
                    d_seq as *const i32
                };

                // 1. fc: [chunk, aux_in_dim] @ fc.weight^T -> [chunk, hidden]
                gemm_linear(
                    &self.shims,
                    aux_chunk_ptr,
                    &self.fc_weight,
                    d_fc_out,
                    chunk,
                    h,
                    aux_in_dim,
                    stream,
                    "qwen_dflash2_gemm(fc)",
                )?;

                // 2. hidden_norm in-place
                let st = unsafe {
                    (self.shims.rmsnorm_bf16)(
                        d_fc_out as *const u16,
                        self.hidden_norm_weight.ptr as *const u16,
                        d_fc_out as *mut u16,
                        chunk as i32,
                        h as i32,
                        self.config.rms_norm_eps,
                        stream,
                    )
                };
                self.shims.check("qwen_dflash2_rmsnorm_bf16(hidden_norm)", st)?;

                // 3. Per-layer kv_proj (or separate k_proj + v_proj) -> kv_ring_append (fuses k_norm + NeoX RoPE)
                for l in 0..self.config.num_hidden_layers {
                    let layer = &self.layers[l];
                    let ring = &self.kv_rings[l];

                    match &layer.qkv {
                        DFlash2QkvWeights::FusedQkv {
                            weight,
                            q_dim,
                            hidden,
                        } => {
                            match weight {
                                DFlash2Weight::Bf16(w) => {
                                    let kv_w_ptr = w.ptr + (q_dim * hidden * 2) as u64;
                                    let st = unsafe {
                                        (self.shims.gemm_bf16_nt)(
                                            d_fc_out as *const u16,
                                            kv_w_ptr as *const u16,
                                            std::ptr::null(),
                                            d_kv as *mut u16,
                                            chunk as i32,
                                            (2 * kv_dim) as i32,
                                            h as i32,
                                            stream,
                                        )
                                    };
                                    self.shims
                                        .check("qwen_dflash2_gemm_bf16_nt(aux fused kv_proj)", st)?;
                                }
                                DFlash2Weight::Fp8Row { fp8, scales } => {
                                    let gfn = self.shims.gemm_fp8_rowwise_nt.ok_or_else(|| {
                                        "qwen_gemm_fp8_rowwise_nt missing from libdragha_engine_gemm_moe"
                                            .to_string()
                                    })?;
                                    let kv_fp8_ptr = fp8.ptr + (q_dim * hidden) as u64;
                                    let kv_sc_ptr = scales.ptr + (q_dim * 4) as u64;
                                    crate::device::cuda::vendor::qwen_shims::gemm_moe::run_with_oom_retry(
                                        "qwen_gemm_fp8_rowwise_nt(dflash2 aux fused kv_proj)",
                                        || unsafe {
                                            gfn(
                                                d_fc_out as *const u16,
                                                kv_fp8_ptr as *const u8,
                                                kv_sc_ptr as *const f32,
                                                d_kv as *mut c_void,
                                                chunk as i32,
                                                (2 * kv_dim) as i32,
                                                h as i32,
                                                0, // BF16 output
                                                stream,
                                            )
                                        },
                                    )?;
                                }
                                DFlash2Weight::Nvfp4 { fp4, bs, gs } => {
                                    let kv_fp4_ptr = fp4.ptr + (q_dim * (hidden / 2)) as u64;
                                    let kv_bs_ptr = bs.ptr + (q_dim * (hidden / 16)) as u64;
                                    let kv_gs_ptr = gs.ptr + (q_dim * 4) as u64;
                                    let st = unsafe {
                                        (self.shims.gemm_nvfp4_nt)(
                                            d_fc_out as *const u16,
                                            kv_fp4_ptr as *const u8,
                                            kv_bs_ptr as *const u8,
                                            kv_gs_ptr as *const f32,
                                            d_kv as *mut u16,
                                            chunk as i32,
                                            (2 * kv_dim) as i32,
                                            h as i32,
                                            stream,
                                        )
                                    };
                                    self.shims
                                        .check("qwen_dflash2_gemm_nvfp4_nt(aux fused kv_proj)", st)?;
                                }
                            }
                            let st = unsafe {
                                (self.shims.kv_ring_append_strided_bf16)(
                                    d_kv as *const u16,
                                    (2 * kv_dim) as i32,
                                    (d_kv + (kv_dim * 2) as u64) as *const u16,
                                    (2 * kv_dim) as i32,
                                    layer.k_norm.ptr as *const u16,
                                    d_pos as *const i32,
                                    d_seq_ptr,
                                    d_slot_ids_ptr,
                                    ring.k_ring.ptr as *mut u16,
                                    ring.v_ring.ptr as *mut u16,
                                    chunk as i32,
                                    kv_heads as i32,
                                    head_dim as i32,
                                    head_dim as i32,
                                    self.config.sliding_window as i32,
                                    self.config.rope_theta,
                                    self.config.rms_norm_eps,
                                    stream,
                                )
                            };
                            self.shims
                                .check("qwen_dflash2_kv_ring_append_strided_bf16", st)?;
                        }
                        DFlash2QkvWeights::SplitQAndKv { kv_proj, .. } => {
                            gemm_linear(
                                &self.shims,
                                d_fc_out,
                                kv_proj,
                                d_kv,
                                chunk,
                                2 * kv_dim,
                                h,
                                stream,
                                "qwen_dflash2_gemm(aux kv_proj)",
                            )?;
                            let st = unsafe {
                                (self.shims.kv_ring_append_strided_bf16)(
                                    d_kv as *const u16,
                                    (2 * kv_dim) as i32,
                                    (d_kv + (kv_dim * 2) as u64) as *const u16,
                                    (2 * kv_dim) as i32,
                                    layer.k_norm.ptr as *const u16,
                                    d_pos as *const i32,
                                    d_seq_ptr,
                                    d_slot_ids_ptr,
                                    ring.k_ring.ptr as *mut u16,
                                    ring.v_ring.ptr as *mut u16,
                                    chunk as i32,
                                    kv_heads as i32,
                                    head_dim as i32,
                                    head_dim as i32,
                                    self.config.sliding_window as i32,
                                    self.config.rope_theta,
                                    self.config.rms_norm_eps,
                                    stream,
                                )
                            };
                            self.shims
                                .check("qwen_dflash2_kv_ring_append_strided_bf16", st)?;
                        }
                        DFlash2QkvWeights::Unfused { k_proj, v_proj, .. } => {
                            gemm_linear(
                                &self.shims,
                                d_fc_out,
                                k_proj,
                                d_k,
                                chunk,
                                kv_dim,
                                h,
                                stream,
                                "qwen_dflash2_gemm(aux k_proj)",
                            )?;
                            gemm_linear(
                                &self.shims,
                                d_fc_out,
                                v_proj,
                                d_v,
                                chunk,
                                kv_dim,
                                h,
                                stream,
                                "qwen_dflash2_gemm(aux v_proj)",
                            )?;
                            let st = unsafe {
                                (self.shims.kv_ring_append_bf16)(
                                    d_k as *const u16,
                                    d_v as *const u16,
                                    layer.k_norm.ptr as *const u16,
                                    d_pos as *const i32,
                                    d_seq_ptr,
                                    d_slot_ids_ptr,
                                    ring.k_ring.ptr as *mut u16,
                                    ring.v_ring.ptr as *mut u16,
                                    chunk as i32,
                                    kv_heads as i32,
                                    head_dim as i32,
                                    head_dim as i32,
                                    self.config.sliding_window as i32,
                                    self.config.rope_theta,
                                    self.config.rms_norm_eps,
                                    stream,
                                )
                            };
                            self.shims.check("qwen_dflash2_kv_ring_append_bf16", st)?;
                        }
                    }
                }

                offset += chunk;
            }

            // Update tracked prefix lengths & per-slot valid ring start floor.
            // Floor valid_start at min_p only on fresh slots (after reset) or
            // genuine forward gaps (min_p > prev_len: warm prefill delta or
            // tail-sliced prefill) so block attention never reads stale ring
            // entries. Overlap/contiguous appends must NOT move the floor:
            // verify commits re-append the anchor token (min_p = prev_len - 1),
            // and flooring there would discard all ring history before the
            // anchor on every step (the acceptance-collapse bug).
            let mut touched: Vec<(usize, i32, i32)> = Vec::new();
            for t in 0..total_tokens {
                let p = positions_host[t];
                if p < 0 {
                    continue;
                }
                let s = if seq_ids_host.is_empty() {
                    0usize
                } else {
                    seq_ids_host[t] as usize
                };
                let slot = if slot_ids_host.is_empty() {
                    s
                } else {
                    slot_ids_host[s] as usize
                };
                if let Some(entry) = touched.iter_mut().find(|e| e.0 == slot) {
                    entry.1 = entry.1.min(p);
                    entry.2 = entry.2.max(p);
                } else {
                    touched.push((slot, p, p));
                }
            }
            for (slot, min_p, max_p) in touched {
                let prev_len = self.slot_prefix_lens[slot];
                let next_len = max_p.saturating_add(1);
                let valid_before = self.slot_valid_starts[slot];
                if self.slot_valid_starts[slot] < 0 || min_p > prev_len {
                    self.slot_valid_starts[slot] = min_p;
                }
                self.slot_prefix_lens[slot] = next_len;
                if std::env::var("DRAGHAENGINE_DFLASH2_TRACE_ALIGN").is_ok() {
                    eprintln!("[df2-append] slot={slot} prev_len={prev_len} min_p={min_p} max_p={max_p} valid {valid_before}->{} next_len={next_len}", self.slot_valid_starts[slot]);
                }
            }

            Ok(())
        }

        /// Launch all draft kernels (steps 1-7 of `draft_block_greedy`): embedding gather,
        /// 5 decoder layers, draft slice, fused lm_head top-16/argmax + selector walk.
        /// Extracted so `draft_block_greedy` can capture it into per-batch CUDA Graphs (`1..=max_graph_batch`).
        #[allow(clippy::too_many_arguments)]
        fn draft_kernels(
            &self,
            embedding_ptr: u64,
            lm_head: &DFlash2LmHeadRef,
            d_block_token_ids: u64,
            d_block_positions: u64,
            d_prefix_lens: u64,
            d_valid_starts: u64,
            d_slot_ids: u64,
            d_anchor_ids: u64,
            d_residual: u64,
            d_h: u64,
            d_conv_proj: u64,
            d_conv_in: u64,
            d_qkv: u64,
            d_q: u64,
            d_k: u64,
            d_v: u64,
            d_attn_out: u64,
            d_o: u64,
            d_gate_up: u64,
            d_mlp_mid: u64,
            d_draft_h: u64,
            d_cand_ids: u64,
            d_cand_vals: u64,
            d_h_proj: u64,
            d_draft_out: u64,
            d_block_attn_ws: u64,
            block_attn_ws_bytes: usize,
            d_lm_head_ws: u64,
            lm_head_ws_bytes: usize,
            batch: usize,
            stream: CudaStreamT,
        ) -> Result<(), String> {
            let h = self.config.hidden_size;
            let inter = self.config.intermediate_size;
            let q_heads = self.config.num_attention_heads;
            let kv_heads = self.config.num_key_value_heads;
            let head_dim = self.config.head_dim;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let block_size = self.config.block_size;
            let num_draft = block_size - 1;
            let total_tokens = batch * block_size;
            let total_draft = batch * num_draft;
            let conv_taps = self.config.conv_kernel_size;
            let conv_group = self.config.conv_group_size;
            let conv_proj_dim = 2 * conv_taps * (h / conv_group);
            let eps = self.config.rms_norm_eps;
            let rank = self.config.selector_rank;
            let top_k = self.config.selector_top_k;
            let vocab_size = self.config.vocab_size;
            let rt = CudaRuntimeApi::load()?;

            // 1. Gather input embeddings -> residual [batch * block_size, hidden]
            let st = unsafe {
                (self.shims.gather_bf16_rows)(
                    embedding_ptr as *const u16,
                    d_block_token_ids as *const i32,
                    d_residual as *mut u16,
                    total_tokens as i32,
                    h as i32,
                    vocab_size as i32,
                    stream,
                )
            };
            self.shims.check("qwen_dflash2_gather_bf16_rows", st)?;
            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                df2_dump_bf16(&rt, d_residual, total_tokens * h, "init_residual", stream);
            }

            // 2. Layer 0 input RMSNorm: h = input_layernorm(residual)
            let st = unsafe {
                (self.shims.rmsnorm_bf16)(
                    d_residual as *const u16,
                    self.layers[0].input_layernorm.ptr as *const u16,
                    d_h as *mut u16,
                    total_tokens as i32,
                    h as i32,
                    eps,
                    stream,
                )
            };
            self.shims.check("qwen_dflash2_rmsnorm_bf16(layer0_in)", st)?;

            // 3. Five DFlashDecoderLayer blocks with exact residual + output_conv chaining
            let num_layers = self.config.num_hidden_layers;
            for l in 0..num_layers {
                let layer = &self.layers[l];
                let ring = &self.kv_rings[l];

                // 3a. Attention GroupedConv prepare (fused conv_proj + prepare by default)
                conv_proj_prepare(
                    &self.shims,
                    self.fuse_conv_prepare,
                    d_h,
                    &layer.attn_conv_proj,
                    layer.attn_conv_base.ptr,
                    d_conv_proj,
                    d_conv_in,
                    total_tokens,
                    h,
                    conv_proj_dim,
                    block_size,
                    conv_taps,
                    conv_group,
                    stream,
                    "attn",
                )?;

            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_conv_in, total_tokens * h, &format!("L{l}_convin_attn"), stream);
                    df2_dump_bf16(&rt, d_conv_proj, total_tokens * conv_proj_dim, &format!("L{l}_proj_attn"), stream);
                }
                // 3b + 3c. Q, K, V projections + QK RMSNorm + NeoX RoPE (+ fused V unpack)
                match &layer.qkv {
                    DFlash2QkvWeights::FusedQkv { weight, .. } => {
                        let qkv_dim = q_dim + 2 * kv_dim;
                        gemm_linear(
                            &self.shims,
                            d_conv_in,
                            weight,
                            d_qkv,
                            total_tokens,
                            qkv_dim,
                            h,
                            stream,
                            "qwen_dflash2_gemm(qkv_proj)",
                        )?;
                        let st = unsafe {
                            (self.shims.qkv_norm_rope_split_bf16)(
                                d_qkv as *const u16,
                                qkv_dim as i32,
                                (d_qkv + (q_dim * 2) as u64) as *const u16,
                                qkv_dim as i32,
                                (d_qkv + ((q_dim + kv_dim) * 2) as u64) as *const u16,
                                qkv_dim as i32,
                                layer.q_norm.ptr as *const u16,
                                layer.k_norm.ptr as *const u16,
                                d_block_positions as *const i32,
                                d_q as *mut u16,
                                d_k as *mut u16,
                                d_v as *mut u16,
                                total_tokens as i32,
                                q_heads as i32,
                                kv_heads as i32,
                                head_dim as i32,
                                head_dim as i32,
                                self.config.rope_theta,
                                eps,
                                stream,
                            )
                        };
                        self.shims
                            .check("qwen_dflash2_qkv_norm_rope_split_bf16(qkv)", st)?;
                    }
                    DFlash2QkvWeights::SplitQAndKv { q_proj, kv_proj } => {
                        gemm_linear(
                            &self.shims,
                            d_conv_in,
                            q_proj,
                            d_q,
                            total_tokens,
                            q_dim,
                            h,
                            stream,
                            "qwen_dflash2_gemm(q_proj)",
                        )?;
                        gemm_linear(
                            &self.shims,
                            d_conv_in,
                            kv_proj,
                            d_qkv,
                            total_tokens,
                            2 * kv_dim,
                            h,
                            stream,
                            "qwen_dflash2_gemm(kv_proj)",
                        )?;
                        let st = unsafe {
                            (self.shims.qkv_norm_rope_split_bf16)(
                                d_q as *const u16,
                                q_dim as i32,
                                d_qkv as *const u16,
                                (2 * kv_dim) as i32,
                                (d_qkv + (kv_dim * 2) as u64) as *const u16,
                                (2 * kv_dim) as i32,
                                layer.q_norm.ptr as *const u16,
                                layer.k_norm.ptr as *const u16,
                                d_block_positions as *const i32,
                                d_q as *mut u16,
                                d_k as *mut u16,
                                d_v as *mut u16,
                                total_tokens as i32,
                                q_heads as i32,
                                kv_heads as i32,
                                head_dim as i32,
                                head_dim as i32,
                                self.config.rope_theta,
                                eps,
                                stream,
                            )
                        };
                        self.shims
                            .check("qwen_dflash2_qkv_norm_rope_split_bf16(kv)", st)?;
                    }
                    DFlash2QkvWeights::Unfused {
                        q_proj,
                        k_proj,
                        v_proj,
                    } => {
                        gemm_linear(
                            &self.shims,
                            d_conv_in,
                            q_proj,
                            d_q,
                            total_tokens,
                            q_dim,
                            h,
                            stream,
                            "qwen_dflash2_gemm(q_proj)",
                        )?;
                        gemm_linear(
                            &self.shims,
                            d_conv_in,
                            k_proj,
                            d_k,
                            total_tokens,
                            kv_dim,
                            h,
                            stream,
                            "qwen_dflash2_gemm(k_proj)",
                        )?;
                        gemm_linear(
                            &self.shims,
                            d_conv_in,
                            v_proj,
                            d_v,
                            total_tokens,
                            kv_dim,
                            h,
                            stream,
                            "qwen_dflash2_gemm(v_proj)",
                        )?;
                        let st = unsafe {
                            (self.shims.qk_norm_rope_bf16)(
                                d_q as *const u16,
                                d_k as *const u16,
                                layer.q_norm.ptr as *const u16,
                                layer.k_norm.ptr as *const u16,
                                d_block_positions as *const i32,
                                d_q as *mut u16,
                                d_k as *mut u16,
                                total_tokens as i32,
                                q_heads as i32,
                                kv_heads as i32,
                                head_dim as i32,
                                head_dim as i32,
                                self.config.rope_theta,
                                eps,
                                stream,
                            )
                        };
                        self.shims.check("qwen_dflash2_qk_norm_rope_bf16", st)?;
                    }
                }

            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_q, total_tokens * q_dim, &format!("L{l}_q"), stream);
                    df2_dump_bf16(&rt, d_k, total_tokens * kv_dim, &format!("L{l}_k"), stream);
                    df2_dump_bf16(&rt, d_v, total_tokens * kv_dim, &format!("L{l}_v"), stream);
                }
                // 3d. Sliding-window ring KV (per-slot valid_starts floored) + block attention
                let is_causal_flag = {
                    static CAUSAL_OVR: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
                    let ovr = *CAUSAL_OVR.get_or_init(|| {
                        std::env::var("DRAGHAENGINE_DFLASH2_IS_CAUSAL").ok().and_then(|v| {
                            match v.trim() {
                                "0" | "false" | "FALSE" | "no" | "off" => Some(0),
                                "1" | "true" | "TRUE" | "yes" | "on" => Some(1),
                                _ => None,
                            }
                        })
                    });
                    ovr.unwrap_or(if self.config.is_causal { 1i32 } else { 0i32 })
                };
                let st = unsafe {
                    (self.shims.block_attn_splitkv_bf16)(
                        d_q as *const u16,
                        d_k as *const u16,
                        d_v as *const u16,
                        ring.k_ring.ptr as *const u16,
                        ring.v_ring.ptr as *const u16,
                        d_prefix_lens as *const i32,
                        d_valid_starts as *const i32,
                        d_slot_ids as *const i32,
                        d_attn_out as *mut u16,
                        batch as i32,
                        block_size as i32,
                        q_heads as i32,
                        kv_heads as i32,
                        head_dim as i32,
                        self.config.sliding_window as i32,
                        self.config.sliding_window as i32,
                        is_causal_flag,
                        0.0f32,
                        d_block_attn_ws as *mut c_void,
                        block_attn_ws_bytes,
                        stream,
                    )
                };
                self.shims.check("qwen_dflash2_block_attn_splitkv_bf16", st)?;

            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_attn_out, total_tokens * q_dim, &format!("L{l}_attn_out"), stream);
                }
                // 3e. O projection
                gemm_linear(
                    &self.shims,
                    d_attn_out,
                    &layer.o_proj,
                    d_o,
                    total_tokens,
                    h,
                    q_dim,
                    stream,
                    "qwen_dflash2_gemm(o_proj)",
                )?;

            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_o, total_tokens * h, &format!("L{l}_o_attn"), stream);
                }
                // 3f. Attention GroupedConv finish + residual add + post_attention_layernorm
                let st = unsafe {
                    (self.shims.grouped_conv_finish_add_rmsnorm)(
                        d_o as *const u16,
                        d_conv_proj as *const u16,
                        layer.attn_conv_base.ptr as *const u16,
                        d_residual as *const u16,
                        layer.post_attention_layernorm.ptr as *const u16,
                        d_residual as *mut u16,
                        d_h as *mut u16,
                        total_tokens as i32,
                        h as i32,
                        block_size as i32,
                        conv_taps as i32,
                        conv_group as i32,
                        eps,
                        stream,
                    )
                };
                self.shims
                    .check("qwen_dflash2_grouped_conv_finish_add_rmsnorm(attn)", st)?;
                if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_h, total_tokens * h, &format!("L{l}_hattn"), stream);
                    df2_dump_bf16(&rt, d_residual, total_tokens * h, &format!("L{l}_res_attn"), stream);
                }

                // 3g. MLP GroupedConv prepare (fused conv_proj + prepare by default)
                conv_proj_prepare(
                    &self.shims,
                    self.fuse_conv_prepare,
                    d_h,
                    &layer.mlp_conv_proj,
                    layer.mlp_conv_base.ptr,
                    d_conv_proj,
                    d_conv_in,
                    total_tokens,
                    h,
                    conv_proj_dim,
                    block_size,
                    conv_taps,
                    conv_group,
                    stream,
                    "mlp",
                )?;

            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_conv_in, total_tokens * h, &format!("L{l}_convin_mlp"), stream);
                    df2_dump_bf16(&rt, d_conv_proj, total_tokens * conv_proj_dim, &format!("L{l}_proj_mlp"), stream);
                }
                // 3h. MLP gate+up -> SwiGLU -> down
                gemm_linear(
                    &self.shims,
                    d_conv_in,
                    &layer.gate_up_proj,
                    d_gate_up,
                    total_tokens,
                    2 * inter,
                    h,
                    stream,
                    "qwen_dflash2_gemm(gate_up)",
                )?;

            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_gate_up, total_tokens * 2 * inter, &format!("L{l}_gateup"), stream);
                }
                let st = unsafe {
                    (self.shims.swiglu_bf16)(
                        d_gate_up as *const u16,
                        d_mlp_mid as *mut u16,
                        total_tokens as i32,
                        inter as i32,
                        stream,
                    )
                };
                self.shims.check("qwen_dflash2_swiglu_bf16", st)?;

                gemm_linear(
                    &self.shims,
                    d_mlp_mid,
                    &layer.down_proj,
                    d_o,
                    total_tokens,
                    h,
                    inter,
                    stream,
                    "qwen_dflash2_gemm(down_proj)",
                )?;

            if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_mlp_mid, total_tokens * inter, &format!("L{l}_mid"), stream);
                    df2_dump_bf16(&rt, d_o, total_tokens * h, &format!("L{l}_down"), stream);
                }
                // 3i. MLP GroupedConv finish + residual add + next layer input_layernorm (or final_norm)
                let next_norm_ptr = if l + 1 < num_layers {
                    self.layers[l + 1].input_layernorm.ptr
                } else {
                    self.final_norm_weight.ptr
                };
                let st = unsafe {
                    (self.shims.grouped_conv_finish_add_rmsnorm)(
                        d_o as *const u16,
                        d_conv_proj as *const u16,
                        layer.mlp_conv_base.ptr as *const u16,
                        d_residual as *const u16,
                        next_norm_ptr as *const u16,
                        d_residual as *mut u16,
                        d_h as *mut u16,
                        total_tokens as i32,
                        h as i32,
                        block_size as i32,
                        conv_taps as i32,
                        conv_group as i32,
                        eps,
                        stream,
                    )
                };
                self.shims
                    .check("qwen_dflash2_grouped_conv_finish_add_rmsnorm(mlp)", st)?;
                if df2_dump_target_step() == Some(df2_dump_peek()) && df2_dump_target_step().is_some() {
                    df2_dump_bf16(&rt, d_h, total_tokens * h, &format!("L{l}_hmlp"), stream);
                    df2_dump_bf16(&rt, d_residual, total_tokens * h, &format!("L{l}_res_mlp"), stream);
                }
            }

            // 4. Slice draft slots 1..block_size into contiguous [batch * num_draft, hidden] BF16.
            let draft_h_ptr = if batch == 1 {
                d_h + (h * 2) as u64
            } else {
                let slice_bytes = num_draft * h * 2;
                let block_bytes = block_size * h * 2;
                for b in 0..batch {
                    let src = d_h + (b * block_bytes + h * 2) as u64;
                    let dst = d_draft_h + (b * slice_bytes) as u64;
                    let rc = unsafe {
                        (rt.cuda_memcpy_async)(
                            dst as *mut c_void,
                            src as *const c_void,
                            slice_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    };
                    rt.check(rc, "dflash2 slice draft_h D2D")?;
                }
                d_draft_h
            };

            // 5. Fused lm_head GEMM (+ optional CandidateSelector lattice walk).
            // When selector_top_k == 1 (or DRAGHAENGINE_DFLASH2_SKIP_SELECTOR=1) with NVFP4 lm_head,
            // run SM120a FP16 Tensor Core argmax directly into d_draft_out and skip CandidateSelector.
            // Otherwise (normal DFlash 2 top_k=16), run SM120a FP16 Tensor Core top-16 + CandidateSelector.
            let skip_selector = top_k == 1 || {
                static SKIP_SELECTOR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *SKIP_SELECTOR.get_or_init(|| {
                    std::env::var("DRAGHAENGINE_DFLASH2_SKIP_SELECTOR")
                        .ok()
                        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
                })
            };

            let (eff_lm_head, eff_vocab_size, d2t_dev_ptr) = if let Some(hv) = self.hot_vocab.as_ref() {
                let dv = hv.map.draft_vocab_size;
                let h_ref = match &hv.lm_head {
                    crate::model_executor::models::qwen4::cuda_backend::cuda_impl::DeviceLinearWeight::Bf16 { weight } => DFlash2LmHeadRef::Bf16 {
                        weight_bf16: weight.ptr,
                        vocab_size: dv,
                        hidden_size: h,
                    },
                    crate::model_executor::models::qwen4::cuda_backend::cuda_impl::DeviceLinearWeight::Fp8Row { weight_fp8, row_scales } => DFlash2LmHeadRef::Fp8Row {
                        weight_fp8: weight_fp8.ptr,
                        row_scales: row_scales.ptr,
                        vocab_size: dv,
                        hidden_size: h,
                    },
                    crate::model_executor::models::qwen4::cuda_backend::cuda_impl::DeviceLinearWeight::Fp8Block128 { weight_fp8, block_scales } => DFlash2LmHeadRef::Fp8Block128 {
                        weight_fp8: weight_fp8.ptr,
                        block_scales: block_scales.ptr,
                        vocab_size: dv,
                        hidden_size: h,
                    },
                    crate::model_executor::models::qwen4::cuda_backend::cuda_impl::DeviceLinearWeight::Nvfp4Dense { weight_fp4, block_scales, row_gs } => DFlash2LmHeadRef::Nvfp4 {
                        weight_fp4: weight_fp4.ptr,
                        block_scales: block_scales.ptr,
                        row_gs: row_gs.ptr,
                        vocab_size: dv,
                        hidden_size: h,
                    },
                };
                (h_ref, dv, hv.d2t_dev.ptr)
            } else {
                (*lm_head, vocab_size, 0u64)
            };

            let mut direct_argmax_done = false;
            match eff_lm_head {
                DFlash2LmHeadRef::Nvfp4 {
                    weight_fp4,
                    block_scales,
                    row_gs,
                    vocab_size: lm_v,
                    hidden_size: lm_h,
                } => {
                    if lm_h != h || lm_v != eff_vocab_size {
                        return Err(format!(
                            "lm_head NVFP4 shape ({lm_v}x{lm_h}) != drafter ({eff_vocab_size}x{h})"
                        ));
                    }
                    if skip_selector {
                        let st = unsafe {
                            (self.shims.lm_head_nvfp4_argmax)(
                                draft_h_ptr as *const u16,
                                weight_fp4 as *const u8,
                                block_scales as *const u8,
                                row_gs as *const f32,
                                d_draft_out as *mut i32,
                                total_draft as i32,
                                lm_v as i32,
                                lm_h as i32,
                                d_lm_head_ws as *mut c_void,
                                lm_head_ws_bytes,
                                stream,
                            )
                        };
                        self.shims.check("qwen_dflash2_lm_head_nvfp4_argmax", st)?;
                        direct_argmax_done = true;
                    } else {
                        let st = unsafe {
                            (self.shims.lm_head_nvfp4_topk16)(
                                draft_h_ptr as *const u16,
                                weight_fp4 as *const u8,
                                block_scales as *const u8,
                                row_gs as *const f32,
                                d_cand_ids as *mut i32,
                                d_cand_vals as *mut f32,
                                total_draft as i32,
                                lm_v as i32,
                                lm_h as i32,
                                d_lm_head_ws as *mut c_void,
                                lm_head_ws_bytes,
                                stream,
                            )
                        };
                        self.shims.check("qwen_dflash2_lm_head_nvfp4_topk16", st)?;
                    }
                }
                DFlash2LmHeadRef::Fp8Row {
                    weight_fp8,
                    row_scales,
                    vocab_size: lm_v,
                    hidden_size: lm_h,
                } => {
                    if lm_h != h || lm_v != eff_vocab_size {
                        return Err(format!(
                            "lm_head FP8 shape ({lm_v}x{lm_h}) != drafter ({eff_vocab_size}x{h})"
                        ));
                    }
                    let st = unsafe {
                        (self.shims.lm_head_fp8_topk16)(
                            draft_h_ptr as *const u16,
                            weight_fp8 as *const u8,
                            row_scales as *const f32,
                            d_cand_ids as *mut i32,
                            d_cand_vals as *mut f32,
                            total_draft as i32,
                            lm_v as i32,
                            lm_h as i32,
                            d_lm_head_ws as *mut c_void,
                            lm_head_ws_bytes,
                            stream,
                        )
                    };
                    self.shims.check("qwen_dflash2_lm_head_fp8_topk16", st)?;
                }
                DFlash2LmHeadRef::Fp8Block128 {
                    weight_fp8,
                    block_scales,
                    vocab_size: lm_v,
                    hidden_size: lm_h,
                } => {
                    if lm_h != h || lm_v != eff_vocab_size {
                        return Err(format!(
                            "lm_head FP8 block-128 shape ({lm_v}x{lm_h}) != drafter ({eff_vocab_size}x{h})"
                        ));
                    }
                    if skip_selector {
                        // Top-1 shortcut: the ops-library block-128 argmax has
                        // the same ABI and resolves through the qwen_shims
                        // wrapper (clear error if the shim predates it).
                        unsafe {
                            crate::device::cuda::vendor::qwen_shims::ops::lm_head_fp8_block128_argmax(
                                draft_h_ptr as *const u16,
                                weight_fp8 as *const u8,
                                block_scales as *const f32,
                                d_draft_out as *mut i32,
                                total_draft as i32,
                                lm_v as i32,
                                lm_h as i32,
                                d_lm_head_ws as *mut c_void,
                                lm_head_ws_bytes,
                                stream,
                            )
                        }?;
                        direct_argmax_done = true;
                    } else if let Some(f) = self.shims.lm_head_fp8_block128_topk16 {
                        let st = unsafe {
                            f(
                                draft_h_ptr as *const u16,
                                weight_fp8 as *const u8,
                                block_scales as *const f32,
                                d_cand_ids as *mut i32,
                                d_cand_vals as *mut f32,
                                total_draft as i32,
                                lm_v as i32,
                                lm_h as i32,
                                d_lm_head_ws as *mut c_void,
                                lm_head_ws_bytes,
                                stream,
                            )
                        };
                        self.shims.check("qwen_dflash2_lm_head_fp8_block128_topk16", st)?;
                    } else {
                        return Err(
                            "DFlash2 lm_head FP8 block-128 top-16 unavailable: \
                             libdragha_engine_dflash2.so lacks qwen_dflash2_lm_head_fp8_block128_topk16; \
                             rebuild CUDA shims or unset DRAGHAENGINE_DENSE_FP8_PACK"
                                .to_string(),
                        );
                    }
                }
                DFlash2LmHeadRef::Bf16 {
                    weight_bf16,
                    vocab_size: lm_v,
                    hidden_size: lm_h,
                } => {
                    if lm_h != h || lm_v != eff_vocab_size {
                        return Err(format!(
                            "lm_head BF16 shape ({lm_v}x{lm_h}) != drafter ({eff_vocab_size}x{h})"
                        ));
                    }
                    let st = unsafe {
                        (self.shims.lm_head_bf16_topk16)(
                            draft_h_ptr as *const u16,
                            weight_bf16 as *const u16,
                            d_cand_ids as *mut i32,
                            d_cand_vals as *mut f32,
                            total_draft as i32,
                            lm_v as i32,
                            lm_h as i32,
                            d_lm_head_ws as *mut c_void,
                            lm_head_ws_bytes,
                            stream,
                        )
                    };
                    self.shims.check("qwen_dflash2_lm_head_bf16_topk16", st)?;
                }
            }

            // C4 hot-vocab remap: map compact `[0, draft_V)` IDs back into target `[0, vocab_size)`
            // space BEFORE `CandidateSelector` (whose codebooks are indexed by target token IDs).
            if d2t_dev_ptr != 0 {
                let remap_fn = self.shims.remap_ids_i32.ok_or_else(|| {
                    "qwen_remap_ids_i32 missing from libdragha_engine_ops".to_string()
                })?;
                if direct_argmax_done {
                    crate::device::cuda::vendor::qwen_shims::ops::run_with_oom_retry(
                        "qwen_remap_ids_i32(dflash2_argmax)",
                        || unsafe {
                            remap_fn(
                                d_draft_out as *mut i32,
                                d2t_dev_ptr as *const i32,
                                total_draft as i32,
                                stream,
                            )
                        },
                    )?;
                } else {
                    crate::device::cuda::vendor::qwen_shims::ops::run_with_oom_retry(
                        "qwen_remap_ids_i32(dflash2_topk16)",
                        || unsafe {
                            remap_fn(
                                d_cand_ids as *mut i32,
                                d2t_dev_ptr as *const i32,
                                (total_draft * top_k) as i32,
                                stream,
                            )
                        },
                    )?;
                }
            }

            if !direct_argmax_done {
                // 6. CandidateSelector hidden_projection: [batch * num_draft, hidden] -> [batch * num_draft, rank]
                gemm_linear(
                    &self.shims,
                    draft_h_ptr,
                    &self.selector_hidden_proj,
                    d_h_proj,
                    total_draft,
                    rank,
                    h,
                    stream,
                    "qwen_dflash2_gemm(selector_hidden_proj)",
                )?;

                // 7. CandidateSelector greedy lattice walk
                let st = unsafe {
                    (self.shims.selector_walk)(
                        d_cand_ids as *const i32,
                        d_cand_vals as *const f32,
                        d_h_proj as *const u16,
                        self.selector_pred_codebook.ptr as *const u16,
                        self.selector_succ_codebook.ptr as *const u16,
                        d_anchor_ids as *const i32,
                        d_draft_out as *mut i32,
                        std::ptr::null_mut(),
                        batch as i32,
                        num_draft as i32,
                        top_k as i32,
                        rank as i32,
                        vocab_size as i32,
                        stream,
                    )
                };
                self.shims.check("qwen_dflash2_selector_walk", st)?;
            }

            Ok(())
        }

        /// Run the full 5-layer `DFlash2DraftModel` forward on `[batch, block_size]`
        /// (`[anchor, MASK, ..., MASK]`) + fused `lm_head` top-16 + `CandidateSelector`
        /// greedy lattice walk, returning `batch` sequences of `block_size - 1` draft token IDs.
        pub fn draft_block_greedy(
            &mut self,
            embedding_ptr: u64,
            lm_head: &DFlash2LmHeadRef,
            anchor_ids: &[i32],
            slot_ids: &[i32],
            stream: CudaStreamT,
        ) -> Result<Vec<Vec<i32>>, String> {
            let batch = anchor_ids.len();
            if batch == 0 {
                return Ok(Vec::new());
            }
            let _df2_dump_call_idx = df2_dump_counter();
            let _df2_do_dump = df2_dump_active(_df2_dump_call_idx) && batch == 1;
            if slot_ids.len() != batch {
                return Err(format!(
                    "draft_block_greedy slot_ids len ({}) != anchor_ids len ({batch})",
                    slot_ids.len()
                ));
            }
            for &sl in slot_ids {
                if sl < 0 || (sl as usize) >= self.num_state_slots {
                    return Err(format!(
                        "draft_block_greedy slot_id {sl} out of range (num_state_slots={})",
                        self.num_state_slots
                    ));
                }
            }

            let h = self.config.hidden_size;
            let inter = self.config.intermediate_size;
            let q_heads = self.config.num_attention_heads;
            let kv_heads = self.config.num_key_value_heads;
            let head_dim = self.config.head_dim;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let block_size = self.config.block_size;
            let num_draft = block_size - 1;
            let total_tokens = batch * block_size;
            let total_draft = batch * num_draft;
            let conv_taps = self.config.conv_kernel_size;
            let conv_group = self.config.conv_group_size;
            let conv_proj_dim = 2 * conv_taps * (h / conv_group);
            let rank = self.config.selector_rank;

            // Packed pinned metadata layout (all i32 fields, 4-byte aligned).
            let meta_anchor_off = 0usize;
            let meta_slot_off = meta_anchor_off + batch * 4;
            let meta_prefix_off = meta_slot_off + batch * 4;
            let meta_valid_off = meta_prefix_off + batch * 4;
            let meta_tok_off = meta_valid_off + batch * 4;
            let meta_pos_off = meta_tok_off + total_tokens * 4;
            let meta_bytes = meta_pos_off + total_tokens * 4;

            // Compute required explicit workspaces for this batch before touching scratch.
            let need_attn_ws = self.block_attn_ws_bytes_for(batch)?;
            let need_lm_ws = self.lm_head_ws_bytes_for(total_draft)?;

            // Ensure all scratch buffers are allocated once / large enough (zero reallocs for batch <= max_graph_batch).
            let gen = &mut self.scratch.decode_gen;
            let (d_block_token_ids, _) =
                ensure_buf_tracked(&mut self.scratch.block_token_ids, total_tokens * 4, gen)?;
            let (d_block_positions, _) =
                ensure_buf_tracked(&mut self.scratch.block_positions, total_tokens * 4, gen)?;
            let (d_prefix_lens, _) =
                ensure_buf_tracked(&mut self.scratch.prefix_lens, batch * 4, gen)?;
            let (d_valid_starts, _) =
                ensure_buf_tracked(&mut self.scratch.valid_starts, batch * 4, gen)?;
            let (d_slot_ids, _) = ensure_buf_tracked(&mut self.scratch.slot_ids, batch * 4, gen)?;
            let (d_anchor_ids, _) =
                ensure_buf_tracked(&mut self.scratch.anchor_ids, batch * 4, gen)?;

            let (d_residual, _) =
                ensure_buf_tracked(&mut self.scratch.residual, total_tokens * h * 2, gen)?;
            let (d_h, _) = ensure_buf_tracked(&mut self.scratch.h, total_tokens * h * 2, gen)?;
            let (d_conv_proj, _) = ensure_buf_tracked(
                &mut self.scratch.conv_proj,
                total_tokens * conv_proj_dim * 2,
                gen,
            )?;
            let (d_conv_in, _) =
                ensure_buf_tracked(&mut self.scratch.conv_in, total_tokens * h * 2, gen)?;
            let (d_qkv, _) = ensure_buf_tracked(
                &mut self.scratch.qkv,
                total_tokens * (q_dim + 2 * kv_dim) * 2,
                gen,
            )?;
            let (d_q, _) = ensure_buf_tracked(&mut self.scratch.q, total_tokens * q_dim * 2, gen)?;
            let (d_k, _) = ensure_buf_tracked(&mut self.scratch.k, total_tokens * kv_dim * 2, gen)?;
            let (d_v, _) = ensure_buf_tracked(&mut self.scratch.v, total_tokens * kv_dim * 2, gen)?;
            let (d_attn_out, _) =
                ensure_buf_tracked(&mut self.scratch.attn_out, total_tokens * q_dim * 2, gen)?;
            let (d_o, _) = ensure_buf_tracked(&mut self.scratch.o, total_tokens * h * 2, gen)?;
            let (d_gate_up, _) = ensure_buf_tracked(
                &mut self.scratch.gate_up,
                total_tokens * 2 * inter * 2,
                gen,
            )?;
            let (d_mlp_mid, _) =
                ensure_buf_tracked(&mut self.scratch.mlp_mid, total_tokens * inter * 2, gen)?;
            let (d_draft_h, _) =
                ensure_buf_tracked(&mut self.scratch.draft_h, total_draft * h * 2, gen)?;
            let (d_cand_ids, _) =
                ensure_buf_tracked(&mut self.scratch.cand_ids, total_draft * 16 * 4, gen)?;
            let (d_cand_vals, _) =
                ensure_buf_tracked(&mut self.scratch.cand_vals, total_draft * 16 * 4, gen)?;
            let (d_h_proj, _) =
                ensure_buf_tracked(&mut self.scratch.h_proj, total_draft * rank * 2, gen)?;
            let (d_draft_out, _) =
                ensure_buf_tracked(&mut self.scratch.draft_out, total_draft * 4, gen)?;
            let (d_block_attn_ws, block_attn_ws_bytes) =
                ensure_buf_tracked(&mut self.scratch.block_attn_ws, need_attn_ws, gen)?;
            let (d_lm_head_ws, lm_head_ws_bytes) =
                ensure_buf_tracked(&mut self.scratch.lm_head_ws, need_lm_ws, gen)?;
            let decode_gen = *gen;

            let rt = CudaRuntimeApi::load()?;
            if self
                .scratch
                .draft_meta_host
                .as_ref()
                .is_none_or(|b| b.len() < meta_bytes)
            {
                self.scratch.draft_meta_host =
                    Some(PinnedHostBuffer::new_zeroed(meta_bytes.max(1024))?);
            }
            {
                let host = self
                    .scratch
                    .draft_meta_host
                    .as_mut()
                    .unwrap()
                    .as_mut_slice();
                let put = |buf: &mut [u8], off: usize, v: i32| {
                    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                };
                for b in 0..batch {
                    let slot = slot_ids[b] as usize;
                    let plen = self.slot_prefix_lens[slot];
                    let valid_start = self.slot_valid_starts[slot];
                    put(host, meta_anchor_off + b * 4, anchor_ids[b]);
                    put(host, meta_slot_off + b * 4, slot_ids[b]);
                    put(host, meta_prefix_off + b * 4, plen);
                    put(host, meta_valid_off + b * 4, valid_start);
                    let row_base = b * block_size;
                    put(host, meta_tok_off + row_base * 4, anchor_ids[b]);
                    put(host, meta_pos_off + row_base * 4, plen);
                    for qr in 1..block_size {
                        let idx = row_base + qr;
                        put(host, meta_tok_off + idx * 4, self.config.mask_token_id);
                        put(host, meta_pos_off + idx * 4, plen + qr as i32);
                    }
                }
            }
            let meta_host = self.scratch.draft_meta_host.as_ref().unwrap();
            h2d_pinned_region(
                rt,
                d_block_token_ids,
                meta_host,
                meta_tok_off,
                total_tokens * 4,
                stream,
                "dflash2 block_token_ids H2D",
            )?;
            h2d_pinned_region(
                rt,
                d_block_positions,
                meta_host,
                meta_pos_off,
                total_tokens * 4,
                stream,
                "dflash2 block_positions H2D",
            )?;
            h2d_pinned_region(
                rt,
                d_prefix_lens,
                meta_host,
                meta_prefix_off,
                batch * 4,
                stream,
                "dflash2 prefix_lens H2D",
            )?;
            h2d_pinned_region(
                rt,
                d_valid_starts,
                meta_host,
                meta_valid_off,
                batch * 4,
                stream,
                "dflash2 valid_starts H2D",
            )?;
            h2d_pinned_region(
                rt,
                d_slot_ids,
                meta_host,
                meta_slot_off,
                batch * 4,
                stream,
                "dflash2 slot_ids H2D",
            )?;
            h2d_pinned_region(
                rt,
                d_anchor_ids,
                meta_host,
                meta_anchor_off,
                batch * 4,
                stream,
                "dflash2 anchor_ids H2D",
            )?;

            if _df2_do_dump {
                let slot0 = slot_ids[0] as usize;
                let ring_elems = self.config.sliding_window * kv_dim;
                let ring_bytes = ring_elems * 2;
                for (li, ring) in self.kv_rings.iter().enumerate() {
                    df2_dump_bf16(&rt, ring.k_ring.ptr + (slot0 * ring_bytes) as u64, ring_elems, &format!("ring_k_L{li}"), stream);
                    df2_dump_bf16(&rt, ring.v_ring.ptr + (slot0 * ring_bytes) as u64, ring_elems, &format!("ring_v_L{li}"), stream);
                }
            }

            // Per-batch CUDA Graph pool for batch in 1..=max_graph_batch (default 4).
            // Pre-allocated decode scratch + explicit workspaces keep device pointers fixed across
            // c=1..=max_graph_batch transitions with zero recapture churn.
            let graph_enabled = batch >= 1
                && batch <= self.max_graph_batch
                && !self.draft_graph_disabled
                && dflash2_graph_env_enabled()
                && df2_dump_target_step().is_none();
            let cur_key = draft_graph_key(
                embedding_ptr,
                lm_head,
                self.kv_rings.first().map_or(0, |r| r.k_ring.ptr),
                decode_gen,
            );
            // If decode scratch grew (e.g. after a batch > max_graph_batch call), destroy any
            // cached graph whose key no longer matches so stale device pointers are never replayed.
            if graph_enabled {
                if let Some(entry) = self.draft_graphs.get_mut(&batch) {
                    if entry.exec != 0 && entry.key != cur_key {
                        let _ = unsafe {
                            (rt.cuda_graph_exec_destroy)(
                                entry.exec as crate::device::cuda::ffi::CudaGraphExecT,
                            )
                        };
                        entry.exec = 0;
                        entry.warm = false;
                    }
                }
            }
            let cached_exec = if graph_enabled {
                self.draft_graphs
                    .get(&batch)
                    .filter(|e| e.exec != 0 && e.key == cur_key)
                    .map(|e| e.exec)
                    .unwrap_or(0)
            } else {
                0
            };
            let is_warm = graph_enabled
                && cached_exec == 0
                && self.draft_graphs.get(&batch).is_some_and(|e| e.warm);

            if cached_exec != 0 {
                let exec = cached_exec as crate::device::cuda::ffi::CudaGraphExecT;
                let rc = unsafe { (rt.cuda_graph_launch)(exec, stream) };
                if let Err(e) = rt.check(rc, "cudaGraphLaunch(dflash2 draft)") {
                    let _ = unsafe { (rt.cuda_graph_exec_destroy)(exec) };
                    if let Some(entry) = self.draft_graphs.get_mut(&batch) {
                        entry.exec = 0;
                    }
                    self.draft_graph_disabled = true;
                    return Err(e);
                }
            } else if is_warm {
                let rc = unsafe {
                    (rt.cuda_stream_begin_capture)(
                        stream,
                        crate::device::cuda::ffi::CUDA_STREAM_CAPTURE_MODE_RELAXED,
                    )
                };
                if rt.check(rc, "cudaStreamBeginCapture(dflash2 draft)").is_err() {
                    self.draft_graph_disabled = true;
                    self.draft_kernels(
                        embedding_ptr, lm_head, d_block_token_ids, d_block_positions,
                        d_prefix_lens, d_valid_starts, d_slot_ids, d_anchor_ids,
                        d_residual, d_h, d_conv_proj, d_conv_in, d_qkv, d_q, d_k, d_v,
                        d_attn_out, d_o, d_gate_up, d_mlp_mid, d_draft_h, d_cand_ids,
                        d_cand_vals, d_h_proj, d_draft_out, d_block_attn_ws,
                        block_attn_ws_bytes, d_lm_head_ws, lm_head_ws_bytes, batch, stream,
                    )?;
                } else {
                    let kernels_res = self.draft_kernels(
                        embedding_ptr, lm_head, d_block_token_ids, d_block_positions,
                        d_prefix_lens, d_valid_starts, d_slot_ids, d_anchor_ids,
                        d_residual, d_h, d_conv_proj, d_conv_in, d_qkv, d_q, d_k, d_v,
                        d_attn_out, d_o, d_gate_up, d_mlp_mid, d_draft_h, d_cand_ids,
                        d_cand_vals, d_h_proj, d_draft_out, d_block_attn_ws,
                        block_attn_ws_bytes, d_lm_head_ws, lm_head_ws_bytes, batch, stream,
                    );
                    let mut graph: crate::device::cuda::ffi::CudaGraphT = std::ptr::null_mut();
                    let rc = unsafe { (rt.cuda_stream_end_capture)(stream, &mut graph) };
                    let mut captured_ok = kernels_res.is_ok()
                        && rt.check(rc, "cudaStreamEndCapture(dflash2 draft)").is_ok()
                        && !graph.is_null();
                    let mut new_exec: u64 = 0;
                    if captured_ok {
                        let mut exec: crate::device::cuda::ffi::CudaGraphExecT =
                            std::ptr::null_mut();
                        let rc = unsafe { (rt.cuda_graph_instantiate)(&mut exec, graph, 0) };
                        if rt.check(rc, "cudaGraphInstantiate(dflash2 draft)").is_ok()
                            && !exec.is_null()
                        {
                            new_exec = exec as u64;
                            let rc = unsafe { (rt.cuda_graph_launch)(exec, stream) };
                            if rt
                                .check(rc, "cudaGraphLaunch(dflash2 draft, captured)")
                                .is_err()
                            {
                                let _ = unsafe { (rt.cuda_graph_exec_destroy)(exec) };
                                new_exec = 0;
                                captured_ok = false;
                            }
                        } else {
                            captured_ok = false;
                        }
                    }
                    if !graph.is_null() {
                        let _ = unsafe { (rt.cuda_graph_destroy)(graph) };
                    }
                    if captured_ok {
                        self.draft_graphs.insert(
                            batch,
                            CapturedDraftGraph {
                                exec: new_exec,
                                key: cur_key,
                                warm: true,
                            },
                        );
                    } else {
                        eprintln!(
                            "[qwen4-dflash2] draft CUDA graph capture failed (batch={batch}); falling back to eager draft launches"
                        );
                        self.draft_graph_disabled = true;
                        self.draft_kernels(
                            embedding_ptr, lm_head, d_block_token_ids, d_block_positions,
                            d_prefix_lens, d_valid_starts, d_slot_ids, d_anchor_ids,
                            d_residual, d_h, d_conv_proj, d_conv_in, d_qkv, d_q, d_k, d_v,
                            d_attn_out, d_o, d_gate_up, d_mlp_mid, d_draft_h, d_cand_ids,
                            d_cand_vals, d_h_proj, d_draft_out, d_block_attn_ws,
                            block_attn_ws_bytes, d_lm_head_ws, lm_head_ws_bytes, batch, stream,
                        )?;
                    }
                }
            } else {
                self.draft_kernels(
                    embedding_ptr, lm_head, d_block_token_ids, d_block_positions,
                    d_prefix_lens, d_valid_starts, d_slot_ids, d_anchor_ids,
                    d_residual, d_h, d_conv_proj, d_conv_in, d_qkv, d_q, d_k, d_v,
                    d_attn_out, d_o, d_gate_up, d_mlp_mid, d_draft_h, d_cand_ids,
                    d_cand_vals, d_h_proj, d_draft_out, d_block_attn_ws,
                    block_attn_ws_bytes, d_lm_head_ws, lm_head_ws_bytes, batch, stream,
                )?;
                if graph_enabled {
                    self.draft_graphs.insert(
                        batch,
                        CapturedDraftGraph {
                            exec: 0,
                            key: cur_key,
                            warm: true,
                        },
                    );
                }
            }

            // 8. Copy [batch, num_draft] i32 draft tokens D2H into pinned host staging and sync.
            let draft_out_bytes = total_draft * std::mem::size_of::<i32>();
            if self
                .scratch
                .draft_out_host
                .as_ref()
                .is_none_or(|b| b.len() < draft_out_bytes)
            {
                self.scratch.draft_out_host =
                    Some(PinnedHostBuffer::new_zeroed(draft_out_bytes.max(256))?);
            }
            let out_host_ptr = self
                .scratch
                .draft_out_host
                .as_ref()
                .unwrap()
                .as_slice()
                .as_ptr() as *mut c_void;
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    out_host_ptr,
                    d_draft_out as *const c_void,
                    draft_out_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            };
            rt.check(rc, "dflash2 draft_out D2H")?;
            let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(rc, "dflash2 draft_block_greedy stream sync")?;

            let mut results = Vec::with_capacity(batch);
            {
                let host_out = self
                    .scratch
                    .draft_out_host
                    .as_ref()
                    .unwrap()
                    .as_slice();
                for b in 0..batch {
                    let mut row = Vec::with_capacity(num_draft);
                    for j in 0..num_draft {
                        let off = (b * num_draft + j) * 4;
                        row.push(i32::from_le_bytes(
                            host_out[off..off + 4].try_into().unwrap(),
                        ));
                    }
                    results.push(row);
                }
            }
            if _df2_do_dump {
                let _ = std::fs::create_dir_all("/tmp/df2dump");
                let host = self
                    .scratch
                    .draft_meta_host
                    .as_ref()
                    .unwrap()
                    .as_slice();
                let read_ids = |off: usize, count: usize| -> Vec<i32> {
                    (0..count)
                        .map(|i| {
                            let o = off + i * 4;
                            i32::from_le_bytes(host[o..o + 4].try_into().unwrap())
                        })
                        .collect()
                };
                let block_token_ids = read_ids(meta_tok_off, total_tokens);
                let block_positions = read_ids(meta_pos_off, total_tokens);
                let prefix_lens_host = read_ids(meta_prefix_off, batch);
                let valid_starts_host = read_ids(meta_valid_off, batch);
                let anchor_ids_dbg = read_ids(meta_anchor_off, batch);
                let slot_ids_dbg = read_ids(meta_slot_off, batch);
                let draft_out_flat: Vec<i32> = results
                    .iter()
                    .flat_map(|v| v.iter().copied())
                    .collect();
                let meta = format!(
                    "block_token_ids={block_token_ids:?}\nblock_positions={block_positions:?}\nprefix_lens={prefix_lens_host:?}\nvalid_starts={valid_starts_host:?}\nanchor_ids={anchor_ids_dbg:?}\nslot_ids={slot_ids_dbg:?}\ndraft_out={draft_out_flat:?}\ncall_idx={_df2_dump_call_idx}\n"
                );
                let _ = std::fs::write("/tmp/df2dump/meta.txt", meta);
                eprintln!("[df2-dump] wrote dumps for call {_df2_dump_call_idx} to /tmp/df2dump");
            }
            Ok(results)
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::*;

// ============================================================================
// Unit Tests (compile & pass with or without `--features cuda`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_DFLASH2_CONFIG_JSON: &str = r#"{
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 5,
        "intermediate_size": 6144,
        "rms_norm_eps": 1e-06,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sliding_window": 2048,
        "rope_theta": 10000000,
        "block_size": 8,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16
        }
    }"#;

    #[test]
    fn parse_dflash2_config_from_json_and_dir() {
        let cfg = DFlash2Config::from_json_str(SAMPLE_DFLASH2_CONFIG_JSON).unwrap();
        assert_eq!(cfg, DFlash2Config::default());
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.intermediate_size, 6144);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.vocab_size, 248_320);
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert!((cfg.rope_theta - 10_000_000.0).abs() < 1e-3);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.sliding_window, 2048);
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.mask_token_id, 248_077);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert!(!cfg.is_causal);

        let non_causal = DFlash2Config::from_json_str(r#"{"is_causal": false}"#).unwrap();
        assert!(!non_causal.is_causal);

        // Top-level HF Qwen3 base config fields (`is_causal: true`, `layer_types: sliding_attention`)
        // must NOT override DFlash 2's bidirectional block diffusion default (`is_causal = false`).
        let hf_base_causal = DFlash2Config::from_json_str(
            r#"{"is_causal": true, "layer_types": ["sliding_attention", "sliding_attention"]}"#,
        )
        .unwrap();
        assert!(!hf_base_causal.is_causal);

        // Explicit `dflash_config.is_causal` override is still honored.
        let explicit_dflash_causal =
            DFlash2Config::from_json_str(r#"{"dflash_config": {"is_causal": true}}"#).unwrap();
        assert!(explicit_dflash_causal.is_causal);

        let snap = DFlash2RingSnapshot {
            prefix_len: 128,
            valid_start: 0,
            layers: vec![(vec![1u8; 4], vec![2u8; 4])],
        };
        assert_eq!(snap.prefix_len, 128);
        assert_eq!(snap.valid_start, 0);
        assert_eq!(snap.layers.len(), 1);

        let dir = std::env::temp_dir().join(format!(
            "dragha_engine-dflash2-cfg-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), SAMPLE_DFLASH2_CONFIG_JSON).unwrap();
        let from_dir = DFlash2Config::from_dir(&dir).unwrap();
        assert_eq!(from_dir, cfg);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reject_invalid_dflash2_configs() {
        let bad_block = r#"{"block_size": 1}"#;
        assert!(DFlash2Config::from_json_str(bad_block).is_err());

        let bad_group = r#"{"hidden_size": 2048, "dflash_config": {"conv_group_size": 15}}"#;
        assert!(DFlash2Config::from_json_str(bad_group).is_err());

        let empty_layers = r#"{"dflash_config": {"target_layer_ids": []}}"#;
        assert!(DFlash2Config::from_json_str(empty_layers).is_err());

        let bad_topk = r#"{"dflash_config": {"selector_top_k": 32}}"#;
        assert!(DFlash2Config::from_json_str(bad_topk).is_err());
    }

    #[test]
    fn dflash2_shim_symbol_manifest_complete() {
        assert_eq!(DFLASH2_SHIM_SYMBOLS.len(), 31);
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_conv_proj_prepare_bf16"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_conv_proj_prepare_nvfp4"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_qkv_norm_rope_split_bf16"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_kv_ring_append_strided_bf16"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_lm_head_nvfp4_argmax"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_lm_head_fp8_block128_topk16"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_quantize_bf16_to_nvfp4"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_gemm_nvfp4_nt"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_copy_aux_slot_bf16"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_conv1d_verify_bf16"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_gdn_verify_split8"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_commit_indexed_state"));
        assert!(DFLASH2_SHIM_SYMBOLS.contains(&"qwen_dflash2_gather_bf16_rows"));
    }
}
