//! Hybrid cache geometry for Qwen4 (plan §Phase 2, item 1).
//!
//! Qwen4 needs two disjoint cache pools, because its 40 layers are not all
//! attention layers:
//!
//! * **Pool A — paged QSA cache**, allocated *only* for the `N_full = 10`
//!   `full_attention` layers (`layers.{3,7,…,39}`). Each token stores BF16
//!   `k`/`v` of shape `[num_kv_heads=2, head_dim=256]` plus a group-4 mean
//!   compressed indexer key `[indexer_kv_heads=1, indexer_head_dim=128]`.
//! * **Pool B — fixed hybrid sequence state**, allocated for *every* layer that
//!   carries recurrent state: 30 GDN layers (`ssm` + depthwise `conv1d`), the
//!   single PLE layer (`layers.1`, dilated `conv1d` + 2-token n-gram context)
//!   and the 10 QSA layers' partial-RoPE tail ring.
//!
//! This module only owns the *geometry* (sizes, strides, byte budgets) and the
//! host-side snapshot of Pool B used to gate prefix caching. It deliberately
//! has no dependency on `worker::cache_engine` (which owns device allocation)
//! and none on any DeepSeek/MLA/YoCo type.

use crate::model_executor::models::qwen4::config::Qwen4TextConfig;

/// Default paged-cache block size; must stay divisible by
/// `indexer_compress_ratio` so a block never splits a compressed group.
pub const DEFAULT_BLOCK_SIZE: usize = 64;

/// Block sizes accepted by [`HybridCacheGeometry::new`].
pub const SUPPORTED_BLOCK_SIZES: &[usize] = &[16, 32, 64, 128];

/// Bytes per QSA `k`/`v` element (BF16).
const DEFAULT_KV_ELEMENT_BYTES: usize = 2;

/// Bytes per GDN `ssm` element when `mamba_ssm_dtype = "float32"`.
const SSM_ELEMENT_BYTES: usize = 4;

/// Bytes per indexer / conv / tail element (BF16).
const DEFAULT_SIDE_ELEMENT_BYTES: usize = 2;

/// Head dimensions accepted for FP8 KV rows (1 B E4M3 element + F32 scale).
pub const FP8_KV_SUPPORTED_HEAD_DIMS: &[usize] = &[64, 128, 256];

/// Inline F32 scale bytes appended after each FP8 head row.
const FP8_KV_SCALE_BYTES: usize = std::mem::size_of::<f32>();

/// Alignment (bytes) of each FP8 head row.
const FP8_KV_ROW_ALIGNMENT: usize = 16;

/// Numeric storage of the paged QSA `k`/`v` cache rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum KvCacheStorage {
    /// Uncompressed BF16 (`2 B` per element).
    #[default]
    Bf16,
    /// NVFP4 E2M1 packed nibbles + 1 FP8 E4M3 scale per 16 elements (`9 B` per 16 elements).
    Fp4,
    /// Rowwise FP8 E4M3 (1 B per element) + inline F32 scale per head row,
    /// padded to 16 B row alignment (`align16(head_dim + 4)` bytes per row).
    Fp8,
    /// Asymmetric mixed storage (ModelOpt A3): FP8 E4M3 keys (`272 B/head` at `D=256`)
    /// paired with NVFP4 E2M1 values (`144 B/head` at `D=256`).
    Fp8K_Fp4V,
}

impl KvCacheStorage {
    /// Parse `DRAGHAENGINE_KV_CACHE_DTYPE` (`bf16`|`bfloat16`|`fp4`|`nvfp4`|`fp8`|`fp8k_fp4v`).
    pub fn from_str_opt(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp4" | "nvfp4" => Ok(Self::Fp4),
            "fp8" => Ok(Self::Fp8),
            "fp8k_fp4v" => Ok(Self::Fp8K_Fp4V),
            other => Err(format!(
                "unsupported kv_cache_dtype {other:?}: expected bf16, fp4, fp8, or fp8k_fp4v"
            )),
        }
    }

    /// Bytes stored per head row of length `head_dim` for symmetric KV storage
    /// (for asymmetric [`Self::Fp8K_Fp4V`], returns the key row width; prefer
    /// [`Self::k_head_row_bytes`] and [`Self::v_head_row_bytes`]).
    ///
    /// FP8 rows are `align16(head_dim + 4)`: `head_dim` inline E4M3 bytes
    /// followed by one F32 scale, zero-padded to a 16 B boundary.
    pub fn head_row_bytes(self, head_dim: usize) -> usize {
        self.k_head_row_bytes(head_dim)
    }

    /// Bytes stored per `k_cache` head row of length `head_dim`.
    pub fn k_head_row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Bf16 => head_dim * DEFAULT_KV_ELEMENT_BYTES,
            Self::Fp4 => (head_dim / 2) + (head_dim / 16),
            Self::Fp8 | Self::Fp8K_Fp4V => {
                (head_dim + FP8_KV_SCALE_BYTES).div_ceil(FP8_KV_ROW_ALIGNMENT)
                    * FP8_KV_ROW_ALIGNMENT
            }
        }
    }

    /// Bytes stored per `v_cache` head row of length `head_dim`.
    pub fn v_head_row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Bf16 => head_dim * DEFAULT_KV_ELEMENT_BYTES,
            Self::Fp4 | Self::Fp8K_Fp4V => (head_dim / 2) + (head_dim / 16),
            Self::Fp8 => {
                (head_dim + FP8_KV_SCALE_BYTES).div_ceil(FP8_KV_ROW_ALIGNMENT)
                    * FP8_KV_ROW_ALIGNMENT
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp4 => "fp4",
            Self::Fp8 => "fp8",
            Self::Fp8K_Fp4V => "fp8k_fp4v",
        }
    }
}

/// Numeric storage of QSA compressed indexer key rows (`idx_k_cache`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexKeyStorage {
    /// Uncompressed BF16 (`2 B` per element).
    #[default]
    Bf16,
    /// Per-row symmetric INT8 codes (`amax/127` scale) + inline F32 scale per
    /// row, padded to 16 B (`align16(head_dim + 4)` bytes per row). Probe
    /// recall@512 on real traces: INT8 0.9961 vs FP4 0.9600 (Sprint 35.3).
    Int8,
}

impl IndexKeyStorage {
    /// Parse `DRAGHAENGINE_INDEX_KEY_DTYPE` (`bf16`|`int8`).
    pub fn from_str_opt(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "bf16" | "bfloat16" => Ok(Self::Bf16),
            "int8" => Ok(Self::Int8),
            other => Err(format!(
                "unsupported index_key_dtype {other:?}: expected bf16 or int8"
            )),
        }
    }

    /// Bytes stored per indexer head row of length `head_dim`. INT8 rows are
    /// `align16(head_dim + 4)`: `head_dim` int8 codes, F32 scale, zero padding.
    pub fn head_row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Bf16 => head_dim * DEFAULT_SIDE_ELEMENT_BYTES,
            Self::Int8 => {
                (head_dim + FP8_KV_SCALE_BYTES).div_ceil(FP8_KV_ROW_ALIGNMENT)
                    * FP8_KV_ROW_ALIGNMENT
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
        }
    }
}

/// Numeric storage of the GDN recurrent state (`s`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SsmStorage {
    /// `F32`, the verified `mamba_ssm_dtype="float32"` default.
    F32,
    /// `BF16`, opt-in via `DRAGHAENGINE_SSM_DTYPE=bf16`.
    Bf16,
    /// Dynamic per-`[K, 64]` tile FP8 E4M3 + FP32 tile scales (ModelOpt A1),
    /// opt-in via `DRAGHAENGINE_SSM_DTYPE=fp8`.
    Fp8,
}

impl SsmStorage {
    /// Resolve from the `mamba_ssm_dtype` config value. Qwen4 checkpoints ship
    /// `"float32"`; anything else is rejected so a typo cannot silently halve
    /// state precision.
    pub fn from_config(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "float32" | "fp32" | "f32" => Ok(Self::F32),
            "bfloat16" | "bf16" => Ok(Self::Bf16),
            "fp8" | "fp8_e4m3" => Ok(Self::Fp8),
            other => Err(format!(
                "unsupported mamba_ssm_dtype {other:?}: expected float32, bfloat16, or fp8"
            )),
        }
    }

    /// Bytes required per stored element.
    pub fn element_bytes(self) -> usize {
        match self {
            Self::F32 => SSM_ELEMENT_BYTES,
            Self::Bf16 => 2,
            Self::Fp8 => 1,
        }
    }

    /// True when per-`[K, 64]` tile FP8 state + FP32 scale slab is active.
    pub fn is_fp8(self) -> bool {
        matches!(self, Self::Fp8)
    }
}

/// Per-sequence geometry of Pool B (the recurrent state slab).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridStateGeometry {
    /// Number of GDN (`linear_attention`) layers carrying an `S` matrix.
    pub gdn_layers: usize,
    /// Number of QSA (`full_attention`) layers carrying a partial-RoPE tail.
    pub qsa_layers: usize,
    /// GDN SSM element shape per layer: `[v_heads, key_dim, value_dim]`.
    pub ssm_shape: [usize; 3],
    /// Bytes per SSM element.
    pub ssm_element_bytes: usize,
    /// GDN depthwise conv width (`conv_kernel_dim - 1` carry + 1 live token).
    pub gdn_conv_shape: [usize; 2],
    /// PLE dilated conv history length (`3 * (conv_kernel_size - 1)`).
    pub ple_conv_shape: [usize; 2],
    /// PLE 2-token n-gram context width.
    pub ple_token_ctx_width: usize,
    /// QSA tail ring shape per layer: `[tail_tokens, head_dim]`.
    pub qsa_tail_shape: [usize; 2],
    /// Tokens of raw `k` kept in the QSA tail ring (`kbuf/2`).
    pub qsa_tail_k_tokens: usize,
    /// Tokens of `cos`/`sin` pairs kept in the QSA tail ring.
    pub qsa_tail_rope_tokens: usize,
    /// Indexer head dimension (`128`), used by CUDA `tail_state` kernels.
    pub indexer_head_dim: usize,
    /// Indexer compression ratio (`4`), used by CUDA `tail_state` kernels (`ratio - 1` rows).
    pub indexer_compress_ratio: usize,
}

impl HybridStateGeometry {
    /// Derive Pool B geometry from a parsed Qwen4 text config.
    pub fn from_config(cfg: &Qwen4TextConfig) -> Result<Self, String> {
        let storage = SsmStorage::from_config(&cfg.mamba_ssm_dtype)?;
        let gdn_layers = cfg.num_linear_attention_layers();
        let qsa_layers = cfg.num_full_attention_layers();
        if gdn_layers + qsa_layers != cfg.num_hidden_layers {
            return Err(format!(
                "layer_types cover {} of {} layers",
                gdn_layers + qsa_layers,
                cfg.num_hidden_layers
            ));
        }

        let gdn_conv_width = cfg
            .linear_conv_kernel_dim
            .checked_sub(1)
            .ok_or_else(|| "linear_conv_kernel_dim must be > 0".to_string())?;
        let rope_dim = cfg.rotary_dim();
        if rope_dim % 2 != 0 {
            return Err("rotary_dim must be even for cos/sin tail storage".into());
        }

        Ok(Self {
            gdn_layers,
            qsa_layers,
            ssm_shape: [
                cfg.linear_num_value_heads,
                cfg.linear_key_head_dim,
                cfg.linear_value_head_dim,
            ],
            ssm_element_bytes: storage.element_bytes(),
            gdn_conv_shape: [cfg.gdn_qkv_width(), gdn_conv_width],
            ple_conv_shape: [
                cfg.hidden_size * cfg.hc_count,
                3 * (cfg.ple_conv_kernel_size - 1),
            ],
            ple_token_ctx_width: 2,
            qsa_tail_shape: [3, cfg.head_dim],
            qsa_tail_k_tokens: cfg.head_dim / 2,
            qsa_tail_rope_tokens: rope_dim / 2,
            indexer_head_dim: cfg.indexer_head_dim,
            indexer_compress_ratio: cfg.indexer_compress_ratio,
        })
    }

    /// Bytes of the GDN SSM slab for one sequence slot across one GDN layer.
    pub fn ssm_bytes_per_layer(&self) -> usize {
        self.ssm_shape.iter().product::<usize>() * self.ssm_element_bytes
    }

    /// Bytes of the GDN SSM slab for one sequence slot.
    pub fn ssm_bytes(&self) -> usize {
        self.gdn_layers * self.ssm_bytes_per_layer()
    }

    /// Number of 64-column `V` tiles per head for dynamic FP8 GDN state scales (`ceil(V / 64)`).
    pub fn ssm_v_tiles(&self) -> usize {
        self.ssm_shape[2].div_ceil(64).max(1)
    }

    /// Bytes of the FP32 per-`[K, 64]` tile scale slab for one sequence slot across one GDN layer
    /// (`v_heads * ceil(value_dim / 64) * 4` when `ssm_element_bytes == 1`, else `0`).
    pub fn ssm_scale_bytes_per_layer(&self) -> usize {
        if self.ssm_element_bytes == 1 {
            self.ssm_shape[0] * self.ssm_v_tiles() * std::mem::size_of::<f32>()
        } else {
            0
        }
    }

    /// Bytes of the FP32 per-tile scale slab across all GDN layers for one sequence slot.
    pub fn ssm_scale_bytes(&self) -> usize {
        self.gdn_layers * self.ssm_scale_bytes_per_layer()
    }

    /// Bytes of the GDN depthwise-conv slab for one sequence slot across one GDN layer.
    pub fn gdn_conv_bytes_per_layer(&self) -> usize {
        self.gdn_conv_shape.iter().product::<usize>() * DEFAULT_SIDE_ELEMENT_BYTES
    }

    /// Bytes of the GDN depthwise-conv slab for one sequence slot.
    pub fn gdn_conv_bytes(&self) -> usize {
        self.gdn_layers * self.gdn_conv_bytes_per_layer()
    }

    /// Bytes of the PLE dilated-conv slab for one sequence slot.
    pub fn ple_conv_bytes(&self) -> usize {
        self.ple_conv_shape.iter().product::<usize>() * DEFAULT_SIDE_ELEMENT_BYTES
    }

    /// Bytes of the PLE n-gram token context for one sequence slot (`I64`).
    pub fn ple_token_ctx_bytes(&self) -> usize {
        self.ple_token_ctx_width * 8
    }

    /// Bytes of the QSA partial-RoPE tail ring for one sequence slot, excluded
    /// from the total; see [`Self::bytes_per_seq`].
    pub fn qsa_tail_bytes_per_layer(&self) -> usize {
        self.qsa_tail_shape.iter().product::<usize>() * DEFAULT_SIDE_ELEMENT_BYTES
    }

    /// Bytes of the QSA tail ring across all full-attention layers.
    pub fn qsa_tail_bytes(&self) -> usize {
        self.qsa_layers * self.qsa_tail_bytes_per_layer()
    }

    /// Bytes of the CUDA QSA indexer tail (`tail_state`, `f32`) for one sequence slot
    /// across one full-attention layer:
    /// `(indexer_compress_ratio - 1) * 3 * indexer_head_dim * size_of::<f32>()`.
    ///
    /// Matches `qsa_indexer.cuh`:
    /// `tail_state + (int64_t)state_slot * (ratio - 1) * 3 * idx_head_dim` (in `float`).
    pub fn qsa_cuda_tail_bytes_per_layer(&self) -> usize {
        self.indexer_compress_ratio.saturating_sub(1)
            * 3
            * self.indexer_head_dim
            * std::mem::size_of::<f32>()
    }

    /// Bytes of the CUDA QSA indexer tail across all full-attention layers for one sequence slot.
    pub fn qsa_cuda_tail_bytes(&self) -> usize {
        self.qsa_layers * self.qsa_cuda_tail_bytes_per_layer()
    }

    /// Bytes of the QSA tail-length scalar for one full-attention layer (`i32`).
    pub fn qsa_tail_len_bytes_per_layer(&self) -> usize {
        std::mem::size_of::<i32>()
    }

    /// Bytes of the QSA tail-length array across all full-attention layers (`i32` per layer).
    pub fn qsa_tail_len_bytes(&self) -> usize {
        self.qsa_layers * self.qsa_tail_len_bytes_per_layer()
    }

    /// Total Pool B bytes for one sequence slot (`~61.6 MB` at production FP32 geometry).
    pub fn bytes_per_seq(&self) -> usize {
        self.ssm_bytes()
            + self.ssm_scale_bytes()
            + self.gdn_conv_bytes()
            + self.ple_conv_bytes()
            + self.ple_token_ctx_bytes()
            + self.qsa_tail_bytes()
            + self.qsa_tail_len_bytes()
    }

    /// Byte offsets and sizes of each of the 6 Pool B slabs for one sequence slot.
    pub fn slot_layout(&self) -> HybridStateSlotLayout {
        let gdn_ssm_offset = 0;
        let gdn_ssm_bytes = self.ssm_bytes();
        let gdn_conv_offset = gdn_ssm_offset + gdn_ssm_bytes;
        let gdn_conv_bytes = self.gdn_conv_bytes();
        let ple_conv_offset = gdn_conv_offset + gdn_conv_bytes;
        let ple_conv_bytes = self.ple_conv_bytes();
        let ple_token_ctx_offset = ple_conv_offset + ple_conv_bytes;
        let ple_token_ctx_bytes = self.ple_token_ctx_bytes();
        let qsa_idx_tail_offset = ple_token_ctx_offset + ple_token_ctx_bytes;
        let qsa_idx_tail_bytes = self.qsa_tail_bytes();
        let qsa_tail_len_offset = qsa_idx_tail_offset + qsa_idx_tail_bytes;
        let qsa_tail_len_bytes = self.qsa_tail_len_bytes();
        HybridStateSlotLayout {
            gdn_ssm_offset,
            gdn_ssm_bytes,
            gdn_conv_offset,
            gdn_conv_bytes,
            ple_conv_offset,
            ple_conv_bytes,
            ple_token_ctx_offset,
            ple_token_ctx_bytes,
            qsa_idx_tail_offset,
            qsa_idx_tail_bytes,
            qsa_tail_len_offset,
            qsa_tail_len_bytes,
            total_bytes_per_seq: qsa_tail_len_offset + qsa_tail_len_bytes,
        }
    }

    /// Symbols that must be copied when forking or recycling a state slot.
    ///
    /// `zero_states` clears every buffer; `clone_states` copies them so a forked
    /// sequence inherits the parent's recurrent history exactly.
    pub const SLOT_FIELDS: [&'static str; 6] = [
        "gdn_ssm_state",
        "gdn_conv_state",
        "ple_conv_state",
        "ple_token_ctx",
        "qsa_idx_tail",
        "qsa_tail_len",
    ];
}

/// Byte layout of the 6 Pool B sub-slabs for one sequence slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridStateSlotLayout {
    pub gdn_ssm_offset: usize,
    pub gdn_ssm_bytes: usize,
    pub gdn_conv_offset: usize,
    pub gdn_conv_bytes: usize,
    pub ple_conv_offset: usize,
    pub ple_conv_bytes: usize,
    pub ple_token_ctx_offset: usize,
    pub ple_token_ctx_bytes: usize,
    pub qsa_idx_tail_offset: usize,
    pub qsa_idx_tail_bytes: usize,
    pub qsa_tail_len_offset: usize,
    pub qsa_tail_len_bytes: usize,
    pub total_bytes_per_seq: usize,
}

/// Pool A geometry: the paged QSA cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaPagedCacheGeometry {
    /// Tokens per block (divisible by `indexer_compress_ratio`).
    pub block_size: usize,
    /// `indexer_compress_ratio` (`4`): keys pooled per compressed indexer row.
    pub compress_ratio: usize,
    /// Number of QSA layers holding a paged cache.
    pub layers: usize,
    /// GQA KV heads (`2`).
    pub num_kv_heads: usize,
    /// Attention head dim (`256`).
    pub head_dim: usize,
    /// Indexer KV heads (`1`).
    pub indexer_kv_heads: usize,
    /// Indexer head dim (`128`).
    pub indexer_head_dim: usize,
    /// Storage dtype (`bf16`, NVFP4 `fp4`, or FP8 `fp8`) for `k_cache` and `v_cache`.
    pub kv_storage: KvCacheStorage,
    /// Storage dtype (`bf16` or `int8`) for compressed `idx_k_cache` rows.
    pub idx_storage: IndexKeyStorage,
}

impl QsaPagedCacheGeometry {
    /// Compressed indexer rows per block.
    pub fn idx_rows_per_block(&self) -> usize {
        self.block_size / self.compress_ratio
    }

    /// Bytes of one `k_cache` token row across `num_kv_heads` for one QSA layer.
    pub fn k_token_bytes(&self) -> usize {
        self.num_kv_heads * self.kv_storage.k_head_row_bytes(self.head_dim)
    }

    /// Bytes of one `v_cache` token row across `num_kv_heads` for one QSA layer.
    pub fn v_token_bytes(&self) -> usize {
        self.num_kv_heads * self.kv_storage.v_head_row_bytes(self.head_dim)
    }

    /// Bytes of one compressed `idx_k_cache` row across `indexer_kv_heads` for one QSA layer.
    pub fn idx_k_token_bytes(&self) -> usize {
        self.indexer_kv_heads * self.idx_storage.head_row_bytes(self.indexer_head_dim)
    }

    /// Bytes of `k_cache` for one block in one QSA layer.
    pub fn k_bytes_per_block_per_layer(&self) -> usize {
        self.block_size * self.k_token_bytes()
    }

    /// Bytes of `v_cache` for one block in one QSA layer.
    pub fn v_bytes_per_block_per_layer(&self) -> usize {
        self.block_size * self.v_token_bytes()
    }

    /// Bytes of `idx_k_cache` for one block in one QSA layer.
    pub fn idx_k_bytes_per_block_per_layer(&self) -> usize {
        self.idx_rows_per_block() * self.idx_k_token_bytes()
    }

    /// Bytes of `k_cache` for one block across all QSA layers.
    pub fn k_bytes_per_block(&self) -> usize {
        self.layers * self.k_bytes_per_block_per_layer()
    }

    /// Bytes of `v_cache` for one block across all QSA layers.
    pub fn v_bytes_per_block(&self) -> usize {
        self.layers * self.v_bytes_per_block_per_layer()
    }

    /// Bytes of `idx_k_cache` for one block across all QSA layers.
    pub fn idx_k_bytes_per_block(&self) -> usize {
        self.layers * self.idx_k_bytes_per_block_per_layer()
    }

    /// Bytes of all paged tensors for one block.
    pub fn bytes_per_block(&self) -> usize {
        self.k_bytes_per_block() + self.v_bytes_per_block() + self.idx_k_bytes_per_block()
    }

    /// Bytes per cached token (`20.64 KB` at production geometry) — tuned by the
    /// indexer compression, not by the attention length budget.
    pub fn bytes_per_token(&self) -> usize {
        self.bytes_per_block() / self.block_size
    }

    /// Blocks required to hold `tokens` positions.
    pub fn blocks_for_tokens(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.block_size)
    }

    /// Total paged-cache bytes for `num_blocks` blocks.
    pub fn total_bytes(&self, num_blocks: usize) -> usize {
        num_blocks * self.bytes_per_block()
    }

    /// Flat slot index for `(block, offset)`, mirroring the kernels'
    /// `slot_mapping = block * block_size + offset` contract. `.4` offsets are
    /// rejected because they are not a whole compressed group.
    pub fn slot(&self, block: usize, offset: usize) -> Result<usize, String> {
        if offset >= self.block_size {
            return Err(format!(
                "offset {offset} outside block_size {}",
                self.block_size
            ));
        }
        if offset % self.compress_ratio != 0 {
            return Err(format!(
                "offset {offset} is not aligned to compress_ratio {}",
                self.compress_ratio
            ));
        }
        Ok(block * self.block_size + offset)
    }
}

/// Combined hybrid cache geometry: Pool A + Pool B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridCacheGeometry {
    /// Pool A: paged QSA cache.
    pub paged: QsaPagedCacheGeometry,
    /// Pool B: per-sequence recurrent state.
    pub state: HybridStateGeometry,
    /// Number of fixed state slots (`num_state_slots`).
    pub num_state_slots: usize,
}

impl HybridCacheGeometry {
    /// Build the full geometry for a config, validating the block size against
    /// `indexer_compress_ratio`.
    pub fn new(
        cfg: &Qwen4TextConfig,
        block_size: usize,
        num_state_slots: usize,
    ) -> Result<Self, String> {
        Self::new_with_kv_storage(cfg, block_size, num_state_slots, KvCacheStorage::Bf16)
    }

    /// Build the full geometry with explicit Pool A KV storage dtype.
    pub fn new_with_kv_storage(
        cfg: &Qwen4TextConfig,
        block_size: usize,
        num_state_slots: usize,
        kv_storage: KvCacheStorage,
    ) -> Result<Self, String> {
        Self::new_with_kv_and_idx_storage(
            cfg,
            block_size,
            num_state_slots,
            kv_storage,
            IndexKeyStorage::Bf16,
        )
    }

    /// Build the full geometry with explicit Pool A KV and index-key storage dtypes.
    pub fn new_with_kv_and_idx_storage(
        cfg: &Qwen4TextConfig,
        block_size: usize,
        num_state_slots: usize,
        kv_storage: KvCacheStorage,
        idx_storage: IndexKeyStorage,
    ) -> Result<Self, String> {
        if !SUPPORTED_BLOCK_SIZES.contains(&block_size) {
            return Err(format!(
                "block_size {block_size} unsupported: expected one of {SUPPORTED_BLOCK_SIZES:?}"
            ));
        }
        if cfg.indexer_compress_ratio == 0 {
            return Err("indexer_compress_ratio must be positive".into());
        }
        if block_size % cfg.indexer_compress_ratio != 0 {
            return Err(format!(
                "block_size {block_size} must be divisible by indexer_compress_ratio {}",
                cfg.indexer_compress_ratio
            ));
        }
        if num_state_slots == 0 {
            return Err("num_state_slots must be positive".into());
        }
        if matches!(kv_storage, KvCacheStorage::Fp4 | KvCacheStorage::Fp8K_Fp4V)
            && cfg.head_dim % 32 != 0
        {
            return Err(format!(
                "FP4 KV cache requires head_dim divisible by 32, got {}",
                cfg.head_dim
            ));
        }
        if idx_storage == IndexKeyStorage::Int8 && cfg.indexer_head_dim % 4 != 0 {
            return Err(format!(
                "INT8 index keys require indexer_head_dim divisible by 4 (inline F32 scale alignment), got {}",
                cfg.indexer_head_dim
            ));
        }
        if matches!(kv_storage, KvCacheStorage::Fp8 | KvCacheStorage::Fp8K_Fp4V)
            && !FP8_KV_SUPPORTED_HEAD_DIMS.contains(&cfg.head_dim)
        {
            return Err(format!(
                "FP8 KV cache requires head_dim one of {FP8_KV_SUPPORTED_HEAD_DIMS:?}, got {}",
                cfg.head_dim
            ));
        }
        Ok(Self {
            paged: QsaPagedCacheGeometry {
                block_size,
                compress_ratio: cfg.indexer_compress_ratio,
                layers: cfg.num_full_attention_layers(),
                num_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                indexer_kv_heads: cfg.indexer_kv_heads,
                indexer_head_dim: cfg.indexer_head_dim,
                kv_storage,
                idx_storage,
            },
            state: HybridStateGeometry::from_config(cfg)?,
            num_state_slots,
        })
    }

    /// Default geometry (`block_size = 64`, one slot per sequence capacity).
    pub fn with_defaults(cfg: &Qwen4TextConfig, max_num_seqs: usize) -> Result<Self, String> {
        Self::new(cfg, DEFAULT_BLOCK_SIZE, max_num_seqs.max(1))
    }

    /// Total Pool B bytes for every slot.
    pub fn state_pool_bytes(&self) -> usize {
        self.num_state_slots * self.state.bytes_per_seq()
    }

    /// Total Pool A bytes for `num_blocks` blocks.
    pub fn paged_pool_bytes(&self, num_blocks: usize) -> usize {
        self.paged.total_bytes(num_blocks)
    }

    /// Combined bytes for both pools.
    pub fn total_bytes(&self, num_blocks: usize) -> usize {
        self.state_pool_bytes() + self.paged_pool_bytes(num_blocks)
    }
}

/// Overflow-safe byte-size accounting for the hybrid pools.
///
/// `num_state_slots × 61.6 MB` and `num_blocks × 1.3 MB` both exceed `u32`, so
/// every product goes through `checked_*` before it reaches a `usize`.
pub fn checked_total_bytes(
    geometry: &HybridCacheGeometry,
    num_blocks: usize,
) -> Result<usize, String> {
    let state = geometry
        .state
        .bytes_per_seq()
        .checked_mul(geometry.num_state_slots)
        .ok_or_else(|| "state pool byte size overflows usize".to_string())?;
    let paged = geometry
        .paged
        .bytes_per_block()
        .checked_mul(num_blocks)
        .ok_or_else(|| "paged pool byte size overflows usize".to_string())?;
    state
        .checked_add(paged)
        .ok_or_else(|| "combined pool byte size overflows usize".to_string())
}

/// Host-side snapshot of one sequence slot's Pool B state.
///
/// Prefix caching is only sound for Qwen4 when the 30 GDN recurrent states are
/// restored alongside the paged QSA blocks: reusing a prefix without its state
/// checkpoint silently corrupts every later token. `None` for any buffer means
/// the checkpoint is incomplete and must not be used as a cache hit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HybridStateSnapshot {
    /// GDN SSM state, `[gdn_layers, v_heads, key_dim, value_dim]` in storage order.
    pub gdn_ssm_state: Option<Vec<u8>>,
    /// GDN depthwise-conv carry, `[gdn_layers, conv_width, conv_len]`.
    pub gdn_conv_state: Option<Vec<u8>>,
    /// PLE dilated-conv history for `layers.1`.
    pub ple_conv_state: Option<Vec<u8>>,
    /// PLE 2-token n-gram context (`I64`, little-endian).
    pub ple_token_ctx: Option<Vec<u8>>,
    /// QSA partial-RoPE tail ring, `[qsa_layers, 3, head_dim]`.
    pub qsa_idx_tail: Option<Vec<u8>>,
    /// Valid tail length per QSA layer.
    pub qsa_tail_len: Option<Vec<u8>>,
}

impl HybridStateSnapshot {
    /// `true` only when every buffer is present and correctly sized, i.e. the
    /// snapshot can be restored bit-exactly.
    pub fn is_complete(&self, geometry: &HybridStateGeometry) -> bool {
        self.gdn_ssm_state.as_ref().is_some_and(|b| b.len() == geometry.ssm_bytes())
            && self
                .gdn_conv_state
                .as_ref()
                .is_some_and(|b| b.len() == geometry.gdn_conv_bytes())
            && self
                .ple_conv_state
                .as_ref()
                .is_some_and(|b| b.len() == geometry.ple_conv_bytes())
            && self
                .ple_token_ctx
                .as_ref()
                .is_some_and(|b| b.len() == geometry.ple_token_ctx_bytes())
            && self
                .qsa_idx_tail
                .as_ref()
                .is_some_and(|b| b.len() == geometry.qsa_tail_bytes())
            && self
                .qsa_tail_len
                .as_ref()
                .is_some_and(|b| b.len() == geometry.qsa_tail_len_bytes())
    }

    /// Total captured bytes (0 for absent buffers).
    pub fn captured_bytes(&self) -> usize {
        [
            &self.gdn_ssm_state,
            &self.gdn_conv_state,
            &self.ple_conv_state,
            &self.ple_token_ctx,
            &self.qsa_idx_tail,
            &self.qsa_tail_len,
        ]
        .into_iter()
        .flatten()
        .map(Vec::len)
        .sum()
    }
}

/// Prefix-cache admission policy for the hybrid cache.
///
/// The plan requires prefix reuse to fail closed until state checkpointing is
/// wired, and to stay disabled for the two mutation modes that break GDN state
/// causality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixCachePolicy {
    /// `false` until [`HybridStateSnapshot`] capture/restore is implemented.
    pub hybrid_state_checkpointing: bool,
    /// Middle-block compaction invalidates recurrent state; must stay `false`.
    pub compact_middle_blocks: bool,
    /// And so does suffix reuse/editing.
    pub suffix_map: bool,
}

impl Default for PrefixCachePolicy {
    fn default() -> Self {
        Self {
            hybrid_state_checkpointing: false,
            compact_middle_blocks: false,
            suffix_map: false,
        }
    }
}

impl PrefixCachePolicy {
    /// Whether a prefix cache hit may be served.
    pub fn allow_prefix_hit(&self) -> bool {
        self.hybrid_state_checkpointing && !self.compact_middle_blocks && !self.suffix_map
    }

    /// Reject any request that would enable a state-invalidating mode.
    pub fn validate(&self) -> Result<(), String> {
        if self.compact_middle_blocks {
            return Err(
                "compact_middle_blocks is unsupported: it invalidates GDN recurrent state".into(),
            );
        }
        if self.suffix_map {
            return Err("suffix_map is unsupported: it invalidates GDN recurrent state".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_geometry_matches_plan_budget() {
        let cfg = Qwen4TextConfig::default();
        let g = HybridCacheGeometry::new(&cfg, DEFAULT_BLOCK_SIZE, 4).unwrap();
        // Pool A: 10 layers x 2 heads x 256 dim x 2 B for k and v.
        assert_eq!(g.paged.k_bytes_per_block(), 10 * 64 * 2 * 256 * 2);
        assert_eq!(g.paged.v_bytes_per_block(), g.paged.k_bytes_per_block());
        // Indexer: 10 layers x 16 compressed rows x 1 head x 128 dim x 2 B.
        assert_eq!(g.paged.idx_rows_per_block(), 16);
        assert_eq!(g.paged.idx_k_bytes_per_block(), 10 * 16 * 128 * 2);
        // 20 KB/token attention + 0.64 KB/token indexer.
        assert_eq!(g.paged.bytes_per_token(), 20 * 1024 + 640);
        // Pool B: 60.0 MB ssm + 1.44 MB gdn conv + 144 KB ple conv + 15 KB tail (+ ctx/len metadata).
        assert_eq!(g.state.ssm_bytes(), 30 * 32 * 128 * 128 * 4);
        assert_eq!(
            g.state.bytes_per_seq(),
            cfg.hybrid_state_bytes_per_seq()
                + g.state.ple_token_ctx_bytes()
                + g.state.qsa_tail_len_bytes()
        );
        assert!(g.state.bytes_per_seq() > 60_000_000);
    }

    #[test]
    fn index_key_int8_geometry() {
        let cfg = Qwen4TextConfig::default();
        let g = HybridCacheGeometry::new_with_kv_and_idx_storage(
            &cfg,
            64,
            1,
            KvCacheStorage::Bf16,
            IndexKeyStorage::Int8,
        )
        .unwrap();
        // align16(128 + 4) = 144 B/row; BF16 default stays 256 B/row.
        assert_eq!(g.paged.idx_k_token_bytes(), 144);
        assert_eq!(g.paged.idx_k_bytes_per_block(), 10 * 16 * 144);
        let gbf = HybridCacheGeometry::new_with_kv_storage(&cfg, 64, 1, KvCacheStorage::Bf16).unwrap();
        assert_eq!(gbf.paged.idx_k_token_bytes(), 256);
        assert_eq!(IndexKeyStorage::Int8.head_row_bytes(128), 144);
        assert_eq!(IndexKeyStorage::from_str_opt("int8").unwrap(), IndexKeyStorage::Int8);
        assert!(IndexKeyStorage::from_str_opt("fp4").is_err());
    }

    #[test]
    fn state_geometry_decomposes_into_named_slabs() {
        let cfg = Qwen4TextConfig::default();
        let s = HybridStateGeometry::from_config(&cfg).unwrap();
        assert_eq!(s.gdn_layers, 30);
        assert_eq!(s.qsa_layers, 10);
        assert_eq!(s.gdn_conv_shape, [8192, 3]);
        assert_eq!(s.ple_conv_shape, [8192, 9]);
        assert_eq!(s.ple_token_ctx_width, 2);
        assert_eq!(s.qsa_tail_k_tokens, 128);
        assert_eq!(s.qsa_tail_rope_tokens, 32);
        assert_eq!(s.ple_token_ctx_bytes(), 16);
        assert_eq!(s.gdn_conv_bytes(), 30 * 8192 * 3 * 2);
        assert_eq!(s.ple_conv_bytes(), 147_456);
        assert_eq!(s.qsa_tail_bytes(), 10 * 3 * 256 * 2);
        assert_eq!(HybridStateGeometry::SLOT_FIELDS.len(), 6);
    }

    #[test]
    fn block_size_must_divide_compression_ratio() {
        let cfg = Qwen4TextConfig::default();
        assert!(HybridCacheGeometry::new(&cfg, 64, 1).is_ok());
        assert!(HybridCacheGeometry::new(&cfg, 16, 1).is_ok());
        // 6 and 48 are not supported block sizes at all.
        assert!(HybridCacheGeometry::new(&cfg, 6, 1).is_err());
        // 10 is unsupported; 32 is fine but a 3-ratio would reject.
        let mut odd = cfg.clone();
        odd.indexer_compress_ratio = 3;
        assert!(HybridCacheGeometry::new(&odd, 32, 1).is_err());
        assert!(HybridCacheGeometry::new(&cfg, 64, 0).is_err());
    }

    #[test]
    fn slot_mapping_is_group_aligned() {
        let cfg = Qwen4TextConfig::default();
        let g = HybridCacheGeometry::new(&cfg, 64, 2).unwrap();
        assert_eq!(g.paged.slot(0, 0).unwrap(), 0);
        assert_eq!(g.paged.slot(2, 60).unwrap(), 188);
        assert!(g.paged.slot(0, 1).is_err());
        assert!(g.paged.slot(0, 64).is_err());
    }

    #[test]
    fn byte_budget_is_overflow_checked() {
        let cfg = Qwen4TextConfig::default();
        let g = HybridCacheGeometry::new(&cfg, 64, 64).unwrap();
        let total = checked_total_bytes(&g, 16_384).unwrap();
        // Pool B = 64 slots x ~61.6 MB; Pool A = 16384 blocks x ~640 KB.
        assert_eq!(total, 64 * g.state.bytes_per_seq() + 16_384 * g.paged.bytes_per_block());
        assert!(checked_total_bytes(&g, usize::MAX).is_err());
    }

    #[test]
    fn fp4_kv_cache_shrinks_pool_a_by_3_3x() {
        let cfg = Qwen4TextConfig::default();
        let g = HybridCacheGeometry::new_with_kv_storage(
            &cfg,
            DEFAULT_BLOCK_SIZE,
            4,
            KvCacheStorage::Fp4,
        )
        .unwrap();
        assert_eq!(g.paged.k_token_bytes(), 2 * 144);
        assert_eq!(g.paged.v_token_bytes(), 2 * 144);
        assert_eq!(g.paged.bytes_per_token(), 6400);
        assert_eq!(g.paged.bytes_per_block(), 409_600);
        assert_eq!(KvCacheStorage::from_str_opt("nvfp4").unwrap(), KvCacheStorage::Fp4);
        assert_eq!(KvCacheStorage::from_str_opt("bf16").unwrap(), KvCacheStorage::Bf16);
    }

    #[test]
    fn default_kv_storage_geometry_unchanged() {
        let cfg = Qwen4TextConfig::default();
        // BF16 stays the default and keeps its original discriminants, so
        // existing graph keys / hashes keyed on `kv_storage as u8` are stable.
        assert_eq!(KvCacheStorage::default(), KvCacheStorage::Bf16);
        assert_eq!(KvCacheStorage::Bf16 as u8, 0);
        assert_eq!(KvCacheStorage::Fp4 as u8, 1);
        assert_eq!(KvCacheStorage::Fp8 as u8, 2);
        let g = HybridCacheGeometry::new(&cfg, DEFAULT_BLOCK_SIZE, 4).unwrap();
        assert_eq!(g.paged.kv_storage, KvCacheStorage::Bf16);
        assert_eq!(KvCacheStorage::Bf16.head_row_bytes(256), 512);
        assert_eq!(g.paged.k_token_bytes(), 2 * 512);
        assert_eq!(g.paged.v_token_bytes(), 2 * 512);
        // 10 layers x (k+v 2048 B/token + 64 B/token indexer) = 21_120 B/token.
        assert_eq!(g.paged.bytes_per_token(), 21_120);
        assert_eq!(g.paged.bytes_per_block(), 21_120 * DEFAULT_BLOCK_SIZE);
        assert_eq!(
            KvCacheStorage::from_str_opt("").unwrap(),
            KvCacheStorage::Bf16
        );
        assert_eq!(KvCacheStorage::Bf16.as_str(), "bf16");
    }

    #[test]
    fn fp8_kv_cache_production_geometry() {
        // align16(head_dim + 4): E4M3 row + inline F32 scale + padding.
        assert_eq!(KvCacheStorage::Fp8.head_row_bytes(64), 80);
        assert_eq!(KvCacheStorage::Fp8.head_row_bytes(128), 144);
        assert_eq!(KvCacheStorage::Fp8.head_row_bytes(256), 272);
        assert_eq!(KvCacheStorage::Fp8.as_str(), "fp8");
        assert_eq!(
            KvCacheStorage::from_str_opt("fp8").unwrap(),
            KvCacheStorage::Fp8
        );
        assert_eq!(
            KvCacheStorage::from_str_opt(" FP8 ").unwrap(),
            KvCacheStorage::Fp8
        );

        let cfg = Qwen4TextConfig::default();
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.num_key_value_heads, 2);
        let g = HybridCacheGeometry::new_with_kv_storage(
            &cfg,
            DEFAULT_BLOCK_SIZE,
            4,
            KvCacheStorage::Fp8,
        )
        .unwrap();
        assert_eq!(g.paged.kv_storage, KvCacheStorage::Fp8);
        assert_eq!(g.paged.head_dim, 256);
        assert_eq!(g.paged.k_token_bytes(), 2 * 272);
        assert_eq!(g.paged.v_token_bytes(), 2 * 272);
        // Per layer per token: k 544 + v 544 + indexer 256/4 = 1152 B;
        // across the 10 QSA layers: 11_520 B/token including the indexer.
        assert_eq!(g.paged.bytes_per_token(), 11_520);
        assert_eq!(g.paged.bytes_per_block(), 11_520 * DEFAULT_BLOCK_SIZE);
        assert_eq!(g.paged.k_bytes_per_block(), 10 * 64 * 544);
        assert_eq!(g.paged.v_bytes_per_block(), 10 * 64 * 544);
        assert_eq!(g.paged.idx_k_bytes_per_block(), 10 * 16 * 128 * 2);
        assert_eq!(
            g.paged.bytes_per_block(),
            g.paged.k_bytes_per_block()
                + g.paged.v_bytes_per_block()
                + g.paged.idx_k_bytes_per_block()
        );
    }

    #[test]
    fn fp8_kv_cache_rejects_unsupported_head_dims() {
        let cfg = Qwen4TextConfig::default();
        for head_dim in FP8_KV_SUPPORTED_HEAD_DIMS {
            let mut ok_cfg = cfg.clone();
            ok_cfg.head_dim = *head_dim;
            assert!(
                HybridCacheGeometry::new_with_kv_storage(
                    &ok_cfg,
                    DEFAULT_BLOCK_SIZE,
                    1,
                    KvCacheStorage::Fp8,
                )
                .is_ok(),
                "head_dim {head_dim} must be accepted for FP8 KV"
            );
        }
        for head_dim in [0usize, 16, 32, 65, 192, 255, 512] {
            let mut bad = cfg.clone();
            bad.head_dim = head_dim;
            let err = HybridCacheGeometry::new_with_kv_storage(
                &bad,
                DEFAULT_BLOCK_SIZE,
                1,
                KvCacheStorage::Fp8,
            )
            .unwrap_err();
            assert!(err.contains("FP8 KV cache"), "{err}");
            assert!(err.contains(&head_dim.to_string()), "{err}");
        }
        // FP4 / BF16 validation is unchanged by the FP8 gate.
        let mut odd = cfg.clone();
        odd.head_dim = 192;
        assert!(HybridCacheGeometry::new_with_kv_storage(
            &odd,
            DEFAULT_BLOCK_SIZE,
            1,
            KvCacheStorage::Fp4,
        )
        .is_ok());
        assert!(KvCacheStorage::from_str_opt("int8").is_err());
    }

    #[test]
    fn bf16_ssm_halves_state_bytes() {
        let mut cfg = Qwen4TextConfig::default();
        cfg.mamba_ssm_dtype = "bfloat16".into();
        let bf16 = HybridStateGeometry::from_config(&cfg).unwrap();
        let fp32 = HybridStateGeometry::from_config(&Qwen4TextConfig::default()).unwrap();
        assert_eq!(bf16.ssm_bytes() * 2, fp32.ssm_bytes());
        cfg.mamba_ssm_dtype = "float8".into();
        assert!(HybridStateGeometry::from_config(&cfg).is_err());
    }

    #[test]
    fn snapshot_completeness_requires_every_slab() {
        let cfg = Qwen4TextConfig::default();
        let g = HybridStateGeometry::from_config(&cfg).unwrap();
        assert!(!HybridStateSnapshot::default().is_complete(&g));

        let full = HybridStateSnapshot {
            gdn_ssm_state: Some(vec![0; g.ssm_bytes()]),
            gdn_conv_state: Some(vec![0; g.gdn_conv_bytes()]),
            ple_conv_state: Some(vec![0; g.ple_conv_bytes()]),
            ple_token_ctx: Some(vec![0; g.ple_token_ctx_bytes()]),
            qsa_idx_tail: Some(vec![0; g.qsa_tail_bytes()]),
            qsa_tail_len: Some(vec![0; g.qsa_layers * 4]),
        };
        assert!(full.is_complete(&g));
        assert_eq!(full.captured_bytes(), g.bytes_per_seq());

        let mut short = full.clone();
        short.ple_token_ctx = Some(vec![0; 8]);
        assert!(!short.is_complete(&g));
    }

    #[test]
    fn prefix_cache_fails_closed() {
        let mut p = PrefixCachePolicy::default();
        assert!(!p.allow_prefix_hit());
        p.hybrid_state_checkpointing = true;
        assert!(p.allow_prefix_hit());
        p.compact_middle_blocks = true;
        assert!(!p.allow_prefix_hit());
        assert!(p.validate().is_err());
        p.compact_middle_blocks = false;
        p.suffix_map = true;
        assert!(!p.allow_prefix_hit());
        assert!(p.validate().is_err());
    }

    #[test]
    fn cuda_qsa_tail_bytes_uses_indexer_head_dim_and_ratio() {
        let cfg = Qwen4TextConfig::default();
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.indexer_head_dim, 128);
        assert_eq!(cfg.indexer_compress_ratio, 4);

        let s = HybridStateGeometry::from_config(&cfg).unwrap();
        // Host/CPU geometry keeps 3 * head_dim * bf16 = 1536 B intact.
        assert_eq!(s.qsa_tail_bytes_per_layer(), 3 * 256 * 2);
        // CUDA tail_state kernel strides by (ratio - 1) * 3 * indexer_head_dim * sizeof(f32) = 4608 B.
        assert_eq!(s.qsa_cuda_tail_bytes_per_layer(), 4608);
        assert_eq!(s.qsa_cuda_tail_bytes(), 10 * 4608);

        let mut custom = cfg.clone();
        custom.indexer_head_dim = 64;
        custom.indexer_compress_ratio = 8;
        let s_custom = HybridStateGeometry::from_config(&custom).unwrap();
        assert_eq!(s_custom.qsa_cuda_tail_bytes_per_layer(), 7 * 3 * 64 * 4);
        assert_eq!(s_custom.qsa_cuda_tail_bytes(), 10 * 7 * 3 * 64 * 4);
    }

    #[test]
    fn fp8k_fp4v_asymmetric_kv_and_fp8_ssm_geometries_match_modelopt_contract() {
        let cfg = Qwen4TextConfig::default();
        assert_eq!(KvCacheStorage::Fp8K_Fp4V as u8, 3);
        assert_eq!(
            KvCacheStorage::from_str_opt("fp8k_fp4v").unwrap(),
            KvCacheStorage::Fp8K_Fp4V
        );
        assert_eq!(KvCacheStorage::Fp8K_Fp4V.as_str(), "fp8k_fp4v");
        assert_eq!(KvCacheStorage::Fp8K_Fp4V.k_head_row_bytes(256), 272);
        assert_eq!(KvCacheStorage::Fp8K_Fp4V.v_head_row_bytes(256), 144);

        let g = HybridCacheGeometry::new_with_kv_and_idx_storage(
            &cfg,
            DEFAULT_BLOCK_SIZE,
            1,
            KvCacheStorage::Fp8K_Fp4V,
            IndexKeyStorage::Int8,
        )
        .unwrap();
        assert_eq!(g.paged.k_token_bytes(), 2 * 272);
        assert_eq!(g.paged.v_token_bytes(), 2 * 144);
        // 10 QSA layers * (544 + 288) = 8,320 B/tok main KV + 10 * 36 = 360 B/tok INT8 idx.
        let main_kv_per_tok =
            (g.paged.k_bytes_per_block() + g.paged.v_bytes_per_block()) / DEFAULT_BLOCK_SIZE;
        let idx_per_tok = g.paged.idx_k_bytes_per_block() / DEFAULT_BLOCK_SIZE;
        assert_eq!(main_kv_per_tok, 8_320);
        assert_eq!(idx_per_tok, 360);
        assert_eq!(g.paged.bytes_per_token(), 8_680);

        let mut fp8_cfg = cfg.clone();
        fp8_cfg.mamba_ssm_dtype = "fp8".into();
        let fp8_s = HybridStateGeometry::from_config(&fp8_cfg).unwrap();
        let fp32_s = HybridStateGeometry::from_config(&cfg).unwrap();
        assert_eq!(fp8_s.ssm_element_bytes, 1);
        assert_eq!(fp8_s.ssm_bytes() * 4, fp32_s.ssm_bytes());
        assert_eq!(fp8_s.ssm_v_tiles(), 2);
        assert_eq!(fp8_s.ssm_scale_bytes_per_layer(), 32 * 2 * 4);
        assert_eq!(fp8_s.ssm_scale_bytes(), 30 * 32 * 2 * 4);
    }

    #[test]
    fn perf_fp4_kv_int8_index_capacity_and_28_session_offload_budget() {
        let cfg = Qwen4TextConfig::default();
        let g = HybridCacheGeometry::new_with_kv_and_idx_storage(
            &cfg,
            DEFAULT_BLOCK_SIZE,
            32,
            KvCacheStorage::Fp4,
            IndexKeyStorage::Int8,
        )
        .unwrap();
        // 10 QSA layers x (2 heads x 144 B k + 2 heads x 144 B v) = 5,760 B/tok,
        // plus 10 layers x 36 B compressed INT8 indexer = 360 B/tok.
        let main_kv = (g.paged.k_bytes_per_block() + g.paged.v_bytes_per_block())
            / DEFAULT_BLOCK_SIZE;
        let idx = g.paged.idx_k_bytes_per_block() / DEFAULT_BLOCK_SIZE;
        assert_eq!(idx, 360);
        assert_eq!(main_kv, 5_760);
        assert_eq!(g.paged.bytes_per_token(), 6_120);
        let gib = |bytes: u128| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let one_million = g.paged.total_bytes(g.paged.blocks_for_tokens(1_048_576)) as u128;
        // ~5.98 GiB per 1M-token session with FP4 KV + INT8 indexer.
        assert!((gib(one_million) - 5.98).abs() < 0.01, "{}", gib(one_million));
        // 28 full 1M-token sessions (~167 GiB) cannot fit a 96 GiB card's KV
        // budget alongside weights, so cold/inactive blocks must leave HBM.
        let sessions28 = one_million * 28;
        assert!(gib(sessions28) > 160.0);
        // A 64 GiB card minus ~40 GiB weights leaves ~24 GiB: holds ~4 full
        // 1M-token sessions; the remainder must spill to host RAM/disk.
        let fits_in_24gib = (24u128 * 1024 * 1024 * 1024) / one_million;
        assert_eq!(fits_in_24gib, 4);
        // fp8k_fp4v costs 42% more HBM per token (8,680 B/tok).
        let mixed = HybridCacheGeometry::new_with_kv_and_idx_storage(
            &cfg,
            DEFAULT_BLOCK_SIZE,
            32,
            KvCacheStorage::Fp8K_Fp4V,
            IndexKeyStorage::Int8,
        )
        .unwrap();
        assert_eq!(mixed.paged.bytes_per_token(), 8_680);
        assert!(mixed.paged.bytes_per_token() > g.paged.bytes_per_token());
    }
}
