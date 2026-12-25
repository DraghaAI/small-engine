//! Model description the planner reasons about.
//!
//! [`ModelSpec`] mirrors the Qwen4-35B-A3B geometry in
//! `dragha_engine::model_executor::models::qwen4::config::Qwen4TextConfig`
//! (same defaults) but is owned by this crate so planning never needs the
//! engine crate. [`ModelSpec::qwen4_35b_a3b_fp8`] reproduces the production
//! checkpoint; [`ModelSpec::tiny`] is for tests.

use crate::error::{MultiGpuError, Result};

/// Weight storage precision. Byte sizes drive every VRAM decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightPrecision {
    /// FP8 E4M3 weights + per-block scales (the production checkpoint).
    /// Native Tensor Cores on Ada SM 8.9+, Hopper SM 9.0, Blackwell
    /// SM 10.x/12.x; Turing SM 7.5 and Ampere SM 8.0/8.6 dequantize to
    /// FP16/BF16 for compute.
    Fp8Block,
    /// NVFP4/MXFP4 weights (0.5 B/param + scales), for Blackwell GPUs
    /// (native on SM 10.x/12.x; older cards fall back to FP16/BF16).
    Fp4Block,
    /// FP16 weights (2 B/param) — the natural compute/storage precision on
    /// Turing T4/RTX 20xx (FP16 Tensor Cores, no BF16/FP8 paths).
    Fp16,
    /// BF16 weights (fallback / reference).
    Bf16,
}

impl WeightPrecision {
    /// Effective bytes per weight element, scales amortised.
    pub fn bytes_per_param(&self) -> f64 {
        match self {
            Self::Fp8Block => 1.0 + 1.0 / 128.0 + 1.0 / 128.0, // E4M3 + UE8M0 (128) + fp32 block scale (128)
            Self::Fp4Block => 0.5 + 1.0 / 16.0 + 1.0 / 128.0,  // E2M1 + E4M3 scale (16) + ...
            Self::Fp16 => 2.0,
            Self::Bf16 => 2.0,
        }
    }

    /// KV / recurrent-state element size in bytes.
    pub fn state_bytes_per_elem(&self) -> f64 {
        match self {
            Self::Fp8Block => 2.0, // BF16 conv/indexer tails; GDN state stays FP32 (see planner)
            Self::Fp4Block => 2.0,
            Self::Fp16 => 2.0,
            Self::Bf16 => 2.0,
        }
    }

    /// Minimum compute capability (`major * 10 + minor`) with native Tensor
    /// Core support for this weight format, or `None` when the format is a
    /// universal FP16/BF16 compute path. The planner uses this to price
    /// compute at the FP16/BF16 rate (with a dequant derate) when a
    /// block-quantized checkpoint must run on an older card.
    pub fn native_min_sm(&self) -> Option<u32> {
        match self {
            Self::Fp8Block => Some(89), // Ada SM 8.9, Hopper SM 9.0, Blackwell
            Self::Fp4Block => Some(100), // Blackwell SM 10.x / SM 12.x
            Self::Fp16 | Self::Bf16 => None,
        }
    }

    /// Short human-readable label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fp8Block => "FP8-block",
            Self::Fp4Block => "FP4-block",
            Self::Fp16 => "FP16",
            Self::Bf16 => "BF16",
        }
    }
}

/// Layer flavour in the Qwen4 hybrid backbone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear-attention layer (recurrent state, no KV growth).
    LinearAttention,
    /// Full Qwen Sparse Attention layer (KV cache + indexer).
    FullAttention,
}

/// Everything the planner needs to size a split. All sizes in elements unless
/// the field name says `bytes`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    /// Embedding and lm_head are distinct tensors unless `tied_embeddings`.
    pub tied_embeddings: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple_layer_id: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub split_ngram_parts: usize,
    pub ngram_vocab_size_base: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub precision: WeightPrecision,
}

impl ModelSpec {
    /// Production `Qwen/Qwen4-35B-A3B-FP8` text backbone.
    pub fn qwen4_35b_a3b_fp8() -> Self {
        let layer_kinds = (0..40)
            .map(|l| {
                if l % 4 == 3 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect();
        Self {
            hidden_size: 2048,
            num_hidden_layers: 40,
            vocab_size: 248320,
            tied_embeddings: false,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            hc_count: 4,
            hc_lowrank: 256,
            ple_layer_id: 1,
            ple_embed_dim: 2048,
            ple_conv_kernel_size: 4,
            split_ngram_parts: 128,
            ngram_vocab_size_base: 10_000_000,
            ngram_size: 3,
            heads_per_ngram: 8,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            layer_kinds,
            precision: WeightPrecision::Fp8Block,
        }
    }

    /// Tiny geometry for tests (mirrors the engine's tiny config).
    pub fn tiny() -> Self {
        Self {
            hidden_size: 256,
            num_hidden_layers: 2,
            vocab_size: 256,
            tied_embeddings: false,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            linear_num_key_heads: 4,
            linear_num_value_heads: 8,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 16,
            indexer_compress_ratio: 4,
            hc_count: 4,
            hc_lowrank: 64,
            ple_layer_id: 0,
            ple_embed_dim: 256,
            ple_conv_kernel_size: 4,
            split_ngram_parts: 4,
            ngram_vocab_size_base: 10_000,
            ngram_size: 3,
            heads_per_ngram: 2,
            num_experts: 16,
            num_experts_per_tok: 2,
            moe_intermediate_size: 128,
            shared_expert_intermediate_size: 64,
            layer_kinds: vec![LayerKind::FullAttention, LayerKind::LinearAttention],
            precision: WeightPrecision::Bf16,
        }
    }

    /// Validate geometry the way the engine's `Qwen4TextConfig::validate` does.
    pub fn validate(&self) -> Result<()> {
        let invalid = |m: &str| MultiGpuError::InvalidInput(m.to_string());
        for (name, v) in [
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("vocab_size", self.vocab_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("linear_num_key_heads", self.linear_num_key_heads),
            ("linear_num_value_heads", self.linear_num_value_heads),
            ("linear_key_head_dim", self.linear_key_head_dim),
            ("linear_value_head_dim", self.linear_value_head_dim),
            ("indexer_n_heads", self.indexer_n_heads),
            ("indexer_kv_heads", self.indexer_kv_heads),
            ("indexer_head_dim", self.indexer_head_dim),
            ("indexer_budget", self.indexer_budget),
            ("indexer_compress_ratio", self.indexer_compress_ratio),
            ("hc_count", self.hc_count),
            ("hc_lowrank", self.hc_lowrank),
            ("split_ngram_parts", self.split_ngram_parts),
            ("heads_per_ngram", self.heads_per_ngram),
            ("num_experts", self.num_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("moe_intermediate_size", self.moe_intermediate_size),
            (
                "shared_expert_intermediate_size",
                self.shared_expert_intermediate_size,
            ),
        ] {
            if v == 0 {
                return Err(invalid(&format!("{name} must be positive")));
            }
        }
        if self.layer_kinds.len() != self.num_hidden_layers {
            return Err(invalid("layer_kinds length != num_hidden_layers"));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(invalid(
                "num_attention_heads must be divisible by num_key_value_heads",
            ));
        }
        if !self
            .linear_num_value_heads
            .is_multiple_of(self.linear_num_key_heads)
        {
            return Err(invalid(
                "linear_num_value_heads must be divisible by linear_num_key_heads",
            ));
        }
        if self.num_experts_per_tok > self.num_experts {
            return Err(invalid("num_experts_per_tok exceeds num_experts"));
        }
        if self.ple_layer_id >= self.num_hidden_layers {
            return Err(invalid("ple_layer_id out of range"));
        }
        if self.ngram_size < 2 || !self.ple_embed_dim.is_multiple_of(self.ple_ngram_heads()) {
            return Err(invalid("invalid PLE n-gram geometry"));
        }
        if !self
            .indexer_budget
            .is_multiple_of(self.indexer_compress_ratio)
        {
            return Err(invalid(
                "indexer_budget must be divisible by indexer_compress_ratio",
            ));
        }
        Ok(())
    }

    pub fn is_full_attention_layer(&self, layer: usize) -> bool {
        self.layer_kinds.get(layer).copied() == Some(LayerKind::FullAttention)
    }

    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|k| **k == LayerKind::FullAttention)
            .count()
    }

    pub fn num_linear_attention_layers(&self) -> usize {
        self.num_hidden_layers - self.num_full_attention_layers()
    }

    /// GDN fused QKV width (`2*QK + V`).
    pub fn gdn_qk_width(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdn_value_width(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_qkv_width(&self) -> usize {
        2 * self.gdn_qk_width() + self.gdn_value_width()
    }

    /// Number of PLE n-gram heads (`heads_per_ngram * (ngram_size - 1)`).
    pub fn ple_ngram_heads(&self) -> usize {
        self.heads_per_ngram * (self.ngram_size - 1)
    }

    /// Per-sequence hybrid state (GDN recurrent + conv + PLE + indexer tails)
    /// in bytes — identical formula to `Qwen4TextConfig::hybrid_state_bytes_per_seq`.
    pub fn hybrid_state_bytes_per_seq(&self) -> u64 {
        let gdn = self.num_linear_attention_layers() as u64
            * self.linear_num_value_heads as u64
            * self.linear_key_head_dim as u64
            * self.linear_value_head_dim as u64
            * 4;
        let conv = self.num_linear_attention_layers() as u64
            * self.gdn_qkv_width() as u64
            * (self.linear_conv_kernel_dim as u64).saturating_sub(1)
            * 2;
        let ple_width = self.hidden_size as u64 * self.hc_count as u64;
        let ple = ple_width * (3 * (self.ple_conv_kernel_size as u64).saturating_sub(1)) * 2;
        let indexer = self.num_full_attention_layers() as u64
            * (self.indexer_compress_ratio as u64).saturating_sub(1)
            * self.indexer_head_dim as u64
            * 2;
        gdn + conv + ple + indexer
    }

    /// Per-token KV bytes for one full-attention layer (K+V, BF16).
    pub fn kv_bytes_per_token_per_layer(&self) -> u64 {
        2 * self.num_key_value_heads as u64 * self.head_dim as u64 * 2
    }

    /// Total KV bytes for `context_len` on one sequence across all FA layers.
    pub fn kv_bytes(&self, context_len: usize) -> u64 {
        self.kv_bytes_per_token_per_layer()
            * self.num_full_attention_layers() as u64
            * context_len as u64
    }

    /// Embedding (+ lm_head when untied) weight bytes.
    pub fn embedding_bytes(&self) -> u64 {
        let elems = self.vocab_size as u64 * self.hidden_size as u64;
        let copies = if self.tied_embeddings { 1 } else { 2 };
        (elems as f64 * self.precision.bytes_per_param() * copies as f64) as u64
    }

    /// One routed expert's weight bytes: `gate/up` (2 × hidden×inter) +
    /// `down` (inter×hidden), FP8/FP4 block-quantised.
    pub fn expert_bytes(&self) -> u64 {
        let elems = 3u64 * self.hidden_size as u64 * self.moe_intermediate_size as u64;
        (elems as f64 * self.precision.bytes_per_param()) as u64
    }

    /// All routed-expert bytes in one layer.
    pub fn layer_expert_bytes(&self) -> u64 {
        self.expert_bytes() * self.num_experts as u64
    }

    /// Non-expert (dense) bytes of one layer: attention projections + HC
    /// mixers + shared expert + norms, at the model precision.
    pub fn layer_dense_bytes(&self, layer: usize) -> u64 {
        let h = self.hidden_size as u64;
        let attn = if self.is_full_attention_layer(layer) {
            let qkv = (2 * self.num_attention_heads as u64 * self.head_dim as u64
                + 2 * self.num_key_value_heads as u64 * self.head_dim as u64
                + (self.indexer_n_heads + self.indexer_kv_heads) as u64
                    * self.indexer_head_dim as u64)
                * h;
            let out = self.num_attention_heads as u64 * self.head_dim as u64 * h;
            qkv + out
        } else {
            let fused_rows = self.gdn_qkv_width() as u64
                + self.gdn_value_width() as u64
                + 2 * self.linear_num_value_heads as u64;
            fused_rows * h
                + self.gdn_value_width() as u64 * h
                + 2 * h * self.linear_num_value_heads as u64 // beta/alpha projections (approx.)
        };
        let hc = 2
            * self.hc_count as u64
            * (h * self.hc_count as u64 + h * self.hc_lowrank as u64 + self.hc_count as u64);
        let shared = 3 * h * self.shared_expert_intermediate_size as u64;
        let norms = 4 * h;
        let elems = attn + hc + shared + norms;
        (elems as f64 * self.precision.bytes_per_param()) as u64
    }

    /// PLE n-gram table bytes (the ~20 GiB host-resident table in the
    /// production checkpoint). Counted separately because the planner keeps
    /// it on host RAM by default.
    pub fn ple_table_bytes(&self) -> u64 {
        // Planner estimate: `split_ngram_parts` shards of
        // `[ngram_vocab_size_base / split_ngram_parts, ple_embed_dim]` rows,
        // times the n-gram arity. The production checkpoint stores ~20 GiB
        // this way; exact shard geometry is a loader concern.
        let per_shard_rows = (self.ngram_vocab_size_base / self.split_ngram_parts.max(1)) as u64;
        let elems = self.split_ngram_parts as u64
            * per_shard_rows
            * self.ple_embed_dim as u64
            * self.ngram_size as u64;
        (elems as f64 * self.precision.bytes_per_param()) as u64
    }

    /// Total weight bytes (embedding + all layers + lm_head), excluding PLE.
    pub fn total_weight_bytes(&self) -> u64 {
        let layers: u64 = (0..self.num_hidden_layers)
            .map(|l| self.layer_dense_bytes(l) + self.layer_expert_bytes())
            .sum();
        self.embedding_bytes() + layers
    }

    /// Dense (non-routed-expert) weight bytes.
    pub fn dense_weight_bytes(&self) -> u64 {
        let layers: u64 = (0..self.num_hidden_layers)
            .map(|l| self.layer_dense_bytes(l))
            .sum();
        self.embedding_bytes() + layers
    }

    /// Routed-expert weight bytes across all layers.
    pub fn expert_weight_bytes(&self) -> u64 {
        self.layer_expert_bytes() * self.num_hidden_layers as u64
    }

    /// Rough per-token active-parameter count (for the roofline): dense
    /// weights read once + `k` experts per layer.
    pub fn active_params_per_token(&self) -> f64 {
        let dense = self.dense_weight_bytes() as f64 / self.precision.bytes_per_param();
        let active_experts = self.num_experts_per_tok as f64 * self.expert_bytes() as f64
            / self.precision.bytes_per_param()
            * self.num_hidden_layers as f64;
        dense + active_experts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_defaults_match_engine_spec() {
        let m = ModelSpec::qwen4_35b_a3b_fp8();
        m.validate().unwrap();
        assert_eq!(m.hidden_size, 2048);
        assert_eq!(m.num_hidden_layers, 40);
        assert_eq!(m.num_full_attention_layers(), 10);
        assert_eq!(m.num_linear_attention_layers(), 30);
        assert_eq!(m.gdn_qkv_width(), 8192);
        assert_eq!(
            m.hybrid_state_bytes_per_seq(),
            30 * 32 * 128 * 128 * 4 + 30 * 8192 * 3 * 2 + 8192 * 9 * 2 + 10 * 3 * 128 * 2
        );
        // (indexer term uses indexer_head_dim=128, matching the engine formula)
    }

    #[test]
    fn expert_and_embedding_sizes_are_sane() {
        let m = ModelSpec::qwen4_35b_a3b_fp8();
        // 248320 vocab x 2048 hidden x ~1.016 B x2 (untied) ~ 1 GiB.
        let emb = m.embedding_bytes();
        assert!(emb > (900 << 20) && emb < (1_200 << 20), "emb={emb}");
        // One expert: 3 * 2048 * 512 * ~1.016 ~ 3.2 MB.
        let exp = m.expert_bytes();
        assert!(exp > (3_000_000) && exp < (3_600_000), "exp={exp}");
        // Full FP8 checkpoint is ~35-40 GB, fits 2x16GB only with care.
        let total = m.total_weight_bytes();
        assert!(
            total > (30u64 << 30) && total < (45u64 << 30),
            "total={total}"
        );
        assert_eq!(m.dense_weight_bytes() + m.expert_weight_bytes(), total);
    }

    #[test]
    fn tiny_validates() {
        ModelSpec::tiny().validate().unwrap();
    }

    #[test]
    fn invalid_geometry_rejected() {
        let mut m = ModelSpec::tiny();
        m.num_key_value_heads = 0;
        assert!(m.validate().is_err());
        let mut m2 = ModelSpec::tiny();
        m2.num_experts_per_tok = m2.num_experts + 1;
        assert!(m2.validate().is_err());
    }
}
