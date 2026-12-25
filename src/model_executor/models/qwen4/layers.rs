//! Qwen4 module weights and state-independent sublayer evaluation.
//!
//! Checkpoint dimensions are validated on load, rather than silently inferred
//! or replaced with production dimensions. These modules consume the fused
//! input projections required by the CUDA backend while retaining a CPU oracle.

use crate::hugging_face::weights::{RawTensor, TensorReader};
use super::act::{sigmoid, silu};
use super::config::Qwen4TextConfig;
use super::norm::{qwen4_rmsnorm, qwen4_rmsnorm_gated};
use super::tensor::{bf16, dot, Tensor};

pub(crate) fn tensor_name(prefix: &str, suffix: &str) -> Vec<String> {
    let name = if prefix.is_empty() { suffix.to_string() } else { format!("{prefix}.{suffix}") };
    if prefix.starts_with("mtp.") || prefix == "mtp" {
        vec![name.clone(), format!("model.{name}")]
    } else {
        vec![format!("model.language_model.{name}"), name]
    }
}

pub(crate) fn read(reader: &mut TensorReader, prefix: &str, suffix: &str) -> Result<RawTensor, String> {
    let mut failures = Vec::new();
    for name in tensor_name(prefix, suffix) {
        match reader.read(&name) {
            Ok(raw) => return Ok(raw),
            Err(error) => failures.push(error),
        }
    }
    Err(failures.join("; "))
}

pub(crate) fn vector(reader: &mut TensorReader, prefix: &str, suffix: &str, len: usize) -> Result<Vec<f32>, String> {
    Tensor::from_hf(read(reader, prefix, suffix)?, len).map(|v| v.data)
}

pub(crate) fn matrix(reader: &mut TensorReader, prefix: &str, suffix: &str, shape: [usize; 2]) -> Result<Tensor, String> {
    Tensor::from_hf_matrix(read(reader, prefix, suffix)?, shape)
}

#[derive(Clone, Debug)]
pub struct HyperConnections {
    pub hc_norm: Vec<f32>,
    pub down: Tensor,
    pub up: Tensor,
    pub inject: Option<Tensor>,
}

impl HyperConnections {
    pub fn load(reader: &mut TensorReader, prefix: &str, cfg: &Qwen4TextConfig, combiner: bool) -> Result<Self, String> {
        let width = cfg.hidden_size * cfg.hc_count;
        Ok(Self {
            hc_norm: vector(reader, prefix, "hc_norm.weight", width)?,
                    down: matrix(reader, prefix, "input_mix_weight_down.weight", [cfg.hc_lowrank, width])?,
                    up: matrix(reader, prefix, "input_mix_weight_up.weight", [width, cfg.hc_lowrank])?,
            inject: if combiner {
                Some(matrix(reader, prefix, "block_inject_weight.weight", [cfg.hc_count, width])?)
            } else { None },
        })
    }

    pub fn pre(&self, h: &[f32], count: usize, cfg: &Qwen4TextConfig) -> Result<(Vec<f32>, Vec<f32>), String> {
        let width = cfg.hidden_size * cfg.hc_count;
        if h.len() != count * width { return Err("hyper-connection hidden width mismatch".into()); }
        let eps = cfg.rms_norm_eps as f32;
        let mut input = vec![0.0; count * cfg.hidden_size];
        let mut inject = Vec::with_capacity(count * cfg.hc_count);
        for token in 0..count {
            let h_n = qwen4_rmsnorm(
                &h[token * width..(token + 1) * width], &self.hc_norm, eps, Some(cfg.hidden_size)
            );
            let mut down = self.down.linear_vec(&h_n).map_err(|e| format!("HC down projection: {e}"))?;
            for x in &mut down { *x = silu(*x / cfg.hc_count as f32); }
            assert_eq!(self.up.cols, down.len());
            let mixture = self.up.linear_vec(&down).map_err(|e| format!("HC up projection norm={} down=[{},{}] up=[{},{}]: {e}", self.hc_norm.len(), self.down.rows, self.down.cols, self.up.rows, self.up.cols))?;
            for stream in 0..cfg.hc_count {
                let stream_base = token * width + stream * cfg.hidden_size;
                for d in 0..cfg.hidden_size {
                    let i = stream_base + d;
                    input[token * cfg.hidden_size + d] += sigmoid(mixture[stream * cfg.hidden_size + d]) * h_n[i] / cfg.hc_count as f32;
                }
            }
            if let Some(weight) = &self.inject {
                let gates = weight.linear_vec(&h_n).map_err(|e| format!("HC inject projection: {e}"))?;
                for &g in &gates { inject.push(2.0 * sigmoid(g / cfg.hc_count as f32)); }
            }
        }
        Ok((input, inject))
    }

    pub fn post(&self, h: &mut [f32], y: &[f32], inj: &[f32], cfg: &Qwen4TextConfig) -> Result<(), String> {
        let injection = self.inject.as_ref().ok_or("final mixer has no injection weights")?;
        let _ = injection;
        let count = y.len() / cfg.hidden_size;
        if h.len() != count * cfg.hidden_size * cfg.hc_count || inj.len() != count * cfg.hc_count {
            return Err("hyper-connection injection layout mismatch".into());
        }
        for t in 0..count {
            for stream in 0..cfg.hc_count {
                for d in 0..cfg.hidden_size {
                    h[(t * cfg.hc_count + stream) * cfg.hidden_size + d] +=
                        inj[t * cfg.hc_count + stream] * bf16(y[t * cfg.hidden_size + d]);
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct GdnWeights {
    pub input: Tensor,
    pub conv: Tensor,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: Tensor,
}

impl GdnWeights {
    pub fn load(reader: &mut TensorReader, prefix: &str, cfg: &Qwen4TextConfig) -> Result<Self, String> {
        let p = format!("{prefix}.linear_attn");
        let qk = cfg.gdn_qk_width();
        let v = cfg.gdn_value_width();
        let input = Tensor::vertical_concat(&[
            &matrix(reader, &p, "in_proj_qkv.weight", [2 * qk + v, cfg.hidden_size])?,
            &matrix(reader, &p, "in_proj_z.weight", [v, cfg.hidden_size])?,
            &matrix(reader, &p, "in_proj_a.weight", [cfg.linear_num_value_heads, cfg.hidden_size])?,
            &matrix(reader, &p, "in_proj_b.weight", [cfg.linear_num_value_heads, cfg.hidden_size])?,
        ])?;
        if input.rows != cfg.gdn_fused_input_shape().rows { return Err("GDN fused input shape mismatch".into()); }
        Ok(Self {
            input,
            conv: Tensor::from_hf_conv(read(reader, &p, "conv1d.weight")?, 2 * qk + v, cfg.linear_conv_kernel_dim)?,
            a_log: vector_batch(reader, &p, "A_log", cfg.linear_num_value_heads)?,
            dt_bias: vector(reader, &p, "dt_bias", cfg.linear_num_value_heads)?,
            norm: vector(reader, &p, "norm.weight", cfg.linear_value_head_dim)?,
            out: matrix(reader, &p, "out_proj.weight", [cfg.hidden_size, v])?,
        })
    }
}

pub(crate) fn vector_batch(reader: &mut TensorReader, prefix: &str, suffix: &str, len: usize) -> Result<Vec<f32>, String> {
    let raw = read(reader, prefix, suffix)?;
    if raw.dtype != "BF16" { return Err(format!("{prefix}.{suffix} must be BF16")); }
    if raw.shape.as_slice() != [len] || raw.data.len() != len * 2 {
        return Err(format!("{prefix}.{suffix} is not BF16 [{len}]"));
    }
    Ok(raw.data.chunks_exact(2).map(|v| bf16(f32::from_bits((u16::from_le_bytes([v[0],v[1]]) as u32) << 16))).collect())
}

#[derive(Clone, Debug)]
pub struct QsaWeights {
    pub input: Tensor,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub idx_q_norm: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
    pub out: Tensor,
}

impl QsaWeights {
    pub fn load(reader: &mut TensorReader, prefix: &str, cfg: &Qwen4TextConfig) -> Result<Self, String> {
        let p = format!("{prefix}.self_attn");
        let q = 2 * cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let idx = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        Ok(Self {
            input: Tensor::vertical_concat(&[
                &matrix(reader, &p, "q_proj.weight", [q, cfg.hidden_size])?,
                &matrix(reader, &p, "k_proj.weight", [kv, cfg.hidden_size])?,
                &matrix(reader, &p, "v_proj.weight", [kv, cfg.hidden_size])?,
                &matrix(reader, &p, "indexer.index_qk_proj.weight", [idx, cfg.hidden_size])?,
            ])?,
            q_norm: vector(reader, &p, "q_norm.weight", cfg.head_dim)?,
            k_norm: vector(reader, &p, "k_norm.weight", cfg.head_dim)?,
            idx_q_norm: vector(reader, &p, "indexer.q_layernorm.weight", cfg.indexer_head_dim)?,
            idx_k_norm: vector(reader, &p, "indexer.k_layernorm.weight", cfg.indexer_head_dim)?,
            out: matrix(reader, &p, "o_proj.weight", [cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim])?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct MoeWeights {
    pub router: Tensor,
    pub gate_up: Vec<Tensor>,
    pub down: Vec<Tensor>,
    pub shared_gate_up: Tensor,
    pub shared_down: Tensor,
    pub shared_gate: Vec<f32>,
}

impl MoeWeights {
    pub fn load(reader: &mut TensorReader, prefix: &str, cfg: &Qwen4TextConfig) -> Result<Self, String> {
        Self::load_sharded(reader, prefix, cfg, None)
    }

    /// Load MoE weights, optionally restricting routed experts to `local_experts`
    /// for Expert Parallelism (`EP > 1`). Remote experts are represented by
    /// empty `[0, 0]` placeholder tensors so each rank only holds its slice.
    pub fn load_sharded(
        reader: &mut TensorReader,
        prefix: &str,
        cfg: &Qwen4TextConfig,
        local_experts: Option<&std::collections::HashSet<usize>>,
    ) -> Result<Self, String> {
        let p = format!("{prefix}.mlp");
        let mut gate_up = Vec::with_capacity(cfg.num_experts);
        let mut down = Vec::with_capacity(cfg.num_experts);
        for expert in 0..cfg.num_experts {
            if local_experts.is_some_and(|set| !set.contains(&expert)) {
                gate_up.push(Tensor::zeros(0, 0));
                down.push(Tensor::zeros(0, 0));
                continue;
            }
            let e = format!("{p}.experts.{expert}");
            let gate = matrix_fp8(reader, &e, "gate_proj", [cfg.moe_intermediate_size, cfg.hidden_size])?;
            let up = matrix_fp8(reader, &e, "up_proj", [cfg.moe_intermediate_size, cfg.hidden_size])?;
            gate_up.push(Tensor::vertical_concat(&[&gate, &up])?);
            down.push(matrix_fp8(reader, &e, "down_proj", [cfg.hidden_size, cfg.moe_intermediate_size])?);
        }
        let sg = matrix(reader, &p, "shared_expert.gate_proj.weight", [cfg.shared_expert_intermediate_size, cfg.hidden_size])?;
        let su = matrix(reader, &p, "shared_expert.up_proj.weight", [cfg.shared_expert_intermediate_size, cfg.hidden_size])?;
        Ok(Self {
            router: matrix(reader, &p, "gate.weight", [cfg.num_experts, cfg.hidden_size])?,
            gate_up,
            down,
            shared_gate_up: Tensor::vertical_concat(&[&sg, &su])?,
            shared_down: matrix(reader, &p, "shared_expert.down_proj.weight", [cfg.hidden_size, cfg.shared_expert_intermediate_size])?,
            shared_gate: vector(reader, &p, "shared_expert_gate.weight", cfg.hidden_size)?,
        })
    }

    pub fn forward_token(&self, x: &[f32], cfg: &Qwen4TextConfig) -> Result<Vec<f32>, String> {
        let mut output = self.forward_token_partial(x, cfg, None, true)?;
        for o in &mut output {
            *o = bf16(*o);
        }
        Ok(output)
    }

    /// Evaluate only the routed experts in `local_experts` (or all if `None`)
    /// and optionally the shared expert, returning the un-rounded FP32 sum so
    /// an EP `all_reduce(Sum)` across ranks followed by per-element `bf16`
    /// reproduces single-device [`forward_token`] exactly.
    pub fn forward_token_partial(
        &self,
        x: &[f32],
        cfg: &Qwen4TextConfig,
        local_experts: Option<&std::collections::HashSet<usize>>,
        include_shared: bool,
    ) -> Result<Vec<f32>, String> {
        if x.len() != cfg.hidden_size { return Err("MoE input width mismatch".into()); }
        let logits = self.router.linear_vec(x)?;
        let (selected, weights) = super::moe::softmax_topk(&logits, cfg.num_experts_per_tok);
        let mut output = vec![0.0f32; cfg.hidden_size];
        for (expert, weight) in selected.into_iter().zip(weights) {
            if local_experts.is_some_and(|set| !set.contains(&expert)) {
                continue;
            }
            if self.gate_up[expert].rows == 0 || self.down[expert].rows == 0 {
                return Err(format!("expert {expert} is not loaded on this shard"));
            }
            let w13 = self.gate_up[expert].linear_vec(x)?;
            let intermediate: Vec<f32> = (0..cfg.moe_intermediate_size)
                .map(|d| bf16(silu(w13[d]) * w13[cfg.moe_intermediate_size + d])).collect();
            let y = self.down[expert].linear_vec(&intermediate)?;
            for (o, y) in output.iter_mut().zip(y) { *o += weight * y; }
        }
        if include_shared {
            let sw13 = self.shared_gate_up.linear_vec(x).map_err(|e| format!("shared expert gate_up: {e}"))?;
            let si: Vec<f32> = (0..cfg.shared_expert_intermediate_size)
                .map(|d| bf16(silu(sw13[d]) * sw13[cfg.shared_expert_intermediate_size + d])).collect();
            let shared = self.shared_down.linear_vec(&si)?;
            let gate = sigmoid(dot(x, &self.shared_gate));
            for (o, s) in output.iter_mut().zip(shared) { *o += gate * s; }
        }
        Ok(output)
    }
}

fn matrix_fp8(reader: &mut TensorReader, prefix: &str, kind: &str, expected: [usize;2]) -> Result<Tensor, String> {
    let weight = read(reader, prefix, &format!("{kind}.weight"))?;
    let scale = read(reader, prefix, &format!("{kind}.weight_scale_inv"))?;
    let matrix = crate::hugging_face::weights::checkpoint_matrix_from_raw(
        &format!("{prefix}.{kind}"), &weight, Some(&scale), [128, 128]
    )?.dequantize()?;
    Tensor::from_tensor_fp32(matrix, expected)
}

#[derive(Clone, Debug)]
pub enum CpuPleStorage {
    Fp8 {
        shards: Vec<(usize, Vec<u8>)>,
        scale: f32,
    },
    Nf4 {
        shards: Vec<(usize, Vec<u8>)>,
        row_bytes: usize,
        channel_scales_f16_le: Vec<u8>,
        codebook_f32: [f32; 16],
    },
}

#[derive(Clone, Debug)]
pub struct PleWeights {
    pub key: Tensor,
    pub value: Tensor,
    pub conv: Tensor,
    pub norm_query: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub storage: CpuPleStorage,
    pub rows_per_shard: usize,
    pub shard_width: usize,
    pub multipliers: [i64; 3],
    pub offsets: Vec<i64>,
    pub vocab_sizes: Vec<usize>,
}

impl PleWeights {
    pub fn load(reader: &mut TensorReader, layer: usize, cfg: &Qwen4TextConfig) -> Result<Self, String> {
        let p = format!("layers.{layer}.ple");
        let stem = format!("{p}.ple_embedding.ngram_embedding");
        let ple_nf4_requested =
            crate::environ::Envs::dragha_engine_ple_dtype().eq_ignore_ascii_case("nf4");
        let nf4_marker = if ple_nf4_requested {
            crate::hugging_face::weights::read_ple_nf4_pack_marker(reader.hf_dir())?
        } else {
            None
        };
        let (storage, rows_per_shard, shard_width) = if let Some(marker) = nf4_marker {
            let ch_name = crate::hugging_face::names::ple_nf4_channel_scales_name(layer);
            if !reader.index().contains_key(&ch_name) {
                return Err(format!("{ch_name}: missing NF4 PLE channel_scales sidecar"));
            }
            let ch_raw = reader.read(&ch_name)?;
            if ch_raw.dtype != "F16"
                || ch_raw.shape != [marker.dim]
                || ch_raw.data.len() != marker.dim * 2
            {
                return Err(format!(
                    "{ch_name}: expected F16 [{}] channel_scales",
                    marker.dim
                ));
            }
            let cb_name = crate::hugging_face::names::ple_nf4_codebook_name(layer);
            if !reader.index().contains_key(&cb_name) {
                return Err(format!("{cb_name}: missing NF4 PLE codebook sidecar"));
            }
            let cb_raw = reader.read(&cb_name)?;
            if cb_raw.dtype != "F32" || cb_raw.shape != [16] || cb_raw.data.len() != 64 {
                return Err(format!("{cb_name}: expected F32 [16] codebook"));
            }
            let mut codebook_f32 = [0.0f32; 16];
            for (i, c) in cb_raw.data.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !v.is_finite() {
                    return Err(format!("{cb_name}: codebook[{i}] is non-finite"));
                }
                codebook_f32[i] = v;
            }
            let mut shards = Vec::with_capacity(cfg.split_ngram_parts);
            let mut rows_per_shard = None;
            for shard in 0..cfg.split_ngram_parts {
                let name = crate::hugging_face::names::ple_nf4_shard_name(layer, shard);
                if !reader.index().contains_key(&name) {
                    return Err(format!("{name}: missing NF4 PLE shard {shard}"));
                }
                let raw = reader.read(&name)?;
                if raw.dtype != "U8" || raw.shape.len() != 2 || raw.shape[1] != marker.row_bytes {
                    return Err(format!(
                        "{name}: expected U8 [rows, {}], got {} {:?}",
                        marker.row_bytes, raw.dtype, raw.shape
                    ));
                }
                if let Some(rows) = rows_per_shard {
                    if raw.shape[0] != rows {
                        return Err("NF4 PLE shard row mismatch".into());
                    }
                } else {
                    rows_per_shard = Some(raw.shape[0]);
                }
                shards.push((shard, raw.data));
            }
            let rows_per_shard = rows_per_shard.ok_or("no NF4 PLE shards")?;
            (
                CpuPleStorage::Nf4 {
                    shards,
                    row_bytes: marker.row_bytes,
                    channel_scales_f16_le: ch_raw.data,
                    codebook_f32,
                },
                rows_per_shard,
                marker.dim,
            )
        } else {
            let mut shards = Vec::new();
            let mut rows_per_shard = None;
            let mut shard_width = None;
            for shard in 0..cfg.split_ngram_parts {
                let raw = matrix_raw(reader, &stem, &format!("shard_{shard}.weight"))?;
                if raw.dtype != "F8_E4M3" || raw.shape.len() != 2 {
                    return Err(format!("{stem}.shard_{shard} must be a 2D F8_E4M3 matrix"));
                }
                if let (Some(rows), Some(width)) = (rows_per_shard, shard_width) {
                    if raw.shape != [rows, width] {
                        return Err("PLE shard row/width mismatch".into());
                    }
                } else {
                    rows_per_shard = Some(raw.shape[0]);
                    shard_width = Some(raw.shape[1]);
                }
                shards.push((shard, raw.data));
            }
            let rows_per_shard = rows_per_shard.ok_or("no PLE shards")?;
            let shard_width = shard_width.ok_or("no PLE shards")?;
            let expected = reader
                .read(&format!("{stem}.weight_scale"))
                .or_else(|_| reader.read(&format!("model.language_model.{stem}.weight_scale")))?;
            if expected.dtype != "BF16" || expected.shape != [1] || expected.data.len() != 2 {
                return Err("PLE weight_scale must be BF16 [1]".into());
            }
            let scale =
                crate::dtype::bf16_to_f32(u16::from_le_bytes([expected.data[0], expected.data[1]]));
            (CpuPleStorage::Fp8 { shards, scale }, rows_per_shard, shard_width)
        };
        let constants = format!("{p}.ple_embedding");
        let multipliers = ints(reader, &constants, "layer_multipliers", cfg.ngram_size)?;
        let offsets = ints(reader, &constants, "ngram_heads_offsets", cfg.ple_ngram_heads())?;
        let vocab_sizes = ints(reader, &constants, "ngram_heads_vocab_sizes", cfg.ple_ngram_heads())?;
        if cfg.ngram_size != 3 || multipliers.len() != 3 {
            return Err("PLE requires three terms [unused,2-gram,3-gram]".into());
        }
        let multipliers: [i64; 3] = multipliers.try_into().unwrap();
        let offsets: Vec<i64> = offsets;
        let vocab_sizes: Vec<usize> = vocab_sizes.into_iter().map(|x| usize::try_from(x).map_err(|_| "PLE vocab exceeds usize".to_string())).collect::<Result<_,_>>()?;
        if vocab_sizes.iter().any(|i| *i == 0) {
            return Err("PLE vocabulary sizes must be nonzero".into());
        }
        let max_index = offsets.iter().zip(&vocab_sizes).map(|(&o,&n)| o as usize + n).max().unwrap_or(0);
        if max_index > rows_per_shard * cfg.split_ngram_parts {
            return Err("PLE hash constants index outside the assembled table".into());
        }
        Ok(Self {
            key: matrix(reader, &p, "key_proj.weight", [cfg.hidden_size * cfg.hc_count, cfg.ple_embed_dim])?,
            value: matrix(reader, &p, "value_proj.weight", [cfg.hidden_size, cfg.ple_embed_dim])?,
            conv: Tensor::from_hf_conv(read(reader, &p, "conv1d.weight")?, cfg.hidden_size * cfg.hc_count, cfg.ple_conv_kernel_size)?,
            norm_query: vector(reader, &p, "norm_query.weight", cfg.hidden_size * cfg.hc_count)?,
            norm_key: vector(reader, &p, "norm_key.weight", cfg.hidden_size * cfg.hc_count)?,
            norm_conv: vector(reader, &p, "norm_conv.weight", cfg.hidden_size * cfg.hc_count)?,
            storage,
            rows_per_shard,
            shard_width,
            multipliers,
            offsets,
            vocab_sizes,
        })
    }

    pub fn embedding(&self, indices: &[i64]) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(indices.len() * self.shard_width);
        match &self.storage {
            CpuPleStorage::Fp8 { shards, scale } => {
                for &index in indices {
                    if index < 0 {
                        return Err("negative PLE embedding index".into());
                    }
                    let index = index as usize;
                    let shard = index / self.rows_per_shard;
                    let row = index % self.rows_per_shard;
                    let (_, data) = shards
                        .get(shard)
                        .ok_or("PLE embedding index exceeds shards")?;
                    let base = row * self.shard_width;
                    if base + self.shard_width > data.len() {
                        return Err("PLE row is truncated".into());
                    }
                    out.extend(
                        data[base..base + self.shard_width]
                            .iter()
                            .map(|&b| bf16(crate::dtype::fp8_e4m3_to_f32(b)) * *scale),
                    );
                }
            }
            CpuPleStorage::Nf4 {
                shards,
                row_bytes,
                channel_scales_f16_le,
                codebook_f32,
            } => {
                let mut decoded = vec![0.0f32; self.shard_width];
                for &index in indices {
                    if index < 0 {
                        return Err("negative PLE embedding index".into());
                    }
                    let index = index as usize;
                    let shard = index / self.rows_per_shard;
                    let row = index % self.rows_per_shard;
                    let (_, data) = shards
                        .get(shard)
                        .ok_or("PLE embedding index exceeds shards")?;
                    let base = row * *row_bytes;
                    if base + *row_bytes > data.len() {
                        return Err("NF4 PLE row is truncated".into());
                    }
                    crate::dtype::decode_nf4_interleaved_row_into(
                        &data[base..base + *row_bytes],
                        channel_scales_f16_le,
                        codebook_f32,
                        &mut decoded,
                    )?;
                    // Match GPU `qwen_ple_dequant_nf4_interleaved` BF16 rounding.
                    out.extend(decoded.iter().map(|&v| bf16(v)));
                }
            }
        }
        Ok(out)
    }
}

fn matrix_raw(reader: &mut TensorReader, prefix: &str, suffix: &str) -> Result<RawTensor, String> {
    read(reader, prefix, suffix)
}

fn ints(reader: &mut TensorReader, prefix: &str, suffix: &str, len: usize) -> Result<Vec<i64>, String> {
    let raw = read(reader, prefix, suffix)?;
    if raw.dtype != "I64" || raw.shape != [len] || raw.data.len() != len * 8 {
        return Err(format!("{prefix}.{suffix} must be I64 [{len}]"));
    }
    Ok(raw.data.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect())
}

/// Normalize GDN recurrence output per head: cast before multiplying by weight,
/// then multiply the materialized BF16 result by the FP32 sigmoid gate.
pub fn normalize_gdn_head(o: &[f32], z: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    qwen4_rmsnorm_gated(o, z, weight, eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespace_resolution_keeps_mtp_distinct() {
        assert_eq!(tensor_name("layers.0", "x"), ["model.language_model.layers.0.x", "layers.0.x"]);
        assert_eq!(tensor_name("mtp.layers.0", "x"), ["mtp.layers.0.x", "model.mtp.layers.0.x"]);
    }
}