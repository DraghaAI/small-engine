//! First-class GDN, QSA and PLE execution state.
//!
//! This owner replaces MLA-compressed-token bookkeeping on the actual Qwen4
//! model path. State is updated only by token execution, never by prefix cache
//! lookup. The same clone/fork semantics are usable by future CUDA graph and
//! speculative verification code.

use super::act::{sigmoid, silu};
use super::config::Qwen4TextConfig;
use super::gdn::{gdn_recurrent_step, softplus, GdnState};
use super::layers::{GdnWeights, PleWeights, QsaWeights};
use super::norm::qwen4_rmsnorm;
use super::ple::{ngram_index, signed_sqrt_gate};
use super::rope::{apply_leading_rope, mrope_leading_cos_sin};
use super::tensor::bf16;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GdnLayerState {
    pub ssm: Vec<f32>,
    pub conv: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QsaKeyTail {
    pub position: usize,
    pub key: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct QsaLayerState {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub compressed_keys: Vec<f32>,
    pub compressed_positions: Vec<usize>,
    pub tail: Vec<QsaKeyTail>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4SequenceState {
    pub token_history: Vec<i64>,
    pub gdn: Vec<GdnLayerState>,
    pub qsa: Vec<QsaLayerState>,
    pub ple_length: usize,
    pub ple_history: Vec<i64>,
    pub ple_conv: Vec<f32>,
}

impl Qwen4SequenceState {
    pub fn new(cfg: &Qwen4TextConfig, eos_id: i64) -> Self {
        let gdn_width = cfg.gdn_qkv_width();
        Self {
            token_history: Vec::new(),
            gdn: vec![GdnLayerState {
                ssm: vec![0.0; cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim],
                conv: vec![0.0; gdn_width * (cfg.linear_conv_kernel_dim - 1)],
            }; cfg.num_linear_attention_layers()],
            qsa: vec![QsaLayerState::default(); cfg.num_full_attention_layers()],
            ple_length: cfg.hidden_size * cfg.hc_count * 3 * (cfg.ple_conv_kernel_size - 1),
            ple_history: vec![eos_id; cfg.ngram_size - 1],
            ple_conv: vec![0.0; cfg.hidden_size * cfg.hc_count * 3 * (cfg.ple_conv_kernel_size - 1)],
        }
    }

    pub fn validate(&self, cfg: &Qwen4TextConfig) -> Result<(), String> {
        if self.gdn.len() != cfg.num_linear_attention_layers()
            || self.qsa.len() != cfg.num_full_attention_layers()
            || self.ple_history.len() != cfg.ngram_size - 1
            || self.ple_conv.len() != self.ple_length
        {
            return Err("recurrent state geometry does not match configuration".into());
        }
        let gdn_len = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        for g in &self.gdn {
            if g.ssm.len() != gdn_len || g.conv.len() != cfg.gdn_qkv_width() * (cfg.linear_conv_kernel_dim - 1) {
                return Err("invalid GDN state shape".into());
            }
        }
        for q in &self.qsa {
            let kv_width = cfg.num_key_value_heads * cfg.head_dim;
            if q.k.len() != q.v.len() || q.k.len() % kv_width != 0
                || q.tail.len() >= cfg.indexer_compress_ratio
                || q.compressed_keys.len() % cfg.indexer_head_dim != 0
                || q.compressed_keys.len() / cfg.indexer_head_dim != q.compressed_positions.len()
            {
                return Err("invalid QSA cache or compression-tail shape".into());
            }
        }
        Ok(())
    }

    pub fn reset(&mut self, cfg: &Qwen4TextConfig, eos_id: i64) {
        *self = Self::new(cfg, eos_id);
    }

    pub fn token(&mut self, input: &[f32], weights: &GdnWeights, cfg: &Qwen4TextConfig, slot: usize) -> Result<Vec<f32>, String> {
        let state = self.gdn.get_mut(slot).ok_or("invalid GDN state slot")?;
        if input.len() != cfg.hidden_size { return Err(format!("GDN input width {} expected {}", input.len(), cfg.hidden_size)); }
        let qk = cfg.gdn_qk_width();
        let v_width = cfg.gdn_value_width();
        let qkv = 2 * qk + v_width;
        let projection = weights.input.linear_vec(input)?;
        let taps = cfg.linear_conv_kernel_dim;
        let mut filtered = vec![0.0; qkv];
        for channel in 0..qkv {
            let carry = &mut state.conv[channel * (taps - 1)..(channel + 1) * (taps - 1)];
            let mut history = Vec::with_capacity(taps);
            for &v in carry.iter() { history.push(v); }
            history.push(bf16(projection[channel]));
            for d in 0..taps - 1 { carry[d] = history[d + 1]; }
            filtered[channel] = bf16(silu(history.iter().enumerate().map(|(i, &v)| {
                v * weights.conv.data[channel * taps + i]
            }).sum()));
        }
        let mut output = vec![0.0; v_width];
        let repeat = cfg.linear_num_value_heads / cfg.linear_num_key_heads;
        for head in 0..cfg.linear_num_value_heads {
            let qk_head = head / repeat;
            let mut q = filtered[qk_head * cfg.linear_key_head_dim..(qk_head + 1) * cfg.linear_key_head_dim].to_vec();
            let mut k = filtered[qk + qk_head * cfg.linear_key_head_dim..qk + (qk_head + 1) * cfg.linear_key_head_dim].to_vec();
            let eps = 1e-6f32;
            let qn = 1.0 / (q.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let kn = 1.0 / (k.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            for v in &mut q { *v *= qn / (cfg.linear_key_head_dim as f32).sqrt(); }
            for v in &mut k { *v *= kn; }
            let z = &projection[qkv + head * cfg.linear_value_head_dim..qkv + (head + 1) * cfg.linear_value_head_dim];
            let a = projection[qkv + v_width + head];
            let b = projection[qkv + v_width + cfg.linear_num_value_heads + head];
            let beta = sigmoid(b);
            let decay = (-weights.a_log[head].exp() * softplus(a + weights.dt_bias[head])).exp();
            let mut recurrent = GdnState {
                s: state.ssm[head * cfg.linear_key_head_dim * cfg.linear_value_head_dim..(head + 1) * cfg.linear_key_head_dim * cfg.linear_value_head_dim].to_vec(),
                conv: Vec::new(),
            };
            let o = gdn_recurrent_step(
                &mut recurrent, &q, &k, &filtered[2 * qk + head * cfg.linear_value_head_dim..2 * qk + (head + 1) * cfg.linear_value_head_dim],
                beta, decay, 1, cfg.linear_key_head_dim, cfg.linear_value_head_dim,
            );
            state.ssm[head * cfg.linear_key_head_dim * cfg.linear_value_head_dim..(head + 1) * cfg.linear_key_head_dim * cfg.linear_value_head_dim].copy_from_slice(&recurrent.s);
            output[head * cfg.linear_value_head_dim..(head + 1) * cfg.linear_value_head_dim]
                .copy_from_slice(&super::norm::qwen4_rmsnorm_gated(&o, z, &weights.norm, cfg.rms_norm_eps as f32));
        }
        weights.out.linear_vec(&output)
    }

    pub fn ple_embed_indices(&self, new_id: i64, cfg: &Qwen4TextConfig, weights: &PleWeights, eos_id: i64) -> Result<Vec<i64>, String> {
        let mut history = self.ple_history.clone();
        history.push(new_id);
        let mut all = Vec::with_capacity(cfg.ple_ngram_heads());
        let offset = history.len() - 1;
        let per_ngram = weights.vocab_sizes.len() / (cfg.ngram_size - 1);
        for shift in 0..cfg.ngram_size - 1 {
            let start = shift * per_ngram;
            let indices = ngram_index(&history, shift, offset, &weights.multipliers,
                &weights.vocab_sizes[start..start + per_ngram],
                &weights.offsets[start..start + per_ngram], eos_id);
            all.extend(indices);
        }
        Ok(all)
    }

    /// PLE executes before the layer's attention hyper-connection.
    pub fn ple(&mut self, token_id: i64, h: &[f32], weights: &PleWeights, cfg: &Qwen4TextConfig, eos_id: i64) -> Result<Vec<f32>, String> {
        let indices = self.ple_embed_indices(token_id, cfg, weights, eos_id)?;
        let embedding = weights.embedding(&indices)?;
        let key = qwen4_rmsnorm(&weights.key.linear_vec(&embedding)?, &weights.norm_key, cfg.rms_norm_eps as f32, Some(cfg.hidden_size));
        let query = qwen4_rmsnorm(h, &weights.norm_query, cfg.rms_norm_eps as f32, Some(cfg.hidden_size));
        let value = weights.value.linear_vec(&embedding)?;
        let mut result = Vec::with_capacity(h.len());
        let taps = cfg.ple_conv_kernel_size;
        for stream in 0..cfg.hc_count {
            let start = stream * cfg.hidden_size;
            let stop = start + cfg.hidden_size;
            let gate_score = key[start..stop].iter().zip(&query[start..stop]).map(|(&k, &q)| k * q).sum::<f32>() / (cfg.hidden_size as f32).sqrt();
            let gate = sigmoid(signed_sqrt_gate(gate_score));
            if stream == 0 && std::env::var_os("QWEN4_TRACE").is_some() { eprintln!("PLE gate {gate_score} {gate}"); }
            for d in 0..cfg.hidden_size {
                result.push(bf16(gate * value[d]));
            }
        }
        // Normalize each stream as a group, then perform the dilation-3 causal
        // convolution independently for every channel.
        let normalized = qwen4_rmsnorm(&result, &weights.norm_conv, cfg.rms_norm_eps as f32, Some(cfg.hidden_size));
        if std::env::var_os("QWEN4_TRACE").is_some() {
            eprintln!("PLE indices={:?} embedding={:?} value={:?} normalized={:?}", indices, &embedding[..5], &result[..5], &normalized[..5]);
        }
        let mut output = vec![0.0; h.len()];
        for (i, out) in output.iter_mut().enumerate() {
            let history = &mut self.ple_conv[i * 3 * (taps - 1)..(i + 1) * 3 * (taps - 1)];
            let mut points = Vec::with_capacity(history.len() + 1);
            points.extend_from_slice(history);
            points.push(normalized[i]);
            let mut acc = 0.0;
            for tap in 0..taps {
                let index = points.len() as isize - 1 - ((taps - 1 - tap) as isize) * 3;
                if index >= 0 { acc += points[index as usize] * weights.conv.data[i * taps + tap]; }
            }
            history.copy_from_slice(&points[1..]);
            if i == 0 && std::env::var_os("QWEN4_TRACE").is_some() { eprintln!("PLE acc0 {acc} w0={:?}", weights.conv.data[i*taps..(i+1)*taps].to_vec()); }
            *out = bf16(result[i] + silu(acc));
        }
        Ok(h.iter().zip(output).map(|(&h, y)| bf16(h + y)).collect())
    }

    /// Compute QSA for one token, updating KV and compressed indexer state
    /// only after this input projection has validated its width.
    pub fn qsa(&mut self, input: &[f32], layer: usize, position: usize, weights: &QsaWeights, cfg: &Qwen4TextConfig) -> Result<Vec<f32>, String> {
        let state = self.qsa.get_mut(layer).ok_or("invalid QSA state slot")?;
        if position != state.k.len() / (cfg.num_key_value_heads * cfg.head_dim) {
            return Err(format!("noncontiguous QSA position {position}; reprefill required"));
        }
        let projected = weights.input.linear_vec(input)?;
        let eps = cfg.rms_norm_eps as f32;
        let q_width = cfg.num_attention_heads * cfg.head_dim;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let k_base = 2 * q_width;
        let v_base = k_base + kv_width;
        let idx_base = v_base + kv_width;
        let mut q = vec![0.0; q_width];
        let mut gate = vec![0.0; q_width];
        for head in 0..cfg.num_attention_heads {
            let src = head * 2 * cfg.head_dim;
            let target = head * cfg.head_dim;
            q[target..target + cfg.head_dim].copy_from_slice(&projected[src..src + cfg.head_dim]);
            gate[target..target + cfg.head_dim].copy_from_slice(&projected[src + cfg.head_dim..src + 2 * cfg.head_dim]);
        }
        // q_norm is per head, not a global RMS reduction over all heads.
        for h in 0..cfg.num_attention_heads {
            let dst = &mut q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let n = qwen4_rmsnorm(dst, &weights.q_norm, eps, None);
            dst.copy_from_slice(&n);
        }
        let mut k = projected[k_base..v_base].to_vec();
        for h in 0..cfg.num_key_value_heads {
            let norm = qwen4_rmsnorm(&k[h * cfg.head_dim..(h + 1) * cfg.head_dim], &weights.k_norm, eps, None);
            k[h * cfg.head_dim..(h + 1) * cfg.head_dim].copy_from_slice(&norm);
        }
        let (cos, sin) = mrope_leading_cos_sin(position as i64, cfg.rotary_dim(), cfg.rope_theta);
        apply_leading_rope(&mut q, cfg.num_attention_heads, cfg.head_dim, &cos, &sin);
        apply_leading_rope(&mut k, cfg.num_key_value_heads, cfg.head_dim, &cos, &sin);
        let v = &projected[v_base..idx_base];
        state.k.extend(k.iter().map(|&x| bf16(x)));
        state.v.extend(v.iter().map(|&x| bf16(x)));
        let idx_q_width = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let mut q_idx = projected[idx_base..idx_base + idx_q_width].to_vec();
        for h in 0..cfg.indexer_n_heads {
            let norm = qwen4_rmsnorm(&q_idx[h * cfg.indexer_head_dim..(h + 1) * cfg.indexer_head_dim], &weights.idx_q_norm, eps, None);
            q_idx[h * cfg.indexer_head_dim..(h + 1) * cfg.indexer_head_dim].copy_from_slice(&norm);
        }
        let (index_cos, index_sin) = mrope_leading_cos_sin(position as i64, (cfg.indexer_head_dim).min(cfg.rotary_dim()), cfg.rope_theta);
        apply_leading_rope(&mut q_idx, cfg.indexer_n_heads, cfg.indexer_head_dim, &index_cos, &index_sin);
        let k_raw = &projected[idx_base + idx_q_width..idx_base + (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim];
        state.tail.push(QsaKeyTail {
            position,
            key: k_raw.to_vec(),
            cos: index_cos,
            sin: index_sin,
        });
        if state.tail.len() == cfg.indexer_compress_ratio {
            let start_pos = state.tail[0].position;
            let mean: Vec<f32> = (0..cfg.indexer_head_dim).map(|d| {
                bf16(state.tail.iter().map(|tail| tail.key[d]).sum::<f32>() / cfg.indexer_compress_ratio as f32)
            }).collect();
            let mut key = qwen4_rmsnorm(&mean, &weights.idx_k_norm, eps, None);
            apply_leading_rope(&mut key, 1, cfg.indexer_head_dim, &state.tail[0].cos, &state.tail[0].sin);
            state.compressed_keys.extend(key.iter().map(|&x| bf16(x)));
            state.compressed_positions.push(start_pos);
            state.tail.clear();
        }
        let groups = qsa_index_scores(&q_idx, &state.compressed_keys, cfg.indexer_n_heads, cfg.indexer_head_dim);
        let chosen = if position + 1 <= cfg.indexer_budget {
            (0..state.compressed_positions.len()).collect::<Vec<_>>()
        } else {
            topk_groups(&groups, cfg.indexer_budget / cfg.indexer_compress_ratio)
        };
        let mut positions = Vec::new();
        for group in chosen {
            let start = state.compressed_positions[group];
            positions.extend(start..start + cfg.indexer_compress_ratio);
        }
        positions.extend(state.tail.iter().map(|t| t.position));
        assert!(positions.iter().all(|&p| p <= position));
        positions.sort_unstable();
        positions.dedup();
        let mut q_out = Vec::with_capacity(q_width);
        for h in 0..cfg.num_attention_heads {
            let kh = h / cfg.qsa_group_size();
            let qh = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let score: Vec<f32> = positions.iter().map(|&p| {
                dot_f32(qh, &state.k[(p * cfg.num_key_value_heads + kh) * cfg.head_dim..(p * cfg.num_key_value_heads + kh + 1) * cfg.head_dim]) / (cfg.head_dim as f32).sqrt()
            }).collect();
            let max = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = score.iter().map(|x| (x - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            for d in 0..cfg.head_dim {
                let mut value = 0.0;
                for (&p, &w) in positions.iter().zip(&exp) {
                    value += w / sum * state.v[(p * cfg.num_key_value_heads + kh) * cfg.head_dim + d];
                }
                let gi = h * cfg.head_dim + d;
                q_out.push(bf16(bf16(value) * sigmoid(gate[gi])));
            }
        }
        weights.out.linear_vec(&q_out)
    }

    pub fn commit_history(&mut self, token: i64, eos_id: i64) {
        self.token_history.push(token);
        let keep = self.ple_history.len();
        self.ple_history.push(if token == eos_id { eos_id } else { token });
        self.ple_history = self.ple_history.split_off(self.ple_history.len() - keep);
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(&a, &b)| a * b).sum() }

pub fn qsa_index_scores(q: &[f32], k: &[f32], heads: usize, dim: usize) -> Vec<f32> {
    assert_eq!(q.len(), heads * dim);
    assert!(dim > 0 && k.len() % dim == 0);
    (0..k.len() / dim).map(|g| {
        (0..heads).map(|h| dot_f32(&q[h * dim..(h + 1) * dim], &k[g * dim..(g + 1) * dim]).max(0.0)).sum::<f32>() / (dim as f32).sqrt()
    }).collect()
}

pub fn topk_groups(scores: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    ids.truncate(k.min(ids.len()));
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_index_hash_does_not_leave_shard_range() {
        let history = [99i64, 99, 1, i64::MIN];
        let m = [-1, 7, 3];
        let ids = ngram_index(&history, 0, 3, &m, &[101], &[0], 99);
        assert!(ids[0] >= 0 && ids[0] < 101);
    }

    #[test]
    fn ple_dilated_conv1d_evaluates_tap_t_minus_9_before_shift() {
        use super::super::layers::PleWeights;
        use super::super::tensor::Tensor;

        let mut cfg = Qwen4TextConfig::default();
        cfg.hidden_size = 1;
        cfg.num_hidden_layers = 2;
        cfg.layer_types = vec!["linear_attention".into(), "linear_attention".into()];
        cfg.vocab_size = 16;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 4;
        cfg.partial_rotary_factor = 0.5;
        cfg.mrope_section = [1, 0, 0];
        cfg.linear_num_key_heads = 1;
        cfg.linear_num_value_heads = 2;
        cfg.linear_key_head_dim = 2;
        cfg.linear_value_head_dim = 2;
        cfg.indexer_n_heads = 1;
        cfg.indexer_head_dim = 2;
        cfg.indexer_budget = 4;
        cfg.hc_count = 1;
        cfg.hc_lowrank = 1;
        cfg.ple_layer_id_0indexed = 1;
        cfg.ple_embed_dim = 2;
        cfg.ple_conv_kernel_size = 4;
        cfg.ngram_size = 3;
        cfg.split_ngram_parts = 1;
        cfg.heads_per_ngram = 1;

        let weights = PleWeights {
            key: Tensor { rows: 1, cols: 2, data: vec![0.0, 0.0] },
            value: Tensor { rows: 1, cols: 2, data: vec![1.0, 0.0] },
            // Only tap=0 (t - 9) is nonzero!
            conv: Tensor { rows: 1, cols: 4, data: vec![1.0, 0.0, 0.0, 0.0] },
            norm_query: vec![0.0],
            norm_key: vec![0.0],
            norm_conv: vec![0.0],
            // FP8 E4M3 1.0 = 0x38; scale = 1.0.
            storage: crate::model_executor::models::qwen4::layers::CpuPleStorage::Fp8 {
                shards: vec![(0, vec![0x38u8])],
                scale: 1.0,
            },
            rows_per_shard: 1,
            shard_width: 1,
            multipliers: [1, 3, 5],
            offsets: vec![0, 0],
            vocab_sizes: vec![1, 1],
        };

        let mut st = Qwen4SequenceState::new(&cfg, 99);
        // Prime history with a distinctive value at t=0, then 8 zeroed inputs at t=1..8.
        // At step t=9, history[0] holds t=0's normalized value, which tap=3 (t-9) must read
        // BEFORE shifting history[0] out.
        st.ple_conv = vec![4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let out = st.ple(0, &[0.0], &weights, &cfg, 99).unwrap();
        // gv = sigmoid(sqrt(1e-6)) * 1.0 ≈ 0.50025; conv acc = 4.0 * 1.0 = 4.0;
        // silu(4.0) ≈ 3.928055; out[0] ≈ 0.50025 + 3.928055 ≈ 4.428.
        assert!(out[0] > 4.0, "expected tap t-9 contribution, got {}", out[0]);
    }
}
