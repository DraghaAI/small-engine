//! Subsystem benchmarks: Sampler, Structured Output bitmask, EPLB, Tokenizer, TensorReader/Dtype, IPC, Envs.

mod common;

use std::collections::HashMap;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;

use common::{active_filter, bench_sample, fill_f32, print_header, SplitMix64};
use dragha_engine::distributed::shm_broadcast::MessageQueue;
use dragha_engine::dtype::{decode_bf16_slice_into, decode_fp8_scaled_into};
use dragha_engine::environ::Envs;
use dragha_engine::hugging_face::tokenizer::{BasicTokenizer, BpeMerges, HfTokenizer, TokenizerInfo};
use dragha_engine::hugging_face::weights::TensorReader;
use dragha_engine::model_executor::eplb::policy::rebalance_experts_global;
use dragha_engine::model_executor::layers::sampler::Sampler;
use dragha_engine::model_executor::layers::sampler_utils::{
    self, LogitsTransformInputs, SamplingKernelInputs,
};
use dragha_engine::structure_output::mask::apply_token_bitmask_by_step_inplace;

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|e| format!("create temp dir: {e}"))?;
        Ok(Self { path: dir })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct MessageQueueGuard {
    writer: MessageQueue,
}

impl Drop for MessageQueueGuard {
    fn drop(&mut self) {
        self.writer.shutdown();
    }
}

fn write_synthetic_shard(
    dir: &std::path::Path,
) -> Result<(HashMap<String, String>, usize), String> {
    let rows = 1024usize;
    let cols = 1024usize;
    let numel = rows * cols;

    let mut bf16_bytes = vec![0u8; numel * 2];
    let mut rng = SplitMix64::new(0x1234_5678);
    let (chunks, _) = bf16_bytes.as_chunks_mut::<2>();
    for chunk in chunks {
        let v = (rng.next_f32() * 0.25).to_bits();
        let hi = (v >> 16) as u16;
        *chunk = hi.to_le_bytes();
    }

    let mut fp8_bytes = vec![0u8; numel];
    for b in &mut fp8_bytes {
        let byte = (rng.next_u64() & 0x7E) as u8;
        *b = byte;
    }

    let bf16_end = bf16_bytes.len();
    let fp8_end = bf16_end + fp8_bytes.len();
    let header_json = serde_json::json!({
        "weight_bf16": {
            "dtype": "BF16",
            "shape": [rows, cols],
            "data_offsets": [0, bf16_end]
        },
        "weight_fp8": {
            "dtype": "F8_E4M3",
            "shape": [rows, cols],
            "data_offsets": [bf16_end, fp8_end]
        }
    });
    let header_bytes = serde_json::to_vec(&header_json).map_err(|e| e.to_string())?;
    let header_len = header_bytes.len() as u64;

    let shard_name = "model-00001-of-00001.safetensors";
    let shard_path = dir.join(shard_name);
    let mut file = File::create(&shard_path).map_err(|e| format!("create shard: {e}"))?;
    file.write_all(&header_len.to_le_bytes())
        .map_err(|e| e.to_string())?;
    file.write_all(&header_bytes).map_err(|e| e.to_string())?;
    file.write_all(&bf16_bytes).map_err(|e| e.to_string())?;
    file.write_all(&fp8_bytes).map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;

    let mut index = HashMap::new();
    index.insert("weight_bf16".to_string(), shard_name.to_string());
    index.insert("weight_fp8".to_string(), shard_name.to_string());
    Ok((index, numel))
}

fn main() -> Result<(), String> {
    let filter = active_filter();
    print_header("sampling_and_io");

    // 1. Sampler (V = 129_280)
    const VOCAB: usize = 129_280;
    let sampler = Sampler::new(VOCAB);
    let logits_1row = fill_f32(VOCAB, 0x1111);

    let greedy_ki = SamplingKernelInputs {
        logits: LogitsTransformInputs::new(vec![0.0], vec![1.0], vec![-1]),
        seq_seeds: vec![42],
        sample_positions: vec![0],
    };
    bench_sample(
        "sampler_decode_greedy_v129280",
        &filter,
        2,
        11,
        1.0,
        "req",
        || {
            let info = sampler.decode(black_box(&logits_1row), 1, &greedy_ki, 0, None);
            Ok(info.token_ids[0])
        },
    )?;

    let topk_ki = SamplingKernelInputs {
        logits: LogitsTransformInputs::new(vec![0.8], vec![1.0], vec![50]),
        seq_seeds: vec![42],
        sample_positions: vec![0],
    };
    bench_sample(
        "sampler_decode_topk50_v129280",
        &filter,
        2,
        11,
        1.0,
        "req",
        || {
            let info = sampler.decode(black_box(&logits_1row), 1, &topk_ki, 0, None);
            Ok(info.token_ids[0])
        },
    )?;

    let topp_ki = SamplingKernelInputs {
        logits: LogitsTransformInputs::new(vec![0.8], vec![0.9], vec![-1]),
        seq_seeds: vec![42],
        sample_positions: vec![0],
    };
    bench_sample(
        "sampler_decode_topp09_v129280",
        &filter,
        2,
        11,
        1.0,
        "req",
        || {
            let info = sampler.decode(black_box(&logits_1row), 1, &topp_ki, 0, None);
            Ok(info.token_ids[0])
        },
    )?;

    let mut scratch_row = logits_1row.clone();
    bench_sample(
        "sampler_utils_apply_top_p_top_k_v129280",
        &filter,
        2,
        11,
        1.0,
        "row",
        || {
            scratch_row.copy_from_slice(&logits_1row);
            sampler_utils::apply_top_p_top_k(black_box(&mut scratch_row), 0.9, 50);
            Ok(scratch_row[0])
        },
    )?;

    bench_sample(
        "sampler_utils_top_k50_v129280",
        &filter,
        2,
        11,
        1.0,
        "row",
        || {
            let (vals, idx) = sampler_utils::top_k(black_box(&logits_1row), 50);
            Ok(vals[0] + idx[0] as f32)
        },
    )?;

    // 2. Structured Output Bitmask (V = 129_280, batch = 4)
    let stride = VOCAB.div_ceil(32);
    let batch = 4usize;
    let base_logits = fill_f32(batch * VOCAB, 0x2222);
    let mut mask_logits = base_logits.clone();
    let indices = [0i32, 1, 2, 3];

    for &(pattern_name, word_val) in &[
        ("sparse", 0x0000_0001i32),
        ("dense", 0x5555_5555i32),
        ("full", -1i32),
    ] {
        let mask = vec![word_val; batch * stride];
        let label = format!("so_bitmask_{pattern_name}_b4_v129280");
        bench_sample(
            &label,
            &filter,
            2,
            15,
            (batch * VOCAB) as f64,
            "elem",
            || {
                mask_logits.copy_from_slice(&base_logits);
                apply_token_bitmask_by_step_inplace(
                    black_box(&mut mask_logits),
                    VOCAB,
                    black_box(&mask),
                    stride,
                    &indices,
                    None,
                    0,
                );
                Ok(mask_logits[0])
            },
        )?;
    }

    // 3. EPLB Rebalance
    let mut eplb_rng = SplitMix64::new(0x3333);
    let tokens_64: Vec<Vec<Vec<f32>>> = (0..8)
        .map(|_| {
            (0..4)
                .map(|_| {
                    (0..64)
                        .map(|_| (eplb_rng.next_u64() % 1000) as f32)
                        .collect()
                })
                .collect()
        })
        .collect();
    bench_sample(
        "eplb_rebalance_s8_l4_e64",
        &filter,
        2,
        11,
        4.0,
        "layer",
        || {
            let res = rebalance_experts_global(black_box(&tokens_64), 72, 9);
            Ok(res.0.len())
        },
    )?;

    let tokens_256: Vec<Vec<Vec<f32>>> = (0..8)
        .map(|_| {
            (0..16)
                .map(|_| {
                    (0..256)
                        .map(|_| (eplb_rng.next_u64() % 1000) as f32)
                        .collect()
                })
                .collect()
        })
        .collect();
    bench_sample(
        "eplb_rebalance_s8_l16_e256",
        &filter,
        1,
        7,
        16.0,
        "layer",
        || {
            let res = rebalance_experts_global(black_box(&tokens_256), 288, 36);
            Ok(res.0.len())
        },
    )?;

    // 4. BPE Tokenizer (1K+ chars, 512+ merge rules)
    let mut info = TokenizerInfo::default();
    let mut tiktoken_map = serde_json::Map::new();
    let mut id_counter = 0i64;
    for b in 0u8..=255 {
        let raw = vec![b];
        tiktoken_map.insert(base64_encode(&raw), serde_json::json!(id_counter));
        info.byte_ranks.insert(raw.clone(), id_counter);
        info.tiktoken_bytes.insert(id_counter, raw);
        if (32..=126).contains(&b) {
            info.insert(&(b as char).to_string(), id_counter);
        }
        id_counter += 1;
    }
    let alphabet: Vec<char> = ('a'..='z').collect();
    let mut current_tokens: Vec<String> = alphabet.iter().map(|c| c.to_string()).collect();
    let mut rule_count = 0usize;
    'outer: for pass in 0..4 {
        let mut next_tokens = Vec::new();
        for i in 0..current_tokens.len() {
            for j in 0..current_tokens.len() {
                if rule_count >= 512 {
                    break 'outer;
                }
                let l = &current_tokens[i];
                let r = &current_tokens[j];
                let merged = format!("{l}{r}");
                let raw = merged.as_bytes().to_vec();
                tiktoken_map.insert(base64_encode(&raw), serde_json::json!(id_counter));
                info.byte_ranks.insert(raw.clone(), id_counter);
                info.tiktoken_bytes.insert(id_counter, raw);
                info.insert(&merged, id_counter);
                id_counter += 1;
                rule_count += 1;
                if pass == 0 && next_tokens.len() < 32 {
                    next_tokens.push(merged);
                }
            }
        }
        if !next_tokens.is_empty() {
            current_tokens = next_tokens;
        }
    }
    let vocab_json = serde_json::Value::Object(tiktoken_map);
    let merges = BpeMerges::parse(Some(&vocab_json)).map_err(|e| e.to_string())?;
    info.merges = merges.clone();
    let tokenizer = BasicTokenizer::new(info);
    let sample_word = "abcdefghijklmnopqrstuvwxyz ".repeat(48); // 1,296 chars
    let sample_pieces: Vec<Vec<u8>> = sample_word.bytes().map(|b| vec![b]).collect();

    bench_sample(
        "bpe_merges_apply_1296c_512r",
        &filter,
        1,
        9,
        sample_word.len() as f64,
        "B",
        || {
            let out = merges.apply(black_box(sample_pieces.clone()));
            Ok(out.len())
        },
    )?;

    bench_sample(
        "tokenizer_encode_1296c_512r",
        &filter,
        1,
        9,
        sample_word.len() as f64,
        "B",
        || {
            let ids = tokenizer.encode(black_box(&sample_word), false);
            Ok(ids.len())
        },
    )?;

    // 5. TensorReader + BF16 / FP8 decode
    let temp_dir = TempDirGuard::create("dragha_engine_bench_shard")?;
    let (index, numel) = write_synthetic_shard(&temp_dir.path)?;
    let mut reader = TensorReader::new(&temp_dir.path, &index);
    let raw_bf16 = reader.read("weight_bf16")?;
    let raw_fp8 = reader.read("weight_fp8")?;

    bench_sample(
        "tensor_reader_read_bf16_1024x1024",
        &filter,
        2,
        11,
        (numel * 2) as f64,
        "B",
        || {
            let raw = reader.read(black_box("weight_bf16"))?;
            Ok(raw.data.len())
        },
    )?;

    let mut decoded_buf = vec![0.0f32; numel];
    bench_sample(
        "decode_f32_bf16_1m",
        &filter,
        2,
        11,
        (numel * 2) as f64,
        "B",
        || {
            decode_bf16_slice_into(black_box(&raw_bf16.data), &mut decoded_buf)?;
            Ok(decoded_buf[0])
        },
    )?;

    let fp8_scales = vec![0.5f32; numel];
    bench_sample(
        "decode_f32_fp8_1m",
        &filter,
        2,
        11,
        numel as f64,
        "B",
        || {
            decode_fp8_scaled_into(
                black_box(&raw_fp8.data),
                black_box(&fp8_scales),
                &mut decoded_buf,
            )?;
            Ok(decoded_buf[0])
        },
    )?;

    // 6. ShmRingBuffer / MessageQueue IPC + Envs Lookup
    let mut mq_guard = MessageQueueGuard {
        writer: MessageQueue::new(1, 1, None, 4096, 8, None)?,
    };
    let handle = mq_guard.writer.export_handle();
    let mut reader_mq = MessageQueue::create_from_handle(handle, 0)?;

    let mut framed_256 = Vec::with_capacity(260);
    framed_256.extend_from_slice(&(256u32).to_le_bytes());
    framed_256.resize(260, 0xAB);

    bench_sample(
        "shm_mq_acquire_write_read_256b",
        &filter,
        5,
        15,
        256.0,
        "B",
        || {
            mq_guard
                .writer
                .acquire_write(black_box(&framed_256), Some(1.0))?;
            let got = reader_mq.acquire_read(Some(1.0))?;
            Ok(got.map_or(0, |v| v.len()))
        },
    )?;

    let msg = vec![1i32, 2, 3, 4, 5, 6, 7, 8];
    bench_sample(
        "shm_mq_enqueue_dequeue_vec8",
        &filter,
        5,
        15,
        1.0,
        "msg",
        || {
            mq_guard.writer.enqueue(black_box(&msg), Some(1.0))?;
            let got: Option<Vec<i32>> = reader_mq.dequeue(Some(1.0))?;
            Ok(got.map_or(0, |v| v.len()))
        },
    )?;

    drop(reader_mq);
    drop(mq_guard);

    bench_sample(
        "envs_lookup_nextn_ringbuf_mtp",
        &filter,
        50,
        21,
        3.0,
        "op",
        || {
            let a = Envs::dragha_engine_use_nextn_decode();
            let b = Envs::dragha_engine_ringbuffer_warning_interval();
            let c = if Envs::dragha_engine_enable_mtp_varlen() {
                1
            } else {
                0
            };
            Ok(a + b + c)
        },
    )?;

    Ok(())
}
