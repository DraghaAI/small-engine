//! End-to-end engine benchmarks: LLMEngine prefill (TTFT), decode tokens/sec, and LLM::generate.

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{active_filter, bench_sample, print_header};
use dragha_engine::attrdict::AttrDict;
use dragha_engine::engine::arg_utils::{CacheConfig, ModelConfig, ParallelConfig};
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::llm_engine::{AddRequest, LLMEngine};
use dragha_engine::engine::scheduler::SchedulerConfig;
use dragha_engine::entrypoints::llm::{GenerateRequest, LLM};
use dragha_engine::environ::rearm_all;
use dragha_engine::model_executor::model_loader::ByteTokenizer;
use dragha_engine::sampling_params::SamplingParams;
use dragha_engine::utils::Counter;
use serde_json::{json, Value};

fn build_compact_v4_cfg(vocab_size: usize, n_layer: usize) -> AttrDict {
    let mut attn_module_list: Vec<Value> = (0..n_layer)
        .map(|_| {
            json!({
                "cfg": {
                    "kv_compress_ratio": 0,
                    "sink_mode": "swa",
                    "index_topk": 0
                }
            })
        })
        .collect();
    attn_module_list.push(json!({}));

    AttrDict::from_value(json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "vocab_size": vocab_size,
        "num_hidden_layers": n_layer,
        "num_attention_heads": 4,
        "head_dim": 16,
        "hidden_size": 64,
        "q_lora_rank": 32,
        "o_lora_rank": 16,
        "o_groups": 1,
        "kv_lora_rank": 504,
        "qk_rope_head_dim": 8,
        "window_size": [32, 32],
        "use_fp4_sparse_kv": false,
        "attn_module_list": attn_module_list,
        "moe": {
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "moe_intermediate_size": 32
        }
    }))
}

fn create_engine(
    vocab_size: usize,
    n_layer: usize,
    max_model_len: i64,
    max_num_seqs: i64,
) -> Result<LLMEngine, String> {
    std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
    std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
    std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", "64");
    rearm_all();

    let model_cfg = build_compact_v4_cfg(vocab_size, n_layer);
    let model_config = ModelConfig::new(
        "cpu-bench",
        "cpu-bench",
        false,
        "dummy",
        0,
        max_num_seqs,
        None,
        None,
        Some(max_model_len),
        Some(max_model_len),
        0,
        "cpu-bench",
        EngineType::Normal,
    )?;
    let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal)?;
    let max_model_len_i32 =
        i32::try_from(max_model_len).map_err(|_| "max_model_len overflow".to_string())?;
    let max_num_seqs_i32 =
        i32::try_from(max_num_seqs).map_err(|_| "max_num_seqs overflow".to_string())?;
    let scheduler = SchedulerConfig {
        max_model_len: max_model_len_i32,
        runtime_max_model_len: max_model_len_i32,
        max_num_batched_tokens: max_model_len_i32,
        max_num_seqs: max_num_seqs_i32,
        stop_preempted_request: true,
        chunked_prefill: false,
        engine_type: EngineType::Normal,
        prefill_attempt_interval: 1,
        prefill_any_attempt_interval: 1,
        mtp_dp_sync_algorithm: "auto".to_string(),
    };
    let cache = CacheConfig::new(16, 0.9, 0)?;
    LLMEngine::new(
        model_config,
        model_cfg,
        cache,
        parallel,
        scheduler,
        false,
        EngineType::Normal,
        true,
        Some(Box::new(ByteTokenizer::new(
            vocab_size as i32 - 1,
            vocab_size,
        ))),
    )
}

fn main() -> Result<(), String> {
    let filter = active_filter();
    print_header("engine_e2e");

    const VOCAB: usize = 1024;
    let mut engine = create_engine(VOCAB, 2, 256, 4)?;
    let sp_16 = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(16)
        .ignore_eos(true)
        .build()?;
    let prompt_64: Vec<i32> = (0i32..64)
        .map(|i| (i * 7 + 3) % (VOCAB as i32 - 1))
        .collect();

    // Measure TTFT (first prefill step) and decode tokens/sec separately across multiple rounds.
    let mut req_id_counter = 0usize;
    bench_sample(
        "engine_prefill_ttft_p64_b1",
        &filter,
        1,
        5,
        64.0,
        "tok",
        || {
            req_id_counter += 1;
            engine.add_request(AddRequest {
                request_id: format!("ttft-{req_id_counter}"),
                sampling_params: Some(
                    SamplingParams::builder()
                        .temperature(0.0)
                        .max_tokens(1)
                        .ignore_eos(true)
                        .build()?,
                ),
                prompt_token_ids: prompt_64.clone(),
                enqueue: true,
                ..Default::default()
            })?;
            let outs = engine.step()?;
            while engine.has_unfinished_requests() {
                let _ = engine.step()?;
            }
            Ok(outs.len())
        },
    )?;

    // Measure sustained decode throughput (batch=1, 15 decode steps after prefill)
    if common::matches_filter("engine_decode_b1_15tok", &filter) {
        let mut samples_tok_s = Vec::with_capacity(5);
        for round in 0..6 {
            engine.add_request(AddRequest {
                request_id: format!("dec1-{round}"),
                sampling_params: Some(sp_16.clone()),
                prompt_token_ids: prompt_64.clone(),
                enqueue: true,
                ..Default::default()
            })?;
            // Step 1: prefill
            let _ = engine.step()?;
            let mut produced = 0usize;
            let t0 = Instant::now();
            while engine.has_unfinished_requests() {
                let outs = engine.step()?;
                produced += outs.len();
            }
            let elapsed = t0.elapsed().as_secs_f64();
            if round >= 1 {
                if produced == 0 {
                    return Err("engine_decode_b1_15tok produced 0 decode tokens".to_string());
                }
                samples_tok_s.push((elapsed, produced));
            }
        }
        let total_s: f64 = samples_tok_s.iter().map(|(s, _)| *s).sum();
        let total_tok: usize = samples_tok_s.iter().map(|(_, t)| *t).sum();
        let tok_s = total_tok as f64 / total_s.max(1e-9);
        let ms_per_tok = (total_s * 1e3) / total_tok.max(1) as f64;
        println!(
            "{:<48} | {:>10} | {:>10} | {:>10} | {:>14}",
            "engine_decode_b1_15tok",
            format!("{ms_per_tok:.3} ms"),
            format!("{ms_per_tok:.3} ms"),
            "-",
            format!("{tok_s:.2} tok/s")
        );
    }

    // Measure full LLM::generate cycle for batch=4, prompt=32, max_tokens=16
    let mut llm = LLM {
        llm_engine: engine,
        request_counter: Counter::new(0),
        decode_sequence: false,
    };
    let batch_prompts: Vec<Vec<i32>> = (0..4)
        .map(|b| {
            (0..32)
                .map(|i| ((b * 31 + i * 11 + 5) % (VOCAB - 1)) as i32)
                .collect()
        })
        .collect();
    bench_sample(
        "llm_generate_b4_p32_out16",
        &filter,
        1,
        5,
        (4 * 16) as f64,
        "tok",
        || {
            let res = llm.generate(GenerateRequest {
                prompt_token_ids: Some(batch_prompts.clone()),
                sampling_params: Some(vec![sp_16.clone()]),
                ..Default::default()
            })?;
            Ok(black_box(res.len()))
        },
    )?;

    llm.close();
    Ok(())
}
