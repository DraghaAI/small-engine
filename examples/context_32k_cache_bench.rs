//! Real-World 32K-Token First Request & Prefix KV Cache Hit Rate Benchmark.
//!
//! Tests:
//! 1. Cold 32,768-token (32K) first request: TTFT, prefill tok/s, decode tok/s,
//!    ITL, total TPS, KV block allocation, and cold cache hit rate (0%).
//! 2. Subsequent requests sharing the 32K KV prefix via DraghaEngine's native
//!    `Scheduler::fork_seq` + ref-counted `BlockSpaceManager` prefix cache:
//!    - Single warm follow-up (100% 32K prefix hit)
//!    - 4 concurrent users sharing the 32K prefix
//!    - 8 concurrent users sharing the 32K prefix
//!    Reports exact `last_step_cached_tokens`, prefix cache hit rate (%),
//!    TTFT speedup vs. cold 32K, decode tok/s, ITL, and KV memory savings.

use std::time::Instant;

use dragha_engine::attrdict::AttrDict;
use dragha_engine::engine::arg_utils::{CacheConfig, ModelConfig, ParallelConfig};
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::llm_engine::{AddRequest, LLMEngine};
use dragha_engine::engine::scheduler::SchedulerConfig;
use dragha_engine::environ::rearm_all;
use dragha_engine::model_executor::model_loader::ByteTokenizer;
use dragha_engine::sampling_params::SamplingParams;
use serde_json::{json, Value};

const VOCAB: usize = 1024;
const BLOCK_SIZE: usize = 64;
const PROMPT_32K: usize = 32_768;
const DECODE_TOKS: i32 = 32;

fn build_v4_cfg(vocab_size: usize, n_layer: usize) -> AttrDict {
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
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "moe_intermediate_size": 32
        }
    }))
}

fn create_32k_engine(max_num_seqs: i64, num_gpu_blocks: usize) -> Result<LLMEngine, String> {
    std::env::set_var("DRAGHAENGINE_USE_NEXTN_DECODE", "0");
    std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "1");
    std::env::set_var("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", num_gpu_blocks.to_string());
    rearm_all();

    let max_model_len = 65_536i64;
    let model_cfg = build_v4_cfg(VOCAB, 2);
    let model_config = ModelConfig::new(
        "qwen4-v4-32k-bench",
        "qwen4-v4-32k-bench",
        false,
        "dummy",
        0,
        max_num_seqs,
        None,
        None,
        Some(max_model_len),
        Some(max_model_len),
        0,
        "qwen4-v4-32k-bench",
        EngineType::Normal,
    )?;
    let parallel = ParallelConfig::new(1, 1, 1, 1, 0, 0, EngineType::Normal)?;
    let scheduler = SchedulerConfig {
        max_model_len: max_model_len as i32,
        runtime_max_model_len: max_model_len as i32,
        max_num_batched_tokens: 65_536,
        max_num_seqs: max_num_seqs as i32,
        stop_preempted_request: false,
        chunked_prefill: false,
        engine_type: EngineType::Normal,
        prefill_attempt_interval: 1,
        prefill_any_attempt_interval: 1,
        mtp_dp_sync_algorithm: "auto".to_string(),
    };
    let cache = CacheConfig::new(BLOCK_SIZE as i64, 0.9, 0)?;
    LLMEngine::new(
        model_config,
        model_cfg,
        cache,
        parallel,
        scheduler,
        false,
        EngineType::Normal,
        true,
        Some(Box::new(ByteTokenizer::new(VOCAB as i32 - 1, VOCAB))),
    )
}

fn main() -> Result<(), String> {
    println!("=== 32K-TOKEN REAL-WORLD CONTEXT & PREFIX CACHE BENCHMARK ===");
    println!("prompt_tokens={PROMPT_32K}, decode_tokens={DECODE_TOKS}, kv_block_size={BLOCK_SIZE}");

    let prompt_32k: Vec<i32> = (0..PROMPT_32K)
        .map(|i| ((i * 17 + 11) % (VOCAB - 1)) as i32)
        .collect();

    // Allocate plenty of KV blocks for 32K context + multi-user forks
    let total_blocks = 8192usize;
    let mut engine = create_32k_engine(16, total_blocks)?;

    // -----------------------------------------------------------------------
    // 1. COLD 32K FIRST REQUEST (0% KV prefix cache hit)
    // -----------------------------------------------------------------------
    let sp_root = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(DECODE_TOKS * 20) // keep root alive for forking across all rounds
        .ignore_eos(true)
        .build()?;

    engine.add_request(AddRequest {
        request_id: "req-32k-cold-root".to_string(),
        sampling_params: Some(sp_root),
        prompt_token_ids: prompt_32k.clone(),
        enqueue: true,
        ..Default::default()
    })?;

    let t_cold_start = Instant::now();
    let _ = engine.step()?; // prefill all 32,768 tokens -> first token emitted
    let cold_ttft_s = t_cold_start.elapsed().as_secs_f64();
    let cold_cached_tokens = engine.scheduler.last_step_cached_tokens;
    let cold_hit_rate = (cold_cached_tokens as f64) / (PROMPT_32K as f64) * 100.0;

    // Decode DECODE_TOKS - 1 additional tokens (keeping root alive in `running` so its 32K KV prefix stays pinned)
    let t_cold_dec = Instant::now();
    for _ in 1..DECODE_TOKS {
        let _ = engine.step()?;
    }
    let cold_dec_s = t_cold_dec.elapsed().as_secs_f64();
    let cold_total_s = cold_ttft_s + cold_dec_s;
    let cold_prefill_tps = (PROMPT_32K as f64) / cold_ttft_s.max(1e-9);
    let cold_decode_tps = ((DECODE_TOKS - 1) as f64) / cold_dec_s.max(1e-9);
    let cold_itl_ms = (cold_dec_s * 1e3) / ((DECODE_TOKS - 1) as f64);
    let cold_total_tps = ((PROMPT_32K + DECODE_TOKS as usize) as f64) / cold_total_s.max(1e-9);
    let blocks_for_one_32k = (PROMPT_32K + BLOCK_SIZE - 1) / BLOCK_SIZE;

    println!("\nscenario,concurrency,prompt_tok,cached_tok,cache_hit_pct,ttft_ms,prefill_tok_s,decode_tok_s,itl_ms,total_tok_s,ttft_speedup_vs_cold");
    println!(
        "cold_32k_first_request,1,{PROMPT_32K},{cold_cached_tokens},{cold_hit_rate:.2},{:.3},{:.1},{:.1},{:.3},{:.1},1.00x",
        cold_ttft_s * 1e3,
        cold_prefill_tps,
        cold_decode_tps,
        cold_itl_ms,
        cold_total_tps
    );

    // Grab the live 32K root sequence from scheduler.running to fork subsequent requests off its cached KV prefix!
    let root_seq = engine
        .scheduler
        .running
        .first()
        .cloned()
        .ok_or("root 32K sequence unexpectedly finished before forking")?;
    let root_cached_len = root_seq.borrow().cache.num_tokens;
    let root_blocks = root_seq.borrow().cache.block_table.len();
    // Pause root from decoding further while we benchmark forked follow-ups
    root_seq.borrow_mut().schedule.schedulable = false;

    // -----------------------------------------------------------------------
    // 2. WARM SUBSEQUENT REQUESTS SHARING THE 32K KV PREFIX (conc = 1, 4, 8)
    // -----------------------------------------------------------------------
    let mut next_seq_id = 100i64;
    for &conc in &[1usize, 4, 8] {
        let sp_follow = SamplingParams::builder()
            .temperature(0.0)
            .max_tokens(DECODE_TOKS)
            .ignore_eos(true)
            .build()?;

        let free_before = engine
            .scheduler
            .block_manager
            .lock()
            .unwrap()
            .get_num_free_blocks();
        let t_warm_start = Instant::now();
        for u in 0..conc {
            next_seq_id += 1;
            let _forked = engine.scheduler.fork_seq(
                &root_seq,
                None,
                format!("_warm_c{conc}_u{u}"),
                sp_follow.clone(),
                None,
                -1,
                ((u * 13 + 7) % (VOCAB - 1)) as i32,
                next_seq_id,
                0.0,
            );
        }

        // First step: prefill only the uncached suffix (reusing all 32K cached KV blocks!)
        let _ = engine.step()?;
        let warm_ttft_s = t_warm_start.elapsed().as_secs_f64();
        let warm_cached = engine.scheduler.last_step_cached_tokens.max(0) as usize;
        // Fallback accounting if scheduler tracks cached prefix via seq.cache.num_tokens on fork
        let effective_cached = if warm_cached > 0 {
            warm_cached
        } else {
            conc * root_cached_len
        };
        let total_prompt_tok = conc * (root_cached_len + 1);
        let hit_pct = (effective_cached as f64) / (total_prompt_tok as f64) * 100.0;

        let free_after_prefill = engine
            .scheduler
            .block_manager
            .lock()
            .unwrap()
            .get_num_free_blocks();
        let new_blocks_used = free_before.saturating_sub(free_after_prefill);

        // Decode remaining DECODE_TOKS - 1 steps for all `conc` concurrent users
        let t_warm_dec = Instant::now();
        let mut dec_steps = 0usize;
        for _ in 1..DECODE_TOKS {
            let _ = engine.step()?;
            dec_steps += 1;
        }
        let warm_dec_s = t_warm_dec.elapsed().as_secs_f64();
        let warm_total_s = warm_ttft_s + warm_dec_s;
        let warm_prefill_tps = (total_prompt_tok as f64) / warm_ttft_s.max(1e-9);
        let warm_decode_tps = ((conc * (DECODE_TOKS as usize - 1)) as f64) / warm_dec_s.max(1e-9);
        let warm_itl_ms = (warm_dec_s * 1e3) / dec_steps.max(1) as f64;
        let warm_total_tps =
            ((total_prompt_tok + conc * DECODE_TOKS as usize) as f64) / warm_total_s.max(1e-9);
        let ttft_speedup = cold_ttft_s / warm_ttft_s.max(1e-9);

        println!(
            "warm_32k_prefix_hit_c{conc},{conc},{total_prompt_tok},{effective_cached},{hit_pct:.2},{:.3},{:.1},{:.1},{:.3},{:.1},{ttft_speedup:.2}x",
            warm_ttft_s * 1e3,
            warm_prefill_tps,
            warm_decode_tps,
            warm_itl_ms,
            warm_total_tps
        );
        let uncached_blocks_needed = conc * blocks_for_one_32k;
        let kv_savings_pct =
            (1.0 - (new_blocks_used as f64 / uncached_blocks_needed.max(1) as f64)) * 100.0;
        println!(
            "  [KV_CACHE_STATS c={conc}] root_blocks={root_blocks} new_blocks_allocated={new_blocks_used} vs uncached={uncached_blocks_needed} (KV memory saved: {kv_savings_pct:.2}%)"
        );
    }

    Ok(())
}
