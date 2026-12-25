//! Tier 1: Opaque-Box Feature Coverage Tests (>= 60 tests, >= 6 per feature F1..F10).
//!
//! Derived from `PROJECT.md` & `TEST_INFRA.md` requirements; exercises public `dragha_engine::*` APIs.

#[path = "e2e_common.rs"]
mod e2e_common;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

use dragha_engine::attrdict::{merge, AttrDict};
use dragha_engine::config::{new_scheduler_config, ModelConfig};
use dragha_engine::device::{
    CheckpointBackend, CommBackend, ComputeBackend, CpuComm, CpuCompute, CpuGraph, DeviceKind,
    DeviceTensor, DummyCheckpoint, GraphBackend, IndexedCheckpoint, ReduceOp,
};
use dragha_engine::distributed::shm_broadcast::{tcp_transport, MessageQueue, ShmRingBuffer};
use dragha_engine::engine::arg_utils::{
    CacheConfig, ModelMetadata as ArgModelMetadata, ParallelConfig,
};
use dragha_engine::engine::block_manager::{AllocStatus, BlockManager};
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::flops_estimator::{FlopsEstimator, FlopsMetadata};
use dragha_engine::engine::llm_engine::{AddRequest, LLMEngine};
use dragha_engine::engine::scheduler::{clone_and_zero_states_and_blocks, Scheduler, SchedulerConfig};
use dragha_engine::engine::sequence::SequenceStatus;
use dragha_engine::entrypoints::llm::{GenerateRequest, GenerateResult, LLM};
use dragha_engine::environ::{
    parse_bool, parse_float, parse_int, parse_str, rearm_all, Envs, YocoPrefillTruncationMode,
};
use dragha_engine::hugging_face::config::qwen4_text_config_from_runtime;
use dragha_engine::hugging_face::loading::{cover_tied_parameters, prepare_hf_coverage};
use dragha_engine::hugging_face::model_config_loader::load_model_config;
use dragha_engine::hugging_face::tokenizer::{
    apply_qwen4_chat_template, get_hf_tokenizer, parse_tokenizer_files, TokenizerOptions,
    QWEN4_ENDOFTEXT_ID, QWEN4_IM_END_ID, QWEN4_IM_START_ID, QWEN4_VOCAB_SIZE,
};
use dragha_engine::hugging_face::weights::{
    dtype_itemsize, load_covered_params, ue8m0_bytes_to_f32, validate_hf_shapes, ParamMeta,
    ShardHeader, TensorReader, INDEX_FILE,
};
use dragha_engine::model_executor::layers::sampler::{
    apply_eos_suppression, is_eos_stop, kernel_inputs_from_params, sample_greedy, sample_token,
    stop_token_ids, Sampler, GOLDEN_NONE,
};
use dragha_engine::model_executor::layers::sampler_utils::{
    apply_top_k, apply_top_p, log_softmax, process_sampling, softmax, sum_smaller_probs,
    ProcessSamplingOptions,
};
use dragha_engine::model_executor::model_loader::{
    finalize_model_config, get_model, ByteTokenizer, CpuReferenceModel, ModelRegistry,
};
use dragha_engine::model_executor::model_metadata_utils::{InputMetadataV4, ModelMetadata};
use dragha_engine::model_executor::models::qwen4::config::Qwen4TextConfig;
use dragha_engine::model_executor::models::qwen4::gdn::{
    gdn_l2norm_scale, gdn_recurrent_step, GdnState,
};
use dragha_engine::model_executor::models::qwen4::kv_cache::{
    HybridCacheGeometry, HybridStateSnapshot, PrefixCachePolicy, SsmStorage,
};
use dragha_engine::model_executor::models::qwen4::model::{Qwen4ForCausalLM, Qwen4Session};
use dragha_engine::model_executor::models::qwen4::moe::{
    shared_gate_scale, softmax_topk, swiglu_gate_up,
};
use dragha_engine::model_executor::models::qwen4::norm::{qwen4_rmsnorm, qwen4_rmsnorm_gated};
use dragha_engine::model_executor::models::qwen4::ple::{ngram_index, signed_sqrt_gate};
use dragha_engine::model_executor::models::qwen4::qsa::{qsa_index_scores, sparse_gather, topk_groups};
use dragha_engine::model_executor::models::qwen4::rope::{apply_leading_rope, mrope_leading_cos_sin};
use dragha_engine::perf::gemm::{
    gemm_nn_micro, gemm_nt, gemm_nt_micro, gemm_nt_naive, use_micro_kernel, Epilogue, GemmConfig,
};
use dragha_engine::sampling_params::{make_seed, SamplingParams, SoArgs, SAMPLING_EPS};
use dragha_engine::shared_memory::{SharedMemory, SharedMemoryPool};
use dragha_engine::structure_output::compiler::XGrammarCompiler;
use dragha_engine::structure_output::mask::XGrammarUtils;
use dragha_engine::structure_output::so_matcher_builder::SOMatcherBuilder;
use dragha_engine::structure_output::{
    allocate_vocab_mask, bitmask_shape, validate_trigger_bound, XGrammarMatcher, FULL_MASK,
};
use dragha_engine::testing::{assert_close, assert_close_default, cal_diff};
use dragha_engine::utils::{is_valid_ipv6_address, safe_divide, Counter, MmapView};
use dragha_engine::worker::cache_engine::GPUCacheInterface;
use serde_json::json;

use e2e_common::{
    bf16_le_bytes_to_f32s, f32_to_bf16_le_bytes, f32s_to_le_bytes, le_bytes_to_f32s,
    make_arg_model_config, make_engine_args, make_seq, make_subset_so_builder, make_v4_cfg,
    make_v4_qwen4_cfg, unique_id, write_hf_qwen4_dir, write_native_tokenizer_dir,
    write_safetensors, EnvGuard, ShmGuard, SubsetCompiler, SubsetMatcher, TempDirGuard, TestSoSeq,
};

// ===========================================================================
// F1: High-level entrypoints::LLM & engine::LLMEngine (6 tests)
// ===========================================================================

#[test]
fn t1_f1_llm_generate_single_prompt_text_decoded() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let cfg = make_v4_cfg(256, 1);
    let args = make_engine_args("cpu-ref", 256, 4);
    let tok = Box::new(ByteTokenizer::new(-1, 256));
    let mut llm = LLM::new(args, cfg, true, Some(tok)).expect("LLM::new");

    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .build()
        .unwrap();
    let res = llm
        .generate(GenerateRequest {
            prompts: Some(vec!["Hi".to_string()]),
            sampling_params: Some(vec![sp]),
            ..Default::default()
        })
        .expect("LLM::generate");

    assert_eq!(res.len(), 1);
    match &res[0] {
        GenerateResult::Text(text) => assert!(!text.is_empty(), "decoded text must be non-empty"),
        other => panic!("expected GenerateResult::Text, got {other:?}"),
    }
    llm.close();
}

#[test]
fn t1_f1_llm_generate_batch_token_ids_sorted_by_request_id() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let cfg = make_v4_cfg(64, 1);
    let args = make_engine_args("cpu-ref", 256, 8);
    let tok = Box::new(ByteTokenizer::new(-1, 64));
    let mut llm = LLM::new(args, cfg, false, Some(tok)).expect("LLM::new");

    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(2)
        .build()
        .unwrap();
    let res = llm
        .generate(GenerateRequest {
            prompt_token_ids: Some(vec![vec![1, 2], vec![3, 4, 5, 6], vec![7]]),
            sampling_params: Some(vec![sp]),
            ..Default::default()
        })
        .expect("LLM::generate batch");

    assert_eq!(res.len(), 3);
    for (idx, item) in res.iter().enumerate() {
        match item {
            GenerateResult::Outputs(outs) => {
                assert_eq!(outs.len(), 2);
                let last = outs.last().unwrap();
                assert_eq!(last.request_id, idx.to_string());
                assert!(last.finished);
                assert_eq!(last.finish_reason.as_deref(), Some("length"));
            }
            other => panic!("expected Outputs, got {other:?}"),
        }
    }
    llm.close();
}

#[test]
fn t1_f1_llm_engine_step_lifecycle_and_request_output_pool() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let cfg = make_v4_cfg(64, 1);
    let mut args = make_engine_args("cpu-ref", 256, 4);
    args.disable_log_stats = false;
    let configs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        configs.model,
        cfg,
        configs.cache,
        configs.parallel,
        configs.scheduler,
        true,
        args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .expect("LLMEngine::new");

    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(2)
        .build()
        .unwrap();
    for id in ["r0", "r1"] {
        engine
            .add_request(AddRequest {
                request_id: id.to_string(),
                prompt_token_ids: vec![1, 2, 3],
                sampling_params: Some(sp.clone()),
                enqueue: true,
                ..Default::default()
            })
            .expect("add_request");
    }

    let mut finished_ids = HashSet::new();
    while engine.has_unfinished_requests() {
        for out in engine.step().expect("step") {
            if out.finished {
                finished_ids.insert(out.request_id);
            }
        }
    }
    for out in engine.flush_inflight_reqs().expect("flush") {
        if out.finished {
            finished_ids.insert(out.request_id);
        }
    }
    assert_eq!(finished_ids.len(), 2);
    assert_eq!(engine.num_finished_completion, 2);
    assert!(!engine.step_stats_history.is_empty());
    engine.close();
    assert!(engine.closed);
}

#[test]
fn t1_f1_llm_engine_eos_stop_vs_ignore_eos() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    // First discover the deterministic greedy first token for prompt [4, 5, 6].
    let cfg = make_v4_cfg(64, 1);
    let args = make_engine_args("cpu-ref", 256, 4);
    let mut probe_llm = LLM::new(
        args.clone(),
        cfg.clone(),
        false,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();
    let probe_sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(1)
        .build()
        .unwrap();
    let probe_out = probe_llm
        .generate(GenerateRequest {
            prompt_token_ids: Some(vec![vec![4, 5, 6]]),
            sampling_params: Some(vec![probe_sp]),
            ..Default::default()
        })
        .unwrap();
    let first_tok = match &probe_out[0] {
        GenerateResult::Outputs(outs) => outs[0].token_id,
        _ => panic!("expected Outputs"),
    };
    probe_llm.close();

    // Now set eos_token_id = first_tok and compare ignore_eos=false vs ignore_eos=true.
    let mut llm = LLM::new(
        args,
        cfg,
        false,
        Some(Box::new(ByteTokenizer::new(first_tok, 64))),
    )
    .unwrap();
    let sp_stop = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(4)
        .ignore_eos(false)
        .build()
        .unwrap();
    let sp_ignore = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(4)
        .ignore_eos(true)
        .build()
        .unwrap();

    let res = llm
        .generate(GenerateRequest {
            prompt_token_ids: Some(vec![vec![4, 5, 6], vec![4, 5, 6]]),
            sampling_params: Some(vec![sp_stop, sp_ignore]),
            ..Default::default()
        })
        .unwrap();

    let out_stop = match &res[0] {
        GenerateResult::Outputs(outs) => outs.clone(),
        _ => panic!("expected Outputs"),
    };
    let out_ignore = match &res[1] {
        GenerateResult::Outputs(outs) => outs.clone(),
        _ => panic!("expected Outputs"),
    };
    assert_eq!(
        out_stop.iter().map(|o| o.token_id).collect::<Vec<_>>(),
        vec![first_tok]
    );
    assert_eq!(
        out_stop.last().unwrap().finish_reason.as_deref(),
        Some("stop")
    );
    assert_eq!(out_ignore.len(), 4);
    assert_eq!(
        out_ignore.last().unwrap().finish_reason.as_deref(),
        Some("length")
    );
    llm.close();
}

#[test]
fn t1_f1_llm_engine_structured_output_builder_constraints() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let cfg = make_v4_cfg(64, 1);
    let args = make_engine_args("cpu-ref", 256, 4);
    let configs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        configs.model,
        cfg,
        configs.cache,
        configs.parallel,
        configs.scheduler,
        false,
        args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();

    let allowed = vec![7i32, 13i32];
    let wrapper = make_subset_so_builder(64, 1, allowed.clone(), 8);
    engine.set_so_matcher_builder(wrapper.builder);

    let so_args = SoArgs::from_value(&json!({
        "schema_type": "json",
        "schema": "{\"type\":\"object\"}"
    }));
    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .so_args(so_args)
        .build()
        .unwrap();
    engine
        .add_request(AddRequest {
            request_id: "so_req".to_string(),
            prompt_token_ids: vec![1, 2],
            sampling_params: Some(sp),
            enqueue: true,
            ..Default::default()
        })
        .expect("add_request with SO");

    let mut generated = Vec::new();
    while engine.has_unfinished_requests() {
        for out in engine.step().unwrap() {
            generated.push(out.token_id);
        }
    }
    for out in engine.flush_inflight_reqs().unwrap() {
        generated.push(out.token_id);
    }
    assert_eq!(generated.len(), 3);
    assert!(generated.iter().all(|t| allowed.contains(t)));
    engine.close();
}

#[test]
fn t1_f1_llm_engine_qwen4_backend_e2e_generate() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let cfg = make_v4_qwen4_cfg(64, 2);
    let args = make_engine_args("qwen4-v4", 256, 4);
    let mut llm1 = LLM::new(
        args.clone(),
        cfg.clone(),
        false,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .expect("LLM::new Qwen4MoeForCausalLM");
    let mut llm2 = LLM::new(args, cfg, false, Some(Box::new(ByteTokenizer::new(-1, 64)))).unwrap();

    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .top_logprobs(2)
        .build()
        .unwrap();
    let req = GenerateRequest {
        prompt_token_ids: Some(vec![vec![2, 5, 8]]),
        sampling_params: Some(vec![sp]),
        ..Default::default()
    };
    let r1 = llm1.generate(req.clone()).unwrap();
    let r2 = llm2.generate(req).unwrap();

    let (t1, lp1): (Vec<i32>, f64) = match &r1[0] {
        GenerateResult::Outputs(outs) => (
            outs.iter().map(|o| o.token_id).collect(),
            outs.iter().map(|o| o.token_logprob as f64).sum(),
        ),
        _ => panic!("expected Outputs"),
    };
    let (t2, lp2): (Vec<i32>, f64) = match &r2[0] {
        GenerateResult::Outputs(outs) => (
            outs.iter().map(|o| o.token_id).collect(),
            outs.iter().map(|o| o.token_logprob as f64).sum(),
        ),
        _ => panic!("expected Outputs"),
    };
    assert_eq!(t1.len(), 3);
    assert_eq!(t1, t2);
    assert!(lp1.is_finite() && (lp1 - lp2).abs() < 1e-6);
    llm1.close();
    llm2.close();
}

// ===========================================================================
// F2: engine::Scheduler & BlockManager (6 tests)
// ===========================================================================

fn make_test_scheduler(block_size: i32, num_blocks: usize, chunked_prefill: bool) -> Scheduler {
    let bm = Arc::new(Mutex::new(BlockManager::new(num_blocks)));
    let sc = SchedulerConfig {
        max_model_len: 64,
        runtime_max_model_len: 64,
        max_num_batched_tokens: if chunked_prefill { 4 } else { 64 },
        max_num_seqs: 8,
        stop_preempted_request: true,
        chunked_prefill,
        engine_type: EngineType::Normal,
        prefill_attempt_interval: 1,
        prefill_any_attempt_interval: 1,
        mtp_dp_sync_algorithm: "auto".to_string(),
    };
    let flops = FlopsEstimator::new(&FlopsMetadata::default(), "off", 0);
    Scheduler::new(
        block_size,
        bm,
        None,
        99,
        sc,
        0,
        0,
        64,
        flops,
        vec![],
        1,
        64,
        false,
    )
}

#[test]
fn t1_f2_block_manager_allocate_pin_free_reset() {
    let mut bm = BlockManager::new(8);
    assert_eq!(bm.get_num_free_blocks(), 7);
    assert_eq!(bm.can_allocate_nolock(7), AllocStatus::Ok);

    let b = bm.allocate_nolock(3);
    assert_eq!(b.len(), 3);
    assert!(b.iter().all(|id| (1..8).contains(id)));
    assert_eq!(bm.get_num_free_blocks(), 4);

    bm.pin_blocks_nolock(&b);
    bm.free_blocks_nolock(&b);
    assert_eq!(
        bm.get_num_free_blocks(),
        4,
        "pinned blocks remain allocated"
    );

    bm.free_blocks_nolock(&b);
    assert_eq!(bm.get_num_free_blocks(), 7, "unpinned blocks freed");

    let single = bm.allocate_single_nolock();
    assert!(single >= 1);
    assert_eq!(bm.get_num_free_blocks(), 6);
    bm.free_blocks_nolock(&[single]);
    bm.reset();
    assert_eq!(bm.get_num_free_blocks(), 7);
}

#[test]
fn t1_f2_scheduler_continuous_batching_prefill_decode_finish() {
    let mut sched = make_test_scheduler(4, 16, false);
    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(2)
        .build()
        .unwrap();
    let s1 = make_seq(1, "req_1", vec![1, 2, 3], sp.clone(), 4);
    let s2 = make_seq(2, "req_2", vec![4, 5, 6, 7, 8], sp, 4);
    sched.add_sequence(s1);
    sched.add_sequence(s2);

    // Step 1: prefill
    let (meta1, mut out1) = sched.schedule();
    assert!(out1.prompt_run);
    assert_eq!(meta1.len(), 2);
    assert_eq!(out1.seqlens_q, vec![3, 5]);
    sched.process_outputs(&mut out1, &[], &[10, 11], Some(&[0, 0]));

    // Step 2: decode
    let (meta2, mut out2) = sched.schedule();
    assert!(!out2.prompt_run);
    assert_eq!(meta2.len(), 2);
    assert_eq!(out2.seqlens_q, vec![1, 1]);
    sched.process_outputs(&mut out2, &[], &[12, 13], Some(&[0, 0]));

    // Step 3: free finished sequences
    let (_meta3, out3) = sched.schedule();
    assert_eq!(out3.finished_seqs.len(), 2);
    for seq in &out3.finished_seqs {
        sched.free_seq(&mut seq.borrow_mut());
    }
    assert!(!sched.has_unfinished_seqs());
    assert_eq!(
        sched.block_manager.lock().unwrap().get_num_free_blocks(),
        15
    );
}

#[test]
fn t1_f2_scheduler_chunked_prefill_respects_token_budget() {
    let mut sched = make_test_scheduler(4, 16, true);
    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(1)
        .build()
        .unwrap();
    let seq = make_seq(1, "chunked", vec![1, 2, 3, 4, 5, 6, 7], sp, 4);
    sched.add_sequence(seq);

    let (m1, mut o1) = sched.schedule();
    assert!(o1.prompt_run);
    assert_eq!(m1[0].seqlen_q, 4);
    assert_eq!(m1[0].seqlen_k, 4);
    sched.process_outputs(&mut o1, &[], &[-1], Some(&[0]));

    let (m2, mut o2) = sched.schedule();
    assert!(o2.prompt_run);
    assert_eq!(m2[0].seqlen_q, 3);
    assert_eq!(m2[0].seqlen_k, 7);
    sched.process_outputs(&mut o2, &[], &[20], Some(&[0]));

    let (_m3, o3) = sched.schedule();
    assert_eq!(o3.finished_seqs.len(), 1);
}

#[test]
fn t1_f2_scheduler_fork_seq_cow_blocks_and_clone_emission() {
    let mut sched = make_test_scheduler(4, 16, false);
    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .build()
        .unwrap();
    let parent = make_seq(1, "parent", vec![1, 2, 3, 4, 5], sp.clone(), 4);
    sched.add_sequence(parent.clone());

    let (_m1, mut o1) = sched.schedule();
    sched.process_outputs(&mut o1, &[], &[10], Some(&[0]));
    let free_after_parent = sched.block_manager.lock().unwrap().get_num_free_blocks();
    assert_eq!(free_after_parent, 13); // 15 - 2 blocks

    let child = sched.fork_seq(
        &parent,
        None,
        "branch_a".to_string(),
        sp,
        None,
        10,
        -1,
        2,
        1.0,
    );
    assert_eq!(child.borrow().schedule.branch_id, "branch_a");

    // Scheduling triggers CoW copy on the shared partial block.
    let (_m2, o2) = sched.schedule();
    assert!(
        !o2.clone_blocks.is_empty(),
        "fork must emit CoW clone_blocks"
    );
}

#[test]
fn t1_f2_scheduler_abort_sequence_and_finished_accounting() {
    let mut sched = make_test_scheduler(4, 16, false);
    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(4)
        .build()
        .unwrap();
    let s1 = make_seq(1, "keep", vec![1, 2], sp.clone(), 4);
    let s2 = make_seq(2, "drop_me", vec![3, 4], sp, 4);
    sched.add_sequence(s1);
    sched.add_sequence(s2.clone());

    let (_m1, mut o1) = sched.schedule();
    sched.process_outputs(&mut o1, &[], &[10, 11], Some(&[0, 0]));

    let aborted = sched.abort_sequence(&["drop_me".to_string()]);
    assert_eq!(aborted.len(), 1);
    assert_eq!(s2.borrow().schedule.status, SequenceStatus::FinishedAborted);
    assert_eq!(sched.num_aborted, 1);

    let (m2, _o2) = sched.schedule();
    assert_eq!(m2.len(), 1);
    assert_eq!(m2[0].request_id, "keep");
}

#[test]
fn t1_f2_scheduler_clone_and_zero_states_and_blocks_copy() {
    let mut states = vec![0u8; 4 * 16];
    states[16..32].fill(0xAA);
    states[48..64].fill(0x55);

    let mut blocks = vec![0u8; 4 * 32];
    for (i, b) in blocks[32..64].iter_mut().enumerate() {
        *b = (i as u8).wrapping_add(1);
    }

    let (rel_states, rel_blocks) = clone_and_zero_states_and_blocks(
        &mut states,
        &mut blocks,
        &[1, 2],
        &[1, 3, 1, 0],
        &[3],
        16,
        32,
    );
    assert_eq!(rel_states, vec![1]);
    assert_eq!(rel_blocks, vec![1, 1]);
    assert_eq!(&states[32..48], &[0xAA; 16]);
    assert_eq!(&states[48..64], &[0u8; 16]);
    assert_eq!(&blocks[96..128], &blocks[32..64]);
    assert_eq!(&blocks[0..32], &[0u8; 32], "dst==0 must skip copy");
}

// ===========================================================================
// F3: Qwen4ForCausalLM / CpuReferenceModel / HybridCacheGeometry (6 tests)
// ===========================================================================

#[test]
fn t1_f3_cpu_reference_model_deterministic_logits_and_embed() {
    let cfg = make_v4_cfg(64, 1);
    let mc = make_arg_model_config("cpu-ref", 128, 4);
    let mut model = get_model(&mc, &cfg, true).expect("get_model CpuReference");
    assert_eq!(model.backend_name(), "cpu-reference");
    assert_eq!(model.vocab_size(), 64);

    let meta = InputMetadataV4 {
        is_prompt: true,
        num_reqs: 2,
        total_q: 2,
        max_seqlen_q: 1,
        max_seqlen_k: 1,
        input_ids: vec![5, 19],
        positions: vec![0, 0],
        seq_lens_q: vec![1, 1],
        seq_lens_k: vec![1, 1],
        query_start_loc: vec![0, 1, 2],
        ..Default::default()
    };
    let caches = GPUCacheInterface::default();
    let out1 = model.forward(&caches, &meta);
    let out2 = model.forward(&caches, &meta);
    assert_eq!(out1.num_tokens, 2);
    assert_eq!(out1.hidden_states, out2.hidden_states);

    let logits = model.logits(&out1.hidden_states, out1.num_tokens);
    assert_eq!(logits.len(), 2 * 64);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert_ne!(&logits[0..64], &logits[64..128]);

    let direct = CpuReferenceModel::new(ModelMetadata::new(&cfg).unwrap(), cfg);
    assert_eq!(direct.embed(5), direct.embed(5));
    assert_ne!(direct.embed(5), direct.embed(19));
}

#[test]
fn t1_f3_qwen4_backend_dummy_forward_and_logits() {
    let _env = EnvGuard::new(&[]);
    let cfg = make_v4_qwen4_cfg(64, 2);
    let mc = make_arg_model_config("qwen4-v4", 128, 4);
    let mut backend = get_model(&mc, &cfg, true).expect("get_model Qwen4MoeForCausalLM");
    assert_eq!(backend.backend_name(), "cpu-reference");

    let meta = InputMetadataV4 {
        is_prompt: true,
        num_reqs: 2,
        total_q: 3,
        max_seqlen_q: 2,
        max_seqlen_k: 2,
        input_ids: vec![1, 2, 3],
        positions: vec![0, 1, 0],
        seq_lens_q: vec![2, 1],
        seq_lens_k: vec![2, 1],
        query_start_loc: vec![0, 2, 3],
        ..Default::default()
    };
    let caches = GPUCacheInterface::default();
    let out = backend.forward(&caches, &meta);
    assert_eq!(out.num_tokens, 3);
    assert_eq!(out.hidden_states.len(), 3 * 32);
    assert!(out.hidden_states.iter().all(|v| v.is_finite()));
    assert!(
        out.hidden_states.iter().any(|v| v.abs() > 1e-8),
        "dummy forward produced all-zero hidden states"
    );

    let logits = backend.logits(&out.hidden_states, out.num_tokens);
    assert_eq!(logits.len(), 3 * 64);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(
        logits.iter().any(|v| v.abs() > 1e-8),
        "dummy forward produced all-zero logits"
    );
    assert_ne!(
        &logits[0..64],
        &logits[64..128],
        "distinct tokens must produce distinct logits"
    );
    assert_ne!(
        &logits[64..128],
        &logits[128..192],
        "distinct tokens must produce distinct logits"
    );

    // Also exercise the real checkpoint-backed Qwen4ForCausalLM + Qwen4Session path.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let model = Qwen4ForCausalLM::load(&fixture).expect("load tiny_qwen4");
    let mut session = Qwen4Session::new(&model);
    let step1 = session.decode(&model, 5).expect("qwen4 decode 5");
    let step2 = session.decode(&model, 6).expect("qwen4 decode 6");
    assert_eq!(step1.logits.len(), model.config.vocab_size);
    assert!(step1.logits.iter().all(|v| v.is_finite()));
    assert_ne!(step1.logits, step2.logits);
}

#[test]
fn t1_f3_qwen4_ple_gdn_and_qsa_forward() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let model = Qwen4ForCausalLM::load(&fixture).expect("load tiny_qwen4");
    let mut session = Qwen4Session::new(&model);
    let (h_after_all, pre_mixer) = session
        .debug_through_layer(&model, 7, model.config.num_hidden_layers)
        .expect("debug_through_layer across GDN + PLE + QSA");
    assert_eq!(h_after_all.len(), model.config.hidden_size * model.config.hc_count);
    assert_eq!(pre_mixer.len(), model.config.hidden_size);
    assert!(pre_mixer.iter().all(|v| v.is_finite()));
    assert!(pre_mixer.iter().any(|v| v.abs() > 1e-8));

    // Verify QSA indexer + topk_groups + sparse_gather directly.
    let q_idx = vec![0.25f32; 4 * 128];
    let mut k_comp = vec![0.1f32; 6 * 128];
    k_comp[2 * 128..3 * 128].fill(2.0);
    let scores = qsa_index_scores(&q_idx, &k_comp);
    assert_eq!(scores.len(), 6);
    let top = topk_groups(&scores, 2);
    assert_eq!(top[0], 2);
    let gathered = sparse_gather(&k_comp, &top, 128);
    assert_eq!(gathered.len(), 2 * 128);

    // Verify GDN recurrent step + L2 norm scaling.
    let mut gdn = GdnState::new(2, 4, 4, 0);
    let q_scaled = gdn_l2norm_scale(&[1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5], 4);
    assert_eq!(q_scaled.len(), 8);
    let o = gdn_recurrent_step(
        &mut gdn,
        &q_scaled,
        &q_scaled,
        &[1.0; 8],
        0.5,
        0.9,
        2,
        4,
        4,
    );
    assert_eq!(o.len(), 8);
    assert!(o.iter().all(|v| v.is_finite()));
}

#[test]
fn t1_f3_qwen4_hybrid_kv_cache_geometry_and_snapshot() {
    let cfg = Qwen4TextConfig::default();
    let geo = HybridCacheGeometry::new(&cfg, 64, 1).expect("HybridCacheGeometry::new");
    assert_eq!(geo.paged.layers, 10);
    assert_eq!(geo.state.gdn_layers, 30);
    assert_eq!(geo.state.qsa_layers, 10);
    assert!(geo.state.bytes_per_seq() > 0);
    assert_eq!(SsmStorage::from_config("float32").unwrap().element_bytes(), 4);
    assert_eq!(SsmStorage::from_config("bfloat16").unwrap().element_bytes(), 2);

    let partial = HybridStateSnapshot::default();
    assert!(!partial.is_complete(&geo.state));
    assert!(!PrefixCachePolicy::default().allow_prefix_hit());
}

#[test]
fn t1_f3_input_metadata_v4_build_and_cut() {
    let mut sched = make_test_scheduler(4, 16, false);
    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(2)
        .build()
        .unwrap();
    sched.add_sequence(make_seq(1, "r1", vec![10, 11, 12], sp.clone(), 4));
    sched.add_sequence(make_seq(2, "r2", vec![20, 21], sp, 4));
    let (metas, _out) = sched.schedule();

    let v4 = InputMetadataV4::build(4, &metas, false, 0, 2, -1, 0);
    assert!(v4.is_prompt);
    assert_eq!(v4.num_reqs, 2);
    assert_eq!(v4.total_q, 5);
    assert_eq!(v4.query_start_loc, vec![0, 3, 5]);
    assert_eq!(v4.positions, vec![0, 1, 2, 0, 1]);
    assert_eq!(v4.slot_mapping.len(), 5);

    let cut = v4.cut(1);
    assert_eq!(cut.num_reqs, 1);
    assert_eq!(cut.total_q, 3);
    assert_eq!(cut.input_ids, vec![10, 11, 12]);
}

#[test]
fn t1_f3_model_registry_and_finalize_model_config() {
    let _env = EnvGuard::new(&[]);
    let archs = ModelRegistry::get_supported_archs();
    assert!(archs.iter().any(|a| a == "CpuReferenceForCausalLM"));
    assert!(archs.iter().any(|a| a == "Qwen4MoeForCausalLM"));
    assert!(archs.iter().any(|a| a == "Qwen4MoeForConditionalGeneration"));

    let mut gpt = make_v4_cfg(64, 1);
    gpt.set("max_num_seqs", json!(4));
    gpt.set("max_num_batched_tokens", json!(64));
    finalize_model_config(&mut gpt, 2, 2).expect("finalize_model_config");

    assert_eq!(gpt.get_i64("max_num_prefilling_tokens"), Some(32));
    assert!(gpt.get_i64("max_num_decoding_tokens").unwrap() >= 4);
    let moe = gpt.get_object("moe").unwrap();
    let n_routed = moe["n_routed_experts"].as_i64().unwrap();
    let n_red = moe["n_redundant_experts"].as_i64().unwrap();
    assert_eq!((n_routed + n_red) % 2, 0);

    let tmp = TempDirGuard::new("t1_f3_reg");
    write_hf_qwen4_dir(&tmp.path, 64, 32, 4);
    let loaded = load_model_config(&tmp.path).expect("load_model_config");
    let loaded_text = AttrDict::from_value(loaded.get("text_config").unwrap().clone());
    let parsed_qwen4 = qwen4_text_config_from_runtime(&loaded_text).expect("qwen4_text_config_from_runtime");
    assert_eq!(parsed_qwen4.num_hidden_layers, 4);
}

// ===========================================================================
// F4: perf::gemm & device::CpuCompute (6 tests)
// ===========================================================================

#[test]
fn t1_f4_gemm_nt_matches_naive_across_unaligned_and_streamk_shapes() {
    for &(m, k, n) in &[(1usize, 13, 5), (7, 19, 11), (65, 129, 67), (196, 196, 196)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.1)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
            .collect();
        let mut d_tiled = vec![0.0f32; m * n];
        let mut d_naive = vec![0.0f32; m * n];

        let cfg = GemmConfig {
            num_threads: 2,
            ..GemmConfig::default()
        };
        let stats = gemm_nt(
            &a,
            &b,
            &mut d_tiled,
            None,
            m,
            k,
            n,
            Epilogue::default(),
            cfg,
        )
        .expect("gemm_nt");
        assert!(stats.tiles > 0);
        gemm_nt_naive(&a, &b, &mut d_naive, None, m, k, n);

        let x: Vec<f64> = d_tiled.iter().map(|&v| v as f64).collect();
        let y: Vec<f64> = d_naive.iter().map(|&v| v as f64).collect();
        assert_close_default(&x, &y, &format!("gemm_{m}x{k}x{n}"));
    }
}

#[test]
fn t1_f4_gemm_nt_epilogue_alpha_beta_static_bias_relu() {
    static BIAS: [f32; 5] = [0.25, -2.0, 0.5, -0.1, 1.0];
    let (m, k, n) = (4, 6, 5);
    let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let b: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32) * 0.2 - 0.5).collect();
    let c: Vec<f32> = (0..m * n).map(|i| (i as f32) * 0.05).collect();
    let mut d = vec![0.0f32; m * n];
    let mut expected = vec![0.0f32; m * n];

    let ep = Epilogue {
        alpha: 1.5,
        beta: 0.5,
        bias: Some(&BIAS),
        relu: true,
    };
    gemm_nt(&a, &b, &mut d, Some(&c), m, k, n, ep, GemmConfig::default()).unwrap();

    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[j * k + p];
            }
            let mut v = ep.alpha * acc + ep.beta * c[i * n + j] + BIAS[j];
            if v < 0.0 {
                v = 0.0;
            }
            expected[i * n + j] = v;
        }
    }
    let xd: Vec<f64> = d.iter().map(|&v| v as f64).collect();
    let xe: Vec<f64> = expected.iter().map(|&v| v as f64).collect();
    assert_close_default(&xd, &xe, "gemm_epilogue");
}

#[test]
fn t1_f4_gemm_micro_kernels_nt_and_nn_accuracy() {
    assert!(use_micro_kernel(4, 1024, 1024));
    assert!(!use_micro_kernel(256, 256, 256));

    for &k in &[1usize, 7, 8, 19] {
        let (m, n) = (3, 5);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.15 - 0.4).collect();
        let b_nt: Vec<f32> = (0..n * k).map(|i| (i as f32) * 0.1 - 0.3).collect();
        let c: Vec<f32> = vec![0.5f32; m * n];
        let mut d_nt = vec![0.0f32; m * n];
        let mut d_ref = vec![0.0f32; m * n];
        gemm_nt_micro(&a, &b_nt, &mut d_nt, Some(&c), m, k, n);
        gemm_nt_naive(&a, &b_nt, &mut d_ref, Some(&c), m, k, n);
        let x: Vec<f64> = d_nt.iter().map(|&v| v as f64).collect();
        let y: Vec<f64> = d_ref.iter().map(|&v| v as f64).collect();
        assert_close_default(&x, &y, &format!("micro_nt_k{k}"));

        // NN: A[m, k] @ B[k, n]
        let b_nn: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.12 - 0.2).collect();
        let mut d_nn = vec![0.0f32; m * n];
        gemm_nn_micro(&a, &b_nn, &mut d_nn, m, k, n);
        let mut nn_ref = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    nn_ref[i * n + j] += a[i * k + p] * b_nn[p * n + j];
                }
            }
        }
        let xn: Vec<f64> = d_nn.iter().map(|&v| v as f64).collect();
        let yn: Vec<f64> = nn_ref.iter().map(|&v| v as f64).collect();
        assert_close_default(&xn, &yn, &format!("micro_nn_k{k}"));
    }
}

#[test]
fn t1_f4_cpu_compute_matmul_small_and_large_paths() {
    let cpu = CpuCompute;
    assert_eq!(cpu.kind(), DeviceKind::Cpu);

    // Small micro-kernel path
    let a = DeviceTensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0]).unwrap();
    let b = DeviceTensor::new(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 2.0, -1.0]).unwrap();
    let c = cpu.matmul(&a, &b).unwrap();
    assert_eq!(c.shape, vec![2, 2]);
    assert_close_default(
        &c.data.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &[7.0, -1.0, 3.0, -1.5],
        "small_matmul",
    );

    // Large tiled path (> 192^3) compared across the full 200x200 matrix
    let (m, k, n) = (200, 200, 200);
    let la_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
    let lb_data: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32 - 2.0) * 0.02).collect();
    let la = DeviceTensor::new(vec![m, k], la_data.clone()).unwrap();
    let lb = DeviceTensor::new(vec![k, n], lb_data.clone()).unwrap();
    let lc = cpu.matmul(&la, &lb).unwrap();
    assert_eq!(lc.shape, vec![m, n]);
    let mut lb_t = vec![0.0f32; n * k];
    for p in 0..k {
        for j in 0..n {
            lb_t[j * k + p] = lb_data[p * n + j];
        }
    }
    let mut ref_c = vec![0.0f32; m * n];
    gemm_nt_naive(&la_data, &lb_t, &mut ref_c, None, m, k, n);
    assert_close_default(
        &lc.data.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &ref_c.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        "large_matmul_200x200",
    );
}

#[test]
fn t1_f4_cpu_compute_rms_norm_rope_softmax_swiglu_topk_attention_moe() {
    let cpu = CpuCompute;

    // rms_norm
    let x = DeviceTensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 2.0]).unwrap();
    let w = DeviceTensor::new(vec![4], vec![1.0; 4]).unwrap();
    let normed = cpu.rms_norm(&x, &w, 1e-6).unwrap();
    assert!((normed.data[4] - 1.0).abs() < 1e-4);

    // rope (unit cos=1, sin=0 preserves vector)
    let cos = vec![1.0f32; 8];
    let sin = vec![0.0f32; 8];
    let roped = cpu.rope(&x, &cos, &sin).unwrap();
    assert_eq!(roped.data, x.data);

    // softmax
    let sm = cpu.softmax(&x, 1).unwrap();
    let row0_sum: f32 = sm.data[0..4].iter().sum();
    assert!((row0_sum - 1.0).abs() < 1e-5);

    // swiglu
    let gate_up = DeviceTensor::new(vec![1, 4], vec![1.0, -1.0, 2.0, 3.0]).unwrap();
    let sw = cpu.swiglu(&gate_up).unwrap();
    assert_eq!(sw.shape, vec![2]);
    let expected0 = -(1.0 / (1.0 + (-1.0f32).exp()));
    assert!((sw.data[0] - expected0).abs() < 1e-5);

    // topk
    let (idx, vals) = cpu.topk(&x, 2).unwrap();
    assert_eq!(idx, vec![3, 2]);
    assert_eq!(vals, vec![4.0, 3.0]);

    // attention (causal vs non-causal across all rows)
    let q = DeviceTensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let attn_causal = cpu.attention(&q, &q, &q, true).unwrap();
    let attn_non_causal = cpu.attention(&q, &q, &q, false).unwrap();
    let scale = 1.0f64 / 2.0f64.sqrt();
    let p_hi = scale.exp() / (1.0 + scale.exp());
    let p_lo = 1.0 / (1.0 + scale.exp());
    assert_close_default(
        &attn_causal
            .data
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
        &[1.0, 0.0, p_lo, p_hi],
        "attn_causal_all_rows",
    );
    assert_close_default(
        &attn_non_causal
            .data
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
        &[p_hi, p_lo, p_lo, p_hi],
        "attn_non_causal_all_rows",
    );
    assert_ne!(attn_causal.data, attn_non_causal.data);

    // moe_gate
    let gate_x = DeviceTensor::new(vec![1, 2], vec![1.0, 0.5]).unwrap();
    let gate_w =
        DeviceTensor::new(vec![2, 4], vec![0.1, 2.0, 1.5, 0.2, 3.0, 0.1, 0.2, 2.5]).unwrap();
    let (e_idx, e_w) = cpu.moe_gate(&gate_x, &gate_w, 2).unwrap();
    assert_eq!(e_idx[0].len(), 2);
    let sum_top2: f32 = e_w[0].iter().sum();
    assert!(sum_top2 > 0.0 && sum_top2 <= 1.0 + 1e-5);
}

#[test]
fn t1_f4_cpu_graph_capture_and_replay_and_cpu_comm() {
    let mut g = CpuGraph::default();
    assert_eq!(g.kind(), DeviceKind::Cpu);
    let a = g.register_tensor(DeviceTensor::new(vec![3], vec![1.0, 2.0, 3.0]).unwrap());
    let b = g.register_tensor(DeviceTensor::new(vec![3], vec![4.0, 5.0, 6.0]).unwrap());
    let c = g.register_tensor(DeviceTensor::zeros(vec![3]));

    g.begin_capture();
    assert!(g.is_capturing());
    g.add(c, a, b).unwrap();
    g.mul(c, c, a).unwrap();
    let h = g.end_capture("add_mul").unwrap();
    assert!(!g.is_capturing());

    g.replay(h).unwrap();
    assert_eq!(g.tensor(c).unwrap().data, vec![5.0, 14.0, 27.0]);
    g.replay(h).unwrap();
    assert_eq!(g.tensor(c).unwrap().data, vec![5.0, 14.0, 27.0]);
    g.destroy(h);

    let comm = CpuComm;
    let mut buf = vec![1.0, 2.0];
    comm.all_reduce(&mut buf, ReduceOp::Sum);
    comm.broadcast(&mut buf, 0);
    assert_eq!(comm.gather(&buf, 0), Some(vec![vec![1.0, 2.0]]));
    assert!(DummyCheckpoint.contains("w"));
    let _ = cal_diff(&[1.0, 2.0], &[1.0, 2.0]);
    assert_close(&[1.0, 2.0], &[1.0, 2.0], "id", 1e-6);
}

// ===========================================================================
// F5: layers::Sampler (6 tests)
// ===========================================================================

#[test]
fn t1_f5_greedy_sampling_and_tie_breaking_with_nans() {
    let sampler = Sampler::new(5);
    assert_eq!(sample_greedy(&[1.0, 3.0, 3.0, 2.0, 0.0]), 1);
    assert_eq!(
        sampler.sample_greedy(&[f32::NAN, 0.5, 2.5, 2.5, f32::NAN]),
        2
    );

    let sp = SamplingParams::builder().temperature(0.0).build().unwrap();
    let ki = kernel_inputs_from_params(&sp, 1, 0);
    let out = sampler.prefill_golden_gen(&[0.1, 4.0, 3.9, 1.0, -2.0], 1, &ki, 2, None);
    assert_eq!(out.token_ids, vec![1]);
    assert_eq!(out.topk_tokens.tokens.unwrap()[0], 1);
}

#[test]
fn t1_f5_temperature_top_k_top_p_filtering_and_force_topk() {
    let mut logits = vec![1.0, 5.0, 2.0, 0.5];
    apply_top_k(&mut logits, 1);
    assert!(logits[1].is_finite());
    assert!(logits[0] == f32::NEG_INFINITY && logits[2] == f32::NEG_INFINITY);

    let mut logits_p = vec![10.0, 0.0, -10.0, -20.0];
    apply_top_p(&mut logits_p, 0.5);
    assert!(logits_p[0].is_finite());
    assert!(logits_p[3] == f32::NEG_INFINITY);

    let sp = SamplingParams::builder()
        .temperature(0.6)
        .top_k(2)
        .top_p(0.95)
        .build()
        .unwrap();
    let sampler = Sampler::new(6).with_force_topk(3);
    let ki = kernel_inputs_from_params(&sp, 1, 0);
    let out = sampler.decode(&[0.1, 0.2, 4.0, 3.5, -1.0, -2.0], 1, &ki, 2, None);
    assert!(out.token_ids[0] == 2 || out.token_ids[0] == 3);
    assert!(out.token_logprobs[0].is_finite());
}

#[test]
fn t1_f5_seed_and_position_determinism_vs_variation() {
    let sp1 = SamplingParams::builder()
        .temperature(1.0)
        .seq_seed(Some(12345))
        .build()
        .unwrap();
    let sp2 = SamplingParams::builder()
        .temperature(1.0)
        .seq_seed(Some(99999))
        .build()
        .unwrap();

    let logits = vec![0.0f32; 32];
    let ki1_a = kernel_inputs_from_params(&sp1, 1, 0);
    let ki1_b = kernel_inputs_from_params(&sp1, 1, 0);
    let ki2 = kernel_inputs_from_params(&sp2, 1, 0);

    let o1_a = process_sampling(
        &logits,
        1,
        32,
        &ki1_a,
        0,
        &ProcessSamplingOptions::default(),
    );
    let o1_b = process_sampling(
        &logits,
        1,
        32,
        &ki1_b,
        0,
        &ProcessSamplingOptions::default(),
    );
    assert_eq!(o1_a.candidate_token_ids, o1_b.candidate_token_ids);

    // Varying seed, position, or tag across flat logits explores distinct tokens.
    let mut seen = HashSet::new();
    for pos in 0..8 {
        let ki = kernel_inputs_from_params(&sp1, 1, pos);
        let o = process_sampling(&logits, 1, 32, &ki, 0, &ProcessSamplingOptions::default());
        seen.insert(o.candidate_token_ids[0]);
    }
    let o2 = process_sampling(&logits, 1, 32, &ki2, 0, &ProcessSamplingOptions::default());
    seen.insert(o2.candidate_token_ids[0]);
    let mtp_opts = ProcessSamplingOptions {
        tag: "mtp",
        ..ProcessSamplingOptions::default()
    };
    let o_mtp = process_sampling(&logits, 1, 32, &ki1_a, 0, &mtp_opts);
    seen.insert(o_mtp.candidate_token_ids[0]);
    assert!(seen.len() > 1);
}

#[test]
fn t1_f5_decode_blacklist_eos_suppression_and_golden_override() {
    let sampler = Sampler::new(5).with_decode_token_blacklist(vec![1]);
    let mut logits = vec![0.5, 10.0, 2.0, 0.1, -1.0];
    sampler.apply_decode_token_blacklist(&mut logits);
    assert_eq!(logits[1], f32::NEG_INFINITY);
    apply_eos_suppression(&mut logits, 2);
    assert_eq!(logits[2], f32::NEG_INFINITY);

    let sp = SamplingParams::builder()
        .temperature(0.0)
        .ignore_eos(false)
        .build()
        .unwrap();
    let mut scalars = sp.sampling_scalars();
    scalars.eos_id = 2;
    assert!(is_eos_stop(2, &scalars));
    assert_eq!(stop_token_ids(&scalars), [2, -1]);

    let ki = kernel_inputs_from_params(&sp, 2, 0);
    let batch_logits = vec![0.0, 9.0, 1.0, 0.0, 0.0, 0.0, 1.0, 8.0, 0.0, 0.0];
    let info = sampler.prefill_golden_gen(&batch_logits, 2, &ki, 0, Some(&[4, GOLDEN_NONE]));
    assert_eq!(info.token_ids, vec![4, 2]);
}

#[test]
fn t1_f5_sum_smaller_probs_bounds_and_top_logprobs() {
    let sampler = Sampler::new(4).with_sum_smaller_probs(true);
    let sp = SamplingParams::builder()
        .temperature(1.0)
        .top_logprobs(3)
        .build()
        .unwrap();
    let ki = kernel_inputs_from_params(&sp, 1, 0);
    let logits = vec![1.0, 2.0, 3.0, 0.5];
    let info = sampler.prefill_golden_gen(&logits, 1, &ki, 3, None);

    let ssp = info.sum_smaller_probs.unwrap();
    let p_tok = info.token_logprobs[0].exp();
    assert!(ssp[0] >= p_tok - 1e-5 && ssp[0] <= 1.0 + 1e-5);
    assert_eq!(info.topk_tokens.tokens.unwrap().len(), 3);

    let sm = softmax(&logits);
    let lsm = log_softmax(&logits);
    let direct = sum_smaller_probs(&lsm, 1, 4, &[2]);
    assert!((direct[0] - (sm[0] + sm[1] + sm[2] + sm[3])).abs() < 1e-4);
}

#[test]
fn t1_f5_structured_output_bitmask_enforcement_multi_word() {
    let vocab_size = 70;
    let sampler = Sampler::new(vocab_size);
    let words = vocab_size.div_ceil(32);
    let mut bitmask = vec![0i32; words];
    // Allow only token 65 (word 2, bit 1) and token 33 (word 1, bit 1).
    bitmask[1] |= 1 << 1;
    bitmask[2] |= 1 << 1;

    let mut logits = vec![10.0f32; vocab_size];
    logits[33] = 1.0;
    logits[65] = 5.0;

    let sp = SamplingParams::builder().temperature(0.0).build().unwrap();
    let scalars = sp.sampling_scalars();
    let out = sample_token(&sampler, &logits, &scalars, 0, None, Some(&bitmask));
    assert_eq!(out.token_ids[0], 65);
}

// ===========================================================================
// F6: structure_output::{XGrammarCompiler, XGrammarMatcher, SOMatcherBuilder} (6 tests)
// ===========================================================================

#[test]
fn t1_f6_compiler_dispatches_json_regex_ebnf_and_cache_knobs() {
    let _env = EnvGuard::new(&[]);
    let inner = Arc::new(SubsetCompiler::new(vec![1, 2], 4));
    let mut compiler = XGrammarCompiler::new(inner.clone());
    assert!(!compiler.is_closed());

    let g_json = compiler.dispatch_and_compile("json", "{}").unwrap();
    assert_eq!(g_json.name(), "json:{}");
    assert_eq!(*inner.last_strict.lock().unwrap(), Some(true));

    let g_regex = compiler.dispatch_and_compile("regex", "[a-z]+").unwrap();
    assert_eq!(g_regex.name(), "regex:[a-z]+");

    let g_ebnf = compiler
        .dispatch_and_compile("ebnf", "root ::= 'a'")
        .unwrap();
    assert_eq!(g_ebnf.name(), "ebnf:root ::= 'a'");

    compiler.clear();
    assert_eq!(inner.cleared.load(std::sync::atomic::Ordering::Relaxed), 1);
    compiler.close();
    assert!(compiler.is_closed());
    assert!(inner.closed.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn t1_f6_matcher_kmp_trigger_and_bound_token_transition() {
    validate_trigger_bound(&[1, 2, 1, 3], Some(9)).unwrap();
    let inner = Box::new(SubsetMatcher {
        allowed_tokens: vec![5, 6],
        history: Vec::new(),
        max_steps: 4,
    });
    let mut m = XGrammarMatcher::new(
        None,
        Some(0),
        vec![FULL_MASK],
        vec![1, 2, 1, 3],
        Some(9),
        Some(inner),
    );
    assert!(!m.constrained());

    // Partial match [1, 2, 1] then mismatch [2] triggers KMP fallback to [1, 2]
    assert!(m.accept_token(1));
    assert!(m.accept_token(2));
    assert!(m.accept_token(1));
    assert!(m.accept_token(2)); // KMP keeps prefix [1, 2]
    assert!(!m.constrained());

    // Bound token resets non-matching progress and enforces exact trigger [1, 2, 1, 3]
    assert!(m.accept_token(9));
    let mut row = vec![0i32; 1];
    assert!(m.fill_vocab_mask(&mut row));
    assert_eq!(row[0], 1 << 1);
    assert!(m.accept_token(1));
    assert!(m.fill_vocab_mask(&mut row));
    assert_eq!(row[0], 1 << 2);
    assert!(m.accept_token(2));
    assert!(m.fill_vocab_mask(&mut row));
    assert_eq!(row[0], 1 << 1);
    assert!(m.accept_token(1));
    assert!(m.fill_vocab_mask(&mut row));
    assert_eq!(row[0], 1 << 3);
    assert!(m.accept_token(3));
    assert!(m.constrained());
}

#[test]
fn t1_f6_matcher_eos_handling_and_fill_vocab_mask() {
    let inner_c = Arc::new(SubsetCompiler::new(vec![4, 5], 4));
    let xg = XGrammarCompiler::new(inner_c);
    let compiled = xg.dispatch_and_compile("json", "{}").unwrap();
    let inner_m = Box::new(SubsetMatcher {
        allowed_tokens: vec![4, 5, 2],
        history: Vec::new(),
        max_steps: 4,
    });
    let mut m = XGrammarMatcher::from_compiled(compiled, 32, 2, vec![], None, inner_m);
    assert!(m.constrained());
    assert!(!m.finished());

    let mut row = vec![0i32; 1];
    assert!(m.fill_vocab_mask(&mut row));
    assert_eq!(row[0], (1 << 4) | (1 << 5) | (1 << 2));

    assert!(m.accept_token(2)); // EOS
    assert!(m.finished());
    assert!(m.fill_vocab_mask(&mut row));
    assert_eq!(row[0], FULL_MASK, "from_compiled uses FULL_MASK after EOS");
}

#[test]
fn t1_f6_matcher_rollback_restores_trigger_and_eos_state() {
    let inner_m = Box::new(SubsetMatcher {
        allowed_tokens: vec![4, 2],
        history: Vec::new(),
        max_steps: 8,
    });
    let mut m = XGrammarMatcher::new(
        None,
        Some(2),
        vec![1 << 2],
        vec![10, 11],
        None,
        Some(inner_m),
    );
    assert!(m.accept_token(10));
    assert!(m.accept_token(11));
    assert!(m.constrained());
    assert!(m.accept_token(4));
    assert!(m.accept_token(2));
    assert!(m.finished());

    m.rollback(2);
    assert!(!m.finished());
    assert!(m.constrained());

    m.rollback(2);
    assert!(!m.constrained());
    m.release();
}

#[test]
fn t1_f6_so_matcher_builder_build_and_submit_pump() {
    let mut wrapper = make_subset_so_builder(64, 1, vec![3, 4, 1], 8);
    assert_eq!(wrapper.builder.vocab_size(), 64);
    assert_eq!(wrapper.builder.eos_id(), 1);

    let so_args = json!({
        "schema_type": "json",
        "schema": "{\"type\":\"object\"}"
    });
    let mut m = wrapper.builder.build(&so_args, &[3]).unwrap();
    assert!(!m.is_aborted());
    assert!(m.accept_token(4));

    let ready = Arc::new(Mutex::new(false));
    let ready_flag = ready.clone();
    wrapper
        .builder
        .submit(
            TestSoSeq { matcher: None },
            &so_args,
            move |seq| {
                assert!(seq.matcher.is_some());
                *ready_flag.lock().unwrap() = true;
            },
            &[],
        )
        .unwrap();
    assert!(wrapper.builder.has_pending());
    assert_eq!(wrapper.builder.get_num_pending(), 1);
    wrapper.builder.pump();
    assert!(!wrapper.builder.has_pending());
    assert!(*ready.lock().unwrap());
    wrapper.builder.shutdown();
}

#[test]
fn t1_f6_xgrammar_utils_apply_vocab_mask_by_step_with_ftp() {
    let (bs, words) = bitmask_shape(2, 64);
    assert_eq!((bs, words), (2, 2));
    let mut mask = allocate_vocab_mask(2, 64, false, false);
    // Row 0 allows token 35 (word 1, bit 3); row 1 allows token 1 (word 0, bit 1)
    mask[1] = 1 << 3;
    mask[words] = 1 << 1;

    let mut logits = vec![2.5f32; 2 * 64];
    let indices = [0i32, 1i32];
    // ftp: [1, 1, 2] -> req 0 has [1..1) (skipped), req 1 has [1..2) (masks row 1 only!)
    let ftp = [1i32, 1i32, 2i32];
    XGrammarUtils::apply_vocab_mask_by_step_inplace(
        &mut logits,
        64,
        &mask,
        words,
        &indices,
        Some(&ftp),
        0,
    );
    // Row 0 untouched because req 0 is empty [1..1) and req 1 starts at 1.
    assert_eq!(logits[0], 2.5);
    // Row 1 masked according to mask[1] (token 1 allowed, token 0 masked to -inf).
    assert_eq!(logits[64 + 1], 2.5);
    assert_eq!(logits[64], f32::NEG_INFINITY);
}

// ===========================================================================
// F7: hugging_face::{TiktokenTokenizer, TensorReader, ModelConfig} (6 tests)
// ===========================================================================

#[test]
fn t1_f7_hf_tokenizer_native_bpe_encode_decode_roundtrip() {
    let tmp = TempDirGuard::new("t1_f7_tok");
    write_native_tokenizer_dir(
        &tmp.path,
        &[
            ("<s>", 0),
            ("</s>", 1),
            ("<pad>", 2),
            ("a", 3),
            ("b", 4),
            ("c", 5),
            ("ab", 6),
            ("abc", 7),
        ],
        &[],
        "<s>",
        "</s>",
        "<pad>",
    );

    let tok = get_hf_tokenizer(&tmp.path, &TokenizerOptions::default()).expect("get_hf_tokenizer");
    assert_eq!(tok.bos_token_id(), Some(0));
    assert_eq!(tok.eos_token_id(), Some(1));
    assert_eq!(tok.pad_token_id(), Some(2));
    // 3 specials + 8-3 explicit + remaining single bytes up to 256 base bytes
    assert!(tok.len() >= 258);

    let ids = tok.encode("abc", true);
    assert_eq!(ids, vec![0, 7]);
    assert_eq!(tok.decode(&[7]), "abc");
    assert_eq!(
        tok.convert_tokens_to_ids(&["ab", "missing"]),
        vec![Some(6), None]
    );
}

#[test]
fn t1_f7_qwen4_chat_template_and_tiktoken_bytes_for_xgrammar() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let info = parse_tokenizer_files(&fixture).expect("parse tiny_qwen4 tokenizer");
    assert_eq!(QWEN4_VOCAB_SIZE, 248_320);
    assert_eq!(QWEN4_ENDOFTEXT_ID, 248_044);
    assert_eq!(QWEN4_IM_START_ID, 248_045);
    assert_eq!(QWEN4_IM_END_ID, 248_046);

    let raw_bytes = info.tiktoken_bytes();
    assert_eq!(raw_bytes.len(), info.len());
    let compiler = XGrammarCompiler::new(Arc::new(SubsetCompiler::new(vec![3, 4], 4)));
    let factory = Arc::new(e2e_common::SubsetMatcherFactory {
        allowed_tokens: vec![3, 4],
        max_steps: 4,
    });
    let builder = SOMatcherBuilder::from_tiktoken(&info, None, |_| Ok(compiler), factory)
        .expect("SOMatcherBuilder::from_tiktoken");
    assert_eq!(builder.tiktoken_bytes(), Some(raw_bytes.as_slice()));

    let prompt = apply_qwen4_chat_template(
        &[("user".to_string(), "hi".to_string())],
        true,
    );
    assert!(prompt.contains("<|im_start|>user\nhi<|im_end|>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn t1_f7_qwen4_ple_ngram_hashing_and_eos_boundary() {
    let mult = [1_000_003i64, 9176, 31];
    let eos = 265i64;
    let hist = [eos, 7i64, 3i64];
    let two = ngram_index(&hist, 0, 2, &mult, &[64], &[0], eos);
    let expected2 = (3i64.wrapping_mul(mult[0]) ^ 7i64.wrapping_mul(mult[1])).rem_euclid(64);
    assert_eq!(two, vec![expected2]);

    // Negative XOR values remain in [offset, offset + vocab) via Euclidean mod.
    let neg = ngram_index(&[1, 2, 3, 4, 5], 1, 4, &[1, -1, 0], &[1000], &[10], eos);
    assert!(neg[0] >= 10 && neg[0] < 1010);

    assert!((signed_sqrt_gate(-4.0) + 2.0).abs() < 1e-6);
    assert!((signed_sqrt_gate(9.0) - 3.0).abs() < 1e-6);
}

#[test]
fn t1_f7_safetensors_shard_header_and_tensor_reader_concat() {
    let tmp = TempDirGuard::new("t1_f7_st");
    let shard_name = "model-00001-of-00001.safetensors";
    let shard_path = tmp.path.join(shard_name);

    let f32_bytes = f32s_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let bf16_bytes = f32_to_bf16_le_bytes(&[1.5, -2.5]);
    let p0 = f32s_to_le_bytes(&[10.0, 20.0]);
    let p1 = f32s_to_le_bytes(&[30.0, 40.0]);
    let scale_bytes = vec![127u8, 128u8]; // 2^0 = 1.0, 2^1 = 2.0

    write_safetensors(
        &shard_path,
        &[
            ("w_f32", "F32", &[2, 2], &f32_bytes),
            ("w_bf16", "BF16", &[2], &bf16_bytes),
            ("part.0", "F32", &[1, 2], &p0),
            ("part.1", "F32", &[1, 2], &p1),
            ("scale", "F8_E8M0", &[2], &scale_bytes),
        ],
    );

    assert_eq!(dtype_itemsize("F32"), Some(4));
    assert_eq!(dtype_itemsize("BF16"), Some(2));
    assert_eq!(ue8m0_bytes_to_f32(&scale_bytes), vec![1.0, 2.0]);

    {
        let hdr = ShardHeader::read(&shard_path).unwrap();
        assert_eq!(hdr.entry("w_f32").unwrap().shape, vec![2, 2]);
    }

    let mut index = HashMap::new();
    for k in ["w_f32", "w_bf16", "part.0", "part.1", "scale"] {
        index.insert(k.to_string(), shard_name.to_string());
    }
    let mut reader = TensorReader::new(&tmp.path, &index);
    let t_f32 = reader.read("w_f32").unwrap();
    assert_eq!(le_bytes_to_f32s(&t_f32.data), vec![1.0, 2.0, 3.0, 4.0]);
    let t_bf16 = reader.read("w_bf16").unwrap();
    assert_eq!(bf16_le_bytes_to_f32s(&t_bf16.data), vec![1.5, -2.5]);
    let t_cat = reader
        .read_concat(&["part.0".to_string(), "part.1".to_string()])
        .unwrap();
    assert_eq!(t_cat.shape, vec![2, 2]);
    assert_eq!(le_bytes_to_f32s(&t_cat.data), vec![10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn t1_f7_hf_coverage_shape_validation_and_load_covered_params() {
    let tmp = TempDirGuard::new("t1_f7_cov");
    let shard_name = "model.safetensors";
    let w_bytes = f32s_to_le_bytes(&[0.5, 1.5, -0.5, 2.5]);
    write_safetensors(
        &tmp.path.join(shard_name),
        &[("embed_tokens.weight", "F32", &[2, 2], &w_bytes)],
    );
    let index_json = json!({
        "weight_map": {
            "embed_tokens.weight": shard_name
        }
    });
    std::fs::write(
        tmp.path.join(INDEX_FILE),
        serde_json::to_vec_pretty(&index_json).unwrap(),
    )
    .unwrap();

    let gpt_cfg = AttrDict::from_value(json!({
        "num_hidden_layers": 0,
        "hc_enabled": false,
        "moe": {"n_routed_experts": 0, "n_shared_experts": 0}
    }));
    let cov = prepare_hf_coverage(&gpt_cfg, &tmp.path).unwrap();
    let mut pnames = HashSet::new();
    pnames.insert("module.module.0.emb.tok_emb.weight".to_string());
    let cov = cover_tied_parameters(&cov, &pnames, 0);

    let mut params = HashMap::new();
    params.insert(
        "module.module.0.emb.tok_emb.weight".to_string(),
        ParamMeta::new("module.module.0.emb.tok_emb.weight", vec![2, 2], "F32"),
    );
    validate_hf_shapes(&params, &cov, &tmp.path).expect("validate_hf_shapes");
    let (loaded, stats) = load_covered_params(&params, &cov, &HashMap::new(), &tmp.path).unwrap();
    assert_eq!(stats.params, 1);
    assert_eq!(
        le_bytes_to_f32s(&loaded["module.module.0.emb.tok_emb.weight"].data),
        vec![0.5, 1.5, -0.5, 2.5]
    );
}

#[test]
fn t1_f7_load_model_config_qwen4() {
    let tmp = TempDirGuard::new("t1_f7_cfg");
    write_hf_qwen4_dir(&tmp.path, 128, 32, 4);

    let cfg = load_model_config(&tmp.path).expect("load_model_config");
    assert_eq!(cfg.get_str("architecture"), Some("Qwen4MoeForCausalLM"));
    let gpt = cfg.get_object("gpt").unwrap();
    assert_eq!(gpt["num_hidden_layers"], 4);
    assert_eq!(gpt["hc_count"], 4);
    assert!(gpt.contains_key("attn_module_list"));
    let text_cfg = AttrDict::from_value(cfg.get("text_config").unwrap().clone());
    let parsed = qwen4_text_config_from_runtime(&text_cfg).unwrap();
    assert_eq!(parsed.num_full_attention_layers(), 1);
    assert_eq!(parsed.num_linear_attention_layers(), 3);
}

// ===========================================================================
// F8: Qwen4 Norms, Leading MRoPE, MoE Routing & Session Parity (4 tests)
// ===========================================================================

#[test]
fn t1_f8_qwen4_rmsnorm_variants_zero_centered_and_gated() {
    let x = vec![1.0f32, 2.0, 3.0, 4.0];
    let w = vec![0.0f32; 4];
    let out = qwen4_rmsnorm(&x, &w, 1e-6, Some(2));
    assert_eq!(out.len(), 4);
    assert!(out.iter().all(|v| v.is_finite()));

    let gated = qwen4_rmsnorm_gated(&[2.0, 2.0], &[0.0, 0.0], &[1.0, 1.0], 1e-6);
    for v in gated {
        assert!((v - 0.5).abs() < 1e-5, "gated={v}");
    }
}

#[test]
fn t1_f8_qwen4_leading_mrope_leaves_tail_dims_untouched() {
    let mut x: Vec<f32> = (0..2 * 16).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let before = x.clone();
    let (cos, sin) = mrope_leading_cos_sin(5, 8, 1e7);
    apply_leading_rope(&mut x, 2, 16, &cos, &sin);
    for h in 0..2 {
        for d in 8..16 {
            assert_eq!(x[h * 16 + d], before[h * 16 + d]);
        }
    }
}

#[test]
fn t1_f8_qwen4_moe_routing_and_swiglu_shared_gate() {
    let (idx, w) = softmax_topk(&[0.5, 3.0, 2.0, 0.1], 2);
    assert_eq!(idx, vec![1, 2]);
    assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    let act = swiglu_gate_up(&[0.0, 0.0], &[0.0, 1.0], &[5.0, 5.0]);
    assert_eq!(act[0], 0.0);
    assert!(act[1] > 3.5);
    assert!((shared_gate_scale(&[0.0, 0.0], &[1.0, 1.0]) - 0.5).abs() < 1e-6);
}

#[test]
fn t1_f8_qwen4_prefill_matches_incremental_decode_state() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let model = Qwen4ForCausalLM::load(&fixture).expect("load tiny_qwen4");
    let prompt = [1i64, 2, 3, 4];

    let mut prefill_sess = Qwen4Session::new(&model);
    let prefill_logits = prefill_sess.prefill(&model, &prompt).unwrap();

    let mut dec_sess = Qwen4Session::new(&model);
    let mut dec_logits = Vec::new();
    for &id in &prompt {
        dec_logits.extend(dec_sess.decode(&model, id).unwrap().logits);
    }
    assert_eq!(prefill_logits.len(), dec_logits.len());
    for (a, b) in prefill_logits.iter().zip(dec_logits.iter()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    assert_eq!(prefill_sess.state, dec_sess.state);
}

// ===========================================================================
// F9: distributed::ShmRingBuffer & shared_memory::SharedMemory (6 tests)
// ===========================================================================

#[test]
fn t1_f9_shared_memory_create_attach_mutate_close_unlink() {
    let mut guard = ShmGuard::new();
    let name = guard.register(unique_id("shm_t1"));
    let mut s1 = SharedMemory::create(&name, 64).unwrap();
    let s2 = SharedMemory::attach(&name).unwrap();

    {
        let mut b1 = s1.buf().unwrap();
        b1[0..4].copy_from_slice(&[10, 20, 30, 40]);
    }
    {
        let b2 = s2.buf().unwrap();
        assert_eq!(&b2[0..4], &[10, 20, 30, 40]);
    }

    s1.close();
    assert!(s1.buf().is_none());
    assert_eq!(&s2.buf().unwrap()[0..4], &[10, 20, 30, 40]);
    s2.unlink();
}

#[test]
fn t1_f9_shared_memory_pool_alloc_free_and_coalesce() {
    let mut pool = SharedMemoryPool::new(4096, 32, 64).unwrap();
    let h1 = pool.alloc(100).unwrap();
    let h2 = pool.alloc(200).unwrap();
    let h3 = pool.alloc(300).unwrap();
    assert_eq!(h1.nbytes, pool.align_up(100));

    pool.get_buffer_slice_mut(h2).unwrap()[0..4].copy_from_slice(b"TEST");
    assert_eq!(&pool.get_buffer_slice(h2).unwrap()[0..4], b"TEST");

    pool.free(h2).unwrap();
    pool.free(h1).unwrap();
    pool.free(h3).unwrap();
    let free = pool.dump_free_list();
    assert_eq!(free.len(), 1);
    assert_eq!(free[0].2, 4096);
    pool.close();
}

#[test]
fn t1_f9_shm_ring_buffer_handle_roundtrip_and_raw_io() {
    let mut guard = ShmGuard::new();
    let writer = ShmRingBuffer::new(2, 128, 4, None).unwrap();
    let handle = writer.handle();
    guard.register(handle.name.clone());
    let reader = ShmRingBuffer::from_handle(&handle).unwrap();

    writer.write_data(1, b"hello_ring").unwrap();
    let got = reader.read_data(1, 10).unwrap();
    assert_eq!(&got, b"hello_ring");
    let meta = reader.read_metadata(1).unwrap();
    assert_eq!(meta.len(), writer.metadata_size);
    writer.shared_memory.as_ref().unwrap().unlink();
}

#[test]
fn t1_f9_message_queue_single_and_multi_reader_wraparound() {
    let mut writer = MessageQueue::new(2, 2, Some(vec![0, 1]), 128, 4, None).unwrap();
    let handle = writer.export_handle();
    let mut r0 = MessageQueue::create_from_handle(handle.clone(), 0).unwrap();
    let mut r1 = MessageQueue::create_from_handle(handle, 1).unwrap();
    writer.wait_until_ready();

    // Write > max_chunks (4) messages to exercise ring wraparound
    for i in 0..7u32 {
        let payload = json!({"seq": i, "msg": "ok"});
        writer.enqueue(&payload, Some(1.0)).unwrap();
        let v0: serde_json::Value = r0.dequeue(Some(1.0)).unwrap().unwrap();
        let v1: serde_json::Value = r1.dequeue(Some(1.0)).unwrap().unwrap();
        assert_eq!(v0["seq"], i);
        assert_eq!(v1["seq"], i);
    }
    writer.shutdown();
}

#[test]
fn t1_f9_tcp_transport_loopback_send_recv_frame() {
    let listener = tcp_transport::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let th = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let f1 = tcp_transport::recv_frame(&mut stream).unwrap();
        let f2 = tcp_transport::recv_frame(&mut stream).unwrap();
        (f1, f2)
    });

    let mut client = std::net::TcpStream::connect(addr).unwrap();
    tcp_transport::send_frame(&mut client, b"").unwrap();
    let big = vec![0xABu8; 4096];
    tcp_transport::send_frame(&mut client, &big).unwrap();
    drop(client);

    let (f1, f2) = th.join().unwrap();
    assert!(f1.is_empty());
    assert_eq!(f2, big);
}

#[test]
fn t1_f9_message_queue_concurrent_writer_and_reader_threads() {
    let mut writer = MessageQueue::new(2, 2, Some(vec![0, 1]), 256, 8, None).unwrap();
    let handle = writer.export_handle();
    let h0 = handle.clone();
    let h1 = handle;

    let t0 = std::thread::spawn(move || {
        let mut r = MessageQueue::create_from_handle(h0, 0).unwrap();
        let mut out = Vec::new();
        for _ in 0..20 {
            let v: u64 = r.dequeue(Some(2.0)).unwrap().unwrap();
            out.push(v);
        }
        out
    });
    let t1 = std::thread::spawn(move || {
        let mut r = MessageQueue::create_from_handle(h1, 1).unwrap();
        let mut out = Vec::new();
        for _ in 0..20 {
            let v: u64 = r.dequeue(Some(2.0)).unwrap().unwrap();
            out.push(v);
        }
        out
    });

    for i in 0..20u64 {
        writer.enqueue(&i, Some(2.0)).unwrap();
    }
    let expected: Vec<u64> = (0..20).collect();
    assert_eq!(t0.join().unwrap(), expected);
    assert_eq!(t1.join().unwrap(), expected);
    writer.shutdown();
}

// ===========================================================================
// F10: environ, attrdict, sampling_params, utils, config (6 tests)
// ===========================================================================

#[test]
fn t1_f10_environ_parsing_and_default_knobs() {
    let _env = EnvGuard::new(&[]);
    assert_eq!(parse_bool(Some("TRUE"), false), Ok(true));
    assert_eq!(parse_bool(Some("0"), true), Ok(false));
    assert_eq!(parse_bool(None, true), Ok(true));
    assert_eq!(parse_int(Some(" 42 "), 0), Ok(42));
    assert_eq!(parse_int(None, -7), Ok(-7));
    assert!((parse_float(Some(" 1.25 "), 0.0).unwrap() - 1.25).abs() < 1e-12);
    assert_eq!(parse_str(None, "fallback"), "fallback");

    // Read default Envs knobs (safe whether cached via EnvsSnapshot or uncached)
    assert!(!Envs::dragha_engine_accelerator().is_empty());
    assert!(Envs::dragha_engine_nccl_num_sms() > 0);
    assert!(Envs::dragha_engine_max_backtracking_tokens() >= 0);
    assert_eq!(
        Envs::dragha_engine_yoco_prefill_truncation_mode(),
        YocoPrefillTruncationMode::Off
    );
    rearm_all();
}

#[test]
fn t1_f10_attrdict_recursive_merge_union_setdefault() {
    let left = AttrDict::from_value(json!({"a": {"x": 1, "y": 2}, "b": 3}));
    let right = AttrDict::from_value(json!({"a": {"y": 9, "z": 7}, "c": 5}));
    let merged = left.merged(right.as_map());
    assert_eq!(merged.get_object("a").unwrap()["x"], 1);
    assert_eq!(merged.get_object("a").unwrap()["y"], 9);
    assert_eq!(merged.get_object("a").unwrap()["z"], 7);
    assert_eq!(merged.get_i64("c"), Some(5));

    let mut d = left.clone();
    d.setdefault("b", json!(99));
    assert_eq!(d.get_i64("b"), Some(3));
    d.setdefault("d", json!(99));
    assert_eq!(d.get_i64("d"), Some(99));
    assert!(d.remove("d"));

    let shallow = merge(left.as_map(), right.as_map());
    assert_eq!(shallow["a"]["y"], 9);
    assert!(AttrDict::from_value(serde_json::from_str(&d.to_json_pretty()).unwrap()).len() >= 2);
}

#[test]
fn t1_f10_sampling_params_builder_greedy_conversion_and_scalars() {
    let sp = SamplingParams::builder()
        .temperature(1e-7)
        .top_p(0.5)
        .top_k(10)
        .max_tokens(0)
        .seq_seed(Some(77))
        .build()
        .unwrap();
    assert_eq!(sp.max_tokens, 1);
    assert!((sp.temperature - SAMPLING_EPS).abs() < 1e-12);
    assert_eq!(sp.top_p, 1.0);
    assert_eq!(sp.top_k, -1);

    let scalars = sp.sampling_scalars();
    assert_eq!(scalars.seq_seed, 77);
    assert_ne!(make_seed(None, 123), 0);
    assert_eq!(make_seed(Some(42), 123), 42);
    assert!(SoArgs::from_value(&json!({"schema": "{}"})).is_some());
}

#[test]
fn t1_f10_utils_mmap_view_counter_ipv6_port_safe_divide() {
    let tmp = TempDirGuard::new("t1_f10_mmap");
    let file_path = tmp.path.join("sample.bin");
    {
        let mut f = std::fs::File::create(&file_path).unwrap();
        f.write_all(b"dragha_engine-mmap-payload").unwrap();
    }
    {
        let view = MmapView::open(&file_path).expect("MmapView::open");
        assert!(!view.is_empty());
        assert_eq!(view.len(), b"dragha_engine-mmap-payload".len());
        assert_eq!(view.as_ref(), b"dragha_engine-mmap-payload");
        // view drops here before TempDirGuard drops on Windows
    }

    let mut c = Counter::new(5);
    assert_eq!(c.next(), Some(5));
    assert_eq!(c.next(), Some(6));
    assert!(is_valid_ipv6_address("::1"));
    assert!(is_valid_ipv6_address("fe80::1%eth0"));
    assert!(dragha_engine::utils::get_open_port().unwrap() > 0);
    assert!((safe_divide(6.0, 2.0) - 3.0).abs() < 1e-12);
}

#[test]
fn t1_f10_model_config_getstate_setstate_roundtrip() {
    let _env = EnvGuard::new(&[("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0"))]);
    let tmp = TempDirGuard::new("t1_f10_mc");
    write_hf_qwen4_dir(&tmp.path, 128, 32, 4);
    let path_str = tmp.path.to_str().unwrap();

    let mc = ModelConfig::new(
        path_str,
        path_str,
        false,
        "auto",
        7,
        4,
        None,
        None,
        Some(256),
        Some(256),
        1024,
        "srv",
        EngineType::Normal,
    )
    .expect("ModelConfig::new");
    assert_eq!(mc.get_vocab_size(), Some(128));
    let state = mc.getstate();
    let restored = ModelConfig::setstate(&state).expect("ModelConfig::setstate");
    assert_eq!(restored.get_vocab_size(), Some(128));
    assert_eq!(restored.architecture, mc.architecture);
    assert_eq!(restored.runtime_max_model_len, mc.runtime_max_model_len);
}

#[test]
fn t1_f10_new_scheduler_config_and_engine_args_configs() {
    let _env = EnvGuard::new(&[]);
    let args = make_engine_args("model-a", 256, 8);
    let mut meta = ArgModelMetadata::with_defaults();
    meta.resolved_tokens_per_block = 128;
    let cfgs = args.create_engine_configs(&meta).unwrap();
    assert_eq!(cfgs.cache.block_size, 128);
    assert_eq!(cfgs.scheduler.max_num_seqs, 8);

    let sc = new_scheduler_config(Some(256), 4, 256, true, false, 1, 1).unwrap();
    assert_eq!(sc.max_model_len, 256);
    assert_eq!(sc.max_num_seqs, 4);

    let cc = CacheConfig::new(128, 0.85, 0).unwrap();
    assert_eq!(cc.block_size, 128);
    let pc = ParallelConfig::new(1, 1, 1, 0, 0, 0, EngineType::Normal).unwrap();
    assert_eq!(pc.context_parallel_size, 1);

    let mut idx_data = BTreeMap::new();
    idx_data.insert(
        "t".to_string(),
        json!({"shape": [2], "offset": 0, "length": 2}),
    );
    let idx_p = TempDirGuard::new("t1_f10_ckpt");
    std::fs::write(
        idx_p.path.join("idx.json"),
        serde_json::to_vec(&idx_data).unwrap(),
    )
    .unwrap();
    std::fs::write(idx_p.path.join("shard.bin"), f32s_to_le_bytes(&[3.0, 4.0])).unwrap();
    let ckpt =
        IndexedCheckpoint::from_files(&idx_p.path.join("idx.json"), &idx_p.path.join("shard.bin"))
            .unwrap();
    assert_eq!(ckpt.load("t").unwrap().data, vec![3.0, 4.0]);
}
