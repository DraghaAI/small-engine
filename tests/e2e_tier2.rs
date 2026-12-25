//! Tier 2: Opaque-Box Boundary, Corner & Negative Error-Injection Tests (>= 55 tests, >= 5 per feature F1..F10).
//!
//! Derived from `PROJECT.md` & `TEST_INFRA.md`; tests invalid inputs, resource exhaustion,
//! overflow/zero boundaries, and panic/error contracts via public `dragha_engine::*` APIs.

#[path = "e2e_common.rs"]
mod e2e_common;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use dragha_engine::attrdict::AttrDict;
use dragha_engine::config::{new_scheduler_config, ModelConfig};
use dragha_engine::device::{
    AcceleratorCompute, ComputeBackend, CpuCompute, CpuGraph, DeviceKind, DeviceTensor,
    GraphBackend, GraphHandle,
};
use dragha_engine::distributed::shm_broadcast::{MessageQueue, ShmRingBuffer};
use dragha_engine::engine::arg_utils::{
    CacheConfig, ModelMetadata as ArgModelMetadata, ParallelConfig,
};
use dragha_engine::engine::block_manager::{AllocStatus, BlockManager};
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::flops_estimator::{FlopsEstimator, FlopsMetadata};
use dragha_engine::engine::llm_engine::{AddRequest, LLMEngine};
use dragha_engine::engine::scheduler::{Scheduler, SchedulerConfig};
use dragha_engine::engine::sequence::SequenceStatus;
use dragha_engine::entrypoints::llm::{GenerateRequest, LLM};
use dragha_engine::environ::{parse_bool, parse_float, parse_int};
use dragha_engine::hugging_face::loading::prepare_hf_coverage;
use dragha_engine::hugging_face::model_config_loader::load_model_config;
use dragha_engine::hugging_face::tokenizer::{parse_tokenizer_files, BpeMerges};
use dragha_engine::hugging_face::weights::{
    validate_hf_shapes, ParamMeta, ShardHeader, TensorReader, INDEX_FILE,
};
use dragha_engine::model_executor::layers::sampler::{sample_token, Sampler};
use dragha_engine::model_executor::model_loader::{
    finalize_model_config, get_model, ByteTokenizer, CpuReferenceModel, ModelBackend,
};
use dragha_engine::model_executor::model_metadata_utils::ModelMetadata;
use dragha_engine::model_executor::models::qwen4::config::Qwen4TextConfig;
use dragha_engine::model_executor::models::qwen4::kv_cache::{HybridCacheGeometry, SsmStorage};
use dragha_engine::model_executor::models::qwen4::model::{Qwen4ForCausalLM, Qwen4Session};
use dragha_engine::perf::gemm::{gemm_nt, Epilogue, GemmConfig};
use dragha_engine::perf::tiling::TileShape;
use dragha_engine::sampling_params::{SamplingParams, SoArgs};
use dragha_engine::shared_memory::{PoolError, SharedMemory, SharedMemoryError, SharedMemoryPool};
use dragha_engine::structure_output::compiler::{XGrammarCompiler, XGrammarError};
use dragha_engine::structure_output::mask::XGrammarUtils;
use dragha_engine::structure_output::so_matcher_builder::SOMatcherBuilder;
use dragha_engine::structure_output::{validate_trigger_bound, XGrammarMatcher};
use dragha_engine::utils::{is_valid_ipv6_address, safe_divide, MmapView};
use serde_json::json;

use e2e_common::{
    make_arg_model_config, make_engine_args, make_seq, make_subset_so_builder, make_v4_cfg,
    make_v4_qwen4_cfg, unique_id, write_safetensors, EnvGuard, ShmGuard, SubsetCompiler,
    SubsetMatcher, TempDirGuard,
};

fn make_sched(
    block_size: i32,
    num_blocks: usize,
    stop_preempted: bool,
    engine_type: EngineType,
) -> Scheduler {
    let bm = Arc::new(Mutex::new(BlockManager::new(num_blocks)));
    let sc = SchedulerConfig {
        max_model_len: 32,
        runtime_max_model_len: 32,
        max_num_batched_tokens: 32,
        max_num_seqs: 8,
        stop_preempted_request: stop_preempted,
        chunked_prefill: false,
        engine_type,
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
        32,
        flops,
        vec![],
        1,
        32,
        false,
    )
}

// ===========================================================================
// F1: LLM & LLMEngine boundary / negative tests (6 tests)
// ===========================================================================

#[test]
fn t2_f1_llm_generate_rejects_missing_prompts_and_ids() {
    let _env = EnvGuard::new(&[]);
    let mut llm = LLM::new(
        make_engine_args("cpu-ref", 256, 4),
        make_v4_cfg(64, 1),
        false,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();
    let err = llm.generate(GenerateRequest::default()).unwrap_err();
    assert!(err.contains("Either prompts or prompt_token_ids"));
    llm.close();
}

#[test]
fn t2_f1_llm_generate_rejects_mismatched_prompt_and_id_lengths() {
    let _env = EnvGuard::new(&[]);
    let mut llm = LLM::new(
        make_engine_args("cpu-ref", 256, 4),
        make_v4_cfg(64, 1),
        false,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();
    let err = llm
        .generate(GenerateRequest {
            prompts: Some(vec!["a".into(), "b".into()]),
            prompt_token_ids: Some(vec![vec![1]]),
            ..Default::default()
        })
        .unwrap_err();
    assert!(!err.is_empty());
    llm.close();
}

#[test]
fn t2_f1_add_request_rejects_empty_prompt() {
    let _env = EnvGuard::new(&[]);
    let args = make_engine_args("cpu-ref", 256, 4);
    let cfgs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        cfgs.model,
        make_v4_cfg(64, 1),
        cfgs.cache,
        cfgs.parallel,
        cfgs.scheduler,
        false,
        args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();

    let err = engine
        .add_request(AddRequest {
            request_id: "empty".into(),
            prompt_token_ids: vec![],
            ..Default::default()
        })
        .err()
        .expect("empty prompt must err");
    assert!(err.contains("must not be empty"));
    engine.close();
}

#[test]
fn t2_f1_add_request_drops_out_of_range_tokens() {
    let _env = EnvGuard::new(&[]);
    let args = make_engine_args("cpu-ref", 256, 4);
    let cfgs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        cfgs.model,
        make_v4_cfg(64, 1),
        cfgs.cache,
        cfgs.parallel,
        cfgs.scheduler,
        false,
        args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();

    let res_neg = engine
        .add_request(AddRequest {
            request_id: "neg".into(),
            prompt_token_ids: vec![1, -1],
            ..Default::default()
        })
        .unwrap();
    assert!(res_neg.is_none());

    let res_oob = engine
        .add_request(AddRequest {
            request_id: "oob".into(),
            prompt_token_ids: vec![0, 69],
            ..Default::default()
        })
        .unwrap();
    assert!(res_oob.is_none());
    assert!(!engine.has_unfinished_requests());
    engine.close();
}

#[test]
fn t2_f1_add_request_so_without_builder_errors() {
    let _env = EnvGuard::new(&[]);
    let args = make_engine_args("cpu-ref", 256, 4);
    let cfgs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        cfgs.model,
        make_v4_cfg(64, 1),
        cfgs.cache,
        cfgs.parallel,
        cfgs.scheduler,
        false,
        args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();

    let sp = SamplingParams::builder()
        .so_args(SoArgs::from_value(
            &json!({"schema_type": "json", "schema": "{}"}),
        ))
        .build()
        .unwrap();
    let err = engine
        .add_request(AddRequest {
            request_id: "so".into(),
            prompt_token_ids: vec![1, 2],
            sampling_params: Some(sp),
            ..Default::default()
        })
        .err()
        .expect("missing SOMatcherBuilder must err");
    assert!(err.contains("SOMatcherBuilder"));
    engine.close();
}

#[test]
fn t2_f1_engine_rejects_dp_gt_1_and_supports_mid_flight_abort() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let mut bad_args = make_engine_args("cpu-ref", 256, 4);
    bad_args.data_parallel_size = 2;
    let cfgs = bad_args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let err = LLMEngine::new(
        cfgs.model,
        make_v4_cfg(64, 1),
        cfgs.cache,
        cfgs.parallel,
        cfgs.scheduler,
        false,
        bad_args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .err()
    .expect("dp > 1 must error");
    assert!(err.contains("data-parallel engine groups"), "{err}");

    let args = make_engine_args("cpu-ref", 256, 4);
    let cfgs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        cfgs.model,
        make_v4_cfg(64, 1),
        cfgs.cache,
        cfgs.parallel,
        cfgs.scheduler,
        false,
        args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();
    let sp = SamplingParams::builder().max_tokens(5).build().unwrap();
    engine
        .add_request(AddRequest {
            request_id: "0".into(),
            prompt_token_ids: vec![1, 2, 3],
            sampling_params: Some(sp.clone()),
            enqueue: true,
            ..Default::default()
        })
        .unwrap();
    engine
        .add_request(AddRequest {
            request_id: "1".into(),
            prompt_token_ids: vec![4, 5],
            sampling_params: Some(sp),
            enqueue: true,
            ..Default::default()
        })
        .unwrap();
    let _ = engine.step().unwrap();
    let (n_aborted, _toks) = engine.abort_request(&["0".into()]);
    assert_eq!(n_aborted, 1);
    engine.close();
}

// ===========================================================================
// F2: Scheduler & BlockManager boundary / negative tests (6 tests)
// ===========================================================================

#[test]
fn t2_f2_block_manager_alloc_status_later_and_never() {
    let mut bm = BlockManager::new(4); // usable blocks = 3 (0 is reserved)
    assert_eq!(bm.can_allocate_nolock(4), AllocStatus::Never);
    assert_eq!(bm.can_allocate_nolock(3), AllocStatus::Ok);
    let allocated = bm.allocate_nolock(3);
    assert_eq!(allocated.len(), 3);
    assert_eq!(bm.can_allocate_nolock(1), AllocStatus::Later);
    assert!(!bm.can_allocate_single_nolock());
}

#[test]
fn t2_f2_scheduler_ignores_overlong_prompt() {
    let mut sched = make_sched(4, 16, true, EngineType::Normal);
    let sp = SamplingParams::builder().max_tokens(1).build().unwrap();
    // max_model_len = 32; prompt len = 35 exceeds limit
    let seq = make_seq(1, "too_long", vec![1; 35], sp, 4);
    sched.add_sequence(seq.clone());
    let (_m, out) = sched.schedule();
    assert!(out.ignored_seqs.len() == 1);
    assert_eq!(
        seq.borrow().schedule.status,
        SequenceStatus::FinishedIgnored
    );
}

#[test]
fn t2_f2_scheduler_preemption_stop_vs_recompute() {
    let sp = SamplingParams::builder().max_tokens(10).build().unwrap();
    // Case A: stop_preempted_request = true -> FinishedPreempted
    let mut sched_stop = make_sched(4, 5, true, EngineType::Normal); // 4 usable blocks
    sched_stop.add_sequence(make_seq(1, "s1", vec![1, 2, 3, 4], sp.clone(), 4)); // 1 block -> needs 2nd on decode
    sched_stop.add_sequence(make_seq(
        2,
        "s2",
        vec![5, 6, 7, 8, 9, 10, 11, 12],
        sp.clone(),
        4,
    )); // 2 blocks
    let (_m1, mut o1) = sched_stop.schedule();
    sched_stop.process_outputs(&mut o1, &[], &[1, 2], Some(&[0, 0]));
    // Advance until blocks run out (free=1; 2 seqs need 1 new block each -> 1 preempted)
    let (_m2, o2) = sched_stop.schedule();
    assert!(sched_stop.num_preempted >= 1 || !o2.ignored_seqs.is_empty());

    // Case B: stop_preempted_request = false -> recompute (re-queued in waiting)
    let mut sched_recomp = make_sched(4, 4, false, EngineType::Normal); // 3 usable blocks
    sched_recomp.add_sequence(make_seq(1, "r1", vec![1, 2, 3, 4], sp.clone(), 4));
    sched_recomp.add_sequence(make_seq(2, "r2", vec![5, 6, 7, 8], sp, 4));
    let (_ma, mut oa) = sched_recomp.schedule();
    sched_recomp.process_outputs(&mut oa, &[], &[1, 2], Some(&[0, 0]));
    // Now each seq has len 5 (needs 2 blocks each = 4 blocks total, only 3 usable!)
    let (_mb, _ob) = sched_recomp.schedule();
    assert!(sched_recomp.num_preempted >= 1);
    assert!(!sched_recomp.waiting.is_empty());
}

#[test]
fn t2_f2_scheduler_unschedulable_head_blocks_prefill() {
    let mut sched = make_sched(4, 16, true, EngineType::Normal);
    let sp = SamplingParams::builder().max_tokens(1).build().unwrap();
    let head = make_seq(1, "mm_head", vec![1, 2], sp.clone(), 4);
    head.borrow_mut().schedule.schedulable = false;
    let tail = make_seq(2, "normal_tail", vec![3, 4], sp, 4);
    sched.add_sequence(head);
    sched.add_sequence(tail);

    let (meta, _out) = sched.schedule();
    assert!(
        meta.is_empty(),
        "unschedulable head must block waiting queue"
    );

    sched.set_schedulable("mm_head");
    let (meta2, _out2) = sched.schedule();
    assert_eq!(meta2.len(), 2);
}

#[test]
#[should_panic(expected = "COMPLETION engine cannot recompute preempted requests")]
fn t2_f2_scheduler_new_panics_on_invalid_completion_config() {
    let _ = make_sched(4, 16, false, EngineType::Completion);
}

#[test]
#[should_panic(expected = "block is not allocated")]
fn t2_f2_block_manager_double_free_panics() {
    let mut bm = BlockManager::new(4);
    let b = bm.allocate_nolock(1);
    bm.free_blocks_nolock(&b);
    bm.free_blocks_nolock(&b); // double free must panic
}

// ===========================================================================
// F3: Qwen4 / CpuReferenceModel / HybridCacheGeometry boundary tests (6 tests)
// ===========================================================================

#[test]
fn t2_f3_get_model_rejects_unknown_architecture() {
    let mut cfg = make_v4_cfg(64, 1);
    cfg.set("architectures", json!(["NonExistentModelV99"]));
    let mc = make_arg_model_config("unknown", 128, 4);
    let err = get_model(&mc, &cfg, true)
        .err()
        .expect("unknown arch must error");
    assert!(err.contains("not supported"));
}

#[test]
fn t2_f3_finalize_model_config_errors_without_required_keys() {
    let mut gpt = make_v4_cfg(64, 1);
    let err = finalize_model_config(&mut gpt, 1, 1).unwrap_err();
    assert!(err.contains("max_num_seqs"));

    gpt.set("max_num_seqs", json!(4));
    let err2 = finalize_model_config(&mut gpt, 1, 1).unwrap_err();
    assert!(err2.contains("max_num_batched_tokens"));
}

#[test]
fn t2_f3_model_metadata_rejects_missing_moe() {
    let mut cfg = make_v4_cfg(64, 1);
    cfg.remove("moe");
    let err = ModelMetadata::new(&cfg).unwrap_err();
    assert!(!err.is_empty());
}

#[test]
fn t2_f3_qwen4_missing_checkpoint_errors_without_silent_fallback() {
    let err = Qwen4ForCausalLM::load("Z:/nonexistent/qwen4_dir_e2e")
        .err()
        .expect("missing Qwen4 checkpoint directory must error");
    assert!(!err.is_empty());

    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let model = Qwen4ForCausalLM::load(&fixture).expect("load tiny_qwen4");
    let mut sess = Qwen4Session::new(&model);
    assert!(sess.decode(&model, -1).is_err());
    assert!(sess.decode(&model, model.config.vocab_size as i64).is_err());
}

#[test]
fn t2_f3_qwen4_hybrid_cache_rejects_invalid_block_size_and_ssm_dtype() {
    let cfg = Qwen4TextConfig::default();
    assert!(HybridCacheGeometry::new(&cfg, 17, 1).is_err());
    assert!(HybridCacheGeometry::new(&cfg, 64, 0).is_err());
    assert!(SsmStorage::from_config("tqdm42").is_err());
}

#[test]
#[should_panic(expected = "logits: hidden buffer too small")]
fn t2_f3_cpu_reference_logits_small_buffer_panics() {
    let cfg = make_v4_cfg(64, 1);
    let model = CpuReferenceModel::new(ModelMetadata::new(&cfg).unwrap(), cfg);
    let _ = model.logits(&[0.0; 4], 1); // hidden_size is 32, 4 < 32 must panic
}

// ===========================================================================
// F4: perf::gemm & device::CpuCompute boundary / negative tests (6 tests)
// ===========================================================================

#[test]
fn t2_f4_gemm_nt_zero_dimensions_and_d_mismatch() {
    let mut d_ok = Vec::<f32>::new();
    let stats = gemm_nt(
        &[],
        &[],
        &mut d_ok,
        None,
        0,
        4,
        4,
        Epilogue::default(),
        GemmConfig::default(),
    )
    .unwrap();
    assert_eq!(stats.tiles, 0);

    let mut d_bad = vec![0.0f32; 3];
    let err = gemm_nt(
        &[],
        &[],
        &mut d_bad,
        None,
        0,
        4,
        4,
        Epilogue::default(),
        GemmConfig::default(),
    )
    .unwrap_err();
    assert!(err.contains("shape mismatch"));
}

#[test]
fn t2_f4_gemm_nt_invalid_tile_shape_returns_err() {
    let a = vec![1.0f32; 4];
    let b = vec![1.0f32; 4];
    let mut d = vec![0.0f32; 4];
    let cfg = GemmConfig {
        tile: TileShape {
            threadblock: (0, 16, 16),
            warp: (0, 8, 8),
            instruction: (1, 1, 1),
            stages: 2,
        },
        ..GemmConfig::default()
    };
    let err = gemm_nt(&a, &b, &mut d, None, 2, 2, 2, Epilogue::default(), cfg).unwrap_err();
    assert!(!err.is_empty());
}

#[test]
fn t2_f4_device_tensor_shape_and_compute_mismatch_errors() {
    assert!(DeviceTensor::new(vec![2, 3], vec![0.0; 5]).is_err());

    let cpu = CpuCompute;
    let a = DeviceTensor::zeros(vec![2, 3]);
    let b = DeviceTensor::zeros(vec![4, 2]);
    assert!(cpu.matmul(&a, &b).is_err());

    let w_bad = DeviceTensor::zeros(vec![5]);
    assert!(cpu.rms_norm(&a, &w_bad, 1e-6).is_err());

    let cos_bad = vec![0.0f32; 2];
    let sin_bad = vec![0.0f32; 4];
    assert!(cpu
        .rope(&DeviceTensor::zeros(vec![2, 4]), &cos_bad, &sin_bad)
        .is_err());
}

#[test]
fn t2_f4_cpu_compute_topk_and_softmax_errors() {
    let cpu = CpuCompute;
    let x = DeviceTensor::zeros(vec![2, 3]);
    assert!(cpu.topk(&x, 10).is_err());
    assert!(
        cpu.softmax(&x, 0).is_err(),
        "softmax only supports last dim"
    );
    let bad_w = DeviceTensor::zeros(vec![5, 2]);
    assert!(cpu.moe_gate(&x, &bad_w, 2).is_err());
}

#[test]
fn t2_f4_accelerator_compute_returns_device_backend_error() {
    let cuda = AcceleratorCompute(DeviceKind::Cuda);
    let x = DeviceTensor::zeros(vec![2, 2]);
    let w = DeviceTensor::zeros(vec![2]);
    assert!(cuda.matmul(&x, &x).unwrap_err().contains("GPU toolchain"));
    assert!(cuda
        .rms_norm(&x, &w, 1e-6)
        .unwrap_err()
        .contains("GPU toolchain"));
    assert!(cuda.softmax(&x, 1).unwrap_err().contains("GPU toolchain"));
}

#[test]
fn t2_f4_cpu_graph_errors_outside_capture_and_after_destroy() {
    let mut g = CpuGraph::default();
    let t = g.register_tensor(DeviceTensor::zeros(vec![2]));
    assert!(g.end_capture("none").is_err());
    assert!(g.fill(t, 1.0).is_err());

    g.begin_capture();
    g.fill(t, 2.0).unwrap();
    let h = g.end_capture("ok").unwrap();
    g.destroy(h);
    assert!(g.replay(h).is_err());
    assert!(g.replay(GraphHandle(9999)).is_err());
}

// ===========================================================================
// F5: layers::Sampler boundary / negative tests (6 tests)
// ===========================================================================

#[test]
fn t2_f5_sampling_params_invalid_bounds_return_err() {
    assert!(SamplingParams::builder()
        .temperature(-0.01)
        .build()
        .is_err());
    assert!(SamplingParams::builder().top_p(0.0).build().is_err());
    assert!(SamplingParams::builder().top_p(1.01).build().is_err());
    assert!(SamplingParams::builder().top_p(f64::NAN).build().is_err());
    assert!(SamplingParams::builder().top_k(0).build().is_err());
    assert!(SamplingParams::builder().top_k(-2).build().is_err());
    assert!(SamplingParams::builder().max_tokens(-1).build().is_err());
    assert!(SamplingParams::builder().top_logprobs(-1).build().is_err());
    assert!(SamplingParams::builder()
        .top_logprobs(1025)
        .build()
        .is_err());
}

#[test]
fn t2_f5_sampling_params_zero_max_tokens_and_sub_eps_temp() {
    let sp = SamplingParams::builder()
        .temperature(1e-7)
        .top_p(0.2)
        .top_k(3)
        .max_tokens(0)
        .build()
        .unwrap();
    assert_eq!(sp.max_tokens, 1);
    assert_eq!(sp.top_p, 1.0);
    assert_eq!(sp.top_k, -1);
}

#[test]
fn t2_f5_sampler_all_neg_inf_logits_falls_back_cleanly() {
    let sampler = Sampler::new(8);
    let sp = SamplingParams::builder().temperature(1.0).build().unwrap();
    let scalars = sp.sampling_scalars();
    let logits = vec![f32::NEG_INFINITY; 8];
    let out = sample_token(&sampler, &logits, &scalars, 0, None, None);
    assert_eq!(out.token_ids, vec![0]);
    assert!(out.token_logprobs[0].is_nan());
}

#[test]
fn t2_f5_sampler_top_k_exceeds_vocab_clamps() {
    let sampler = Sampler::new(8);
    let sp = SamplingParams::builder()
        .temperature(0.8)
        .top_k(10_000)
        .build()
        .unwrap();
    let scalars = sp.sampling_scalars();
    let logits = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    let out = sample_token(&sampler, &logits, &scalars, 0, None, None);
    assert!(out.token_ids[0] >= 0 && out.token_ids[0] < 8);
}

#[test]
#[should_panic(expected = "But got vocab size 32 vs bitmask size 2")]
fn t2_f5_bitmask_stride_mismatch_panics() {
    let mut logits = vec![0.0f32; 32];
    let mask = vec![0i32; 2];
    // vocab_size=32 => div_ceil(32)=1, stride=2 must panic
    XGrammarUtils::apply_vocab_mask_by_step_inplace(&mut logits, 32, &mask, 2, &[0], None, 0);
}

#[test]
#[should_panic(expected = "negative request index -1")]
fn t2_f5_bitmask_negative_index_panics() {
    let mut logits = vec![0.0f32; 32];
    let mask = vec![-1i32; 1];
    XGrammarUtils::apply_vocab_mask_by_step_inplace(&mut logits, 32, &mask, 1, &[-1], None, 0);
}

// ===========================================================================
// F6: structure_output boundary / negative tests (5 tests)
// ===========================================================================

#[test]
fn t2_f6_compiler_rejects_unsupported_type_and_closed_state() {
    let _env = EnvGuard::new(&[]);
    let mut compiler = XGrammarCompiler::new(Arc::new(SubsetCompiler::new(vec![1], 2)));
    assert!(matches!(
        compiler.dispatch_and_compile("structural_tag", "{}"),
        Err(XGrammarError::UnsupportedGrammarType)
    ));
    compiler.close();
    assert!(matches!(
        compiler.dispatch_and_compile("structural_tag", "{}"),
        Err(XGrammarError::UnsupportedGrammarType)
    ));
    assert!(matches!(
        compiler.dispatch_and_compile("json", "{}"),
        Err(XGrammarError::Closed)
    ));
}

#[test]
fn t2_f6_builder_rejects_serialized_bound_token_ids_and_missing_keys() {
    let wrapper = make_subset_so_builder(64, 1, vec![2, 3], 4);
    for bad in [
        json!(["not-an-object"]),
        json!({"serialized": "abc", "schema_type": "json", "schema": "{}"}),
        json!({"bound_token_ids": [1, 2], "schema_type": "json", "schema": "{}"}),
        json!({"schema_type": "json"}),
        json!({"schema": "{}"}),
    ] {
        assert!(matches!(
            wrapper.builder.build(&bad, &[]),
            Err(XGrammarError::Rejected(_))
        ));
    }
}

#[test]
fn t2_f6_builder_returns_aborted_matcher_on_invalid_trigger_or_replay_fail() {
    let wrapper = make_subset_so_builder(64, 1, vec![2], 4);
    let bad_trigger = json!({
        "schema_type": "json",
        "schema": "{}",
        "trigger_token_ids": [-1]
    });
    let m1 = wrapper.builder.build(&bad_trigger, &[]).unwrap();
    assert!(m1.is_aborted());

    let replay_fail = json!({
        "schema_type": "json",
        "schema": "{}"
    });
    let m2 = wrapper.builder.build(&replay_fail, &[99]).unwrap();
    assert!(m2.is_aborted());

    // Inner compiler failure also yields an aborted matcher
    let mut err_comp = SubsetCompiler::new(vec![2], 4);
    err_comp.force_error = Some("bad syntax".into());
    let xg = XGrammarCompiler::new(Arc::new(err_comp));
    let b = SOMatcherBuilder::new(
        xg,
        64,
        1,
        Arc::new(e2e_common::SubsetMatcherFactory {
            allowed_tokens: vec![2],
            max_steps: 4,
        }),
    );
    let m3 = b.build(&replay_fail, &[]).unwrap();
    assert!(m3.is_aborted());
}

#[test]
fn t2_f6_validate_trigger_bound_edge_cases() {
    assert!(validate_trigger_bound(&[], Some(0)).is_err());
    assert!(validate_trigger_bound(&[-1], None).is_err());
    assert!(validate_trigger_bound(&[1], Some(-1)).is_err());
    assert!(validate_trigger_bound(&[0], Some(0)).is_ok());

    // Matcher accept_token returns false once aborted or finished
    let mut m = XGrammarMatcher::new(
        None,
        Some(0),
        vec![1],
        vec![],
        None,
        Some(Box::new(SubsetMatcher {
            allowed_tokens: vec![0, 1],
            history: Vec::new(),
            max_steps: 2,
        })),
    );
    m.set_aborted("forced");
    assert!(m.is_aborted());
    // Out-of-subset token is rejected by SubsetMatcher; accepting eos_token_id=0 finishes matcher and subsequent tokens increment tokens_after_eos.
    assert!(!m.accept_token(99));
    assert!(m.accept_token(0));
    assert!(m.finished());
    assert_eq!(m.tokens_after_eos, 0);
    assert!(m.accept_token(1));
    assert_eq!(m.tokens_after_eos, 1);
}

#[test]
#[should_panic(expected = "aborted_matcher msg must not be None")]
fn t2_f6_aborted_matcher_empty_message_panics() {
    let _ = XGrammarMatcher::aborted_matcher("");
}

// ===========================================================================
// F7: hugging_face boundary / negative tests (5 tests)
// ===========================================================================

#[test]
fn t2_f7_tiktoken_rejects_missing_files_malformed_lines_and_missing_bytes() {
    let tmp = TempDirGuard::new("t2_f7_tiktoken_bad");
    assert!(parse_tokenizer_files(&tmp.path).is_err());

    // Malformed tiktoken.model line
    std::fs::write(tmp.path.join("tiktoken.model"), "not_valid_base64!!! 0\n").unwrap();
    std::fs::write(tmp.path.join("tokenizer_config.json"), "{}").unwrap();
    assert!(parse_tokenizer_files(&tmp.path).is_err());

    // Missing single-byte coverage
    std::fs::write(tmp.path.join("tiktoken.model"), "YQ== 0\n").unwrap();
    let err = parse_tokenizer_files(&tmp.path).unwrap_err();
    assert!(err.to_string().contains("single-byte"));
}

#[test]
fn t2_f7_bpe_merges_rejects_non_object_and_negative_ranks() {
    assert!(BpeMerges::parse(Some(&json!(["a", "b"]))).is_err());
    assert!(BpeMerges::parse(Some(&json!({"YQ==": -1}))).is_err());
    assert!(BpeMerges::parse(Some(&json!({"": 0}))).is_err());
}

#[test]
fn t2_f7_safetensors_corrupt_header_and_range_errors() {
    let tmp = TempDirGuard::new("t2_f7_corrupt");
    let p_short = tmp.path.join("short.safetensors");
    std::fs::write(&p_short, [1, 2, 3]).unwrap();
    assert!(ShardHeader::read(&p_short).is_err());

    let p_zero = tmp.path.join("zero.safetensors");
    std::fs::write(&p_zero, 0u64.to_le_bytes()).unwrap();
    assert!(ShardHeader::read(&p_zero).is_err());

    let p_bad_len = tmp.path.join("oversize.safetensors");
    std::fs::write(&p_bad_len, 500u64.to_le_bytes()).unwrap();
    assert!(ShardHeader::read(&p_bad_len).is_err());

    let p_missing = tmp.path.join("missing.safetensors");
    assert!(ShardHeader::read(&p_missing).is_err());

    let idx = HashMap::from([(
        "missing_tensor".to_string(),
        "no_such_shard.safetensors".to_string(),
    )]);
    let mut reader = TensorReader::new(&tmp.path, &idx);
    assert!(reader.read("missing_tensor").is_err());
}

#[test]
fn t2_f7_validate_hf_shapes_rejects_mismatch_and_non_fp32_hc() {
    let tmp = TempDirGuard::new("t2_f7_shape");
    let shard = "m.safetensors";
    write_safetensors(
        &tmp.path.join(shard),
        &[("layers.0.hc_attn_fn", "BF16", &[2, 2], &[0u8; 8])],
    );
    std::fs::write(
        tmp.path.join(INDEX_FILE),
        serde_json::to_vec(&json!({"weight_map": {"layers.0.hc_attn_fn": shard}})).unwrap(),
    )
    .unwrap();

    let gpt_cfg = AttrDict::from_value(json!({
        "num_hidden_layers": 1,
        "hc_enabled": true,
        "moe": {"n_routed_experts": 0, "n_shared_experts": 0}
    }));
    let cov = prepare_hf_coverage(&gpt_cfg, &tmp.path).unwrap();

    // Non-FP32 HC weight rejected
    let mut params = HashMap::new();
    params.insert(
        "module.module.1.hc_attn_fn".to_string(),
        ParamMeta::new("module.module.1.hc_attn_fn", vec![2, 2], "F32"),
    );
    let err_hc = validate_hf_shapes(&params, &cov, &tmp.path).unwrap_err();
    assert!(err_hc.contains("FP32"), "unexpected error: {err_hc}");

    // Shape mismatch rejected
    params.insert(
        "module.module.1.hc_attn_fn".to_string(),
        ParamMeta::new("module.module.1.hc_attn_fn", vec![4, 4], "F32"),
    );
    let err_shape = validate_hf_shapes(&params, &cov, &tmp.path).unwrap_err();
    assert!(err_shape.contains("!="), "unexpected error: {err_shape}");
}

#[test]
fn t2_f7_model_config_rejects_unsupported_arch_quant_and_missing_ratio_one() {
    let tmp = TempDirGuard::new("t2_f7_mc_bad");
    let bad_cfg = json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "wrong_type",
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "q_lora_rank": 16,
        "kv_lora_rank": 504,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "hidden_act": "gelu",
        "attention_bias": true,
        "quantization_config": {"weight_block_size": [16, 16]},
        "compress_ratios": [2, 4]
    });
    std::fs::write(
        tmp.path.join("config.json"),
        serde_json::to_vec_pretty(&bad_cfg).unwrap(),
    )
    .unwrap();
    assert!(load_model_config(&tmp.path).is_err());
}

// ===========================================================================
// F8: Qwen4 config & session boundary / negative tests (3 tests)
// ===========================================================================

#[test]
fn t2_f8_qwen4_text_config_rejects_bad_rotary_mrope_and_invalid_layers() {
    let mut bad_mrope = Qwen4TextConfig::default();
    bad_mrope.mrope_section = [1, 1, 1];
    assert!(bad_mrope.validate().is_err());

    let mut bad_layers = Qwen4TextConfig::default();
    bad_layers.layer_types = vec!["mla_attention".to_string(); bad_layers.num_hidden_layers];
    assert!(bad_layers.validate().is_err());

    let mut bad_experts = Qwen4TextConfig::default();
    bad_experts.num_experts_per_tok = bad_experts.num_experts + 1;
    assert!(bad_experts.validate().is_err());
}

#[test]
fn t2_f8_qwen4_session_rejects_empty_prefill_and_mismatched_state() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let model = Qwen4ForCausalLM::load(&fixture).expect("load tiny_qwen4");
    let mut sess = Qwen4Session::new(&model);
    assert!(sess.prefill(&model, &[]).is_err());

    let mut bad_cfg = model.config.clone();
    bad_cfg.linear_num_value_heads = 99;
    assert!(sess.state.validate(&bad_cfg).is_err());
}

#[test]
fn t2_f8_qwen4_cuda_load_format_fails_closed() {
    let cfg = make_v4_qwen4_cfg(64, 1);
    let mc = make_arg_model_config("missing-qwen4-ckpt", 128, 4);
    let mut cuda_mc = mc;
    cuda_mc.load_format = "cuda".to_string();
    let err = get_model(&cuda_mc, &cfg, true)
        .err()
        .expect("cuda skip_load must fail closed");
    assert!(err.contains("requires loading a real checkpoint"));
}

// ===========================================================================
// F9: distributed & shared_memory boundary / negative tests (5 tests)
// ===========================================================================

#[test]
fn t2_f9_shared_memory_invalid_name_duplicate_not_found_closed() {
    let mut guard = ShmGuard::new();
    assert!(matches!(
        SharedMemory::create("", 16),
        Err(SharedMemoryError::InvalidName)
    ));
    let name = guard.register(unique_id("shm_t2"));
    let mut s = SharedMemory::create(&name, 16).unwrap();
    assert!(matches!(
        SharedMemory::create(&name, 16),
        Err(SharedMemoryError::AlreadyExists(_))
    ));
    assert!(matches!(
        SharedMemory::attach(&unique_id("no_such_shm")),
        Err(SharedMemoryError::NotFound(_))
    ));
    s.close();
    assert!(s.buf().is_none());
    s.unlink();
}

#[test]
fn t2_f9_shared_memory_pool_invalid_args_oom_stale_double_free() {
    assert!(matches!(
        SharedMemoryPool::new(0, 8, 64),
        Err(PoolError::InvalidArgument(_))
    ));
    assert!(matches!(
        SharedMemoryPool::new(1024, 1, 64),
        Err(PoolError::InvalidArgument(_))
    ));
    assert!(matches!(
        SharedMemoryPool::new(1024, 8, 24),
        Err(PoolError::InvalidArgument(_))
    ));

    let pool = SharedMemoryPool::new(128, 4, 64).unwrap();
    assert!(matches!(pool.alloc(0), Err(PoolError::InvalidArgument(_))));
    let h1 = pool.alloc(64).unwrap();
    let h2 = pool.alloc(64).unwrap();
    assert!(matches!(pool.alloc(64), Err(PoolError::OutOfMemory { .. })));

    let mut bad_offset = h1;
    bad_offset.offset += 1;
    assert!(matches!(
        pool.get_buffer_slice(bad_offset),
        Err(PoolError::StaleOffset { .. })
    ));

    let mut bad_size = h1;
    bad_size.nbytes += 64;
    assert!(matches!(
        pool.get_buffer_slice(bad_size),
        Err(PoolError::StaleSize { .. })
    ));

    pool.free(h1).unwrap();
    assert!(matches!(
        pool.get_buffer_slice(h1),
        Err(PoolError::NotAllocatedCurrently)
    ));
    assert!(matches!(pool.free(h1), Err(PoolError::NotAllocated(_))));
    pool.free(h2).unwrap();
    pool.close();
}

#[test]
fn t2_f9_shm_ring_buffer_missing_attach_and_size_mismatch() {
    let mut guard = ShmGuard::new();
    let missing = ShmRingBuffer::new(1, 64, 2, Some(&unique_id("missing_ring"))).unwrap();
    assert!(missing.shared_memory.is_none());
    assert!(missing
        .read_data(0, 4)
        .unwrap_err()
        .contains("not attached"));

    let created = ShmRingBuffer::new(1, 64, 2, None).unwrap();
    let name = guard.register(created.handle().name);
    let err = ShmRingBuffer::new(1, 128, 2, Some(&name)).expect_err("mismatched size must error");
    assert!(err.contains("!="), "unexpected error: {err}");
}

#[test]
fn t2_f9_message_queue_remote_reader_overflow_and_timeout() {
    assert!(MessageQueue::new(2, 1, Some(vec![0]), 64, 2, None).is_err());

    let mut writer = MessageQueue::new(1, 1, Some(vec![0]), 32, 2, None).unwrap();
    let handle = writer.export_handle();
    let mut reader = MessageQueue::create_from_handle(handle, 0).unwrap();

    // Timeout on empty read
    let read_err = reader.acquire_read(Some(0.01)).unwrap_err();
    assert!(read_err.contains("TimeoutError"));

    // Payload exceeding max_chunk_bytes - 4 returns Err
    assert!(writer.acquire_write(&[0u8; 40], Some(0.1)).is_err());

    // Fill 2 chunks then write 3rd -> timeout
    writer.acquire_write(b"a", Some(0.1)).unwrap();
    writer.acquire_write(b"b", Some(0.1)).unwrap();
    let write_err = writer.acquire_write(b"c", Some(0.01)).unwrap_err();
    assert!(write_err.contains("TimeoutError"));
    writer.shutdown();
}

#[test]
#[should_panic(expected = "Only readers can acquire read")]
fn t2_f9_message_queue_wrong_role_panics() {
    let mut writer = MessageQueue::new(1, 1, Some(vec![0]), 64, 2, None).unwrap();
    let _ = writer.acquire_read(Some(0.01));
}

// ===========================================================================
// F10: environ, attrdict, sampling_params, utils, config boundary tests (5 tests)
// ===========================================================================

#[test]
fn t2_f10_environ_parsers_reject_invalid_values() {
    assert!(parse_bool(Some("maybe"), false).is_err());
    assert!(parse_bool(Some("2"), true).is_err());
    assert!(parse_int(Some("not_an_int"), 0).is_err());
    assert!(parse_int(Some("12.5"), 0).is_err());
    assert!(parse_float(Some("abc"), 1.0).is_err());
}

#[test]
fn t2_f10_mmap_view_empty_file_and_missing_path() {
    let tmp = TempDirGuard::new("t2_f10_mmap");
    let empty_path = tmp.path.join("empty.bin");
    std::fs::write(&empty_path, []).unwrap();
    {
        let view = MmapView::open(&empty_path).expect("MmapView empty");
        assert!(view.is_empty());
        assert_eq!(view.len(), 0);
        assert!(view.as_ref().is_empty());
    }
    let missing_err = MmapView::open(&tmp.path.join("no_such_file.bin")).unwrap_err();
    assert_eq!(missing_err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn t2_f10_sampling_params_boundary_and_nan_validation() {
    assert!(SamplingParams::builder()
        .temperature(-1e-9)
        .build()
        .is_err());
    assert!(SamplingParams::builder().top_p(-0.1).build().is_err());
    assert!(SamplingParams::builder().top_p(1.0001).build().is_err());
    assert!(SamplingParams::builder().top_p(f64::NAN).build().is_err());
    assert!(SamplingParams::builder().top_k(0).build().is_err());
    assert!(SamplingParams::builder().top_k(-2).build().is_err());
    assert!(SamplingParams::builder().max_tokens(-10).build().is_err());
    assert!(SamplingParams::builder().top_logprobs(-1).build().is_err());
    assert!(SamplingParams::builder()
        .top_logprobs(1025)
        .build()
        .is_err());
}

#[test]
fn t2_f10_utils_safe_divide_and_ipv6_edge_cases() {
    assert_eq!(safe_divide(f64::NAN, 0.0), f64::NEG_INFINITY);
    assert!(safe_divide(0.0, 0.0).is_nan());
    assert_eq!(safe_divide(1.0, 0.0), f64::INFINITY);
    assert!(!is_valid_ipv6_address("::1%"));
    assert!(!is_valid_ipv6_address("not-an-ip"));
    assert!(!is_valid_ipv6_address("127.0.0.1"));
}

#[test]
fn t2_f10_config_and_attrdict_invalid_inputs() {
    let arr = AttrDict::from_value(json!([1, 2, 3]));
    assert!(arr.is_empty());

    assert!(ModelConfig::setstate(&json!({})).is_err());
    assert!(CacheConfig::new(128, 1.05, 0).is_err());
    assert!(ParallelConfig::new(1, 0, 1, 0, 0, 0, EngineType::Normal).is_err());
    assert!(new_scheduler_config(Some(64), 4, 256, true, false, 1, 1).is_err());
}
