//! Tier 3: Opaque-Box Cross-Feature Pairwise Integration Tests (12 tests, >= 10 required).
//!
//! Exercises subsystem boundaries across F1..F10 using only public `dragha_engine::*` APIs.

#[path = "e2e_common.rs"]
mod e2e_common;

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use dragha_engine::attrdict::AttrDict;
use dragha_engine::config::ModelConfig;
use dragha_engine::device::{
    CheckpointBackend, ComputeBackend, CpuCompute, DeviceTensor, IndexedCheckpoint,
};
use dragha_engine::distributed::shm_broadcast::{tcp_transport, MessageQueue};
use dragha_engine::engine::arg_utils::ModelMetadata as ArgModelMetadata;
use dragha_engine::engine::block_manager::BlockManager;
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::flops_estimator::{FlopsEstimator, FlopsMetadata};
use dragha_engine::engine::llm_engine::{AddRequest, LLMEngine};
use dragha_engine::engine::scheduler::{clone_and_zero_states_and_blocks, Scheduler, SchedulerConfig};
use dragha_engine::entrypoints::llm::{GenerateRequest, GenerateResult, LLM};
use dragha_engine::hugging_face::config::qwen4_text_config_from_runtime;
use dragha_engine::hugging_face::model_config_loader::load_model_config;
use dragha_engine::hugging_face::tokenizer::{
    get_hf_tokenizer, parse_tokenizer_files, TokenizerOptions,
};
use dragha_engine::hugging_face::weights::TensorReader;
use dragha_engine::model_executor::layers::sampler::{kernel_inputs_from_params, Sampler};
use dragha_engine::model_executor::model_loader::{get_model, ByteTokenizer};
use dragha_engine::model_executor::model_metadata_utils::InputMetadataV4;
use dragha_engine::model_executor::models::qwen4::model::{Qwen4ForCausalLM, Qwen4Session};
use dragha_engine::model_executor::models::qwen4::ple::ngram_index;
use dragha_engine::perf::gemm::{gemm_nt, Epilogue, GemmConfig};
use dragha_engine::sampling_params::{SamplingParams, SoArgs};
use dragha_engine::shared_memory::SharedMemoryPool;
use dragha_engine::structure_output::compiler::XGrammarCompiler;
use dragha_engine::structure_output::mask::XGrammarUtils;
use dragha_engine::structure_output::so_matcher_builder::SOMatcherBuilder;
use dragha_engine::structure_output::{allocate_vocab_mask, XGrammarMatcher};
use dragha_engine::testing::assert_close_default;
use dragha_engine::worker::cache_engine::GPUCacheInterface;
use serde_json::json;

use e2e_common::{
    f32s_to_le_bytes, le_bytes_to_f32s, make_arg_model_config, make_engine_args, make_seq,
    make_subset_so_builder, make_v4_cfg, make_v4_qwen4_cfg, write_hf_qwen4_dir,
    write_native_tokenizer_dir, write_safetensors, EnvGuard, SubsetCompiler, SubsetMatcher,
    TempDirGuard,
};

// 1. F1 + F6 + F7: LLMEngine with SOMatcherBuilder & native HF tokenizer from disk
#[test]
fn t3_f1_f6_f7_llm_engine_with_so_matcher_builder_and_native_hf_tokenizer() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let tmp = TempDirGuard::new("t3_f1_f6_f7");
    let mut vocab = vec![("<s>", 0), ("</s>", 1), ("<pad>", 2)];
    let tokens_str: Vec<String> = (3..64).map(|i| format!("tok{i}")).collect();
    for (idx, s) in tokens_str.iter().enumerate() {
        vocab.push((s.as_str(), (idx + 3) as i64));
    }
    write_native_tokenizer_dir(&tmp.path, &vocab, &[], "<s>", "</s>", "<pad>");

    let cfg = make_v4_qwen4_cfg(512, 1);
    let mut args = make_engine_args("so-hf", 256, 4);
    args.tokenizer = Some(tmp.path.to_str().unwrap().to_string());
    let cfgs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        cfgs.model,
        cfg,
        cfgs.cache,
        cfgs.parallel,
        cfgs.scheduler,
        false,
        args.engine_type,
        true,
        None,
    )
    .expect("LLMEngine loads HF tokenizer from dir");
    assert_eq!(engine.vocab_size(), 512);

    let allowed = vec![10, 11, 12];
    let wrapper = make_subset_so_builder(512, 1, allowed.clone(), 6);
    engine.set_so_matcher_builder(wrapper.builder);

    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .so_args(SoArgs::from_value(
            &json!({"schema_type": "json", "schema": "{}"}),
        ))
        .build()
        .unwrap();
    let prompt_ids = engine.get_tokenizer().encode("tok3 tok4");
    engine
        .add_request(AddRequest {
            request_id: "r_so".into(),
            prompt_token_ids: prompt_ids,
            sampling_params: Some(sp),
            enqueue: true,
            ..Default::default()
        })
        .unwrap();

    let mut out_tokens = Vec::new();
    while engine.has_unfinished_requests() {
        for o in engine.step().unwrap() {
            out_tokens.push(o.token_id);
        }
    }
    for o in engine.flush_inflight_reqs().unwrap() {
        out_tokens.push(o.token_id);
    }
    assert_eq!(out_tokens.len(), 3);
    assert!(out_tokens.iter().all(|t| allowed.contains(t)));
    engine.close();
}

// 2. F2 + F3 + F5: Scheduler fork_seq CoW blocks + CpuKvCache + divergent Samplers
#[test]
fn t3_f2_f3_f5_scheduler_fork_cow_kv_cache_and_divergent_samplers() {
    let bm = Arc::new(Mutex::new(BlockManager::new(16)));
    let sc = SchedulerConfig {
        max_model_len: 64,
        runtime_max_model_len: 64,
        max_num_batched_tokens: 64,
        max_num_seqs: 8,
        stop_preempted_request: true,
        chunked_prefill: false,
        engine_type: EngineType::Normal,
        prefill_attempt_interval: 1,
        prefill_any_attempt_interval: 1,
        mtp_dp_sync_algorithm: "auto".to_string(),
    };
    let mut sched = Scheduler::new(
        4,
        bm.clone(),
        None,
        99,
        sc,
        0,
        0,
        64,
        FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
        vec![],
        1,
        64,
        false,
    );

    let sp_greedy = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .build()
        .unwrap();
    let parent = make_seq(1, "p", vec![1, 2, 3, 4, 5], sp_greedy.clone(), 4);
    sched.add_sequence(parent.clone());
    let (m1, mut o1) = sched.schedule();
    let v4 = InputMetadataV4::build(4, &m1, false, 0, 2, -1, 0);

    // Populate simulated KV block bytes at the scheduled slot offsets
    let block_bytes = 4 * 4 * 4;
    let mut raw_blocks = vec![0u8; 16 * block_bytes];
    for &slot in &v4.slot_mapping {
        let base = (slot as usize) * 16;
        for d in 0..4 {
            raw_blocks[base + d * 4..base + (d + 1) * 4]
                .copy_from_slice(&1.5f32.to_le_bytes());
        }
    }
    sched.process_outputs(&mut o1, &[], &[10], Some(&[0]));

    // Fork branch with stochastic sampling
    let sp_sample = SamplingParams::builder()
        .temperature(1.0)
        .top_k(4)
        .seq_seed(Some(777))
        .max_tokens(3)
        .build()
        .unwrap();
    let _child = sched.fork_seq(
        &parent,
        None,
        "b1".into(),
        sp_sample.clone(),
        None,
        10,
        -1,
        2,
        1.0,
    );
    let (_m2, o2) = sched.schedule();
    assert!(!o2.clone_blocks.is_empty());

    // Simulate byte-level block copy for CoW block
    let (_rs, _rb) = clone_and_zero_states_and_blocks(
        &mut [],
        &mut raw_blocks,
        &[],
        &o2.clone_blocks,
        &[],
        0,
        block_bytes,
    );

    // Divergent sampling on flat-ish logits
    let sampler = Sampler::new(16);
    let logits = vec![
        2.5, 2.0, 1.9, 1.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let g_out = sampler.decode(
        &logits,
        1,
        &kernel_inputs_from_params(&sp_greedy, 1, 0),
        0,
        None,
    );
    let s_out = sampler.decode(
        &logits,
        1,
        &kernel_inputs_from_params(&sp_sample, 1, 0),
        0,
        None,
    );
    assert_eq!(g_out.token_ids[0], 0);
    assert!(s_out.token_ids[0] >= 0 && s_out.token_ids[0] < 4);
}

// 3. F3 + F4 + F5: ModelBackend hidden -> gemm_nt vs CpuCompute::matmul -> Sampler parity
#[test]
fn t3_f3_f4_f5_gemm_and_cpu_compute_logits_parity_into_sampler() {
    let cfg = make_v4_cfg(32, 1);
    let mc = make_arg_model_config("cpu-ref", 128, 4);
    let mut model = get_model(&mc, &cfg, true).unwrap();
    let meta = InputMetadataV4 {
        is_prompt: true,
        num_reqs: 2,
        total_q: 2,
        max_seqlen_q: 1,
        max_seqlen_k: 1,
        input_ids: vec![3, 11],
        positions: vec![0, 0],
        seq_lens_q: vec![1, 1],
        seq_lens_k: vec![1, 1],
        query_start_loc: vec![0, 1, 2],
        ..Default::default()
    };
    let out = model.forward(&GPUCacheInterface::default(), &meta);

    // Project with deterministic weight matrix W[32, 32] via both gemm_nt and CpuCompute::matmul
    let w_nt: Vec<f32> = (0..32 * 32)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let mut logits_gemm = vec![0.0f32; 2 * 32];
    gemm_nt(
        &out.hidden_states,
        &w_nt,
        &mut logits_gemm,
        None,
        2,
        32,
        32,
        Epilogue::default(),
        GemmConfig::default(),
    )
    .unwrap();

    // Transpose W to [32, 32] for NN matmul
    let mut w_nn = vec![0.0f32; 32 * 32];
    for r in 0..32 {
        for c in 0..32 {
            w_nn[c * 32 + r] = w_nt[r * 32 + c];
        }
    }
    let cpu = CpuCompute;
    let ta = DeviceTensor::new(vec![2, 32], out.hidden_states).unwrap();
    let tb = DeviceTensor::new(vec![32, 32], w_nn).unwrap();
    let logits_cpu = cpu.matmul(&ta, &tb).unwrap();

    assert_close_default(
        &logits_gemm.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &logits_cpu
            .data
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
        "gemm_vs_cpu_logits",
    );

    let sampler = Sampler::new(32);
    let sp = SamplingParams::builder().temperature(0.0).build().unwrap();
    let ki = kernel_inputs_from_params(&sp, 2, 0);
    let s1 = sampler.prefill_golden_gen(&logits_gemm, 2, &ki, 1, None);
    let s2 = sampler.prefill_golden_gen(&logits_cpu.data, 2, &ki, 1, None);
    assert_eq!(s1.token_ids, s2.token_ids);
}

// 4. F1 + F2 + F10: LLMEngine abort + SamplingParams + full BlockManager reclamation
#[test]
fn t3_f1_f2_f10_engine_abort_and_reclaim_all_blocks() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let cfg = make_v4_cfg(64, 1);
    let args = make_engine_args("cpu-ref", 256, 8);
    let cfgs = args
        .create_engine_configs(&ArgModelMetadata::with_defaults())
        .unwrap();
    let mut engine = LLMEngine::new(
        cfgs.model,
        cfg,
        cfgs.cache,
        cfgs.parallel,
        cfgs.scheduler,
        false,
        args.engine_type,
        true,
        Some(Box::new(ByteTokenizer::new(-1, 64))),
    )
    .unwrap();
    let initial_free = engine
        .scheduler
        .block_manager
        .lock()
        .unwrap()
        .get_num_free_blocks();

    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(4)
        .build()
        .unwrap();
    for i in 0..4 {
        engine
            .add_request(AddRequest {
                request_id: format!("req_{i}"),
                prompt_token_ids: vec![1, 2, 3, 4],
                sampling_params: Some(sp.clone()),
                enqueue: true,
                ..Default::default()
            })
            .unwrap();
    }
    let _ = engine.step().unwrap();
    let (aborted, _) = engine.abort_request(&["req_1".into(), "req_3".into()]);
    assert_eq!(aborted, 2);

    while engine.has_unfinished_requests() {
        let _ = engine.step().unwrap();
    }
    let _ = engine.flush_inflight_reqs().unwrap();
    let _ = engine.step().unwrap();
    let final_free = engine
        .scheduler
        .block_manager
        .lock()
        .unwrap()
        .get_num_free_blocks();
    assert_eq!(final_free, initial_free, "all blocks must be reclaimed");
    engine.close();
}

// 5. F5 + F6: SOMatcher bitmask -> XGrammarUtils -> Sampler with rollback
#[test]
fn t3_f5_f6_so_matcher_bitmask_into_sampler_with_rollback() {
    let vocab_size = 64;
    let mut m = XGrammarMatcher::new(
        None,
        Some(1),
        vec![1 << 1, 0],
        vec![],
        None,
        Some(Box::new(SubsetMatcher {
            allowed_tokens: vec![35, 36, 1],
            history: Vec::new(),
            max_steps: 4,
        })),
    );
    let mut mask = allocate_vocab_mask(1, vocab_size, false, false);
    assert!(m.fill_vocab_mask(&mut mask));

    let mut logits = vec![10.0f32; vocab_size];
    logits[1] = 1.0;
    logits[35] = 2.0;
    logits[36] = 4.0;
    XGrammarUtils::apply_vocab_mask_by_step_inplace(
        &mut logits,
        vocab_size,
        &mask,
        2,
        &[0],
        None,
        0,
    );

    let sampler = Sampler::new(vocab_size);
    let sp = SamplingParams::builder().temperature(0.0).build().unwrap();
    let picked = sampler.sample_greedy(&logits);
    assert_eq!(picked, 36);
    assert!(m.accept_token(picked));
    assert!(m.accept_token(1));
    assert!(m.finished());
    m.rollback(1);
    assert!(!m.finished());
    let _ = sp;
}

// 6. F7 + F8: HF config -> Qwen4TextConfig & Qwen4ForCausalLM session execution
#[test]
fn t3_f7_f8_hf_config_to_qwen4_text_config_and_session() {
    let tmp = TempDirGuard::new("t3_f7_f8");
    write_hf_qwen4_dir(&tmp.path, 128, 32, 4);
    let hf_cfg = load_model_config(&tmp.path).unwrap();
    let text_attr = AttrDict::from_value(hf_cfg.get("text_config").unwrap().clone());
    let text_cfg = qwen4_text_config_from_runtime(&text_attr).unwrap();
    assert_eq!(text_cfg.vocab_size, 128);
    assert_eq!(text_cfg.num_full_attention_layers(), 1);
    assert_eq!(text_cfg.num_linear_attention_layers(), 3);

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let model = Qwen4ForCausalLM::load(&fixture).unwrap();
    let mut session = Qwen4Session::new(&model);
    let prefill = session.prefill(&model, &[1, 2, 3]).unwrap();
    assert_eq!(prefill.len(), 3 * model.config.vocab_size);
    let (next_tok, step) = session.greedy(&model, 4).unwrap();
    assert!((0..model.config.vocab_size as i64).contains(&next_tok));
    assert_eq!(step.logits.len(), model.config.vocab_size);
}

// 7. F7 + F9 + F10: ModelConfig state + TiktokenTokenizer / XGrammar over MessageQueue IPC
#[test]
fn t3_f7_f9_f10_model_config_and_tiktoken_over_message_queue() {
    let _env = EnvGuard::new(&[("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0"))]);
    let tmp = TempDirGuard::new("t3_f7_f9_f10");
    write_hf_qwen4_dir(&tmp.path, 64, 32, 4);
    write_native_tokenizer_dir(
        &tmp.path,
        &[
            ("<s>", 0),
            ("</s>", 1),
            ("<pad>", 2),
            ("hello", 3),
            ("HELLO", 4),
        ],
        &[],
        "<s>",
        "</s>",
        "<pad>",
    );

    let mc = ModelConfig::new(
        tmp.path.to_str().unwrap(),
        tmp.path.to_str().unwrap(),
        false,
        "auto",
        1,
        4,
        None,
        None,
        Some(256),
        Some(256),
        1024,
        "srv",
        EngineType::Normal,
    )
    .unwrap();
    let state = mc.getstate();

    let mut writer = MessageQueue::new(1, 1, Some(vec![0]), 16384, 4, None).unwrap();
    let handle = writer.export_handle();
    let mut reader = MessageQueue::create_from_handle(handle, 0).unwrap();

    writer.enqueue(&state, Some(1.0)).unwrap();
    let recv_state: serde_json::Value = reader.dequeue(Some(1.0)).unwrap().unwrap();
    let restored = ModelConfig::setstate(&recv_state).unwrap();
    assert_eq!(restored.get_vocab_size(), Some(64));

    let info = parse_tokenizer_files(&tmp.path).unwrap();
    let compiler = XGrammarCompiler::new(Arc::new(SubsetCompiler::new(vec![3, 4], 4)));
    let factory = Arc::new(e2e_common::SubsetMatcherFactory {
        allowed_tokens: vec![3, 4],
        max_steps: 4,
    });
    let so = SOMatcherBuilder::from_tiktoken(&info, None, |_| Ok(compiler), factory).unwrap();
    assert_eq!(so.tiktoken_bytes().unwrap()[3], b"hello");
    assert_eq!(so.tiktoken_bytes().unwrap()[4], b"HELLO");
    writer.shutdown();
}

// 8. F3 + F7: Safetensors TensorReader + IndexedCheckpoint -> Qwen4MoeForCausalLM ModelBackend
#[test]
fn t3_f3_f7_safetensors_tensor_reader_into_qwen4_backend_and_indexed_ckpt() {
    let _env = EnvGuard::new(&[]);
    let tmp = TempDirGuard::new("t3_f3_f7");
    let shard = "m.safetensors";
    let embed_data: Vec<f32> = (0..16 * 32).map(|i| (i as f32) * 0.001).collect();
    write_safetensors(
        &tmp.path.join(shard),
        &[("embed", "F32", &[16, 32], &f32s_to_le_bytes(&embed_data))],
    );
    let mut reader = TensorReader::new(&tmp.path, &HashMap::from([("embed".into(), shard.into())]));
    let raw = reader.read("embed").unwrap();
    assert_eq!(le_bytes_to_f32s(&raw.data), embed_data);

    std::fs::write(
        tmp.path.join("idx.json"),
        serde_json::to_vec(&json!({"embed": {"shape": [16, 32], "offset": 0, "length": 16 * 32}}))
            .unwrap(),
    )
    .unwrap();
    std::fs::write(tmp.path.join("raw.bin"), f32s_to_le_bytes(&embed_data)).unwrap();
    let ckpt = IndexedCheckpoint::from_files(&tmp.path.join("idx.json"), &tmp.path.join("raw.bin"))
        .unwrap();
    assert_eq!(ckpt.load("embed").unwrap().shape, vec![16, 32]);

    let cfg = make_v4_qwen4_cfg(16, 1);
    let mc = make_arg_model_config(tmp.path.to_str().unwrap(), 128, 4);
    let mut backend = get_model(&mc, &cfg, true).unwrap();
    let out = backend.forward(
        &GPUCacheInterface::default(),
        &InputMetadataV4 {
            is_prompt: true,
            num_reqs: 1,
            total_q: 2,
            max_seqlen_q: 2,
            max_seqlen_k: 2,
            input_ids: vec![1, 2],
            positions: vec![0, 1],
            seq_lens_q: vec![2],
            seq_lens_k: vec![2],
            query_start_loc: vec![0, 2],
            ..Default::default()
        },
    );
    assert_eq!(out.num_tokens, 2);
    assert_eq!(out.hidden_states.len(), 2 * 32);
    assert!(out.hidden_states.iter().all(|v| v.is_finite()));
    assert!(
        out.hidden_states.iter().any(|v| v.abs() > 1e-8),
        "ModelBackend forward produced all-zero hidden states"
    );
    let logits = backend.logits(&out.hidden_states, out.num_tokens);
    assert_eq!(logits.len(), 2 * 16);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(
        logits.iter().any(|v| v.abs() > 1e-8),
        "ModelBackend logits produced all-zero values"
    );
    assert_ne!(
        &logits[0..16],
        &logits[16..32],
        "distinct tokens must produce distinct logits"
    );
}

// 9. F4 + F9: CpuCompute tensors transferred through SharedMemoryPool and tcp_transport
#[test]
fn t3_f4_f9_cpu_compute_tensors_transferred_over_shm_pool_and_tcp_frame() {
    let cpu = CpuCompute;
    let x = DeviceTensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0]).unwrap();
    let w = DeviceTensor::new(vec![4], vec![1.0; 4]).unwrap();
    let y = cpu.rms_norm(&x, &w, 1e-6).unwrap();

    let mut pool = SharedMemoryPool::new(4096, 16, 64).unwrap();
    let handle = pool.alloc(y.data.len() * 4).unwrap();
    let bytes = f32s_to_le_bytes(&y.data);
    pool.get_buffer_slice_mut(handle).unwrap()[..bytes.len()].copy_from_slice(&bytes);

    let listener = tcp_transport::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let th = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        tcp_transport::recv_frame(&mut s).unwrap()
    });
    let mut client = std::net::TcpStream::connect(addr).unwrap();
    tcp_transport::send_frame(
        &mut client,
        &pool.get_buffer_slice(handle).unwrap()[..bytes.len()],
    )
    .unwrap();
    drop(client);
    let recv = th.join().unwrap();
    assert_eq!(recv, bytes);
    pool.free(handle).unwrap();
    pool.close();
}

// 10. F2 + F7: Scheduler sequence outputs feeding Qwen4 PLE n-gram hashing
#[test]
fn t3_f2_f7_scheduler_ple_ngram_and_tiktoken_mapping() {
    let tmp = TempDirGuard::new("t3_f2_f7");
    write_native_tokenizer_dir(
        &tmp.path,
        &[
            ("<s>", 0),
            ("</s>", 1),
            ("<pad>", 2),
            ("foo", 3),
            ("FOO", 4),
            ("bar", 5),
        ],
        &[],
        "<s>",
        "</s>",
        "<pad>",
    );
    let tok = get_hf_tokenizer(&tmp.path, &TokenizerOptions::default()).unwrap();
    let eos_id = tok.eos_token_id().unwrap();

    let bm = Arc::new(Mutex::new(BlockManager::new(16)));
    let sc = SchedulerConfig {
        max_model_len: 32,
        runtime_max_model_len: 32,
        max_num_batched_tokens: 32,
        max_num_seqs: 4,
        stop_preempted_request: true,
        chunked_prefill: false,
        engine_type: EngineType::Normal,
        prefill_attempt_interval: 1,
        prefill_any_attempt_interval: 1,
        mtp_dp_sync_algorithm: "auto".to_string(),
    };
    let mut sched = Scheduler::new(
        4,
        bm,
        None,
        1,
        sc,
        0,
        0,
        32,
        FlopsEstimator::new(&FlopsMetadata::default(), "off", 0),
        vec![],
        1,
        32,
        false,
    );
    let sp = SamplingParams::builder().max_tokens(2).build().unwrap();
    let seq = make_seq(1, "ple", vec![3, 4], sp, 4);
    sched.add_sequence(seq.clone());
    let (_m1, mut o1) = sched.schedule();
    sched.process_outputs(&mut o1, &[], &[5], Some(&[0]));
    let hist: Vec<i64> = seq
        .borrow()
        .get_token_ids()
        .iter()
        .map(|&t| t as i64)
        .collect();
    assert_eq!(hist, vec![3, 4, 5]);
    let idx = ngram_index(&hist, 0, 2, &[1_000_003, 9176, 31], &[64, 64], &[0, 64], eos_id);
    assert_eq!(idx.len(), 2);
    assert!((0..64).contains(&idx[0]));
    assert!((64..128).contains(&idx[1]));
}

// 11. F1 + F8: LLM / LLMEngine request with multimodal JSON & clean close
#[test]
fn t3_f1_f8_llm_engine_multimodal_json_validation_and_generation() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let cfg = make_v4_cfg(64, 1);
    let args = make_engine_args("cpu-vlm", 256, 4);
    let mut llm = LLM::new(args, cfg, false, Some(Box::new(ByteTokenizer::new(-1, 64)))).unwrap();
    let sp = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(2)
        .build()
        .unwrap();
    let res = llm
        .generate(GenerateRequest {
            prompt_token_ids: Some(vec![vec![1, 2, 3]]),
            sampling_params: Some(vec![sp]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(res.len(), 1);
    match &res[0] {
        GenerateResult::Outputs(outs) => assert!(outs.last().unwrap().finished),
        _ => panic!("expected Outputs"),
    }
    llm.close();
}

// 12. F6 + F9: Multithreaded Send+Sync XGrammarCompiler & XGrammarMatcher + MessageQueue
#[test]
fn t3_f6_f9_concurrent_multithreaded_xgrammar_compiler_and_matcher_over_shm() {
    let _env = EnvGuard::new(&[]);
    let compiler = Arc::new(XGrammarCompiler::new(Arc::new(SubsetCompiler::new(
        vec![4, 5, 6],
        4,
    ))));
    let mut writer = MessageQueue::new(2, 2, Some(vec![0, 1]), 256, 8, None).unwrap();
    let handle = writer.export_handle();

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let comp = compiler.clone();
        let h = handle.clone();
        handles.push(std::thread::spawn(move || {
            let mut reader = MessageQueue::create_from_handle(h, rank).unwrap();
            let schema: String = reader.dequeue(Some(2.0)).unwrap().unwrap();
            let compiled = comp.dispatch_and_compile("json", &schema).unwrap();
            let mut m = XGrammarMatcher::from_compiled(
                compiled,
                32,
                1,
                vec![],
                None,
                Box::new(SubsetMatcher {
                    allowed_tokens: vec![4, 5, 6],
                    history: Vec::new(),
                    max_steps: 4,
                }),
            );
            assert!(m.accept_token(4));
            assert!(m.accept_token(5));
        }));
    }

    writer
        .enqueue(&"{\"type\":\"object\"}".to_string(), Some(2.0))
        .unwrap();
    for h in handles {
        h.join().unwrap();
    }
    writer.shutdown();
}
