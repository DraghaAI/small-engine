//! Tier 4: Opaque-Box Real-World Multi-Feature Application Scenarios (5 scenarios).
//!
//! Exercises full end-to-end inference, multimodal VLM, distributed IPC, prefix-forking,
//! and high-churn continuous batching workloads through public `dragha_engine::*` APIs.

#[path = "e2e_common.rs"]
mod e2e_common;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use dragha_engine::attrdict::AttrDict;
use dragha_engine::config::ModelConfig;
use dragha_engine::device::{ComputeBackend, CpuCompute, DeviceTensor};
use dragha_engine::distributed::shm_broadcast::{tcp_transport, MessageQueue};
use dragha_engine::engine::arg_utils::ModelMetadata as ArgModelMetadata;
use dragha_engine::engine::block_manager::BlockManager;
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::flops_estimator::{FlopsEstimator, FlopsMetadata};
use dragha_engine::engine::llm_engine::{AddRequest, LLMEngine};
use dragha_engine::engine::scheduler::{clone_and_zero_states_and_blocks, Scheduler, SchedulerConfig};
use dragha_engine::engine::sequence::SequenceStatus;
use dragha_engine::hugging_face::config::qwen4_text_config_from_runtime;
use dragha_engine::hugging_face::model_config_loader::load_model_config;
use dragha_engine::hugging_face::tokenizer::{
    apply_qwen4_chat_template, get_hf_tokenizer, parse_tokenizer_files, TokenizerOptions,
};
use dragha_engine::hugging_face::weights::TensorReader;
use dragha_engine::model_executor::layers::sampler::{kernel_inputs_from_params, Sampler};
use dragha_engine::model_executor::model_metadata_utils::InputMetadataV4;
use dragha_engine::model_executor::models::qwen4::model::{Qwen4ForCausalLM, Qwen4Session};
use dragha_engine::model_executor::models::qwen4::ple::ngram_index;
use dragha_engine::perf::gemm::{gemm_nt, gemm_nt_naive, Epilogue, GemmConfig};
use dragha_engine::sampling_params::{SamplingParams, SoArgs};
use dragha_engine::structure_output::compiler::XGrammarCompiler;
use dragha_engine::structure_output::so_matcher_builder::SOMatcherBuilder;
use dragha_engine::testing::assert_close_default;
use dragha_engine::utils::MmapView;
use serde_json::json;

use e2e_common::{
    f32s_to_le_bytes, le_bytes_to_f32s, make_engine_args, make_seq, make_subset_so_builder,
    make_v4_qwen4_cfg, write_hf_qwen4_dir, write_native_tokenizer_dir, write_safetensors,
    EnvGuard, TempDirGuard,
};

/// Scenario 1: Offline batched text generation with structured JSON grammar & mixed stop criteria.
#[test]
fn t4_scenario1_offline_batched_text_generation_with_so_grammar_and_mixed_stops() {
    let _env = EnvGuard::new(&[
        ("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0")),
        ("DRAGHAENGINE_ENFORCE_EAGER", Some("1")),
        ("DRAGHAENGINE_CPU_NUM_GPU_BLOCKS", Some("64")),
        ("DRAGHAENGINE_ZERO_OVERHEAD_SCHEDULING", Some("0")),
    ]);
    let tmp = TempDirGuard::new("t4_s1");
    let mut vocab = vec![("<s>", 0), ("</s>", 1), ("<pad>", 2)];
    let tok_names: Vec<String> = (3..64).map(|i| format!("w{i}")).collect();
    for (i, s) in tok_names.iter().enumerate() {
        vocab.push((s.as_str(), (i + 3) as i64));
    }
    write_native_tokenizer_dir(&tmp.path, &vocab, &[], "<s>", "</s>", "<pad>");

    let cfg = make_v4_qwen4_cfg(512, 2);
    let mut args = make_engine_args("qwen4-s1", 256, 8);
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
        true,
        args.engine_type,
        true,
        None,
    )
    .unwrap();
    let initial_free = engine
        .scheduler
        .block_manager
        .lock()
        .unwrap()
        .get_num_free_blocks();

    let allowed = vec![15, 16, 17];
    let so_builder = make_subset_so_builder(512, 1, allowed.clone(), 8);
    engine.set_so_matcher_builder(so_builder.builder);

    let sp_greedy = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .build()
        .unwrap();
    let sp_stochastic = SamplingParams::builder()
        .temperature(0.8)
        .top_k(5)
        .top_p(0.9)
        .max_tokens(4)
        .seq_seed(Some(42))
        .build()
        .unwrap();
    let sp_so = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .so_args(SoArgs::from_value(
            &json!({"schema_type": "json", "schema": "{}"}),
        ))
        .build()
        .unwrap();

    let p0 = engine.get_tokenizer().encode("w3 w4");
    let p1 = engine.get_tokenizer().encode("w5 w6 w7");
    let p2 = engine.get_tokenizer().encode("w8");
    let p3 = engine.get_tokenizer().encode("w9 w10");

    engine
        .add_request(AddRequest {
            request_id: "0".into(),
            prompt_token_ids: p0,
            sampling_params: Some(sp_greedy),
            enqueue: true,
            ..Default::default()
        })
        .unwrap();
    engine
        .add_request(AddRequest {
            request_id: "1".into(),
            prompt_token_ids: p1,
            sampling_params: Some(sp_stochastic),
            enqueue: true,
            ..Default::default()
        })
        .unwrap();
    engine
        .add_request(AddRequest {
            request_id: "2".into(),
            prompt_token_ids: p2,
            sampling_params: Some(sp_so),
            enqueue: true,
            ..Default::default()
        })
        .unwrap();
    engine
        .add_request(AddRequest {
            request_id: "3".into(),
            prompt_token_ids: p3,
            sampling_params: Some(SamplingParams::builder().max_tokens(6).build().unwrap()),
            enqueue: true,
            ..Default::default()
        })
        .unwrap();

    let mut collected_tokens: HashMap<String, Vec<i32>> = HashMap::new();
    let mut finished_ids = HashSet::new();
    for o in engine.step().unwrap() {
        collected_tokens
            .entry(o.request_id.clone())
            .or_default()
            .push(o.token_id);
        if o.finished {
            finished_ids.insert(o.request_id.clone());
        }
    }
    let (aborted, _) = engine.abort_request(&["3".into()]);
    assert_eq!(aborted, 1);

    while engine.has_unfinished_requests() {
        for o in engine.step().unwrap() {
            collected_tokens
                .entry(o.request_id.clone())
                .or_default()
                .push(o.token_id);
            if o.finished {
                finished_ids.insert(o.request_id.clone());
            }
        }
    }
    for o in engine.flush_inflight_reqs().unwrap() {
        collected_tokens
            .entry(o.request_id.clone())
            .or_default()
            .push(o.token_id);
        if o.finished {
            finished_ids.insert(o.request_id.clone());
        }
    }
    let _ = engine.step().unwrap();

    assert!(finished_ids.contains("0"));
    assert!(finished_ids.contains("1"));
    assert!(finished_ids.contains("2"));
    assert_eq!(collected_tokens["0"].len(), 3);
    assert_eq!(collected_tokens["1"].len(), 4);
    assert!(collected_tokens["2"].iter().all(|t| allowed.contains(t)));
    let decoded = engine.get_tokenizer().decode(&collected_tokens["0"]);
    assert!(!decoded.is_empty());

    let final_free = engine
        .scheduler
        .block_manager
        .lock()
        .unwrap()
        .get_num_free_blocks();
    assert_eq!(final_free, initial_free);
    engine.close();
}

/// Scenario 2: Qwen4 config + Tiktoken + XGrammar + Qwen4Session end-to-end pipeline.
#[test]
fn t4_scenario2_qwen4_config_tiktoken_xgrammar_and_session_pipeline() {
    let _env = EnvGuard::new(&[]);
    let tmp = TempDirGuard::new("t4_s2");
    write_hf_qwen4_dir(&tmp.path, 128, 32, 4);
    let hf_cfg = load_model_config(&tmp.path).unwrap();
    let text_attr = AttrDict::from_value(hf_cfg.get("text_config").unwrap().clone());
    let text_cfg = qwen4_text_config_from_runtime(&text_attr).unwrap();
    assert_eq!(text_cfg.num_hidden_layers, 4);

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let info = parse_tokenizer_files(&fixture).unwrap();
    let tok = get_hf_tokenizer(&fixture, &TokenizerOptions::default()).unwrap();
    let prompt_str = apply_qwen4_chat_template(
        &[("user".to_string(), "hi".to_string())],
        true,
    );
    let prompt_ids = tok.encode(&prompt_str, false);
    assert!(!prompt_ids.is_empty());

    let compiler = XGrammarCompiler::new(Arc::new(e2e_common::SubsetCompiler::new(
        vec![3, 4, 5],
        4,
    )));
    let factory = Arc::new(e2e_common::SubsetMatcherFactory {
        allowed_tokens: vec![3, 4, 5],
        max_steps: 4,
    });
    let builder = SOMatcherBuilder::from_tiktoken(&info, None, |_| Ok(compiler), factory).unwrap();
    assert_eq!(builder.tiktoken_bytes().unwrap().len(), info.len());

    let model = Qwen4ForCausalLM::load(&fixture).unwrap();
    let mut session = Qwen4Session::new(&model);
    let logits = session.prefill(&model, &prompt_ids).unwrap();
    assert_eq!(logits.len(), prompt_ids.len() * model.config.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));
}

/// Scenario 3: Multi-worker distributed IPC request/output pipeline (MessageQueue + CpuCompute/GEMM + Sampler + tcp_transport).
#[test]
fn t4_scenario3_multi_worker_distributed_ipc_compute_and_tcp_stream() {
    let _env = EnvGuard::new(&[("DRAGHAENGINE_USE_NEXTN_DECODE", Some("0"))]);
    let tmp = TempDirGuard::new("t4_s3");
    write_hf_qwen4_dir(&tmp.path, 32, 16, 4);
    let mc = ModelConfig::new(
        tmp.path.to_str().unwrap(),
        tmp.path.to_str().unwrap(),
        false,
        "auto",
        1,
        4,
        None,
        None,
        Some(128),
        Some(128),
        1024,
        "dist-srv",
        EngineType::Normal,
    )
    .unwrap();
    let cfg_state = mc.getstate();

    let mut mq = MessageQueue::new(2, 2, Some(vec![0, 1]), 16384, 8, None).unwrap();
    let handle = mq.export_handle();
    let listener = tcp_transport::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let mut worker_threads = Vec::new();
    for rank in 0..2usize {
        let h = handle.clone();
        worker_threads.push(std::thread::spawn(move || {
            let mut reader = MessageQueue::create_from_handle(h, rank).unwrap();
            let state: serde_json::Value = reader.dequeue(Some(2.0)).unwrap().unwrap();
            let restored = ModelConfig::setstate(&state).unwrap();
            let vocab = restored.get_vocab_size().unwrap() as usize;

            let work_req: serde_json::Value = reader.dequeue(Some(2.0)).unwrap().unwrap();
            let step_id = work_req["step"].as_u64().unwrap() as usize;

            let cpu = CpuCompute;
            let hidden = DeviceTensor::new(
                vec![1, 16],
                (0..16)
                    .map(|i| ((i + step_id + rank) as f32) * 0.1)
                    .collect(),
            )
            .unwrap();
            let proj = DeviceTensor::new(
                vec![16, vocab],
                (0..16 * vocab)
                    .map(|i| ((i % 37) as f32 - 18.0) * 0.02)
                    .collect(),
            )
            .unwrap();
            let logits = cpu.matmul(&hidden, &proj).unwrap();

            let sampler = Sampler::new(vocab);
            let sp = SamplingParams::builder().temperature(0.0).build().unwrap();
            let sampled = sampler.decode(
                &logits.data,
                1,
                &kernel_inputs_from_params(&sp, 1, 0),
                0,
                None,
            );

            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            let msg = serde_json::to_vec(&json!({
                "rank": rank,
                "token": sampled.token_ids[0],
                "logprob": sampled.token_logprobs[0],
            }))
            .unwrap();
            tcp_transport::send_frame(&mut stream, &msg).unwrap();
        }));
    }

    mq.enqueue(&cfg_state, Some(2.0)).unwrap();
    mq.enqueue(&json!({"step": 3}), Some(2.0)).unwrap();

    let mut results = Vec::new();
    for _ in 0..2 {
        let (mut stream, _) = listener.accept().unwrap();
        let frame = tcp_transport::recv_frame(&mut stream).unwrap();
        let val: serde_json::Value = serde_json::from_slice(&frame).unwrap();
        results.push(val);
    }
    for th in worker_threads {
        th.join().unwrap();
    }
    assert_eq!(results.len(), 2);
    let mut seen_ranks = HashSet::new();
    let cpu_check = CpuCompute;
    let proj_check = DeviceTensor::new(
        vec![16, 32],
        (0..16 * 32)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.02)
            .collect(),
    )
    .unwrap();
    for r in &results {
        let rank = r["rank"].as_u64().unwrap() as usize;
        assert!(rank < 2);
        assert!(seen_ranks.insert(rank), "duplicate worker rank {rank}");
        let tok = r["token"].as_i64().unwrap();
        assert!((0..32).contains(&tok));
        let logprob = r["logprob"].as_f64().unwrap();
        assert!(logprob.is_finite() && logprob <= 0.0);

        let hidden_check = DeviceTensor::new(
            vec![1, 16],
            (0..16).map(|i| ((i + 3 + rank) as f32) * 0.1).collect(),
        )
        .unwrap();
        let logits_check = cpu_check.matmul(&hidden_check, &proj_check).unwrap();
        let expected_argmax = logits_check
            .data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(idx, _)| idx as i64)
            .unwrap();
        assert_eq!(
            tok, expected_argmax,
            "temperature=0.0 must select deterministic greedy argmax for rank {rank}"
        );
    }
    assert_eq!(seen_ranks.len(), 2);
    mq.shutdown();
}

/// Scenario 4: Prefix-forking speculative / beam-style branching workload with safetensors & MmapView.
#[test]
fn t4_scenario4_prefix_forking_speculative_branching_with_safetensors() {
    let tmp = TempDirGuard::new("t4_s4");
    let shard = "weights.safetensors";
    let w_data: Vec<f32> = (0..16 * 16)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    write_safetensors(
        &tmp.path.join(shard),
        &[(
            "lm_head.weight",
            "F32",
            &[16, 16],
            &f32s_to_le_bytes(&w_data),
        )],
    );
    {
        let view = MmapView::open(&tmp.path.join(shard)).unwrap();
        assert!(view.len() > 8);
    }
    let mut reader = TensorReader::new(
        &tmp.path,
        &HashMap::from([("lm_head.weight".into(), shard.into())]),
    );
    let lm_head = le_bytes_to_f32s(&reader.read("lm_head.weight").unwrap().data);

    let bm = Arc::new(Mutex::new(BlockManager::new(32)));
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

    let sp_parent = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(3)
        .build()
        .unwrap();
    let parent = make_seq(1, "root", vec![1, 2, 3, 4, 5], sp_parent.clone(), 4);
    sched.add_sequence(parent.clone());

    let (m1, mut o1) = sched.schedule();
    let v4 = InputMetadataV4::build(4, &m1, false, 0, 2, -1, 0);
    let block_bytes = 4 * 16 * 4;
    let mut raw_blocks = vec![0u8; 32 * block_bytes];
    for &slot in &v4.slot_mapping {
        let base = (slot as usize) * (16 * 4);
        for d in 0..16 {
            raw_blocks[base + d * 4..base + (d + 1) * 4]
                .copy_from_slice(&0.25f32.to_le_bytes());
        }
    }
    sched.process_outputs(&mut o1, &[], &[7], Some(&[0]));
    let free_after_prefill = bm.lock().unwrap().get_num_free_blocks();
    assert!(free_after_prefill < 31);

    let sp_b1 = SamplingParams::builder()
        .temperature(0.0)
        .max_tokens(2)
        .build()
        .unwrap();
    let sp_b2 = SamplingParams::builder()
        .temperature(1.0)
        .top_p(0.8)
        .seq_seed(Some(2026))
        .max_tokens(2)
        .build()
        .unwrap();

    let b1 = sched.fork_seq(
        &parent,
        None,
        "greedy_branch".into(),
        sp_b1.clone(),
        None,
        7,
        -1,
        2,
        1.0,
    );
    let b2 = sched.fork_seq(
        &parent,
        None,
        "sampled_branch".into(),
        sp_b2.clone(),
        None,
        7,
        -1,
        3,
        2.0,
    );
    assert_eq!(b1.borrow().schedule.branch_id, "greedy_branch");
    assert_eq!(b2.borrow().schedule.branch_id, "sampled_branch");
    assert_eq!(
        b1.borrow().cache.block_table,
        parent.borrow().cache.block_table
    );
    assert_eq!(
        b2.borrow().cache.block_table,
        parent.borrow().cache.block_table
    );
    assert_eq!(
        bm.lock().unwrap().get_num_free_blocks(),
        free_after_prefill,
        "fork_seq pins shared blocks without allocating new ones"
    );

    let (_m2, o2) = sched.schedule();
    assert!(!o2.clone_blocks.is_empty());
    assert!(o2.clone_blocks.len().is_multiple_of(2));
    assert!(
        bm.lock().unwrap().get_num_free_blocks() < free_after_prefill,
        "CoW branching must allocate new blocks"
    );

    let (rs, rb) = clone_and_zero_states_and_blocks(
        &mut [],
        &mut raw_blocks,
        &[],
        &o2.clone_blocks,
        &[],
        0,
        block_bytes,
    );
    assert!(rs.is_empty());
    assert_eq!(rb.len(), o2.clone_blocks.len() / 2);
    for (i, &pair) in o2.clone_blocks.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(rb[i], pair[0]);
        let src = pair[0] as usize;
        let dst = pair[1] as usize;
        if dst != 0 {
            let src_slice = &raw_blocks[src * block_bytes..(src + 1) * block_bytes];
            let dst_slice = &raw_blocks[dst * block_bytes..(dst + 1) * block_bytes];
            assert!(
                src_slice.iter().any(|&b| b != 0),
                "source KV block must contain non-zero prefix data"
            );
            assert_eq!(
                dst_slice, src_slice,
                "cloned destination KV block bytes must match source block"
            );
        }
    }

    // Reclaim forked sequences and CoW-released blocks; verify full BlockManager accounting.
    sched.free_seq(&mut b1.borrow_mut());
    sched.free_seq(&mut b2.borrow_mut());
    sched.free_seq(&mut parent.borrow_mut());
    let rb_usize: Vec<usize> = rb.iter().map(|&id| id as usize).collect();
    bm.lock().unwrap().free_blocks_nolock(&rb_usize);
    assert_eq!(bm.lock().unwrap().get_num_free_blocks(), 31);
    bm.lock().unwrap().reset();

    // Project a hidden vector with loaded lm_head and verify branch sampling independence
    let hidden = vec![0.5f32; 16];
    let mut logits = vec![0.0f32; 16];
    gemm_nt(
        &hidden,
        &lm_head,
        &mut logits,
        None,
        1,
        16,
        16,
        Epilogue::default(),
        GemmConfig::default(),
    )
    .unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(logits.iter().any(|v| v.abs() > 1e-8));
    let expected_greedy = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(idx, _)| idx as i32)
        .unwrap();

    let sampler = Sampler::new(16);
    let out_b1 = sampler.decode(
        &logits,
        1,
        &kernel_inputs_from_params(&sp_b1, 1, 0),
        0,
        None,
    );
    let out_b1_repeat = sampler.decode(
        &logits,
        1,
        &kernel_inputs_from_params(&sp_b1, 1, 0),
        0,
        None,
    );
    assert_eq!(out_b1.token_ids[0], expected_greedy);
    assert_eq!(out_b1_repeat.token_ids[0], expected_greedy);
    assert!(out_b1.token_logprobs[0].is_finite());

    let out_b2 = sampler.decode(
        &logits,
        1,
        &kernel_inputs_from_params(&sp_b2, 1, 0),
        0,
        None,
    );
    let out_b2_repeat = sampler.decode(
        &logits,
        1,
        &kernel_inputs_from_params(&sp_b2, 1, 0),
        0,
        None,
    );
    assert_eq!(out_b2.token_ids[0], out_b2_repeat.token_ids[0]);
    assert!(out_b2.token_logprobs[0].is_finite());
    assert!((0..16).contains(&out_b2.token_ids[0]));

    let mut saw_non_greedy = false;
    for seed in 1..32u64 {
        let sp_alt = SamplingParams::builder()
            .temperature(1.0)
            .top_p(0.8)
            .seq_seed(Some(seed))
            .max_tokens(2)
            .build()
            .unwrap();
        let alt = sampler.decode(
            &logits,
            1,
            &kernel_inputs_from_params(&sp_alt, 1, 0),
            0,
            None,
        );
        if alt.token_ids[0] != expected_greedy {
            saw_non_greedy = true;
            break;
        }
    }
    assert!(
        saw_non_greedy,
        "stochastic top_p branch must diverge from greedy branch across seeds"
    );
}

/// Scenario 5: High-churn continuous batching + preemption + Qwen4 PLE n-gram hashing + GEMM epilogue.
#[test]
fn t4_scenario5_high_churn_continuous_batching_preemption_ple_and_gemm() {
    let tmp = TempDirGuard::new("t4_s5");
    let mut vocab = vec![("<s>", 0), ("</s>", 1), ("<pad>", 2)];
    let words: Vec<String> = (3..32).map(|i| format!("Word{i}")).collect();
    for (i, w) in words.iter().enumerate() {
        vocab.push((w.as_str(), (i + 3) as i64));
    }
    write_native_tokenizer_dir(&tmp.path, &vocab, &[], "<s>", "</s>", "<pad>");
    let tok = get_hf_tokenizer(&tmp.path, &TokenizerOptions::default()).unwrap();
    let eos_id = tok.eos_token_id().unwrap();
    let ple_idx = ngram_index(
        &[3, 4, 5, 6],
        0,
        3,
        &[1_000_003, 9176, 31],
        &[64, 64],
        &[0, 64],
        eos_id,
    );
    assert_eq!(ple_idx.len(), 2);

    for &stop_preempted in &[false, true] {
        let num_blocks = 12usize; // 11 usable blocks (block 0 reserved) -> forces preemption!
        let bm = Arc::new(Mutex::new(BlockManager::new(num_blocks)));
        let sc = SchedulerConfig {
            max_model_len: 32,
            runtime_max_model_len: 32,
            max_num_batched_tokens: 32,
            max_num_seqs: 6,
            stop_preempted_request: stop_preempted,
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

        let mut seqs = Vec::new();
        for i in 0..25 {
            let prompt_len = 3 + (i % 5);
            let max_tok = 2 + (i % 3);
            let sp = SamplingParams::builder()
                .temperature(0.0)
                .max_tokens(max_tok)
                .build()
                .unwrap();
            let prompt: Vec<i32> = (0..prompt_len).map(|j| 3 + ((i + j) % 20)).collect();
            let s = make_seq(i as i64, &format!("churn_{i}"), prompt, sp, 4);
            seqs.push(s.clone());
            sched.add_sequence(s);
        }

        let mut steps = 0usize;
        while sched.has_unfinished_seqs() {
            steps += 1;
            assert!(steps < 500, "churn loop exceeded 500 steps");
            let (metas, mut out) = sched.schedule();
            for s in out.finished_seqs.iter().chain(out.ignored_seqs.iter()) {
                sched.free_seq(&mut s.borrow_mut());
            }

            // Verify BlockManager accounting invariant: free + unique_allocated == num_blocks - 1
            let mut allocated_set = HashSet::new();
            for s in &seqs {
                let b = s.borrow();
                for &blk in &b.cache.block_table {
                    allocated_set.insert(blk);
                }
            }
            let free_now = bm.lock().unwrap().get_num_free_blocks();
            assert_eq!(free_now + allocated_set.len(), num_blocks - 1);

            if !metas.is_empty() {
                let n = out.seqlens_q.len();
                let next_toks: Vec<i32> =
                    metas.iter().map(|m| 4 + (m.seq_id as i32 % 10)).collect();
                let zeros = vec![0i32; n];
                sched.process_outputs(&mut out, &[], &next_toks, Some(&zeros));
            }
        }
        // Final drain check
        let (_m_end, o_end) = sched.schedule();
        for s in o_end.finished_seqs.iter().chain(o_end.ignored_seqs.iter()) {
            sched.free_seq(&mut s.borrow_mut());
        }
        assert_eq!(bm.lock().unwrap().get_num_free_blocks(), num_blocks - 1);
        assert!(seqs.iter().all(|s| {
            let st = s.borrow().schedule.status;
            st >= SequenceStatus::FinishedStopped
        }));
    }

    // Verify GEMM epilogue numerical accuracy as part of compute verification
    static BIAS: [f32; 8] = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
    let a: Vec<f32> = (0..5 * 9).map(|i| (i as f32) * 0.1).collect();
    let b: Vec<f32> = (0..8 * 9).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let mut d = vec![0.0f32; 5 * 8];
    let mut d_ref = vec![0.0f32; 5 * 8];
    gemm_nt(
        &a,
        &b,
        &mut d,
        None,
        5,
        9,
        8,
        Epilogue {
            alpha: 1.0,
            beta: 0.0,
            bias: Some(&BIAS),
            relu: true,
        },
        GemmConfig::default(),
    )
    .unwrap();
    gemm_nt_naive(&a, &b, &mut d_ref, None, 5, 9, 8);
    for r in 0..5 {
        for c in 0..8 {
            d_ref[r * 8 + c] = (d_ref[r * 8 + c] + BIAS[c]).max(0.0);
        }
    }
    assert_close_default(
        &d.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &d_ref.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        "scenario5_gemm_epilogue",
    );
}
