//! CPU-executable integration coverage for Qwen4-35B-A3B-FP8 components:
//! - [`Qwen4FlopsMetadata`] 3:1 GDN/QSA + MoE + HC + PLE analytical breakdown
//! - [`ArchitectureMode::HybridGdnQsa`] ServeCast adaptation & capped-2048 decode
//! - [`PleHostTable`] 128-shard addressing, 2 KB/token FP8 gather & GPU toggle
//! - [`CudaGraphRunner`] Qwen4 bucket schedule & 256B-aligned [`DecodeWorkspaceArena`]
//! - [`ModelBackend::try_forward_for_serving`] zero-D2H serving + selected logits

use std::path::Path;

use dragha_engine::engine::arg_utils::ModelConfig;
use dragha_engine::engine::engine_type::EngineType;
use dragha_engine::engine::flops_estimator::Qwen4FlopsMetadata;
use dragha_engine::engine::servecast::advisor::{
    hardware_from_sku, model_from_attrdict, ArchitectureMode, PrecisionConfig, StoragePrecision,
};
use dragha_engine::engine::servecast::{HardwareParams, TimingCoefficients};
use dragha_engine::environ::Envs;
use dragha_engine::hugging_face::model_config_loader::load_hf_model_config;
use dragha_engine::hugging_face::weights::{
    PleHostBuffer, PleHostTable, PLE_DEFAULT_BYTES_PER_TOKEN, PLE_HOST_ALIGNMENT,
};
use dragha_engine::model_executor::model_loader::get_model;
use dragha_engine::model_executor::model_metadata_utils::InputMetadataV4;
use dragha_engine::model_executor::models::qwen4::config::Qwen4TextConfig;
use dragha_engine::worker::cache_engine::GPUCacheInterface;
use dragha_engine::worker::cuda_graph_runner::{
    build_qwen4_graph_batch_sizes, CudaGraphRunner, DecodeWorkspaceArena, ARENA_ALIGN_BYTES,
    QWEN4_CAPTURE_BUCKETS,
};

#[test]
fn qwen4_flops_metadata_models_hybrid_components_and_sparse_bypass() {
    let default_meta = Qwen4FlopsMetadata::default();
    assert_eq!(default_meta.num_gdn_layers, 30);
    assert_eq!(default_meta.num_qsa_layers, 10);
    assert_eq!(default_meta.num_moe_layers, 40);
    assert_eq!(default_meta.num_hc_projections, 80);
    assert_eq!(default_meta.num_ple_layers, 1);

    let cfg_meta = Qwen4FlopsMetadata::from_qwen4_config(&Qwen4TextConfig::default());
    assert_eq!(cfg_meta, default_meta);

    let dense_decode = cfg_meta.estimate_decode_step(4, 1024);
    let bypass_edge = cfg_meta.estimate_decode_step(4, 2048);
    let sparse_8k = cfg_meta.estimate_decode_step(4, 8192);
    let sparse_32k = cfg_meta.estimate_decode_step(4, 32_768);

    for cost in [&dense_decode, &bypass_edge, &sparse_8k, &sparse_32k] {
        assert!(cost.gdn.flops > 0 && cost.gdn.hbm_bytes > 0);
        assert!(cost.qsa.flops > 0 && cost.qsa.hbm_bytes > 0);
        assert!(cost.moe.flops > 0 && cost.moe.hbm_bytes > 0);
        assert!(cost.hc.flops > 0 && cost.hc.hbm_bytes > 0);
        assert!(cost.ple.flops > 0 && cost.ple.hbm_bytes > 0);
        assert_eq!(
            cost.total_flops(),
            cost.gdn.flops + cost.qsa.flops + cost.moe.flops + cost.hc.flops + cost.ple.flops
        );
    }

    // GDN state + MoE + HC + PLE decode costs stay constant with context length.
    assert_eq!(dense_decode.gdn, sparse_32k.gdn);
    assert_eq!(dense_decode.moe, sparse_32k.moe);
    assert_eq!(dense_decode.hc, sparse_32k.hc);
    assert_eq!(dense_decode.ple, sparse_32k.ple);

    // Above 2048 tokens, QSA switches from dense bypass to capped-2048 + indexer reads.
    assert!(bypass_edge.qsa.hbm_bytes > dense_decode.qsa.hbm_bytes);
    assert!(sparse_32k.qsa.hbm_bytes > sparse_8k.qsa.hbm_bytes);

    let prefill = cfg_meta.estimate_prefill_step(4096);
    assert!(prefill.total_flops() > sparse_8k.total_flops());
}

#[test]
fn servecast_hybrid_gdn_qsa_architecture_mode_and_capped_decode() {
    let fixture_cfg_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny_qwen4/config.json");
    let attr_cfg = load_hf_model_config(&fixture_cfg_path).expect("load tiny_qwen4 config.json");

    let adaptation = model_from_attrdict(&attr_cfg, PrecisionConfig::uniform(StoragePrecision::Bf16))
        .expect("adapt tiny_qwen4 into ServeCast");
    assert_eq!(adaptation.architecture, ArchitectureMode::HybridGdnQsa);
    let hybrid = adaptation
        .hybrid
        .as_ref()
        .expect("HybridGdnQsa must populate HybridGdnQsaShape");
    assert_eq!(hybrid.num_gdn_layers, 3);
    assert_eq!(hybrid.num_qsa_layers, 1);
    assert_eq!(hybrid.qsa_budget_tokens, 16);

    let hw: HardwareParams =
        hardware_from_sku("h100-sxm", StoragePrecision::Bf16, None, vec![1, 4, 8, 16]).unwrap();
    let pred = adaptation
        .build_predictor(hw, TimingCoefficients::default(), None)
        .expect("build HybridGdnQsa ServeCast predictor");

    let ctx_16 = hybrid
        .decode_bytes_for_request(&adaptation.params, 16)
        .unwrap();
    let ctx_1024 = hybrid
        .decode_bytes_for_request(&adaptation.params, 1024)
        .unwrap();
    let ctx_4096 = hybrid
        .decode_bytes_for_request(&adaptation.params, 4096)
        .unwrap();
    assert!(ctx_1024 >= ctx_16);
    // Above the 16-token QSA budget, only compressed indexer-K grows (much slower than dense KV).
    assert!(ctx_4096 > ctx_1024);

    let curve_16 = pred.decode_perf_curve(&[1, 4, 8, 16], 16).unwrap();
    let curve_4096 = pred.decode_perf_curve(&[1, 4, 8, 16], 4096).unwrap();
    assert_eq!(curve_16.len(), 4);
    assert_eq!(curve_4096.len(), 4);
    assert!(curve_4096[0].1 >= curve_16[0].1);
}

#[test]
fn ple_host_table_128_shard_addressing_and_gather() {
    let num_shards = 128usize;
    let rows_per_shard = 4usize;
    let row_bytes = PLE_DEFAULT_BYTES_PER_TOKEN; // 16 heads * 128 B = 2048 B
    let total_rows = num_shards * rows_per_shard;

    let mut buffer = PleHostBuffer::new_host_aligned(total_rows * row_bytes);
    assert!(!buffer.is_pinned());
    assert_eq!(buffer.as_ptr() as usize % PLE_HOST_ALIGNMENT, 0);

    let scales: Vec<f32> = (0..num_shards).map(|s| 0.25 + s as f32 * 0.01).collect();
    for idx in 0..total_rows {
        let start = idx * row_bytes;
        let tag = (idx % 251) as u8;
        buffer[start..start + row_bytes].fill(tag);
        buffer[start] = (idx / rows_per_shard) as u8;
        buffer[start + 1] = (idx % rows_per_shard) as u8;
    }

    let mut table = PleHostTable::from_host_parts(
        [total_rows, row_bytes],
        buffer,
        scales.clone(),
        rows_per_shard,
        false,
    )
    .expect("construct 128-shard PleHostTable");

    assert_eq!(table.num_shards(), 128);
    assert_eq!(table.rows_per_shard(), rows_per_shard);
    assert_eq!(table.row_bytes(), row_bytes);
    assert!(!table.is_gpu_resident());
    assert_eq!(table.device_ptr(), None);

    // Addressing contract: shard = idx / rows_per_shard, row = idx % rows_per_shard.
    assert_eq!(table.resolve_row_address(0).unwrap(), (0, 0));
    assert_eq!(table.resolve_row_address(511).unwrap(), (127, 3));
    assert_eq!(table.scale_for_row(511), Some(scales[127]));
    assert!(table.resolve_row_address(-1).is_err());
    assert!(table.resolve_row_address(total_rows as i64).is_err());

    let indices = [0i64, 17, 259, 511];
    let mut gathered = vec![0u8; indices.len() * row_bytes];
    let written = table
        .gather_rows_fp8(&indices, &mut gathered)
        .expect("gather 4 PLE rows");
    assert_eq!(written, indices.len() * row_bytes);
    for (pos, &idx) in indices.iter().enumerate() {
        let row = &gathered[pos * row_bytes..(pos + 1) * row_bytes];
        assert_eq!(row[0], (idx as usize / rows_per_shard) as u8);
        assert_eq!(row[1], (idx as usize % rows_per_shard) as u8);
        assert_eq!(row[2], (idx as usize % 251) as u8);
    }

    // Host-resident mode returns Ok(false) from stage_h2d_async without touching CUDA.
    assert!(!table.stage_h2d_async(std::ptr::null_mut()).unwrap());
}

#[test]
fn cuda_graph_runner_qwen4_arena_and_bucket_staging() {
    let prev_graph = std::env::var_os("DRAGHAENGINE_CUDA_GRAPH");
    let prev_eager = std::env::var_os("DRAGHAENGINE_ENFORCE_EAGER");
    std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
    std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", "0");
    Envs::refresh_cache();

    assert!(CudaGraphRunner::is_enabled());
    assert_eq!(QWEN4_CAPTURE_BUCKETS, &[1, 2, 4, 8, 16, 24, 32, 48, 64]);
    assert_eq!(
        build_qwen4_graph_batch_sizes(40),
        vec![1, 2, 4, 8, 16, 24, 32, 40]
    );

    let runner = CudaGraphRunner::new_qwen4(64, true);
    assert_eq!(runner.batch_sizes, QWEN4_CAPTURE_BUCKETS);

    let arena = DecodeWorkspaceArena::for_qwen4_decode(
        64, 2048, 4, 16, 256, 8, 512, 1024, 4096,
    )
    .expect("plan Qwen4 decode workspace arena");
    assert!(arena.capacity_bytes() > 0);
    assert_eq!(arena.used_bytes(), arena.capacity_bytes());
    for slice in arena.slices() {
        assert_eq!(
            slice.offset % ARENA_ALIGN_BYTES,
            0,
            "slice {} not 256B aligned",
            slice.name
        );
    }
    assert!(arena.find_slice("hc_hidden").is_some());
    assert!(arena.find_slice("qsa_split_kv_scratch").is_some());
    assert!(arena.find_slice("moe_act_scratch").is_some());
    assert!(arena.find_slice("logits_fp32").is_some());

    match prev_graph {
        Some(v) => std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", v),
        None => std::env::remove_var("DRAGHAENGINE_CUDA_GRAPH"),
    }
    match prev_eager {
        Some(v) => std::env::set_var("DRAGHAENGINE_ENFORCE_EAGER", v),
        None => std::env::remove_var("DRAGHAENGINE_ENFORCE_EAGER"),
    }
    Envs::refresh_cache();
}

#[test]
fn qwen4_try_forward_for_serving_zero_d2h_and_selected_logits() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4");
    let cfg = load_hf_model_config(&fixture.join("config.json")).expect("load config.json");
    let mc = ModelConfig::new(
        fixture.to_str().unwrap(),
        fixture.to_str().unwrap(),
        false,
        "auto",
        0,
        4,
        None,
        None,
        Some(256),
        Some(256),
        0,
        "tiny-qwen4",
        EngineType::Normal,
    )
    .expect("valid ModelConfig");

    let mut serving_model = get_model(&mc, &cfg, false).expect("load Qwen4CpuBackend");
    let mut full_model = get_model(&mc, &cfg, false).expect("load reference Qwen4CpuBackend");
    assert_eq!(serving_model.backend_name(), "qwen4-cpu");

    let cache = GPUCacheInterface::default();
    let md = InputMetadataV4 {
        is_prompt: true,
        num_reqs: 1,
        total_q: 3,
        max_seqlen_q: 3,
        max_seqlen_k: 3,
        input_ids: vec![5, 6, 7],
        positions: vec![0, 1, 2],
        seq_lens_q: vec![3],
        seq_lens_k: vec![3],
        query_start_loc: vec![0, 3],
        block_tables: vec![0],
        max_num_blocks: 1,
        context_lens: vec![3],
        slot_mapping: vec![0, 1, 2],
        state_ids: vec![0],
        ..Default::default()
    };

    let serving_out = serving_model
        .try_forward_for_serving(&cache, &md)
        .expect("try_forward_for_serving");
    assert!(
        serving_out.hidden_states.is_empty(),
        "zero-D2H serving path must omit full hidden_states host copy"
    );
    assert_eq!(serving_out.hidden_size, 32);

    let selected_logits = serving_model
        .try_logits_selected(&serving_out.hidden_states, 3, &[2])
        .expect("try_logits_selected");
    let full_out = full_model.try_forward(&cache, &md).expect("try_forward");
    let full_logits = full_model
        .try_logits(&full_out.hidden_states, 3)
        .expect("try_logits");
    let vocab = full_model.vocab_size();
    assert_eq!(selected_logits, full_logits[2 * vocab..3 * vocab]);

    let greedy = serving_model
        .try_sample_greedy(&serving_out.hidden_states, 3, &[2])
        .expect("try_sample_greedy")
        .expect("greedy token returned");
    let expected_tok = selected_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    assert_eq!(greedy, vec![expected_tok]);
}
