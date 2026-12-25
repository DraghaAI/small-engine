use dragha_engine::model_executor::models::qwen4::model::{
    CheckpointCoverage, Qwen4ForCausalLM, Qwen4Session,
};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    if let Some(dir) = std::env::var_os("DRAGHAENGINE_QWEN4_TINY_DIR") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_qwen4")
}

fn require_fixture() -> PathBuf {
    let dir = fixture();
    assert!(
        dir.join("golden_logits.json").is_file(),
        "Generate the independent golden fixture with `python scripts/make_tiny_qwen4_checkpoint.py`: {}",
        dir.display()
    );
    dir
}

fn floats(golden: &Value, name: &str) -> Vec<f32> {
    golden[name]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn max_difference(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn tiny_checkpoint_matches_independent_golden_prefill_and_decode() {
    let dir = require_fixture();
    let model = Qwen4ForCausalLM::load(&dir).unwrap();

    let golden: Value =
        serde_json::from_slice(&std::fs::read(dir.join("golden_logits.json")).unwrap()).unwrap();
    let prompt: Vec<i64> = golden["prompt"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    let expected_prefill = floats(&golden, "prompt_logits");
    assert!(!expected_prefill.is_empty());

    let mut prefill_session = Qwen4Session::new(&model);
    let prefill = prefill_session.prefill(&model, &prompt).unwrap();
    let prefill_diff = max_difference(&prefill, &expected_prefill);
    assert!(prefill_diff < 2e-2, "prefill max_abs_diff={prefill_diff}");

    let mut incremental = Qwen4Session::new(&model);
    let actual_steps: Vec<f32> = prompt
        .iter()
        .flat_map(|&id| incremental.decode(&model, id).unwrap().logits)
        .collect();
    let incremental_diff = max_difference(&actual_steps, &expected_prefill);
    assert!(
        incremental_diff < 2e-2,
        "incremental max_abs_diff={incremental_diff}"
    );
    assert_eq!(prefill_session.state, incremental.state);

    let expected_tokens: Vec<i64> = golden["generated_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    assert_eq!(expected_tokens.len(), 16);
    let expected_logits = floats(&golden, "decode_logits");
    let mut generated = Vec::new();
    let mut last_logits = prefill
        .chunks_exact(model.config.vocab_size)
        .last()
        .unwrap()
        .to_vec();
    for (i, expected_token) in expected_tokens.iter().enumerate() {
        let next = last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i64;
        assert_eq!(next, *expected_token, "greedy token mismatch at step {i}");
        generated.push(next);
        let step = incremental.decode(&model, next).unwrap();
        assert_eq!(step.logits.len(), model.config.vocab_size);
        let diff = max_difference(
            &step.logits,
            &expected_logits[i * model.config.vocab_size..(i + 1) * model.config.vocab_size],
        );
        assert!(diff < 2e-2, "decode step {i} max_abs_diff={diff}");
        last_logits = step.logits;
    }
    assert_eq!(generated, expected_tokens);

    let coverage: CheckpointCoverage = model.coverage().unwrap();
    assert!(coverage.missing.is_empty());
    assert!(coverage.extra_text_tensors.is_empty());
    assert_eq!(coverage.loaded_text_tensors, coverage.required_text_tensors);
}

#[test]
fn prefix_reuse_requires_complete_hybrid_snapshots() {
    let geo = dragha_engine::model_executor::models::qwen4::kv_cache::HybridCacheGeometry::new(
        &dragha_engine::model_executor::models::qwen4::config::Qwen4TextConfig::default(),
        64,
        1,
    )
    .unwrap();
    let partial = dragha_engine::model_executor::models::qwen4::kv_cache::HybridStateSnapshot::default();
    assert!(!partial.is_complete(&geo.state));
    assert!(
        !dragha_engine::model_executor::models::qwen4::kv_cache::PrefixCachePolicy::default()
            .allow_prefix_hit()
    );
}

#[test]
fn tiny_checkpoint_nf4_ple_variant_prefill_decode_and_coverage_parity() {
    use dragha_engine::dtype::{
        bf16_to_f32, encode_nf4_interleaved_row_into, f32_to_f16, fp8_e4m3_to_f32,
        nf4_interleaved_row_bytes, NF4_CODEBOOK,
    };
    use dragha_engine::hugging_face::loading::read_weight_map;
    use dragha_engine::hugging_face::names::{
        ple_nf4_channel_scales_name, ple_nf4_codebook_name, ple_nf4_shard_name,
    };
    use dragha_engine::hugging_face::weights::{TensorReader, PLE_NF4_PACK_MARKER_KEY};

    let src_dir = require_fixture();
    let golden: Value = serde_json::from_slice(
        &std::fs::read(src_dir.join("golden_logits.json")).unwrap(),
    )
    .unwrap();
    let prompt: Vec<i64> = golden["prompt"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    let expected_prefill = floats(&golden, "prompt_logits");

    // Build a temporary converted copy of tiny_qwen4 carrying NF4 PLE sidecars.
    let dst_dir = std::env::temp_dir().join(format!(
        "dragha_engine_tiny_qwen4_nf4_ple_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dst_dir);
    std::fs::create_dir_all(&dst_dir).unwrap();
    for entry in std::fs::read_dir(&src_dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if entry.path().is_file() {
            std::fs::copy(entry.path(), dst_dir.join(&name)).unwrap();
        }
    }

    let wmap = read_weight_map(&src_dir).unwrap();
    let mut reader = TensorReader::new(&src_dir, &wmap);
    let stem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    let scale_raw = reader.read(&format!("{stem}.weight_scale")).unwrap();
    let fp8_scale = bf16_to_f32(u16::from_le_bytes([scale_raw.data[0], scale_raw.data[1]]));

    let mut raw_shards = Vec::new();
    let mut dim = 0usize;
    let mut shard_rows = 0usize;
    let mut sum_sq = Vec::new();
    for s in 0..4usize {
        let raw = reader.read(&format!("{stem}.shard_{s}.weight")).unwrap();
        if s == 0 {
            shard_rows = raw.shape[0];
            dim = raw.shape[1];
            sum_sq = vec![0.0f64; dim];
        }
        for row in raw.data.chunks_exact(dim) {
            for (c, &b) in row.iter().enumerate() {
                let v = (fp8_e4m3_to_f32(b) * fp8_scale) as f64;
                sum_sq[c] += v * v;
            }
        }
        raw_shards.push(raw.data);
    }
    let total_rows = (shard_rows * 4) as f64;
    let ch_scales_f16: Vec<u8> = sum_sq
        .iter()
        .flat_map(|&ss| {
            let rms = (ss / total_rows).sqrt().max(1e-4) as f32;
            f32_to_f16(rms).to_le_bytes()
        })
        .collect();
    let cb_bytes: Vec<u8> = NF4_CODEBOOK.iter().flat_map(|v| v.to_le_bytes()).collect();
    let row_bytes = nf4_interleaved_row_bytes(dim);
    let mut nf4_shards = Vec::new();
    for data in &raw_shards {
        let mut out = vec![0u8; shard_rows * row_bytes];
        let mut row_f32 = vec![0.0f32; dim];
        for (r, row) in data.chunks_exact(dim).enumerate() {
            for (c, &b) in row.iter().enumerate() {
                row_f32[c] = fp8_e4m3_to_f32(b) * fp8_scale;
            }
            encode_nf4_interleaved_row_into(
                &row_f32,
                &ch_scales_f16,
                &NF4_CODEBOOK,
                &mut out[r * row_bytes..(r + 1) * row_bytes],
            )
            .unwrap();
        }
        nf4_shards.push(out);
    }

    // Write NF4 sidecar safetensors and update index + config marker.
    let sidecar_rel = "ple_nf4_sidecar.safetensors";
    let mut hdr = serde_json::Map::new();
    let mut body = Vec::new();
    let mut new_wmap = wmap.clone();
    let mut add_tensor = |name: String, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
        let start = body.len();
        body.extend_from_slice(bytes);
        let end = body.len();
        hdr.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
        );
        new_wmap.insert(name, sidecar_rel.to_string());
    };
    add_tensor(ple_nf4_channel_scales_name(1), "F16", vec![dim], &ch_scales_f16);
    add_tensor(ple_nf4_codebook_name(1), "F32", vec![16], &cb_bytes);
    for (s, bytes) in nf4_shards.iter().enumerate() {
        add_tensor(ple_nf4_shard_name(1, s), "U8", vec![shard_rows, row_bytes], bytes);
    }
    let mut hbytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    while hbytes.len() % 8 != 0 {
        hbytes.push(b' ');
    }
    let mut st = Vec::new();
    st.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&hbytes);
    st.extend_from_slice(&body);
    std::fs::write(dst_dir.join(sidecar_rel), &st).unwrap();

    let mut cfg: Value =
        serde_json::from_slice(&std::fs::read(dst_dir.join("config.json")).unwrap()).unwrap();
    cfg.as_object_mut().unwrap().insert(
        PLE_NF4_PACK_MARKER_KEY.to_string(),
        serde_json::json!({
            "version": 1,
            "format": "nf4_block32_chan_rms",
            "layout": "interleaved_row",
            "block_size": 32,
            "dim": dim,
            "row_bytes": row_bytes,
            "codebook_kind": "nf4"
        }),
    );
    std::fs::write(dst_dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    let mut idx: Value = serde_json::from_slice(
        &std::fs::read(dst_dir.join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    idx.as_object_mut().unwrap().insert(
        "weight_map".to_string(),
        serde_json::to_value(&new_wmap).unwrap(),
    );
    std::fs::write(
        dst_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&idx).unwrap(),
    )
    .unwrap();

    // Load under DRAGHAENGINE_PLE_DTYPE=nf4 and verify coverage, prefill==decode, and proximity to FP8 golden.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = std::env::var_os("DRAGHAENGINE_PLE_DTYPE");
    std::env::set_var("DRAGHAENGINE_PLE_DTYPE", "nf4");
    dragha_engine::environ::Envs::refresh_cache();

    let nf4_model = Qwen4ForCausalLM::load(&dst_dir).unwrap();
    let cov: CheckpointCoverage = nf4_model.coverage().unwrap();
    assert!(cov.missing.is_empty());
    assert!(cov.extra_text_tensors.is_empty());
    assert_eq!(cov.loaded_text_tensors, cov.required_text_tensors);
    assert!(matches!(
        nf4_model.weights.layers[1].ple.as_ref().unwrap().storage,
        dragha_engine::model_executor::models::qwen4::layers::CpuPleStorage::Nf4 { .. }
    ));

    let mut prefill_session = Qwen4Session::new(&nf4_model);
    let prefill = prefill_session.prefill(&nf4_model, &prompt).unwrap();
    let mut incremental = Qwen4Session::new(&nf4_model);
    let actual_steps: Vec<f32> = prompt
        .iter()
        .flat_map(|&id| incremental.decode(&nf4_model, id).unwrap().logits)
        .collect();
    assert!(
        max_difference(&prefill, &actual_steps) < 1e-5,
        "NF4 PLE prefill vs incremental decode mismatch"
    );
    assert_eq!(prefill_session.state, incremental.state);
    // NF4 is a 4-bit quantization of the PLE embedding; logits must stay close to FP8 golden.
    let diff_vs_fp8 = max_difference(&prefill, &expected_prefill);
    assert!(
        diff_vs_fp8 < 0.25,
        "NF4 PLE prefill diverged too far from FP8 golden: max_abs_diff={diff_vs_fp8}"
    );

    // Unconverted checkpoint (without marker) under DRAGHAENGINE_PLE_DTYPE=nf4 falls back cleanly to FP8.
    let mut no_marker_cfg = cfg.clone();
    no_marker_cfg
        .as_object_mut()
        .unwrap()
        .remove(PLE_NF4_PACK_MARKER_KEY);
    std::fs::write(
        dst_dir.join("config.json"),
        serde_json::to_vec_pretty(&no_marker_cfg).unwrap(),
    )
    .unwrap();
    let fallback_model = Qwen4ForCausalLM::load(&dst_dir).unwrap();
    assert!(matches!(
        fallback_model.weights.layers[1].ple.as_ref().unwrap().storage,
        dragha_engine::model_executor::models::qwen4::layers::CpuPleStorage::Fp8 { .. }
    ));

    match prev {
        Some(v) => std::env::set_var("DRAGHAENGINE_PLE_DTYPE", v),
        None => std::env::remove_var("DRAGHAENGINE_PLE_DTYPE"),
    }
    dragha_engine::environ::Envs::refresh_cache();
    let _ = std::fs::remove_dir_all(&dst_dir);
}
