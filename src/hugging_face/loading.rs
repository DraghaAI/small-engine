//! Ported from Python: `dragha_engine/hugging_face/loading.py`.
//!
//! Validate HF shard integrity, tensor coverage and target shapes before
//! loading. HC matrices include their norm weights and attention sinks contain
//! effective FP32 logits; both must be loaded in the runtime representation.
//!
//! Shards are published by atomic rename in Python and kept immutable during
//! planning and loading. Here the on-disk index and safetensors headers are
//! read once and passed as plain data; no mutable global state is involved.
//! FIXME(gpu): the Python device placement, `safe_open` tensor views and
//! CUDA/HCCL copies are replaced by CPU header/byte-range checks; device
//! loading is delegated to the GPU phase (see `weights.rs`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::Value;

use crate::attrdict::AttrDict;
use crate::hugging_face::weights::{
    build_coverage, HFCoverage, ShardHeader, INDEX_FILE, SINGLE_SHARD_FILE,
};

/// True when a tensor name has a folded HC norm weight (which would mean the
/// runtime would have to unfold it; that is unsupported).
fn has_folded_hc_norm(name: &str) -> bool {
    for suffix in [
        "hc_attn_norm.weight",
        "hc_ffn_norm.weight",
        "hc_head_norm.weight",
    ] {
        if let Some(prefix) = name.strip_suffix(suffix) {
            if prefix.is_empty() || prefix.ends_with('.') {
                return true;
            }
        }
    }
    false
}

/// Read and validate the shard index `model.safetensors.index.json`.
pub fn read_weight_map(hf_dir: &Path) -> Result<HashMap<String, String>, String> {
    let path = hf_dir.join(INDEX_FILE);
    if !path.is_file() {
        let single = hf_dir.join(SINGLE_SHARD_FILE);
        if !single.is_file() {
            return Err(format!(
                "neither {} nor {} exists",
                path.display(),
                single.display()
            ));
        }
        let header = ShardHeader::read(&single)?;
        return header
            .entries
            .keys()
            .filter(|name| name.as_str() != "__metadata__")
            .map(|name| Ok((name.clone(), SINGLE_SHARD_FILE.to_string())))
            .collect();
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("failed to read HF index {}: {e}", path.display()))?;
    let json: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid HF index {}: {e}", path.display()))?;
    let map = json
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| "HF index is missing weight_map".to_string())?;
    map.iter()
        .map(|(name, shard)| {
            shard
                .as_str()
                .map(|s| (name.clone(), s.to_string()))
                .ok_or_else(|| format!("HF index shard for {name} must be a string"))
        })
        .collect()
}

/// Validate published shards and complete HF tensor groups.
pub fn prepare_hf_coverage(gpt_cfg: &AttrDict, hf_dir: &Path) -> Result<HFCoverage, String> {
    let index = read_weight_map(hf_dir)?;
    let mut missing_shards: Vec<&String> = index
        .values()
        .collect::<HashSet<_>>()
        .into_iter()
        .filter(|shard| !hf_dir.join(shard).is_file())
        .collect();
    missing_shards.sort();
    if !missing_shards.is_empty() {
        return Err(format!(
            "HF checkpoint {} is missing shards: {missing_shards:?}",
            hf_dir.display()
        ));
    }

    // HC fn matrices must include the norm weights required by the runtime.
    let mut norms: Vec<&String> = index.keys().filter(|n| has_folded_hc_norm(n)).collect();
    norms.sort();
    if !norms.is_empty() {
        let preview: Vec<&String> = norms.into_iter().take(10).collect();
        return Err(format!(
            "HF requires folded HC weights; separate HC norm tensors are unsupported: {preview:?}"
        ));
    }
    let mut plain: HashSet<&str> = HashSet::with_capacity(index.len());
    for name in index.keys() {
        plain.insert(name.strip_prefix("model.").unwrap_or(name));
    }
    if plain.len() != index.len() {
        return Err("HF index contains ambiguous model.-prefixed aliases".to_string());
    }

    let mut by_shard: HashMap<&String, Vec<&String>> = HashMap::new();
    for (name, shard) in &index {
        by_shard.entry(shard).or_default().push(name);
    }
    for (shard, indexed_names) in by_shard {
        let header = ShardHeader::read(&hf_dir.join(shard))
            .map_err(|e| format!("HF shard is unreadable: {shard}: {e}"))?;
        for name in indexed_names {
            // Validate dtype, shape and range as well as existence. Falling
            // through to a same-named tensor in another shard would mask a
            // stale index and make the read fail much later.
            if let Some(entry) = header.entries.get(name) {
                if entry.as_object().is_some() {
                    header.entry(name).map_err(|e| {
                        format!("invalid indexed tensor {name:?} in {shard:?}: {e}")
                    })?;
                    continue;
                }
            }
            let keys = header.entries.keys().cloned().collect();
            let found = crate::hugging_face::names::resolve_hf_name(name, &keys)
                .ok()
                .filter(|key| index.get(key).map(String::as_str) == Some(shard.as_str()))
                .ok_or_else(|| format!("stale reference {name:?} in indexed shard {shard:?}"))?;
            header.entry(&found)?;
        }
    }

    build_coverage(&index, gpt_cfg)
}

/// Map MTP embedding/head targets to their backbone storage owners.
pub fn cover_tied_parameters(
    coverage: &HFCoverage,
    param_names: &HashSet<String>,
    n_layer: usize,
) -> HFCoverage {
    let mut aliases = coverage.aliases.clone();
    let emb = "module.module.0.emb.tok_emb.weight".to_string();
    let head = format!("module.module.{}.shared_head.head.weight", n_layer + 1);
    for cm in param_names {
        let parts: Vec<&str> = cm.splitn(4, '.').collect();
        if parts.len() != 4 || parts[0] != "module" || parts[1] != "module" {
            continue;
        }
        let Some(layer) = parts[2].parse::<usize>().ok() else {
            continue;
        };
        if layer <= n_layer + 1 {
            continue;
        }
        let source = match parts[3] {
            "emb.tok_emb.weight" => Some(&emb),
            "shared_head.head.weight" => Some(&head),
            _ => None,
        };
        if let Some(source) = source {
            if coverage.tensors.contains_key(source) && param_names.contains(source) {
                aliases.insert(cm.clone(), source.clone());
            }
        }
    }
    coverage.with_aliases(aliases)
}

/// Re-export: shape validation reads safetensors headers, not huge weights.
pub use crate::hugging_face::weights::validate_hf_shapes as check_hf_shapes;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("dragha_engine_loading_test_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(dir: &std::path::Path, shard: &str, names: &[&str]) {
        let mut entries = serde_json::Map::new();
        for (i, name) in names.iter().enumerate() {
            entries.insert(
                name.to_string(),
                json!({"dtype": "F32", "shape": [1], "data_offsets": [i * 4, (i + 1) * 4]}),
            );
        }
        let header = serde_json::to_vec(&Value::Object(entries)).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&[0u8; 64]);
        std::fs::write(dir.join(shard), bytes).unwrap();
    }

    fn write_index(dir: &std::path::Path, names: &[&str], shards: &[&str]) {
        let mut weight_map = serde_json::Map::new();
        for (i, name) in names.iter().enumerate() {
            weight_map.insert(name.to_string(), json!(shards[i]));
        }
        let text = serde_json::to_string(&json!({"weight_map": weight_map})).unwrap();
        std::fs::write(dir.join(INDEX_FILE), text).unwrap();
    }

    fn gpt_cfg() -> AttrDict {
        AttrDict::from_value(json!({
            "num_hidden_layers": 2,
            "num_experts": 2
        }))
    }

    #[test]
    fn coverage_preparation_validates_index_and_shards() {
        let dir = tmp_dir("ok");
        let names = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "lm_head.weight",
        ];
        write_index(&dir, &names, &["s0", "s0", "s1"]);
        write_shard(&dir, "s0", &names[..2]);
        write_shard(&dir, "s1", &names[2..]);
        let cov = prepare_hf_coverage(&gpt_cfg(), &dir).unwrap();
        assert!(cov
            .tensors
            .contains_key("module.module.0.emb.tok_emb.weight"));
        assert!(cov
            .tensors
            .contains_key("module.module.1.attn_hyper_connection.hc_norm.weight"));
        assert!(cov
            .tensors
            .contains_key("module.module.3.shared_head.head.weight"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_shards_are_rejected() {
        let dir = tmp_dir("missing");
        write_index(&dir, &["embed.weight"], &["not-there.safetensors"]);
        let err = prepare_hf_coverage(&gpt_cfg(), &dir).unwrap_err();
        assert!(err.contains("missing shards"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn folded_hc_norm_and_aliases_are_rejected() {
        let dir = tmp_dir("hc");
        let names = ["layer.0.hc_attn_norm.weight", "layer.0.hc_attn_fn.weight"];
        write_index(&dir, &names, &["s0", "s0"]);
        write_shard(&dir, "s0", &names);
        let err = prepare_hf_coverage(&gpt_cfg(), &dir).unwrap_err();
        assert!(err.contains("folded HC weights"), "{err}");

        let dir2 = tmp_dir("aliases");
        let names2 = ["embed.weight", "model.embed.weight"];
        write_index(&dir2, &names2, &["s0", "s0"]);
        write_shard(&dir2, "s0", &names2);
        let err2 = prepare_hf_coverage(&gpt_cfg(), &dir2).unwrap_err();
        assert!(err2.contains("ambiguous"), "{err2}");
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&dir2).ok();
    }

    #[test]
    fn missing_tensors_are_rejected() {
        let dir = tmp_dir("absent");
        write_index(&dir, &["embed.weight"], &["s0"]);
        write_shard(&dir, "s0", &["something.else"]);
        let err = prepare_hf_coverage(&gpt_cfg(), &dir).unwrap_err();
        assert!(err.contains("stale reference"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn single_safetensors_builds_a_live_index() {
        let dir = tmp_dir("single");
        write_shard(&dir, SINGLE_SHARD_FILE, &["embed.weight"]);
        let cov = prepare_hf_coverage(&gpt_cfg(), &dir).unwrap();
        assert_eq!(cov.weight_map["embed.weight"], SINGLE_SHARD_FILE);
        let mut reader = crate::hugging_face::weights::TensorReader::new(&dir, &cov.weight_map);
        assert_eq!(reader.read("embed.weight").unwrap().data, [0; 4]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stale_alias_reference_is_not_found_in_another_shard() {
        let dir = tmp_dir("stale-alias");
        write_index(&dir, &["model.embed.weight"], &["s0"]);
        write_shard(&dir, "s0", &["absent"]);
        write_shard(&dir, "s1", &["embed.weight"]);
        let err = prepare_hf_coverage(&gpt_cfg(), &dir).unwrap_err();
        assert!(err.contains("stale reference"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tied_parameters_map_to_backbone_owners() {
        let coverage = HFCoverage {
            tensors: HashMap::from([
                (
                    "module.module.0.emb.tok_emb.weight".to_string(),
                    vec!["embed.weight".to_string()],
                ),
                (
                    "module.module.3.shared_head.head.weight".to_string(),
                    vec!["head.weight".to_string()],
                ),
            ]),
            ..HFCoverage::default()
        };
        let params = HashSet::from([
            "module.module.0.emb.tok_emb.weight".to_string(),
            "module.module.3.shared_head.head.weight".to_string(),
            "module.module.4.emb.tok_emb.weight".to_string(),
            "module.module.4.shared_head.head.weight".to_string(),
        ]);
        let cov = cover_tied_parameters(&coverage, &params, 2);
        assert_eq!(
            cov.aliases["module.module.4.emb.tok_emb.weight"],
            "module.module.0.emb.tok_emb.weight"
        );
        assert_eq!(
            cov.aliases["module.module.4.shared_head.head.weight"],
            "module.module.3.shared_head.head.weight"
        );
        assert_eq!(cov.tensors.len(), 2);
    }

    #[test]
    fn shape_validation_helper_is_available() {
        // The re-export points at the weights.rs implementation; an empty
        // coverage trivially validates.
        let params = HashMap::new();
        check_hf_shapes(&params, &HFCoverage::default(), std::path::Path::new(".")).unwrap();
    }
}
