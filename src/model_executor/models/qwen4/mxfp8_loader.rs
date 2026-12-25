//! P4e: MXFP8 routed-expert sidecar discovery and safetensors header validation.
//!
//! Matches `scripts/convert_mxfp8.py --scope routed-experts` output:
//!   - 21 shards, ~33.02 GB E4M3 weights + ~1.03 GB UE8M0 block scales
//!   - Opt-in via `DRAGHAENGINE_MOE_MXFP8_SIDECAR=<dir>`
//!
//! Live GPU dispatch stays gated until the grouped SM120a MXFP8 kernel
//! (`benches/sm120_mxfp8_grouped_bench.cu`, currently 161.5/153.6 TF/s)
//! closes the gap against `bk128<3>` FP8 (`405.8/212.0 TF/s`).

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Sidecar discovery metadata for a converted MXFP8 routed-expert checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mxfp8SidecarManifest {
    pub root: PathBuf,
    pub shards: Vec<PathBuf>,
    pub total_tensors: usize,
    pub weight_tensors: usize,
    pub scale_tensors: usize,
}

/// Optional sidecar directory configured via `DRAGHAENGINE_MOE_MXFP8_SIDECAR`.
pub fn configured_sidecar_dir() -> Option<PathBuf> {
    let raw = std::env::var("DRAGHAENGINE_MOE_MXFP8_SIDECAR").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
        return None;
    }
    Some(PathBuf::from(trimmed))
}

/// Read only the JSON header of a `.safetensors` file (no weight payload I/O).
pub fn read_safetensors_header_json(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len {}: {e}", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > 256 * 1024 * 1024 {
        return Err(format!("invalid safetensors header_len={header_len} in {}", path.display()));
    }
    let mut json_buf = vec![0u8; header_len];
    f.read_exact(&mut json_buf)
        .map_err(|e| format!("read header json {}: {e}", path.display()))?;
    String::from_utf8(json_buf).map_err(|e| format!("utf8 header {}: {e}", path.display()))
}

/// Map a routed-expert weight tensor name to its companion UE8M0 block-scale tensor name.
pub fn companion_ue8m0_scale_name(weight_name: &str) -> Option<String> {
    weight_name.strip_suffix(".weight").map(|stem| format!("{stem}.weight_scale_inv"))
}

/// Scan a sidecar directory and validate shard presence + header tensor counts.
pub fn inspect_sidecar_dir(root: &Path) -> Result<Mxfp8SidecarManifest, String> {
    if !root.is_dir() {
        return Err(format!("MXFP8 sidecar directory not found: {}", root.display()));
    }
    let mut shards: Vec<PathBuf> = std::fs::read_dir(root)
        .map_err(|e| format!("read_dir {}: {e}", root.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(format!("no .safetensors shards found in {}", root.display()));
    }

    let mut total_tensors = 0usize;
    let mut weight_tensors = 0usize;
    let mut scale_tensors = 0usize;
    for shard in &shards {
        let header = read_safetensors_header_json(shard)?;
        let val: serde_json::Value = serde_json::from_str(&header)
            .map_err(|e| format!("parse header {}: {e}", shard.display()))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("non-object header in {}", shard.display()))?;
        for k in obj.keys() {
            if k == "__metadata__" {
                continue;
            }
            total_tensors += 1;
            if k.ends_with(".weight_scale_inv") {
                scale_tensors += 1;
            } else if k.ends_with(".weight") {
                weight_tensors += 1;
            }
        }
    }

    Ok(Mxfp8SidecarManifest {
        root: root.to_path_buf(),
        shards,
        total_tensors,
        weight_tensors,
        scale_tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_name_mapping_matches_convert_mxfp8() {
        let w = "model.layers.0.mlp.experts.0.gate_proj.weight";
        assert_eq!(
            companion_ue8m0_scale_name(w).as_deref(),
            Some("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv")
        );
        assert_eq!(companion_ue8m0_scale_name("not_a_weight"), None);
    }

    #[test]
    fn reads_synthetic_safetensors_header() {
        let dir = std::env::temp_dir().join("qwen4_mxfp8_loader_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let header = r#"{"__metadata__":{"format":"pt"},"model.layers.0.mlp.experts.0.gate_proj.weight":{"dtype":"F8_E4M3"},"model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv":{"dtype":"U8"}}"#;
        let mut bytes = Vec::with_capacity(8 + header.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        std::fs::write(dir.join("model-00001-of-00001.safetensors"), &bytes).unwrap();
        let m = inspect_sidecar_dir(&dir).unwrap();
        assert_eq!(m.shards.len(), 1);
        assert_eq!(m.total_tensors, 2);
        assert_eq!(m.weight_tensors, 1);
        assert_eq!(m.scale_tensors, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}