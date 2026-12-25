//! Ported from Python: `dragha_engine/hugging_face/parameters.py`.
//!
//! HF parameter ownership and native FP8 scale preparation.
//!
//! The native parameter container's registered paths are the HF loader's
//! targets. Runtime modules take ownership of these tensors after loading.
//!
//! This crate has no tensor backend, so the torch-specific pieces are modelled
//! with plain data. [`model_params`] reproduces the name construction of
//! `model_params` over a lightweight [`Module`] tree, and [`collect_ue8m0_sf`]
//! reproduces the *selection* logic of `set_ue8m0_sf` (which ordinary 2D
//! E4M3 FP8 parameters are collected, which are skipped, and with which
//! grouping/transposition flags) without performing the external
//! `tile_kernels.quant.batched_transpose_weight_sf` kernel call.

// ---------------------------------------------------------------------------
// Name construction (`model_params`).
// ---------------------------------------------------------------------------

/// Build a registered path from a module name and a local tensor key.
///
/// Mirrors `f"{name}.{key}" if name else key`.
pub fn param_full_name(module_name: &str, key: &str) -> String {
    if module_name.is_empty() {
        key.to_string()
    } else {
        format!("{module_name}.{key}")
    }
}

/// A lightweight stand-in for `torch.nn.Module` for name collection.
///
/// `parameters` are local (non-recursive) parameters, `buffers` are local
/// persistent buffers, `non_persistent_buffers` lists local buffer keys that
/// are not registered (matching `module._non_persistent_buffers_set`), and
/// `children` are submodules keyed by `name`.
#[derive(Clone, Debug, Default)]
pub struct Module<T> {
    /// Local attribute name (empty for the root, matching `named_modules`).
    pub name: String,
    /// Local `(key, tensor)` parameters (`named_parameters(recurse=False)`).
    pub parameters: Vec<(String, T)>,
    /// Local `(key, tensor)` buffers (`named_buffers(recurse=False)`).
    pub buffers: Vec<(String, T)>,
    /// Local buffer keys to exclude (`_non_persistent_buffers_set`).
    pub non_persistent_buffers: Vec<String>,
    /// Submodules.
    pub children: Vec<Module<T>>,
}

/// Return registered HF target paths, including persistent buffers.
///
/// The native container holds one complete stage, so its paths already match
/// the HF name map. Shared modules are visited once while parameters tied
/// across distinct modules (for example embedding/head copies) are retained,
/// since each distinct module name produces a distinct key.
///
/// Output is `(full_name, tensor)` in `named_modules` order, mirroring the
/// Python `dict` insertion order.
pub fn model_params<T: Clone>(model: &Module<T>) -> Vec<(String, T)> {
    let mut params = Vec::new();
    collect_module("", model, &mut params);
    params
}

fn collect_module<T: Clone>(module_name: &str, module: &Module<T>, out: &mut Vec<(String, T)>) {
    // `module.named_parameters(recurse=False)`
    for (key, tensor) in &module.parameters {
        out.push((param_full_name(module_name, key), tensor.clone()));
    }
    // `module.named_buffers(recurse=False)` excluding non-persistent keys
    for (key, tensor) in &module.buffers {
        if module.non_persistent_buffers.iter().any(|k| k == key) {
            continue;
        }
        out.push((param_full_name(module_name, key), tensor.clone()));
    }
    // `model.named_modules()` recursion in registration order
    for child in &module.children {
        let child_name = if module_name.is_empty() {
            child.name.clone()
        } else {
            format!("{}.{}", module_name, child.name)
        };
        collect_module(&child_name, child, out);
    }
}

// ---------------------------------------------------------------------------
// Native FP8 scale preparation (`set_ue8m0_sf`).
// ---------------------------------------------------------------------------

/// `torch.float8_e4m3fn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    /// `torch.float8_e4m3fn`.
    Float8E4M3Fn,
    /// Any other dtype.
    Other,
}

/// Tensor device (`tensor.device.type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// `cpu`.
    Cpu,
    /// `meta`.
    Meta,
    /// Any other device (e.g. CUDA); the external kernel would run here.
    Other,
}

/// A scale tensor (`param.sf`): shape plus device. Only shape/device affect
/// the selection logic; raw scale values are handled by the external kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleTensor {
    /// `tensor.shape`.
    pub shape: Vec<usize>,
    /// `tensor.device.type`.
    pub device: Device,
}

impl ScaleTensor {
    /// `tensor.size(-1)`.
    pub fn last_dim(&self) -> usize {
        self.shape.last().copied().unwrap_or(0)
    }

    /// Total number of elements (`tensor.numel()`).
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// `tensor.view(num_groups, -1, tensor.size(-1))`.
    ///
    /// `num_groups == None` returns `self` unchanged (Python `if num_groups`
    /// is falsy for `None`/`0`); otherwise the middle dimension is inferred.
    pub fn view_groups(&self, num_groups: Option<usize>) -> ScaleTensor {
        match num_groups {
            Some(g) if g > 0 => {
                let last = self.last_dim();
                let total = self.numel();
                let middle = if last == 0 { 0 } else { total / (g * last) };
                ScaleTensor {
                    shape: vec![g, middle, last],
                    device: self.device,
                }
            }
            _ => self.clone(),
        }
    }
}

/// A quantized parameter as seen by [`collect_ue8m0_sf`].
///
/// Mirrors the torch attributes read by `set_ue8m0_sf`.
#[derive(Clone, Debug)]
pub struct Fp8Param {
    /// `getattr(param, "mxfp4", False)`.
    pub mxfp4: bool,
    /// `getattr(param, "is_engram", False)`.
    pub is_engram: bool,
    /// `param.dtype`.
    pub dtype: DType,
    /// `param.shape`; ordinary 2D E4M3 FP8 requires `dim() == 2`.
    pub shape: Vec<usize>,
    /// `param.einsum_info` = `(h, d, r)` when present (`hasattr`).
    pub einsum_info: Option<(usize, usize, usize)>,
    /// `getattr(param, "n_experts", None)`.
    pub n_experts: Option<usize>,
    /// `param.sf`.
    pub sf: ScaleTensor,
    /// Whether `param.ue8m0_sf` is already set (`hasattr(param, "ue8m0_sf")`).
    pub has_ue8m0_sf: bool,
}

/// Error raised by [`collect_ue8m0_sf`]; mirrors Python `AssertionError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetUe8m0Error {
    /// Human-readable message.
    pub message: String,
}

impl std::fmt::Display for SetUe8m0Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for SetUe8m0Error {}

/// A parameter's scale prepared for `batched_transpose_weight_sf`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ue8m0Entry {
    /// `sf`, possibly `.view(num_groups, -1, sf.size(-1))`.
    pub sf: ScaleTensor,
    /// `transpose_sf1` flag.
    pub transpose_sf1: bool,
    /// Existing `param.ue8m0_sf` would be passed as `outs`, if present.
    pub has_ue8m0_sf: bool,
}

/// Result of the pure selection phase of `set_ue8m0_sf`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ue8m0Plan {
    /// Number of ordinary 2D E4M3 FP8 params that would be packed.
    pub fp8_count: usize,
    /// Per-parameter `(sf, transpose_sf1)` entries in input order.
    pub entries: Vec<Ue8m0Entry>,
}

/// Whether `set_ue8m0_sf` would warn and skip a meta-device scale.
pub fn is_meta_skipped(sf: &ScaleTensor) -> bool {
    sf.device == Device::Meta
}

/// Whether `set_ue8m0_sf` would skip a CPU-device scale.
pub fn is_cpu_skipped(sf: &ScaleTensor) -> bool {
    sf.device == Device::Cpu
}

/// Pack scales for ordinary 2D E4M3 FP8 parameters only (selection phase).
///
/// FP4 and Engram parameters must use their dedicated loading/packing paths.
/// Preserve grouped/einsum layouts, existing output allocations and CPU/meta
/// scale handling. Runtime layers specify their GEMM recipes.
///
/// Mirrors `set_ue8m0_sf` up to (and excluding) the external
/// `tile_kernels.quant.batched_transpose_weight_sf` call:
/// - `assert not mxfp4 and not is_engram`, "Expected ordinary FP8 parameters";
/// - `assert dtype == float8_e4m3fn and dim() == 2`;
/// - `einsum_info = (h, d, r)` requires `h * d == shape[0] and r == shape[1]`,
///   sets `num_groups = h`, `transpose_sf1 = true`;
/// - otherwise `num_groups = n_experts`, `transpose_sf1 = false`;
/// - `sf = sf.view(num_groups, -1, sf.size(-1)) if num_groups else sf`;
/// - meta-device `sf`: warn and skip;
/// - CPU-device `sf`: `assert not hasattr(param, "ue8m0_sf")`, skip;
/// - remaining entries keep input order.
///
/// Returns a [`Ue8m0Plan`]; the caller passes `entries` to
/// `batched_transpose_weight_sf` and assigns `param.ue8m0_sf`.
pub fn collect_ue8m0_sf(params: &[Fp8Param]) -> Result<Ue8m0Plan, SetUe8m0Error> {
    let mut plan = Ue8m0Plan::default();
    for param in params {
        if param.mxfp4 || param.is_engram {
            return Err(SetUe8m0Error {
                message: "Expected ordinary FP8 parameters".to_string(),
            });
        }
        if param.dtype != DType::Float8E4M3Fn || param.shape.len() != 2 {
            return Err(SetUe8m0Error {
                message: "Expected ordinary 2D E4M3 FP8 parameters".to_string(),
            });
        }
        let (num_groups, transpose_sf1) = if let Some((h, d, r)) = param.einsum_info {
            let shape0 = param.shape.first().copied().unwrap_or(0);
            let shape1 = param.shape.get(1).copied().unwrap_or(0);
            if h * d != shape0 || r != shape1 {
                return Err(SetUe8m0Error {
                    message: format!("einsum_info = ({h}, {d}, {r}), shape = {:?}", param.shape),
                });
            }
            (Some(h), true)
        } else {
            (param.n_experts, false)
        };
        let sf = param.sf.view_groups(num_groups);
        if sf.device == Device::Meta {
            // Python warns "WARNING: sf is on meta device, skipping setting ue8m0_sf..." and skips.
            continue;
        }
        if sf.device == Device::Cpu {
            // Python asserts no stale `ue8m0_sf` on CPU, then skips.
            if param.has_ue8m0_sf {
                return Err(SetUe8m0Error {
                    message: "CPU sf must not retain stale ue8m0_sf".to_string(),
                });
            }
            continue;
        }
        plan.entries.push(Ue8m0Entry {
            sf,
            transpose_sf1,
            has_ue8m0_sf: param.has_ue8m0_sf,
        });
    }
    plan.fp8_count = plan.entries.len();
    Ok(plan)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_full_name_handles_root() {
        assert_eq!(param_full_name("", "weight"), "weight");
        assert_eq!(param_full_name("a", "weight"), "a.weight");
        assert_eq!(param_full_name("a.b", "weight"), "a.b.weight");
    }

    #[test]
    fn model_params_collects_names_and_persistent_buffers() {
        let model: Module<i32> = Module {
            name: String::new(),
            parameters: vec![("w".to_string(), 1)],
            buffers: vec![],
            non_persistent_buffers: vec![],
            children: vec![
                Module {
                    name: "layer".to_string(),
                    parameters: vec![("w".to_string(), 2), ("b".to_string(), 3)],
                    buffers: vec![("running".to_string(), 4), ("scratch".to_string(), 5)],
                    non_persistent_buffers: vec!["scratch".to_string()],
                    children: vec![Module {
                        name: "attn".to_string(),
                        parameters: vec![("q".to_string(), 6)],
                        buffers: vec![],
                        non_persistent_buffers: vec![],
                        children: vec![],
                    }],
                },
                // tied parameter shared across distinct modules is retained
                Module {
                    name: "head".to_string(),
                    parameters: vec![("w".to_string(), 1)],
                    buffers: vec![],
                    non_persistent_buffers: vec![],
                    children: vec![],
                },
            ],
        };
        let params = model_params(&model);
        let names: Vec<&str> = params.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "w",
                "layer.w",
                "layer.b",
                "layer.running",
                "layer.attn.q",
                "head.w",
            ]
        );
        // non-persistent buffer excluded
        assert!(!names.contains(&"layer.scratch"));
        // tied parameter retained under both names
        assert!(names.contains(&"w") && names.contains(&"head.w"));
    }

    fn fp8(shape: Vec<usize>, sf_shape: Vec<usize>, device: Device) -> Fp8Param {
        Fp8Param {
            mxfp4: false,
            is_engram: false,
            dtype: DType::Float8E4M3Fn,
            shape,
            einsum_info: None,
            n_experts: None,
            sf: ScaleTensor {
                shape: sf_shape,
                device,
            },
            has_ue8m0_sf: false,
        }
    }

    #[test]
    fn scale_tensor_view_groups() {
        let sf = ScaleTensor {
            shape: vec![4, 8],
            device: Device::Other,
        };
        assert_eq!(sf.last_dim(), 8);
        assert_eq!(sf.numel(), 32);
        // num_groups None -> unchanged
        assert_eq!(sf.view_groups(None).shape, vec![4, 8]);
        // num_groups 0 -> unchanged (Python `if num_groups` falsy)
        assert_eq!(sf.view_groups(Some(0)).shape, vec![4, 8]);
        // view(g, -1, last)
        assert_eq!(sf.view_groups(Some(4)).shape, vec![4, 1, 8]);
        assert_eq!(sf.view_groups(Some(2)).shape, vec![2, 2, 8]);
    }

    #[test]
    fn collect_ue8m0_sf_selection_and_flags() {
        let mut einsum = fp8(vec![4, 8], vec![2, 1], Device::Other);
        einsum.einsum_info = Some((2, 2, 8)); // h*d==4==shape[0], r==8==shape[1]
        let mut experts = fp8(vec![8, 8], vec![4, 2], Device::Other);
        experts.n_experts = Some(4);
        let meta = fp8(vec![8, 8], vec![1, 1], Device::Meta);
        let cpu = fp8(vec![8, 8], vec![1, 1], Device::Cpu);

        let plan = collect_ue8m0_sf(&[einsum, experts, meta, cpu]).unwrap();
        // meta + cpu skipped
        assert_eq!(plan.fp8_count, 2);
        // einsum: num_groups=h=2, transpose_sf1=true; sf.view(2,-1,last)
        assert!(plan.entries[0].transpose_sf1);
        assert_eq!(plan.entries[0].sf.shape.first().copied(), Some(2));
        // n_experts grouped, transpose_sf1=false
        assert!(!plan.entries[1].transpose_sf1);
        assert_eq!(plan.entries[1].sf.shape, vec![4, 1, 2]);
    }

    #[test]
    fn collect_ue8m0_sf_asserts() {
        // mxfp4 rejected
        let mut p = fp8(vec![8, 8], vec![1, 1], Device::Other);
        p.mxfp4 = true;
        assert!(collect_ue8m0_sf(&[p]).is_err());
        // is_engram rejected
        let mut p = fp8(vec![8, 8], vec![1, 1], Device::Other);
        p.is_engram = true;
        assert!(collect_ue8m0_sf(&[p]).is_err());
        // wrong dtype rejected
        let mut p = fp8(vec![8, 8], vec![1, 1], Device::Other);
        p.dtype = DType::Other;
        assert!(collect_ue8m0_sf(&[p]).is_err());
        // non-2D rejected
        let p = fp8(vec![8], vec![1], Device::Other);
        assert!(collect_ue8m0_sf(&[p]).is_err());
        // bad einsum_info rejected
        let mut p = fp8(vec![4, 8], vec![1, 1], Device::Other);
        p.einsum_info = Some((3, 3, 8)); // h*d=9 != 4
        assert!(collect_ue8m0_sf(&[p]).is_err());
        // CPU with stale ue8m0_sf rejected
        let mut p = fp8(vec![8, 8], vec![1, 1], Device::Cpu);
        p.has_ue8m0_sf = true;
        assert!(collect_ue8m0_sf(&[p]).is_err());
    }
}
