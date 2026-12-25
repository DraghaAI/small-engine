//! Configuration and hardware adapters for ServeCast reports.
//!
//! The hardware table contains conservative analytical defaults, not device
//! discovery or measured kernel rates. MLA is conservatively represented as an
//! ordinary full-attention shape; the existing predictor therefore does not
//! claim MLA compression or FlashMLA/DeepMLA kernel behavior.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{HardwareParams, HybridGdnQsaShape, ModelParams, MoeShape};
use super::{Prediction, ServeCast};

use super::sim::{
    required_iteration_bound, simulate_closed_workload, SimRequest, SimulationBounds,
    SimulationConfig, SimulationReport,
};
use crate::attrdict::AttrDict;

/// Supported weight/KV storage precision for the analytical roofline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoragePrecision {
    /// BFloat16 weights and cache, two bytes per element.
    Bf16,
    /// IEEE FP16 weights and cache, two bytes per element.
    Fp16,
    /// IEEE FP32 weights and cache, four bytes per element.
    Fp32,
}

impl StoragePrecision {
    /// Parse the stable CLI/API spelling of a storage precision.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp16" | "float16" | "half" => Ok(Self::Fp16),
            "fp32" | "float32" | "f32" | "float" => Ok(Self::Fp32),
            _ => Err("storage precision must be bf16, fp16, or fp32".into()),
        }
    }

    /// Storage bytes used for both model weights and individual KV elements.
    pub fn bytes(self) -> f64 {
        match self {
            Self::Bf16 | Self::Fp16 => 2.0,
            Self::Fp32 => 4.0,
        }
    }
}

/// One inclusive hardware specification range. Values are specifications, not
/// observations; `sustained` is the deliberately conservative roofline input.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConservativeRate {
    /// Lower end of the published/configuration-dependent range.
    pub minimum: f64,
    /// Upper end of the published/configuration-dependent range.
    pub maximum: f64,
    /// Selected conservative value, always equal to `minimum`.
    pub sustained: f64,
}

impl ConservativeRate {
    const fn at_minimum(minimum: f64, maximum: f64) -> Self {
        Self {
            minimum,
            maximum,
            sustained: minimum,
        }
    }

    fn validate(&self, description: &str) -> Result<(), String> {
        if self.minimum.is_finite()
            && self.minimum > 0.0
            && self.maximum.is_finite()
            && self.maximum >= self.minimum
            && self.sustained == self.minimum
        {
            Ok(())
        } else {
            Err(format!("invalid conservative {description} range"))
        }
    }
}

/// Static SKU entry used by [`hardware_from_sku`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareSpec {
    /// Stable SKU spelling accepted by the CLI.
    pub sku: &'static str,
    /// Memory bandwidth range in bytes/second.
    pub memory_bandwidth_bytes_per_sec: ConservativeRate,
    /// Dense BF16/FP16 tensor arithmetic range in FLOP/second at the reference
    /// clock. Sparsity-advertised peaks are deliberately excluded.
    pub tensor_flops_per_sec: ConservativeRate,
    /// Dense FP32 arithmetic range in FLOP/second at the reference clock.
    /// TensorFloat32 rates are not substituted for true FP32.
    pub fp32_flops_per_sec: ConservativeRate,
    /// Reference clock paired with the table peak, in hertz.
    pub reference_clock_hz: f64,
    /// Human-readable scope of the specification range.
    pub specification_note: &'static str,
}

// These are vendor peak/configuration specifications, rounded down where a
// vendor publishes a fractional value. They are not empirical throughput data.
// Actual SKU, power/clock state, GEMM shape and kernels can produce lower rates.
const HARDWARE_TABLE: &[HardwareSpec] = &[
    HardwareSpec {
        sku: "a100-sxm80",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(1.555e12, 2.039e12),
        tensor_flops_per_sec: ConservativeRate::at_minimum(312.0e12, 312.0e12),
        fp32_flops_per_sec: ConservativeRate::at_minimum(19.5e12, 19.5e12),
        reference_clock_hz: 1.410e9,
        specification_note: "A100 SXM 40/80 GB configurations; dense tensor peaks, no sparsity",
    },
    HardwareSpec {
        sku: "h100-sxm",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(3.0e12, 3.35e12),
        tensor_flops_per_sec: ConservativeRate::at_minimum(989.0e12, 989.0e12),
        fp32_flops_per_sec: ConservativeRate::at_minimum(67.0e12, 67.0e12),
        reference_clock_hz: 1.830e9,
        specification_note: "H100 SXM 80 GB (SM 9.0a); dense Hopper tensor peaks, no sparsity",
    },
    HardwareSpec {
        sku: "h100-pcie",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(2.0e12, 2.0e12),
        tensor_flops_per_sec: ConservativeRate::at_minimum(756.0e12, 756.0e12),
        fp32_flops_per_sec: ConservativeRate::at_minimum(51.0e12, 51.0e12),
        reference_clock_hz: 1.620e9,
        specification_note: "H100 PCIe 80 GB (SM 9.0a); dense Hopper tensor peaks, no sparsity",
    },
    HardwareSpec {
        sku: "h100-nvl",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(3.9e12, 3.9e12),
        tensor_flops_per_sec: ConservativeRate::at_minimum(835.0e12, 835.0e12),
        fp32_flops_per_sec: ConservativeRate::at_minimum(60.0e12, 60.0e12),
        reference_clock_hz: 1.785e9,
        specification_note: "H100 NVL 94 GB (SM 9.0a); dense Hopper tensor peaks, no sparsity",
    },
    HardwareSpec {
        sku: "h200-sxm",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(4.8e12, 4.8e12),
        tensor_flops_per_sec: ConservativeRate::at_minimum(989.0e12, 989.0e12),
        fp32_flops_per_sec: ConservativeRate::at_minimum(67.0e12, 67.0e12),
        reference_clock_hz: 1.830e9,
        specification_note: "H200 SXM 141 GB (SM 9.0a); dense Hopper tensor peaks, no sparsity",
    },
    HardwareSpec {
        sku: "h200-nvl",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(4.8e12, 4.8e12),
        tensor_flops_per_sec: ConservativeRate::at_minimum(835.0e12, 835.0e12),
        fp32_flops_per_sec: ConservativeRate::at_minimum(60.0e12, 60.0e12),
        reference_clock_hz: 1.785e9,
        specification_note: "H200 NVL 141 GB (SM 9.0a); dense Hopper tensor peaks, no sparsity",
    },
    HardwareSpec {
        sku: "b200-sxm",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(7.7e12, 8.0e12),
        tensor_flops_per_sec: ConservativeRate::at_minimum(2.2e15, 2.25e15),
        fp32_flops_per_sec: ConservativeRate::at_minimum(75.0e12, 80.0e12),
        reference_clock_hz: 1.965e9,
        specification_note: "B200 configuration-dependent specifications; dense, no sparsity",
    },
    HardwareSpec {
        sku: "rtx-5070-ti",
        memory_bandwidth_bytes_per_sec: ConservativeRate::at_minimum(8.96e11, 8.96e11),
        tensor_flops_per_sec: ConservativeRate::at_minimum(87.9e12, 87.9e12),
        fp32_flops_per_sec: ConservativeRate::at_minimum(43.9e12, 43.9e12),
        reference_clock_hz: 2.452e9,
        specification_note: "RTX 5070 Ti (GB203) GDDR7 896 GB/s; dense FP32-accumulate BF16/FP16 tensor peak, no sparsity",
    },
];

/// Return the complete explicit hardware table.
pub fn hardware_table() -> &'static [HardwareSpec] {
    HARDWARE_TABLE
}

/// Map a CUDA device name (e.g. `"NVIDIA H100 80GB HBM3"`, `"NVIDIA H200"`)
/// to its closest ServeCast hardware SKU in [`HARDWARE_TABLE`].
pub fn sku_from_device_name(name: &str) -> Option<&'static str> {
    let lower = name.to_ascii_lowercase();
    if lower.contains("h200") {
        if lower.contains("nvl") {
            Some("h200-nvl")
        } else {
            Some("h200-sxm")
        }
    } else if lower.contains("h100") {
        if lower.contains("nvl") {
            Some("h100-nvl")
        } else if lower.contains("pcie") {
            Some("h100-pcie")
        } else {
            Some("h100-sxm")
        }
    } else if lower.contains("b200") {
        Some("b200-sxm")
    } else if lower.contains("5070 ti") || lower.contains("5070-ti") {
        Some("rtx-5070-ti")
    } else if lower.contains("a100") {
        Some("a100-sxm80")
    } else {
        None
    }
}

/// Convert a supported SKU to conservative predictor parameters.
///
/// `core_clock_hz` must describe the target operating clock. Defaults are used
/// only where `None` is supplied; no device is queried. The selected bandwidth
/// is the low end of the entry's configuration range, which biases predicted
/// durations high rather than promising best-case throughput.
pub fn hardware_from_sku(
    sku: &str,
    precision: StoragePrecision,
    core_clock_hz: Option<f64>,
    graph_batch_sizes: Vec<u64>,
) -> Result<HardwareParams, String> {
    let spec = hardware_table()
        .iter()
        .find(|spec| spec.sku == sku.to_ascii_lowercase())
        .ok_or_else(|| {
            format!(
                "unsupported GPU SKU {sku:?}; supported SKUs: {}",
                hardware_table()
                    .iter()
                    .map(|spec| spec.sku)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    spec.memory_bandwidth_bytes_per_sec
        .validate("memory bandwidth")?;
    spec.tensor_flops_per_sec.validate("tensor FLOPs")?;
    spec.fp32_flops_per_sec.validate("FP32 FLOPs")?;
    if !spec.reference_clock_hz.is_finite() || spec.reference_clock_hz <= 0.0 {
        return Err(format!(
            "GPU SKU {sku:?} has an invalid reference clock in the table"
        ));
    }
    let clock = core_clock_hz.unwrap_or(spec.reference_clock_hz);
    let hardware = HardwareParams {
        memory_bandwidth_bytes_per_sec: spec.memory_bandwidth_bytes_per_sec.sustained,
        peak_flops_per_sec: match precision {
            StoragePrecision::Bf16 | StoragePrecision::Fp16 => spec.tensor_flops_per_sec.sustained,
            StoragePrecision::Fp32 => spec.fp32_flops_per_sec.sustained,
        },
        reference_clock_hz: spec.reference_clock_hz,
        core_clock_hz: clock,
        graph_batch_sizes,
    };
    hardware.validate()?;
    Ok(hardware)
}

/// Explicit precision inputs required because HF dtype metadata does not
/// describe the actual resident weights and KV-cache storage reliably.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrecisionConfig {
    /// Bytes per active stored weight.
    pub weight_bytes_per_parameter: f64,
    /// Bytes per stored KV-cache element.
    pub kv_cache_bytes_per_element: f64,
}

impl PrecisionConfig {
    /// Use the same precision for weights and the KV cache.
    pub fn uniform(precision: StoragePrecision) -> Self {
        let bytes = precision.bytes();
        Self {
            weight_bytes_per_parameter: bytes,
            kv_cache_bytes_per_element: bytes,
        }
    }
}

/// How an existing model configuration was mapped into the core predictor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureMode {
    /// Conventional query/KV head dimensions map directly to the predictor.
    FullAttention,
    /// MLA metadata was detected but no MLA reduction was applied; explicit
    /// full-attention dimensions are used as a conservative fallback.
    MlaFullAttentionFallback,
    /// Qwen4 hybrid Gated DeltaNet + QSA sparse attention: constant-memory
    /// GDN decode state plus capped-2048 QSA KV reads on full-attention layers.
    HybridGdnQsa,
}

/// Configuration adaptation, including non-performance modeling caveats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelAdaptation {
    /// Parameters accepted by the unchanged analytical predictor.
    pub params: ModelParams,
    /// Shape-mapping mode.
    pub architecture: ArchitectureMode,
    /// Hybrid GDN+QSA parameters when `architecture == ArchitectureMode::HybridGdnQsa`.
    #[serde(default)]
    pub hybrid: Option<HybridGdnQsaShape>,
    /// All approximation/fallback notices suitable for API or CLI output.
    pub limitations: Vec<String>,
}

impl ModelAdaptation {
    /// Construct a [`ServeCast`] predictor, attaching [`Self::hybrid`] when present.
    pub fn build_predictor(
        &self,
        hardware: HardwareParams,
        timing: super::TimingCoefficients,
        fit_mape: Option<f64>,
    ) -> Result<ServeCast, String> {
        let pred = ServeCast::new(self.params.clone(), hardware, timing, fit_mape)?;
        match &self.hybrid {
            Some(hybrid) => pred.with_hybrid(hybrid.clone()),
            None => Ok(pred),
        }
    }
}

/// Adapt either an HF `config.json`, its `text_config`, a DraghaEngine
/// `model_cfg.gpt`, or a wrapper containing `gpt` into predictor parameters.
///
/// Only homogeneous dense or uniform-expert MoE configurations are supported.
/// Dense-layer/FFN-layer exceptions, quantization, multimodal parts, routing,
/// tensor parallelism and per-layer heterogeneous attention are not inferred.
pub fn model_from_attrdict(
    config: &AttrDict,
    precision: PrecisionConfig,
) -> Result<ModelAdaptation, String> {
    let map = select_model_map(config)?;
    let hidden_size = required_u64(map, &["hidden_size"])?;
    let num_layers = required_u64(
        map,
        &["num_hidden_layers", "n_layer", "num_layers", "n_layers"],
    )?;
    let num_query_heads = required_u64(map, &["num_attention_heads", "n_head", "num_query_heads"])?;
    let is_mla = map.contains_key("kv_lora_rank")
        || map.contains_key("q_lora_rank")
        || map.contains_key("qk_nope_head_dim");
    let num_kv_heads = optional_u64(map, &["num_key_value_heads", "num_kv_heads"])?
        .unwrap_or(if is_mla { num_query_heads } else { 0 });
    if num_kv_heads == 0 {
        return Err("num_key_value_heads is required for a non-MLA configuration".into());
    }
    let vocab_size = required_u64(map, &["vocab_size"])?;
    let ffn_intermediate_size = optional_u64(map, &["intermediate_size"])?.unwrap_or(0);
    // Qwen4: `gpt.intermediate_size` mirrors the shared-expert width; the MoE
    // block below prefers it as the shared fallback.
    let moe_map = map.get("moe").and_then(Value::as_object);
    let moe_source = moe_map.unwrap_or(map);
    let num_experts = optional_u64(moe_source, &["n_routed_experts", "num_experts"])?
        .or(optional_u64(map, &["num_experts"])?)
        .unwrap_or(0);
    let moe = if num_experts > 0 {
        let expert_intermediate_size = required_u64(
            moe_source,
            &["moe_intermediate_size", "expert_intermediate_size"],
        )
        .or(optional_u64(map, &["moe_intermediate_size"])?.map_or_else(
            || Err("missing model configuration field moe_intermediate_size".to_string()),
            |v| Ok(v),
        ))?;
        let shared_fallback = if ffn_intermediate_size > 0 {
            ffn_intermediate_size
        } else {
            expert_intermediate_size
        };
        Some(MoeShape {
            num_experts,
            top_k: required_u64(moe_source, &["num_experts_per_tok", "top_k"])
                .or(optional_u64(map, &["num_experts_per_tok"])?.map_or_else(
                    || Err("missing model configuration field num_experts_per_tok".to_string()),
                    |v| Ok(v),
                ))?,
            expert_intermediate_size,
            num_shared_experts: optional_u64(
                moe_source,
                &["n_shared_experts", "num_shared_experts"],
            )?
            .or(optional_u64(map, &["n_shared_experts"])?.or(Some(1)))
            .unwrap_or(0),
            shared_expert_intermediate_size: optional_u64(
                moe_source,
                &["shared_expert_intermediate_size", "intermediate_size"],
            )?
            .or(optional_u64(map, &["shared_expert_intermediate_size"])?)
            .unwrap_or(shared_fallback),
        })
    } else {
        None
    };
    let params = ModelParams {
        hidden_size,
        num_layers,
        num_query_heads,
        num_kv_heads,
        vocab_size,
        ffn_intermediate_size,
        weight_bytes_per_parameter: precision.weight_bytes_per_parameter,
        kv_cache_bytes_per_element: precision.kv_cache_bytes_per_element,
        moe,
    };
    params.validate()?;
    let mut limitations = vec![
        "analytical roofline only: active uniform expert widths and full decoder layers".to_owned(),
        "no tensor parallelism, quantization kernels, scheduling, queueing, or KV-capacity model"
            .to_owned(),
    ];
    let layer_types = map.get("layer_types").and_then(Value::as_array);
    let has_linear_layer = layer_types.is_some_and(|arr| {
        arr.iter()
            .any(|v| v.as_str() == Some("linear_attention"))
    });
    let is_hybrid_gdn_qsa = has_linear_layer
        || (map.contains_key("linear_num_key_heads") && map.contains_key("indexer_budget"));

    let (architecture, hybrid) = if is_hybrid_gdn_qsa {
        let (num_gdn_layers, num_qsa_layers) = if let Some(arr) = layer_types {
            let gdn = arr
                .iter()
                .filter(|v| v.as_str() == Some("linear_attention"))
                .count() as u64;
            let qsa = arr
                .iter()
                .filter(|v| v.as_str() == Some("full_attention"))
                .count() as u64;
            if gdn + qsa == num_layers {
                (gdn, qsa)
            } else {
                let qsa = num_layers / 4;
                (num_layers - qsa, qsa)
            }
        } else {
            let qsa = num_layers / 4;
            (num_layers - qsa, qsa)
        };
        let lin_k_heads = optional_u64(map, &["linear_num_key_heads"])?.unwrap_or(16);
        let lin_v_heads = optional_u64(map, &["linear_num_value_heads"])?.unwrap_or(32);
        let lin_k_dim = optional_u64(map, &["linear_key_head_dim"])?.unwrap_or(128);
        let lin_v_dim = optional_u64(map, &["linear_value_head_dim"])?.unwrap_or(128);
        let lin_conv_k = optional_u64(map, &["linear_conv_kernel_dim"])?.unwrap_or(4);
        let ssm_bytes = match map.get("mamba_ssm_dtype").and_then(Value::as_str) {
            Some("bf16") | Some("bfloat16") => 2u64,
            _ => 4u64,
        };
        let gdn_qkv_width = 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim;
        let gdn_state_per_layer = lin_v_heads * lin_k_dim * lin_v_dim * ssm_bytes
            + gdn_qkv_width * lin_conv_k.saturating_sub(1) * 2;
        // Read + write GDN state per decode request across all GDN layers.
        let gdn_state_bytes_per_request = num_gdn_layers
            .saturating_mul(2)
            .saturating_mul(gdn_state_per_layer);
        let qsa_budget_tokens = optional_u64(map, &["indexer_budget"])?.unwrap_or(2048);
        let qsa_head_dim =
            optional_u64(map, &["head_dim"])?.unwrap_or(hidden_size / num_query_heads);
        let indexer_compress_ratio =
            optional_u64(map, &["indexer_compress_ratio"])?.unwrap_or(4);
        let indexer_kv_heads = optional_u64(map, &["indexer_kv_heads"])?.unwrap_or(1);
        let indexer_head_dim = optional_u64(map, &["indexer_head_dim"])?.unwrap_or(128);
        limitations.push(format!(
            "HybridGdnQsa: constant-memory GDN decode ({num_gdn_layers} layers) + capped-{qsa_budget_tokens} QSA decode ({num_qsa_layers} layers)"
        ));
        (
            ArchitectureMode::HybridGdnQsa,
            Some(HybridGdnQsaShape {
                num_gdn_layers,
                num_qsa_layers,
                gdn_state_bytes_per_request,
                qsa_budget_tokens,
                qsa_head_dim,
                indexer_compress_ratio,
                indexer_kv_heads,
                indexer_head_dim,
            }),
        )
    } else if is_mla {
        limitations.push(
            "MLA detected: using unmodified full-attention query/KV dimensions without latent-cache savings; MLA kernels and KV compression are not modeled"
                .to_owned(),
        );
        (ArchitectureMode::MlaFullAttentionFallback, None)
    } else {
        (ArchitectureMode::FullAttention, None)
    };
    if map.contains_key("text_config")
        || map.contains_key("vision_config")
        || config.get_object("text_config").is_some()
        || config.get_object("vision_config").is_some()
    {
        limitations.push("only the selected language-model configuration is represented".into());
    }
    Ok(ModelAdaptation {
        params,
        architecture,
        hybrid,
        limitations,
    })
}

fn select_model_map(config: &AttrDict) -> Result<&Map<String, Value>, String> {
    if let Some(gpt) = config.get_object("gpt") {
        return Ok(gpt);
    }
    if !config.as_map().contains_key("hidden_size") {
        if let Some(text) = config.get_object("text_config") {
            return Ok(text);
        }
    }
    if config.is_empty() {
        Err("model configuration must be a nonempty JSON object".into())
    } else {
        Ok(config.as_map())
    }
}

fn optional_u64(map: &Map<String, Value>, keys: &[&str]) -> Result<Option<u64>, String> {
    for key in keys {
        if let Some(value) = map.get(*key) {
            if value.is_null() {
                continue;
            }
            return value.as_u64().map(Some).ok_or_else(|| {
                format!("model configuration field {key} must be a nonnegative integer")
            });
        }
    }
    Ok(None)
}

fn required_u64(map: &Map<String, Value>, keys: &[&str]) -> Result<u64, String> {
    optional_u64(map, keys)?
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("missing or zero model configuration field {}", keys[0]))
}

/// Shape describing one advisor computation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadShape {
    /// Number of independent requests.
    pub requests: u64,
    /// Prompt tokens per request in this homogeneous shape.
    pub input_tokens: u64,
    /// Already-cached prefix before the first scheduled prefill chunk.
    #[serde(default)]
    pub cached_tokens: u64,
    /// Output tokens per request, including the token emitted at prefill.
    pub output_tokens: u64,
    /// Maximum prefill tokens per request per iteration.
    pub prefill_chunk_tokens: u64,
    /// Must be absent: this closed-workload reconstruction performs prefill
    /// and pure decode, not mixed iterations.
    #[serde(default)]
    pub mixed_decode_batch: Option<u64>,
}

impl WorkloadShape {
    /// Validate finite, nonempty inputs without imposing an arbitrary workload cap.
    pub fn validate(&self) -> Result<(), String> {
        if self.requests == 0 || self.input_tokens == 0 || self.output_tokens == 0 {
            return Err("requests, input_tokens, and output_tokens must be positive".into());
        }
        if self.prefill_chunk_tokens == 0 {
            return Err("prefill_chunk_tokens must be positive".into());
        }
        if self.mixed_decode_batch.is_some() {
            return Err("mixed_decode_batch is not supported by this pure-decode replay".into());
        }
        self.input_tokens
            .checked_add(self.output_tokens)
            .and_then(|value| value.checked_add(self.cached_tokens))
            .ok_or_else(|| "request token counts overflow u64".to_owned())?;
        Ok(())
    }
}

/// Predicted aggregate and per-request service metrics, never measurements.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadEstimate {
    /// Completed/admitted request count assumed by this analytical estimate.
    pub requests: u64,
    /// Total prompt tokens, excluding cached prefixes.
    pub input_tokens: u128,
    /// Total generated tokens.
    pub output_tokens: u128,
    /// Predicted request tokens divided by predicted elapsed service seconds.
    pub throughput_tokens_per_sec: f64,
    /// Predicted completed requests divided by predicted elapsed service seconds.
    pub throughput_requests_per_sec: f64,
    /// Mean predicted time to the first output token over request waves.
    pub mean_ttft_seconds: f64,
    /// Mean predicted pure-decode interval after the first token.
    pub mean_decode_tpot_seconds: f64,
    /// Mean predicted per-request end-to-end service latency.
    pub mean_request_latency_seconds: f64,
    /// Total modeled service time, excluding arrival/queue delays.
    pub elapsed_seconds: f64,
    /// Predictor iteration count.
    pub iterations: u64,
    /// Whether the estimate used an optional mixed decode schedule.
    pub mixed_batch_mode: bool,
}

/// Advisor-shaped result for one homogeneous workload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdvisorEstimate {
    /// Echoed workload.
    pub workload: WorkloadShape,
    /// Scalar service predictions.
    pub estimate: WorkloadEstimate,
    /// First predicted batch used by the replay.
    pub first_prefill_prediction: Prediction,
    /// Final predictor batch, whether prefill or decode.
    pub last_prediction: Prediction,
    /// Whether this is an analytical prediction rather than a measured run.
    pub prediction_only: bool,
}

/// Estimate a homogeneous closed workload using only the existing predictor.
///
/// All requests are admitted together (the finite request count is the bound),
/// their prefill chunks run as batches, then synchronized pure decode runs.
/// This is a service-composition model, not a queueing or production scheduler.
pub fn estimate_workload(
    predictor: &ServeCast,
    shape: &WorkloadShape,
) -> Result<AdvisorEstimate, String> {
    shape.validate()?;
    let requests = usize::try_from(shape.requests)
        .map_err(|_| "request count does not fit this platform's address space".to_owned())?;
    let traces = (0..requests)
        .map(|index| SimRequest {
            id: format!("request-{index}"),
            input_tokens: shape.input_tokens,
            cached_tokens: shape.cached_tokens,
            output_tokens: shape.output_tokens,
        })
        .collect::<Vec<_>>();
    let config = SimulationConfig {
        max_concurrency: shape.requests,
        prefill_chunk_tokens: shape.prefill_chunk_tokens,
        max_iterations: required_iteration_bound(
            &traces,
            &SimulationConfig {
                max_concurrency: shape.requests,
                prefill_chunk_tokens: shape.prefill_chunk_tokens,
                max_iterations: 1,
            },
        )
        .max(1),
    };
    let replay = simulate_closed_workload(
        predictor,
        &traces,
        &config,
        SimulationBounds {
            max_requests: requests,
        },
    )?;
    advisor_from_replay(shape.clone(), replay)
}

/// Convert a completed arbitrary closed-workload replay into advisor-facing scalars.
pub fn advisor_from_replay(
    workload: WorkloadShape,
    replay: SimulationReport,
) -> Result<AdvisorEstimate, String> {
    workload.validate()?;
    let summary = replay.summary;
    let first_prefill_prediction = replay
        .iterations
        .iter()
        .find(|iteration| iteration.prediction.prefill_tokens > 0)
        .map(|iteration| iteration.prediction.clone())
        .ok_or_else(|| "completed replay contains no prefill prediction".to_owned())?;
    let last_prediction = replay
        .iterations
        .last()
        .map(|iteration| iteration.prediction.clone())
        .ok_or_else(|| "completed replay contains no iterations".to_owned())?;
    let total_tokens = (summary.input_tokens + summary.output_tokens) as f64;
    let estimate = WorkloadEstimate {
        requests: summary.requests as u64,
        input_tokens: summary.input_tokens,
        output_tokens: summary.output_tokens,
        throughput_tokens_per_sec: finite_positive(
            total_tokens / summary.elapsed_seconds,
            "token throughput",
        )?,
        throughput_requests_per_sec: summary.requests_per_sec,
        mean_ttft_seconds: summary.mean_ttft_seconds,
        mean_decode_tpot_seconds: summary.mean_decode_tpot_seconds,
        mean_request_latency_seconds: summary.mean_request_latency_seconds,
        elapsed_seconds: summary.elapsed_seconds,
        iterations: summary.iterations,
        mixed_batch_mode: false,
    };
    Ok(AdvisorEstimate {
        workload,
        estimate,
        first_prefill_prediction,
        last_prediction,
        prediction_only: true,
    })
}

fn finite_positive(value: f64, description: &str) -> Result<f64, String> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{description} must be finite and positive"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_qwen4_config_adapts_consistently_raw_and_loaded() {
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/model_executor/models/qwen4/testdata/tiny_qwen4_config.json");
        let loaded_attr =
            crate::hugging_face::model_config_loader::load_hf_model_config(&cfg_path).unwrap();
        // `load_hf_model_config` nests the flat HF keys under `gpt`, except
        // `moe` which is nested one level deeper (`gpt.moe`). Adapt both for
        // the raw-vs-loaded equivalence check.
        let gpt = loaded_attr.get_object("gpt").unwrap();
        let mut merged = gpt.clone();
        merged.remove("text_config");
        if let Some(moe) = gpt.get("moe").and_then(Value::as_object) {
            for (k, v) in moe {
                merged.entry(k.clone()).or_insert(v.clone());
            }
        }
        let raw_attr = AttrDict::from_value(Value::Object(merged));

        let prec = PrecisionConfig::uniform(StoragePrecision::Bf16);
        let raw_adapted = model_from_attrdict(&raw_attr, prec).unwrap();
        let loaded_adapted = model_from_attrdict(&loaded_attr, prec).unwrap();

        assert_eq!(raw_adapted.params, loaded_adapted.params);
        assert_eq!(raw_adapted.architecture, ArchitectureMode::HybridGdnQsa);
        assert_eq!(raw_adapted.hybrid, loaded_adapted.hybrid);
        let hybrid = raw_adapted.hybrid.as_ref().unwrap();
        assert_eq!(hybrid.num_gdn_layers, 3);
        assert_eq!(hybrid.num_qsa_layers, 1);
        assert_eq!(hybrid.qsa_budget_tokens, 16);
        let moe = raw_adapted.params.moe.as_ref().unwrap();
        assert_eq!(moe.num_experts, 8);
        assert_eq!(moe.top_k, 2);
        assert_eq!(moe.expert_intermediate_size, 32);
        assert_eq!(moe.num_shared_experts, 1);
        assert_eq!(moe.shared_expert_intermediate_size, 16);
        // Flat Qwen4 configs carry no text_config/vision nesting: no
        // language-model scoping limitation is reported.
        assert!(raw_adapted.limitations.iter().all(|msg| !msg
            .contains("language-model configuration")));
    }

    #[test]
    fn rtx_5070_ti_sku_uses_conservative_blackwell_specs() {
        let bf16 =
            hardware_from_sku("rtx-5070-ti", StoragePrecision::Bf16, None, vec![1, 2, 4]).unwrap();
        assert_eq!(bf16.memory_bandwidth_bytes_per_sec, 8.96e11);
        assert_eq!(bf16.peak_flops_per_sec, 87.9e12);
        assert_eq!(bf16.reference_clock_hz, 2.452e9);
        assert_eq!(bf16.core_clock_hz, 2.452e9);
        assert_eq!(bf16.graph_batch_sizes, vec![1, 2, 4]);

        let fp32 = hardware_from_sku(
            "rtx-5070-ti",
            StoragePrecision::Fp32,
            Some(2.0e9),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(fp32.peak_flops_per_sec, 43.9e12);
        assert_eq!(fp32.core_clock_hz, 2.0e9);
    }

    #[test]
    fn hopper_h100_h200_skus_and_device_name_detection() {
        let h100_sxm =
            hardware_from_sku("h100-sxm", StoragePrecision::Bf16, None, vec![1, 8]).unwrap();
        assert_eq!(h100_sxm.memory_bandwidth_bytes_per_sec, 3.0e12);
        assert_eq!(h100_sxm.peak_flops_per_sec, 989.0e12);

        let h100_pcie =
            hardware_from_sku("h100-pcie", StoragePrecision::Bf16, None, Vec::new()).unwrap();
        assert_eq!(h100_pcie.memory_bandwidth_bytes_per_sec, 2.0e12);
        assert_eq!(h100_pcie.peak_flops_per_sec, 756.0e12);
        assert_eq!(h100_pcie.reference_clock_hz, 1.620e9);

        let h100_nvl =
            hardware_from_sku("h100-nvl", StoragePrecision::Bf16, None, Vec::new()).unwrap();
        assert_eq!(h100_nvl.memory_bandwidth_bytes_per_sec, 3.9e12);
        assert_eq!(h100_nvl.peak_flops_per_sec, 835.0e12);
        assert_eq!(h100_nvl.reference_clock_hz, 1.785e9);

        let h200_sxm =
            hardware_from_sku("h200-sxm", StoragePrecision::Bf16, None, Vec::new()).unwrap();
        assert_eq!(h200_sxm.memory_bandwidth_bytes_per_sec, 4.8e12);
        assert_eq!(h200_sxm.peak_flops_per_sec, 989.0e12);

        let h200_nvl =
            hardware_from_sku("h200-nvl", StoragePrecision::Bf16, None, Vec::new()).unwrap();
        assert_eq!(h200_nvl.memory_bandwidth_bytes_per_sec, 4.8e12);
        assert_eq!(h200_nvl.peak_flops_per_sec, 835.0e12);
        assert_eq!(h200_nvl.reference_clock_hz, 1.785e9);

        assert_eq!(
            sku_from_device_name("NVIDIA H100 80GB HBM3"),
            Some("h100-sxm")
        );
        assert_eq!(sku_from_device_name("NVIDIA H100 PCIe"), Some("h100-pcie"));
        assert_eq!(sku_from_device_name("NVIDIA H100 NVL"), Some("h100-nvl"));
        assert_eq!(sku_from_device_name("NVIDIA H200"), Some("h200-sxm"));
        assert_eq!(sku_from_device_name("NVIDIA H200 NVL"), Some("h200-nvl"));
        assert_eq!(sku_from_device_name("NVIDIA B200"), Some("b200-sxm"));
        assert_eq!(
            sku_from_device_name("NVIDIA GeForce RTX 5070 Ti"),
            Some("rtx-5070-ti")
        );
        assert_eq!(sku_from_device_name("NVIDIA A100-SXM4-80GB"), Some("a100-sxm80"));
        assert_eq!(sku_from_device_name("Unknown GPU"), None);
    }

    #[test]
    fn qwen4_hybrid_gdn_qsa_adaptation_and_capped_decode() {
        let layer_types: Vec<&str> = (0..40)
            .map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" })
            .collect();
        let cfg = AttrDict::from_value(serde_json::json!({
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "n_shared_experts": 1,
            "shared_expert_intermediate_size": 512
        }));
        let adapted = model_from_attrdict(&cfg, PrecisionConfig::uniform(StoragePrecision::Bf16)).unwrap();
        assert_eq!(adapted.architecture, ArchitectureMode::HybridGdnQsa);
        let hybrid = adapted.hybrid.as_ref().unwrap();
        assert_eq!(hybrid.num_gdn_layers, 30);
        assert_eq!(hybrid.num_qsa_layers, 10);
        assert_eq!(hybrid.qsa_budget_tokens, 2048);

        let hardware = hardware_from_sku("h200-nvl", StoragePrecision::Bf16, None, vec![1, 8]).unwrap();
        let predictor = adapted
            .build_predictor(hardware, super::super::TimingCoefficients::default(), None)
            .unwrap();
        let p2k = predictor
            .predict(&super::super::BatchComposition {
                decode_requests: vec![super::super::DecodeRequest {
                    context_tokens: 2048,
                    count: 1,
                }],
                ..Default::default()
            })
            .unwrap();
        let p64k = predictor
            .predict(&super::super::BatchComposition {
                decode_requests: vec![super::super::DecodeRequest {
                    context_tokens: 65536,
                    count: 1,
                }],
                ..Default::default()
            })
            .unwrap();
        // Because main QSA KV is capped at 2048 tokens and GDN state is constant,
        // 64k context adds only compressed indexer K reads (1.25x vs ~8x+ if uncapped).
        assert!(p64k.attention_seconds > p2k.attention_seconds);
        assert!(p64k.attention_seconds < p2k.attention_seconds * 1.35);

        let uncapped = ServeCast::new(
            adapted.params.clone(),
            hardware_from_sku("h200-nvl", StoragePrecision::Bf16, None, vec![1, 8]).unwrap(),
            super::super::TimingCoefficients::default(),
            None,
        )
        .unwrap()
        .predict(&super::super::BatchComposition {
            decode_requests: vec![super::super::DecodeRequest {
                context_tokens: 65536,
                count: 1,
            }],
            ..Default::default()
        })
        .unwrap();
        assert!(p64k.attention_seconds * 10.0 < uncapped.attention_seconds);
    }
}
