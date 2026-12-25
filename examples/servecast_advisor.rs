//! Produce an analytical ServeCast estimate from JSON, never a GPU measurement.
//!
//! cargo run --offline --features cuda --example servecast_advisor -- \
//!   --model config.json --gpu h100-sxm --requests 8 --input 2048 --output 256

use dragha_engine::engine::servecast::advisor::{
    advisor_from_replay, hardware_from_sku, model_from_attrdict, AdvisorEstimate, PrecisionConfig,
    StoragePrecision, WorkloadShape,
};
use dragha_engine::engine::servecast::sim::{
    simulate_closed_workload, SimRequest, SimulationBounds, SimulationConfig,
};
use dragha_engine::engine::servecast::{ServeCast, TimingCoefficients};
use dragha_engine::AttrDict;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::PathBuf;

#[derive(Serialize)]
struct AdvisorReport {
    prediction_only: bool,
    measurement_notice: &'static str,
    workload: WorkloadShape,
    model: Value,
    hardware: Value,
    coefficients: Value,
    advisor: AdvisorEstimate,
    replay: Value,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("servecast_advisor: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let mut model = None;
    let mut model_config = None;
    let mut output = None;
    let mut gpu = None;
    let mut precision = "bf16".to_owned();
    let mut clock = None;
    let mut graphs = Vec::new();
    let mut calibration = None;
    let mut options = Arguments::new(args);
    while let Some(argument) = options.next() {
        match argument.as_str() {
            "--model" => model = Some(PathBuf::from(options.value("--model")?)),
            "--model-config" => {
                model_config = Some(PathBuf::from(options.value("--model-config")?))
            }
            "--gpu" | "--gpu-sku" => gpu = Some(options.value("--gpu")?),
            "--precision" => precision = options.value("--precision")?,
            "--clock-mhz" => clock = Some(options.number::<f64>("--clock-mhz")? * 1.0e6),
            "--calibration" | "--coefficients" => {
                calibration = Some(PathBuf::from(options.value("--calibration")?));
            }
            "--graph-batches" => graphs = options.uints("--graph-batches")?,
            "--requests" | "--input" | "--output" | "--cache" | "--prefill-chunk"
            | "--max-concurrency" | "--max-iterations" | "--eta-c" | "--c0-cycles"
            | "--cd-cycles" => {
                options.value(&argument)?;
            }
            "--out" => output = Some(PathBuf::from(options.value("--out")?)),
            other => return Err(format!("unknown argument {other:?}; use --help")),
        }
    }
    let model_path = model
        .or(model_config)
        .ok_or_else(|| "--model is required".to_owned())?;
    let gpu = gpu.ok_or_else(|| "--gpu is required; no hardware is auto-detected".to_owned())?;
    let json = read_json(&model_path)?;
    let storage = StoragePrecision::parse(&precision)?;
    let adapted = model_from_attrdict(
        &AttrDict::from_value(json),
        PrecisionConfig::uniform(storage),
    )?;
    let hardware = hardware_from_sku(&gpu, storage, clock, graphs)?;
    let calibrated = calibration
        .as_ref()
        .map(dragha_engine::engine::servecast::runtime::CalibrationArtifact::load)
        .transpose()?;
    let timing = if let Some(artifact) = calibrated.as_ref() {
        if ["--eta-c", "--c0-cycles", "--cd-cycles"]
            .into_iter()
            .any(|key| options.values.contains_key(key))
        {
            return Err(
                "calibration and manual coefficient overrides are mutually exclusive".into(),
            );
        }
        if !artifact.matches(&adapted.params, &hardware) {
            return Err("calibration does not match the advisor model, SKU, clock, precision, or graph ladder".into());
        }
        artifact.predictor().timing
    } else {
        TimingCoefficients {
            eta_c: options.get_number("--eta-c", 0.75)?,
            c0_cycles: options.get_number("--c0-cycles", 0.0)?,
            cd_cycles_per_decode: options.get_number("--cd-cycles", 0.0)?,
        }
    };
    timing.validate()?;
    let (predictor, coefficient_provenance) = if let Some(artifact) = calibrated {
        let fit_quality = json!({
            "train_weighted_mape": artifact.fit.training_quality.weighted_mape,
            "holdout_mape": artifact.fit.holdout_mape,
            "holdout_observations": artifact.fit.holdout_observations,
        });
        (
            artifact.predictor(),
            json!({"source": "target_calibrated_artifact", "path": calibration, "fit_quality": fit_quality}),
        )
    } else {
        let mut predictor = ServeCast::new(adapted.params.clone(), hardware.clone(), timing, None)?;
        predictor.source = dragha_engine::engine::servecast::CoefficientSource::OperatorDeclared;
        (
            predictor,
            Value::String("operator_declared_uncalibrated".to_owned()),
        )
    };
    let shape = WorkloadShape {
        requests: options.get_uint("--requests", 1)?,
        input_tokens: options.get_uint("--input", 1)?,
        cached_tokens: options.get_uint("--cache", 0)?,
        output_tokens: options.get_uint("--output", 1)?,
        prefill_chunk_tokens: options.get_uint("--prefill-chunk", 1024)?,
        mixed_decode_batch: None,
    };
    shape.validate()?;
    let max_concurrency = options.get_uint("--max-concurrency", shape.requests)?;
    if max_concurrency > shape.requests {
        return Err("--max-concurrency cannot exceed --requests for this homogeneous shape".into());
    }
    let config = SimulationConfig {
        max_concurrency,
        prefill_chunk_tokens: shape.prefill_chunk_tokens,
        max_iterations: options.get_uint("--max-iterations", 100000)?,
    };
    let request_count = usize::try_from(shape.requests)
        .map_err(|_| "--requests does not fit this platform's address space".to_owned())?;
    let requests: Vec<_> = (0..request_count)
        .map(|index| SimRequest {
            id: format!("request-{index}"),
            input_tokens: shape.input_tokens,
            cached_tokens: shape.cached_tokens,
            output_tokens: shape.output_tokens,
        })
        .collect();
    let replay = simulate_closed_workload(
        &predictor,
        &requests,
        &config,
        SimulationBounds {
            max_requests: request_count,
        },
    )?;
    let estimate = advisor_from_replay(shape.clone(), replay.clone())?;
    let hardware_block = json!({
        "requested_sku": gpu,
        "storage_precision": precision,
        "parameters": hardware,
        "provenance": "conservative vendor-specification table; not device discovery or measurement",
        "limitations": [
            "configuration and precision ranges are documented in docs/perf-servecast.md",
            "no tensor parallelism, quantization, kernel efficiency, thermal throttling, or dynamic clocks are discovered",
            "observed calibration must replace the default eta_c/c0/cd coefficients before using these estimates for deployment"
        ]
    });
    let report = AdvisorReport {
        prediction_only: true,
        measurement_notice: "ANALYTICAL PREDICTION ONLY; no GPU was executed and no performance validation is claimed",
        workload: shape,
        model: json!({
            "file": model_path,
            "parameters": adapted.params,
            "architecture": adapted.architecture,
            "limitations": adapted.limitations,
        }),
        hardware: hardware_block,
        coefficients: json!({
            "parameters": timing,
            "provenance": coefficient_provenance,
        }),
        advisor: estimate,
        replay: serde_json::to_value(&replay).map_err(|error| error.to_string())?,
    };
    let rendered = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    if let Some(path) = output {
        fs::write(&path, &rendered)
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    println!("{rendered}");
    Ok(())
}

fn read_json(path: &PathBuf) -> Result<Value, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| format!("invalid model JSON: {error}"))
}

struct Arguments {
    values: Map<String, Value>,
    pending: std::vec::IntoIter<String>,
}

impl Arguments {
    fn new(args: Vec<String>) -> Self {
        Self {
            values: Map::new(),
            pending: args.into_iter(),
        }
    }
    fn next(&mut self) -> Option<String> {
        self.pending.next()
    }
    fn value(&mut self, name: &str) -> Result<String, String> {
        let value = self
            .pending
            .next()
            .ok_or_else(|| format!("{name} requires a value"))?;
        self.values
            .insert(name.to_owned(), Value::String(value.clone()));
        Ok(value)
    }
    fn number<T: std::str::FromStr>(&mut self, name: &str) -> Result<T, String> {
        self.value(name)?
            .parse()
            .map_err(|_| format!("{name} has an invalid value"))
    }
    fn uints(&mut self, name: &str) -> Result<Vec<u64>, String> {
        self.value(name)?
            .split(',')
            .map(|value| {
                value
                    .parse::<u64>()
                    .map_err(|_| format!("{name} must contain comma-separated positive integers"))
            })
            .collect()
    }
    fn get_number(&self, key: &str, fallback: f64) -> Result<f64, String> {
        self.values
            .get(key)
            .and_then(Value::as_str)
            .map_or(Ok(fallback), |value| {
                value
                    .parse::<f64>()
                    .map_err(|_| format!("{key} must be numeric"))
            })
    }
    fn get_uint(&self, key: &str, fallback: u64) -> Result<u64, String> {
        self.values
            .get(key)
            .and_then(Value::as_str)
            .map_or(Ok(fallback), |value| {
                value
                    .parse::<u64>()
                    .map_err(|_| format!("{key} must be an integer"))
            })
    }
}

const HELP: &str = "ServeCast analytical advisor (predictions only)
Usage: servecast_advisor --model CONFIG.json --gpu SKU [options]

Required:
  --model FILE              HF config.json, text_config, or model_cfg wrapper JSON
  --gpu SKU                 a100-sxm80, h100-sxm, h200-sxm, b200-sxm, or rtx-5070-ti

Workload:
  --requests N              closed request count (default 1)
  --input N                 prompt tokens per request (default 1)
  --cache N                 already-cached prefix (default 0)
  --output N                total outputs/request including prefill token (default 1)
  --prefill-chunk N         chunk length (default 1024)
  --max-concurrency N       replay admission bound (default --requests)
  --max-iterations N        hard replay bound (default 100000)

Hardware/model:
  --precision bf16|fp16|fp32 (default bf16; no quantized SKU peak is inferred)
  --clock-mhz N             operating core clock in MHz (default table reference)
  --graph-batches N,N       CUDA graph token sizes
  --calibration FILE        validated runtime artifact from --runtime-out
  --eta-c X                 analytical compute efficiency (default 0.75; uncalibrated)
  --c0-cycles X             residual cycles (default 0)
  --cd-cycles X             residual cycles/decode (default 0)

Output:
  --model-config FILE       alias for --model
  --out FILE                also write the JSON report to FILE

The tool executes no GPU and reports no measured/validated throughput or speedup.
Use servecast_calibrate with real GPU JSON to obtain fitted coefficients.
Supported hardware is an explicit specification-range table, not auto-detection.";
