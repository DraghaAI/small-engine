//! Fit ServeCast coefficients ONLY from user-supplied real GPU iteration JSON.
//!
//! This program performs no GPU execution and cannot authenticate provenance.
//! It requires an explicit provenance declaration and stable run identifiers.
//!
//! cargo run --offline --features cuda --example servecast_calibrate -- \
//!   --model config.json --gpu h100-sxm \
//!   --real-gpu-measurements measurements.json --provenance "real GPU export: run-42"

use dragha_engine::engine::servecast::advisor::{
    hardware_from_sku, model_from_attrdict, PrecisionConfig, StoragePrecision,
};
use dragha_engine::engine::servecast::fit::{fit_measured_iterations, MeasuredIteration};
use dragha_engine::AttrDict;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct MeasurementFile {
    measurements: Vec<MeasuredIteration>,
    #[serde(default)]
    holdout: Vec<MeasuredIteration>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("servecast_calibrate: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let args = parse_args(raw)?;
    require_keys(
        &args,
        &[
            "--model",
            "--gpu",
            "--real-gpu-measurements",
            "--provenance",
        ],
    )?;
    let measured_path = required_path(&args, "--real-gpu-measurements")?;
    let trained = read_measurements(&measured_path)?;
    let (training, mut holdout) = (trained.measurements, trained.holdout);
    let holdout_file = args.get("--holdout-measurements").map(PathBuf::from);
    if let Some(path) = &holdout_file {
        if !holdout.is_empty() {
            return Err("supplied holdout both inline and via --holdout-measurements".into());
        }
        let holdout_contents = read_measurements(path)?;
        if !holdout_contents.measurements.is_empty() {
            return Err("--holdout-measurements must contain only nonempty holdout data; inline measurements must be empty".into());
        }
        holdout = holdout_contents.holdout;
        if holdout.is_empty() {
            return Err("--holdout-measurements file must contain a nonempty holdout array".into());
        }
        if args.get("--holdout-provenance").is_none() {
            return Err("--holdout-provenance is required with --holdout-measurements".into());
        }
    }
    let precision = StoragePrecision::parse(arg_or(&args, "--precision", "bf16"))?;
    let clock = args
        .get("--clock-mhz")
        .map(|value| number(value, "--clock-mhz").map(|value| value * 1.0e6))
        .transpose()?;
    let graph_batch_sizes = args
        .get("--graph-batches")
        .map(|value| uints(value, "--graph-batches"))
        .transpose()?
        .unwrap_or_default();
    let model_path = required_path(&args, "--model")?;
    let adapted = model_from_attrdict(
        &AttrDict::from_value(read_json(&model_path)?),
        PrecisionConfig::uniform(precision),
    )?;
    let hardware = hardware_from_sku(
        required(&args, "--gpu")?,
        precision,
        clock,
        graph_batch_sizes,
    )?;
    let fit = fit_measured_iterations(&adapted.params, &hardware, &training, &holdout)?;
    let report = json!({
        "status": "fitted_to_user_supplied_real_gpu_observations",
        "prediction_only": true,
        "measurement_notice": "coefficients fitted to supplied observations; no GPU executed, no live-speed or speedup claim",
        "provenance": {
            "user_declaration": required(&args, "--provenance")?,
            "independently_verified": false,
            "training_file": measured_path,
            "holdout_file": holdout_file,
            "holdout_user_declaration": args.get("--holdout-provenance"),
        },
        "model": {
            "path": model_path,
            "parameters": adapted.params,
            "architecture": adapted.architecture,
            "limitations": adapted.limitations,
        },
        "hardware": {
            "sku": required(&args, "--gpu")?,
            "precision": precision,
            "parameters": hardware,
            "provenance": "conservative specification table; measured-run clock and graph settings must match these inputs",
        },
        "coefficients": fit.coefficients,
        "quality": {
            "train_weighted_mape": fit.training_quality.weighted_mape,
            "train_observations": fit.training_quality.observations,
            "branch_fixed_sweeps": fit.training_quality.iterations,
            "branch_boundaries_handled": "initial roofline branches fixed; no iterative branch reassignment",
            "holdout_mape": fit.holdout_mape,
            "holdout_observations": fit.holdout_observations,
            "quality_notice": "MAPE describes these supplied observations only; nonzero training error and finite holdout do not establish general validation",
            "bounded_parameters": "eta_c constrained to (0, 1]; c0/c_d clamped by the existing fitter physical bounds",
        },
        "measurements": {
            "training": training.iter().map(measurement_provenance).collect::<Vec<_>>(),
            "holdout": holdout.iter().map(measurement_provenance).collect::<Vec<_>>(),
            "fabricated_samples": 0,
        },
        "predictor": fit.predictor,
    });
    let mut report = report;
    if let Some(path) = args.get("--runtime-out") {
        let artifact = dragha_engine::engine::servecast::runtime::CalibrationArtifact::new(fit.clone());
        let serialized = serde_json::to_vec_pretty(&artifact).map_err(|error| error.to_string())?;
        fs::write(path, serialized)
            .map_err(|error| format!("cannot write runtime artifact {path}: {error}"))?;
        report["runtime_artifact"] = json!({
            "path": path,
            "scheduling_eligible": artifact.eligible_for_scheduling(),
            "exact_model_and_hardware_match_required": true,
        });
    }
    let rendered = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    if let Some(path) = args.get("--out") {
        fs::write(path, &rendered)
            .map_err(|error| format!("cannot write calibration report {path}: {error}"))?;
    }
    println!("{rendered}");
    Ok(())
}

fn measurement_provenance(measurement: &MeasuredIteration) -> Value {
    json!({
        "measurement_id": measurement.measurement_id,
        "source": measurement.source,
        "measured_seconds": measurement.measured_seconds,
    })
}

fn read_measurements(path: &Path) -> Result<MeasurementFile, String> {
    let file: MeasurementFile = serde_json::from_value(read_json(path)?)
        .map_err(|error| format!("invalid measurement file {}: {error}", path.display()))?;
    for measurement in file.measurements.iter().chain(file.holdout.iter()) {
        measurement
            .validate()
            .map_err(|error| format!("refusing measurement input {}: {error}", path.display()))?;
    }
    Ok(file)
}

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes = fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    // serde_json rejects nonstandard NaN/Infinity tokens. Numbers too large for
    // f64 are subsequently rejected by the explicit measurement validations.
    serde_json::from_str(&bytes)
        .map_err(|error| format!("invalid JSON {}: {error}", path.display()))
}

fn parse_args(raw: Vec<String>) -> Result<HashMap<String, String>, String> {
    const VALUE_KEYS: &[&str] = &[
        "--model",
        "--model-config",
        "--gpu",
        "--gpu-sku",
        "--real-gpu-measurements",
        "--provenance",
        "--holdout-measurements",
        "--holdout-provenance",
        "--out",
        "--runtime-out",
        "--precision",
        "--clock-mhz",
        "--graph-batches",
    ];
    let mut result = HashMap::new();
    let mut iter = raw.into_iter();
    while let Some(key) = iter.next() {
        if !VALUE_KEYS.contains(&key.as_str()) {
            return Err(format!("unknown argument {key:?}; use --help"));
        }
        let value = iter
            .next()
            .ok_or_else(|| format!("{key} requires a value"))?;
        if value.starts_with("--") {
            return Err(format!("{key} requires a value, found option {value}"));
        }
        let canonical = match key.as_str() {
            "--model-config" => "--model",
            "--gpu-sku" => "--gpu",
            other => other,
        };
        if result.insert(canonical.to_owned(), value).is_some() {
            return Err(format!("duplicate argument {canonical}"));
        }
    }
    Ok(result)
}

fn require_keys(args: &HashMap<String, String>, keys: &[&str]) -> Result<(), String> {
    for key in keys {
        required(args, key)?;
    }
    Ok(())
}

fn required<'a>(args: &'a HashMap<String, String>, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .map(String::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| format!("required argument {key} is missing or empty"))
}

fn required_path(args: &HashMap<String, String>, key: &str) -> Result<PathBuf, String> {
    required(args, key).map(PathBuf::from)
}

fn arg_or<'a>(args: &'a HashMap<String, String>, key: &str, fallback: &'a str) -> &'a str {
    args.get(key).map(String::as_str).unwrap_or(fallback)
}

fn number(value: &str, key: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .map_err(|_| format!("{key} must be finite and numeric"))
}

fn uints(value: &str, key: &str) -> Result<Vec<u64>, String> {
    value
        .split(',')
        .map(|entry| {
            entry
                .parse::<u64>()
                .map_err(|_| format!("{key} must contain comma-separated nonnegative integers"))
        })
        .collect()
}

const HELP: &str = "Fit ServeCast from user-supplied REAL GPU measurements only

Usage:
  servecast_calibrate --model CONFIG.json --gpu SKU
    --real-gpu-measurements FILE --provenance TEXT [options]

Required:
  --real-gpu-measurements FILE  JSON with measurements: [MeasuredIteration]
  --provenance TEXT             user declaration identifying the real GPU export

Input JSON:
  {
    \"measurements\": [
      {\"measurement_id\": \"run-42-iter-1\", \"source\": \"profiler-export\",
       \"batch\": {\"prefill_chunks\": [], \"decode_requests\": [
         {\"context_tokens\": 512, \"count\": 1}]},
       \"measured_seconds\": 0.01, \"weight\": null}
    ],
    \"holdout\": []
  }
At least three training samples and nonempty exact batch compositions are needed.
Every duration is the observed mean iteration time in seconds. Values must be
finite and positive. Do not substitute analytical, generated or placeholder times.
The program neither executes GPU work nor independently verifies provenance.
Weights default to 1/T^2; all fitting uses the existing branch-fixed solver.

Options:
  --model-config FILE          alias for --model
  --gpu-sku SKU                alias for --gpu
  --holdout-measurements FILE  JSON with a nonempty holdout array, no training use
  --holdout-provenance TEXT    required with a separate holdout file
  --precision bf16|fp16|fp32   default bf16; must match measured storage
  --clock-mhz N                measured fixed core clock in MHz
  --graph-batches N,N          graph sizes used in the measured run
  --out FILE                   also write coefficient/quality JSON to FILE
  --runtime-out FILE           write exact model/hardware/fit runtime artifact

Training weighted MAPE and optional real holdout MAPE are reported separately.
No synthetic durations, general validation conclusion, or speedup is provided.";
