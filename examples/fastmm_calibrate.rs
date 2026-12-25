//! GPU-only calibration and numerical validation for native FP32 FastMM.
//! Every timing is measured with CUDA events. There are no synthetic costs,
//! calibration identities, or error coefficients.

use dragha_engine::device::cuda::fastmm::{current_calibration_key, CudaVendorGemm};
use dragha_engine::device::cuda::ffi::CudaCachingAllocator;
use dragha_engine::perf::fastmm::calib::FastmmCalibration;
use dragha_engine::perf::fastmm::error_model::{
    fit_error_model, ErrorObservation, MeasuredPrefixError,
};
use dragha_engine::perf::fastmm::plan::{FastmmPlan, FastmmPlanLevel, LeafPlan, PlanCaps};
use dragha_engine::perf::fastmm::planner::{FastmmPlanner, PlanCalibration};
use dragha_engine::perf::fastmm::scheme::{all_schemes, scheme, SchemeId};

use std::collections::HashMap;

fn main() {
    if let Err(error) = run() {
        eprintln!("fastmm_calibrate: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args = arguments()?;
    if args.contains_key("--help") {
        println!("--m N --k N --n N --out FILE [--m2 N --k2 N --n2 N] [--device ID] [--repetitions 20] [--workspace-mb 512]");
        return Ok(());
    }
    let shape = (
        dimension(&args, "--m")?,
        dimension(&args, "--k")?,
        dimension(&args, "--n")?,
    );
    let second = (
        optional_dimension(&args, "--m2", shape.0)?,
        optional_dimension(&args, "--k2", shape.1)?,
        optional_dimension(&args, "--n2", shape.2)?,
    );
    let device = number(&args, "--device", 0)?;
    let repetitions = number(&args, "--repetitions", 20)?;
    let workspace_mb = number(&args, "--workspace-mb", 512)?;
    if repetitions < 3 || workspace_mb == 0 {
        return Err("at least three samples and a nonzero workspace are required".into());
    }
    let schemes = all_schemes().to_vec();
    for &id in &schemes {
        let descriptor = scheme(id);
        if shape.0 % descriptor.grid.0 != 0
            || shape.1 % descriptor.grid.1 != 0
            || shape.2 % descriptor.grid.2 != 0
        {
            return Err(format!(
                "calibration shape must select {id:?}; use --m/--k divisible by 6 and --n divisible by 6"
            ));
        }
    }
    let backend = CudaVendorGemm::new(device, CudaCachingAllocator::new(device), 7)?;
    backend.set_max_workspace_bytes(workspace_mb << 20);

    // Verify the actual CUDA L/R/P/cubic-leaf path against the strict-FP32
    // cuBLASLt leaf. Small K also makes hostile-path numerical errors detectable.
    let parity_shape = (6, 6, 6);
    let mut seed = 0x51a7_c31bu64;
    let parity_a = random_inputs(parity_shape.0 * parity_shape.1, &mut seed);
    let parity_b = random_inputs(parity_shape.2 * parity_shape.1, &mut seed);
    let mut reference = vec![0.0; parity_shape.0 * parity_shape.2];
    backend.execute_fp32_leaf(
        &parity_a,
        &parity_b,
        &mut reference,
        parity_shape.0,
        parity_shape.1,
        parity_shape.2,
    )?;
    let classical_exact_error =
        exact_relative_error(&parity_a, &parity_b, &reference, parity_shape);
    let mut identity_report = Vec::new();
    eprintln!("FP32 leaf / f64 relative L2: {classical_exact_error}");
    for &id in &schemes {
        let mut plan = one_level_plan(id, parity_shape);
        plan.error_growth = 1.0;
        plan.workspace_bytes = workspace_mb << 20;
        let mut actual = vec![0.0; reference.len()];
        backend.execute_native_plan(&plan, &parity_a, &parity_b, &mut actual)?;
        eprintln!(
            "{id:?} CUDA / f64 relative L2: {}",
            exact_relative_error(&parity_a, &parity_b, &actual, parity_shape)
        );
        let error = relative_l2(&actual, &reference)?;
        if error > 2e-5 {
            return Err(format!(
                "{id:?} CUDA identity/parity check failed against FP32 cuBLASLt: relative L2 {error}"
            ));
        }
        identity_report
            .push(serde_json::json!({"scheme": format!("{id:?}"), "relative_l2": error}));
    }

    let mut plan_calibration = PlanCalibration {
        id: current_calibration_key(device)?.scheme_crc,
        fp32_leaf: true,
        ..PlanCalibration::default()
    };
    let mut max_bandwidth_bytes_s = 0.0f64;
    let mut timing_report = Vec::new();
    for &shape in &[shape, second] {
        for streams in [1u8, 4, 6] {
            let seconds = measure(repetitions, || {
                backend.time_fp32_leaf_batch_ms(
                    &vec![0.25; shape.0 * shape.1],
                    &vec![0.25; shape.2 * shape.1],
                    shape.0,
                    shape.1,
                    shape.2,
                    1,
                    streams,
                )
            })? / 1000.0;
            plan_calibration.leaf_seconds.insert(
                PlanCalibration::leaf_key(shape.0, shape.1, shape.2, streams),
                seconds,
            );
            timing_report.push(serde_json::json!({"kind": "one_fp32_leaf", "shape": shape, "streams": streams, "seconds": seconds}));
        }
    }
    for &id in &schemes {
        for &shape in &[shape, second] {
            for depth in 1..=2 {
                let levels: Vec<_> = (0..depth).map(|_| id).collect();
                if !can_execute_levels(&levels, shape) {
                    return Err(format!(
                        "{id:?} recursive calibration must be valid at depth two"
                    ));
                }
                let mut recursive = FastmmPlan {
                    levels: levels
                        .iter()
                        .copied()
                        .map(|scheme| FastmmPlanLevel {
                            scheme,
                            pass_threads: 1,
                        })
                        .collect(),
                    leaf: Some(LeafPlan::Vendor { streams: 6 }),
                    shape,
                    ..Default::default()
                };
                let levels = recursive.levels.clone();
                let ids = levels.iter().map(|level| level.scheme).collect::<Vec<_>>();
                let workspace = retained_fastmm_bytes(&ids, shape)? + 4 * shape.0 * shape.2;
                if workspace > (workspace_mb << 20) {
                    timing_report.push(serde_json::json!({
                        "kind": "skipped_exceeds_workspace_mb",
                        "scheme": format!("{id:?}"),
                        "depth": depth,
                        "shape": shape,
                        "workspace_bytes": workspace,
                        "workspace_cap_bytes": workspace_mb << 20,
                    }));
                    continue;
                }
                let seconds = measure(repetitions, || {
                    backend.time_native_plan_ms(
                        &recursive,
                        &vec![0.25; shape.0 * shape.1],
                        &vec![0.25; shape.2 * shape.1],
                        &mut vec![0.0; shape.0 * shape.2],
                    )
                })? / 1000.0;
                recursive.levels = levels.clone();
                plan_calibration.subtree_seconds.insert(
                    PlanCalibration::subtree_key(&levels, shape.0, shape.1, shape.2),
                    seconds,
                );
                plan_calibration.subtree_workspace_bytes.insert(
                    PlanCalibration::subtree_key(&levels, shape.0, shape.1, shape.2),
                    workspace,
                );
                timing_report.push(serde_json::json!({"kind": "measured_recursive_prefix", "scheme": format!("{id:?}"), "depth": depth, "shape": shape, "seconds": seconds, "workspace_bytes": workspace}));
            }
            let mut passes = 0.0;
            let mut pass_timings = Vec::new();
            for pass in 0..3 {
                let seconds =
                    measure(repetitions, || backend.time_transform_ms(id, pass, shape))? / 1000.0;
                pass_timings.push(seconds);
                passes += seconds;
            }
            // The runtime launches the three passes independently; their sum is
            // the conservative sequential estimate used by this one-level model.
            plan_calibration.pass_seconds.insert(
                PlanCalibration::pass_key(id, shape.0, shape.1, shape.2, 1),
                passes,
            );
            let descriptor = scheme(id);
            let subshape = (
                shape.0 / descriptor.grid.0,
                shape.1 / descriptor.grid.1,
                shape.2 / descriptor.grid.2,
            );
            let traffic_bytes = 4.0
                * ((shape.0 * shape.1 + descriptor.rank * subshape.0 * subshape.1)
                    + (shape.1 * shape.2 + descriptor.rank * subshape.1 * subshape.2)
                    + (descriptor.rank * subshape.0 * subshape.2 + shape.0 * shape.2))
                    as f64;
            if passes > 0.0 {
                max_bandwidth_bytes_s = max_bandwidth_bytes_s.max(traffic_bytes / passes);
            }
            let seconds = measure(repetitions, || {
                backend.time_fp32_leaf_batch_ms(
                    &vec![0.25; subshape.0 * subshape.1],
                    &vec![0.25; subshape.2 * subshape.1],
                    subshape.0,
                    subshape.1,
                    subshape.2,
                    descriptor.rank,
                    6,
                )
            })? / 1000.0;
            // Product timing is the complete rank batch divided by rank. The
            // planner reconstructs the calibrated whole-batch cost, including
            // stream concurrency and joins, rather than rxa serial launch.
            plan_calibration.product_seconds.insert(
                PlanCalibration::product_key(id, subshape.0, subshape.1, subshape.2, 1),
                seconds / descriptor.rank as f64,
            );
            timing_report.push(serde_json::json!({
                "scheme": format!("{id:?}"), "shape": shape,
                "l_r_p_seconds": pass_timings, "rank_batch_seconds": seconds
            }));
        }
    }

    let mut observations = Vec::new();
    for &levels in &[
        &[][..],
        &[SchemeId::Sw][..],
        &[SchemeId::Sw, SchemeId::Sw][..],
        &[SchemeId::R633][..],
        &[SchemeId::R336][..],
        &[SchemeId::R363][..],
    ] {
        if !can_execute_levels(levels, shape) {
            return Err("error observations require a shape shared by every scheme".into());
        }
        let mut classical_sum = 0.0;
        let mut measured_sum = 0.0;
        for _ in 0..3 {
            let a = random_inputs(shape.0 * shape.1, &mut seed);
            let b = random_inputs(shape.2 * shape.1, &mut seed);
            let (measured, classical) = numerical_error_units(&backend, levels, shape, &a, &b)?;
            measured_sum += measured;
            classical_sum += classical;
        }
        let classical = classical_sum / 3.0;
        let measured = measured_sum / 3.0;
        let classical_c = classical / (shape.1 as f64).sqrt();
        if !classical_c.is_finite() || classical_c <= 0.0 {
            return Err(
                "FP32 reference matches f64 too closely to calibrate; vary input magnitudes".into(),
            );
        }
        observations.push(ErrorObservation {
            levels: levels.to_vec(),
            k: shape.1,
            classical_c,
            measured_growth: measured / classical,
        });
    }
    let error = fit_error_model(&observations, &schemes)?;
    plan_calibration.error_model = error;
    plan_calibration.classical_c = observations[0].classical_c;
    plan_calibration.memory_bandwidth_bytes_s = max_bandwidth_bytes_s;
    let prefix_errors = observations
        .iter()
        .filter(|obs| !obs.levels.is_empty())
        .map(|obs| MeasuredPrefixError {
            levels: obs.levels.clone(),
            shape,
            growth: obs.measured_growth,
            classical_c: obs.classical_c,
        })
        .collect();
    let calibration = FastmmCalibration {
        schema_version: FastmmCalibration::SCHEMA_VERSION,
        key: current_calibration_key(device)?,
        plan: plan_calibration,
        error,
        prefix_errors,
        gpu_verified_schemes: schemes,
        created_by: "fastmm_calibrate: target-GPU transform identities, CUDA event timings, measured FP32/f64 Frobenius error".into(),
    };
    calibration.validate_for(&current_calibration_key(device)?, true)?;
    std::fs::write(args["--out"].as_str(), calibration.to_json()?).map_err(|e| e.to_string())?;
    let mut planner = FastmmPlanner::new(calibration.plan.clone());
    let mut selected_plans = Vec::new();
    for &s in &[shape, second] {
        for &cap in &[1.0f64, 1.25f64] {
            let plan = planner.plan(
                s.0,
                s.1,
                s.2,
                PlanCaps {
                    max_error_growth: cap,
                    max_workspace_bytes: workspace_mb << 20,
                    ..PlanCaps::default()
                },
            );
            let leaf_only = planner.plan(
                s.0,
                s.1,
                s.2,
                PlanCaps {
                    max_depth: 0,
                    ..PlanCaps::default()
                },
            );
            selected_plans.push(serde_json::json!({
                "shape": s,
                "max_error_growth_cap": cap,
                "levels": format!("{:?}", plan.levels.iter().map(|l| l.scheme).collect::<Vec<_>>()),
                "leaf_only": plan.is_leaf_only(),
                "plan_time_s": plan.time_s,
                "leaf_time_s": leaf_only.time_s,
                "error_growth": plan.error_growth,
                "workspace_bytes": plan.workspace_bytes,
            }));
        }
    }
    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "status": "target_gpu_verified_calibration",
        "artifact": args["--out"],
        "gpu_identities": identity_report,
        "timings": timing_report,
        "numerical_observations": observations.iter().map(|obs| serde_json::json!({
            "levels": format!("{:?}", obs.levels), "classical_c": obs.classical_c, "growth": obs.measured_growth
        })).collect::<Vec<_>>(),
        "error_model": error,
        "selected_plans": selected_plans,
    })).map_err(|e| e.to_string())?);
    Ok(())
}

fn retained_fastmm_bytes(
    levels: &[SchemeId],
    root: (usize, usize, usize),
) -> Result<usize, String> {
    fn visit(
        levels: &[SchemeId],
        index: usize,
        shape: (usize, usize, usize),
        total: &mut usize,
    ) -> Result<(), String> {
        if index == levels.len() {
            return Ok(());
        }
        let descriptor = scheme(levels[index]);
        let (g1, g2, g3) = descriptor.grid;
        if shape.0 % g1 != 0 || shape.1 % g2 != 0 || shape.2 % g3 != 0 {
            return Err("workspace estimator received an invalid recursive plan".into());
        }
        let subshape = (shape.0 / g1, shape.1 / g2, shape.2 / g3);
        let elements = [
            subshape.0 * subshape.1,
            subshape.1 * subshape.2,
            subshape.0 * subshape.2,
        ]
        .into_iter()
        .map(|extent| {
            descriptor
                .rank
                .checked_mul(extent)
                .ok_or("FastMM workspace overflow")
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum::<usize>();
        *total = total
            .checked_add(4 * elements)
            .ok_or("FastMM workspace overflow")?;
        for _ in 0..descriptor.rank {
            visit(levels, index + 1, subshape, total)?;
        }
        Ok(())
    }
    let mut total = 0;
    visit(levels, 0, root, &mut total)?;
    Ok(total)
}

fn one_level_plan(id: SchemeId, shape: (usize, usize, usize)) -> FastmmPlan {
    FastmmPlan {
        levels: vec![FastmmPlanLevel {
            scheme: id,
            pass_threads: 1,
        }],
        leaf: Some(LeafPlan::Vendor { streams: 6 }),
        shape,
        ..Default::default()
    }
}

fn can_execute_levels(levels: &[SchemeId], mut shape: (usize, usize, usize)) -> bool {
    levels.len() <= 3
        && levels.iter().all(|&id| {
            let d = scheme(id);
            let valid =
                shape.0 % d.grid.0 == 0 && shape.1 % d.grid.1 == 0 && shape.2 % d.grid.2 == 0;
            shape = (shape.0 / d.grid.0, shape.1 / d.grid.1, shape.2 / d.grid.2);
            valid
        })
}

fn numerical_error_units(
    backend: &CudaVendorGemm,
    levels: &[SchemeId],
    shape: (usize, usize, usize),
    a: &[f32],
    b: &[f32],
) -> Result<(f64, f64), String> {
    let mut classical = vec![0.0; shape.0 * shape.2];
    backend.execute_fp32_leaf(a, b, &mut classical, shape.0, shape.1, shape.2)?;
    let measured = if levels.is_empty() {
        classical.clone()
    } else {
        let mut plan = FastmmPlan {
            levels: levels
                .iter()
                .map(|&scheme| FastmmPlanLevel {
                    scheme,
                    pass_threads: 1,
                })
                .collect(),
            leaf: Some(LeafPlan::Vendor { streams: 6 }),
            shape,
            ..Default::default()
        };
        plan.workspace_bytes = 512 << 20;
        let mut output = vec![0.0; classical.len()];
        backend.execute_native_plan(&plan, a, b, &mut output)?;
        output
    };
    let mut reference = vec![0.0f64; classical.len()];
    for i in 0..shape.0 {
        for j in 0..shape.2 {
            reference[i * shape.2 + j] = (0..shape.1)
                .map(|x| f64::from(a[i * shape.1 + x]) * f64::from(b[j * shape.1 + x]))
                .sum();
        }
    }
    let norm = |values: &[f32]| -> Result<f64, String> {
        let sum: f64 = values
            .iter()
            .zip(&reference)
            .map(|(&actual, &exact)| {
                let delta = f64::from(actual) - exact;
                delta * delta
            })
            .sum();
        if !sum.is_finite() {
            return Err("nonfinite numerical error measurement".into());
        }
        Ok(sum.sqrt())
    };
    let roundoff = f64::from(f32::EPSILON);
    Ok((norm(&measured)? / roundoff, norm(&classical)? / roundoff))
}

fn exact_relative_error(a: &[f32], b: &[f32], actual: &[f32], shape: (usize, usize, usize)) -> f64 {
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for i in 0..shape.0 {
        for j in 0..shape.2 {
            let exact: f64 = (0..shape.1)
                .map(|p| f64::from(a[i * shape.1 + p]) * f64::from(b[j * shape.1 + p]))
                .sum();
            numerator += (f64::from(actual[i * shape.2 + j]) - exact).powi(2);
            denominator += exact.powi(2);
        }
    }
    (numerator / denominator).sqrt()
}

fn relative_l2(actual: &[f32], reference: &[f32]) -> Result<f64, String> {
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for (&a, &r) in actual.iter().zip(reference) {
        numerator += (f64::from(a) - f64::from(r)).powi(2);
        denominator += f64::from(r).powi(2);
    }
    if !numerator.is_finite() || !denominator.is_finite() || denominator == 0.0 {
        return Err("invalid CUDA identity comparison".into());
    }
    Ok((numerator / denominator).sqrt())
}

fn random_inputs(count: usize, seed: &mut u64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let center = ((*seed >> 32) as i32 % 201 - 100) as f32 / 100.0;
            let exponent = ((*seed >> 24) & 15) as i32 - 8;
            let scale = if i % 37 == 0 {
                2.0f32.powi(exponent)
            } else {
                1.0
            };
            center * scale
        })
        .collect()
}

fn measure(
    mut repetitions: usize,
    mut timing: impl FnMut() -> Result<f64, String>,
) -> Result<f64, String> {
    for _ in 0..2 {
        let _ = timing()?;
    }
    let mut samples = Vec::with_capacity(repetitions);
    while repetitions > 0 {
        let seconds = timing()? / 1000.0;
        if !seconds.is_finite() || seconds <= 0.0 {
            return Err("zero or nonfinite CUDA timing rejected".into());
        }
        samples.push(seconds);
        repetitions -= 1;
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[samples.len() / 2] * 1000.0)
}

fn number<T: std::str::FromStr>(
    args: &HashMap<String, String>,
    key: &str,
    default: T,
) -> Result<T, String> {
    args.get(key)
        .map(|value| value.parse::<T>())
        .transpose()
        .map_err(|_| format!("invalid {key}"))
        .map(|value| value.unwrap_or(default))
}

fn dimension(args: &HashMap<String, String>, key: &str) -> Result<usize, String> {
    number(args, key, 0).and_then(|value| {
        if value == 0 {
            Err(format!("{key} must be positive and present"))
        } else {
            Ok(value)
        }
    })
}

fn optional_dimension(
    args: &HashMap<String, String>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    number(args, key, default)
}

fn arguments() -> Result<HashMap<String, String>, String> {
    let mut result = HashMap::new();
    let mut raw = std::env::args().skip(1);
    while let Some(key) = raw.next() {
        if key == "--help" || key == "-h" {
            result.insert("--help".into(), "1".into());
            continue;
        }
        if !matches!(
            key.as_str(),
            "--m"
                | "--k"
                | "--n"
                | "--m2"
                | "--k2"
                | "--n2"
                | "--device"
                | "--out"
                | "--repetitions"
                | "--workspace-mb"
        ) {
            return Err(format!("unknown argument {key:?}"));
        }
        let value = raw
            .next()
            .ok_or_else(|| format!("{key} requires a value"))?;
        if result.insert(key.clone(), value).is_some() {
            return Err(format!("duplicate {key}"));
        }
    }
    for key in ["--m", "--k", "--n", "--out"] {
        if !result.contains_key(key) {
            return Err(format!("missing required {key}"));
        }
    }
    Ok(result)
}
