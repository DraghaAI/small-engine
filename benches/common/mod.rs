//! Shared pure-Rust benchmark harness for `DraghaEngine_Rust` (`--offline` safe).

#![allow(dead_code)]

use std::hint::black_box;
use std::time::{Duration, Instant};

/// Deterministic SplitMix64 PRNG (zero external crates).
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5
    }
}

pub fn fill_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    (0..len).map(|_| rng.next_f32()).collect()
}

pub fn fill_i32(len: usize, modulo: i32, seed: u64) -> Vec<i32> {
    let mut rng = SplitMix64::new(seed);
    let m = modulo.max(1) as u64;
    (0..len).map(|_| (rng.next_u64() % m) as i32).collect()
}

/// CLI filter parsed from `std::env::args()` (`--filter` or positional substring).
pub fn active_filter() -> Option<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for (idx, arg) in args.iter().enumerate() {
        if arg == "--bench" || arg.starts_with('-') {
            continue;
        }
        if idx > 0 && args[idx - 1] == "--filter" {
            return Some(arg.clone());
        }
        return Some(arg.clone());
    }
    None
}

pub fn matches_filter(name: &str, filter: &Option<String>) -> bool {
    match filter {
        None => true,
        Some(pat) => name.contains(pat.as_str()),
    }
}

pub fn print_header(suite: &str) {
    println!("\n=== Benchmark Suite: {suite} ===");
    println!(
        "{:<48} | {:>10} | {:>10} | {:>10} | {:>14}",
        "benchmark", "min", "p50", "p95", "throughput"
    );
    println!("{}", "-".repeat(104));
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000.0 {
        format!("{:.3} ms", ns / 1_000_000.0)
    } else if ns >= 1_000.0 {
        format!("{:.3} us", ns / 1_000.0)
    } else {
        format!("{:.1} ns", ns)
    }
}

fn fmt_throughput(p50_ns: f64, work_units: f64, unit: &str) -> String {
    if p50_ns <= 0.0 || work_units <= 0.0 {
        return "-".to_string();
    }
    let sec = p50_ns * 1e-9;
    let rate = work_units / sec;
    match unit {
        "FLOP" => {
            if rate >= 1e9 {
                format!("{:.2} GFLOPS", rate / 1e9)
            } else {
                format!("{:.2} MFLOPS", rate / 1e6)
            }
        }
        "B" => {
            if rate >= 1e9 {
                format!("{:.2} GB/s", rate / 1e9)
            } else {
                format!("{:.2} MB/s", rate / 1e6)
            }
        }
        other => {
            if rate >= 1e6 {
                format!("{:.2} M{other}/s", rate / 1e6)
            } else if rate >= 1e3 {
                format!("{:.2} K{other}/s", rate / 1e3)
            } else {
                format!("{:.2} {other}/s", rate)
            }
        }
    }
}

/// Runs warmup, then `samples` timed batches (auto-calibrating `iters_per_sample`
/// so each sample targets >= `target_sample_ms` or at least 1 call), and prints
/// min / p50 / p95 + throughput.
pub fn bench_sample<R, F>(
    name: &str,
    filter: &Option<String>,
    warmup_iters: usize,
    samples: usize,
    work_units: f64,
    unit: &str,
    mut f: F,
) -> Result<(), String>
where
    F: FnMut() -> Result<R, String>,
{
    if !matches_filter(name, filter) {
        return Ok(());
    }

    for _ in 0..warmup_iters.max(1) {
        black_box(f()?);
    }

    // Calibrate inner batch size so very fast ops don't drown in Instant::now() overhead.
    let probe_t0 = Instant::now();
    black_box(f()?);
    let probe_ns = probe_t0.elapsed().as_nanos().max(1);
    let target_ns = Duration::from_millis(8).as_nanos();
    let batch_iters = ((target_ns / probe_ns).clamp(1, 20_000)) as usize;

    let sample_count = samples.max(5);
    let mut per_iter_ns = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let t0 = Instant::now();
        for _ in 0..batch_iters {
            black_box(f()?);
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        per_iter_ns.push(elapsed_ns / batch_iters as f64);
    }

    per_iter_ns.sort_by(|a, b| a.total_cmp(b));
    let min_ns = per_iter_ns[0];
    let p50_ns = per_iter_ns[sample_count / 2];
    let p95_idx = ((sample_count as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(sample_count - 1);
    let p95_ns = per_iter_ns[p95_idx];

    println!(
        "{:<48} | {:>10} | {:>10} | {:>10} | {:>14}",
        name,
        fmt_ns(min_ns),
        fmt_ns(p50_ns),
        fmt_ns(p95_ns),
        fmt_throughput(p50_ns, work_units, unit),
    );
    Ok(())
}
