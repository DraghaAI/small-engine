//! CUTLASS-inspired GEMM benchmark: naive triple loop vs the structured kernel.
//!
//! Run with:
//! ```bash
//! cargo run --release --example cutlass_perf
//! ```

use std::hint::black_box;
use std::time::Instant;

use dragha_engine::perf::gemm::{gemm_nt, gemm_nt_naive, Epilogue, GemmConfig};
use dragha_engine::perf::tiling::TileShape;

fn fill(n: usize, mul: usize) -> Vec<f32> {
    let mut s = 12345usize;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(mul).wrapping_add(1013904223);
            (((s >> 8) & 0xFF_FFFF) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}

fn median_secs(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn run(m: usize, k: usize, n: usize) -> Result<(), String> {
    let a = fill(m * k, 1103515245);
    let b = fill(n * k, 1664525);
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    let cfg = GemmConfig {
        tile: TileShape::l1_resident(),
        ..GemmConfig::default()
    };

    let mut naive = vec![0.0f32; m * n];
    gemm_nt_naive(
        black_box(&a),
        black_box(&b),
        black_box(&mut naive),
        None,
        m,
        k,
        n,
    );
    let iters = if m >= 512 { 3 } else { 5 };
    let mut naive_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        gemm_nt_naive(
            black_box(&a),
            black_box(&b),
            black_box(&mut naive),
            None,
            m,
            k,
            n,
        );
        black_box(&naive);
        naive_times.push(t0.elapsed().as_secs_f64());
    }
    let naive_s = median_secs(naive_times);

    let mut fast = vec![0.0f32; m * n];
    let _ = gemm_nt(
        black_box(&a),
        black_box(&b),
        black_box(&mut fast),
        None,
        m,
        k,
        n,
        Epilogue::default(),
        cfg,
    )?;
    let mut fast_times = Vec::with_capacity(iters);
    let mut last_stats = None;
    for _ in 0..iters {
        let t1 = Instant::now();
        let stats = gemm_nt(
            black_box(&a),
            black_box(&b),
            black_box(&mut fast),
            None,
            m,
            k,
            n,
            Epilogue::default(),
            cfg,
        )?;
        black_box(&fast);
        fast_times.push(t1.elapsed().as_secs_f64());
        last_stats = Some(stats);
    }
    let stats = last_stats.ok_or_else(|| "missing gemm_nt stats".to_string())?;
    let fast_s = median_secs(fast_times);

    let max_err = naive
        .iter()
        .zip(&fast)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);

    println!(
        "M={m:<5} K={k:<5} N={n:<5} | naive {:8.3} ms ({:7.2} GFLOPS) | cutlass {:8.3} ms ({:7.2} GFLOPS) | speedup {:5.2}x | tiles={} splits={} stages={} smem={} KiB | max_err={:.2e}",
        naive_s * 1e3,
        flops / naive_s / 1e9,
        fast_s * 1e3,
        flops / fast_s / 1e9,
        naive_s / fast_s,
        stats.tiles,
        stats.splits,
        stats.stages,
        stats.shared_memory_bytes / 1024,
        max_err
    );
    Ok(())
}

fn main() -> Result<(), String> {
    println!("CUTLASS-inspired CPU GEMM (f32, D = A @ B^T)");
    println!("threads = {}\n", GemmConfig::default().resolved_threads());
    println!(
        "note: below ~256^2 the naive kernel still wins (every matrix is already L1/L2\n\
         resident, so blocking only adds staging cost); the structured kernel wins from\n\
         256^2 up, where the naive kernel re-streams operands from memory.\n"
    );
    for (m, k, n) in [
        (128usize, 128usize, 128usize),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 512, 512),
    ] {
        run(m, k, n)?;
    }
    Ok(())
}
