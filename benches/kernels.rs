//! Compute kernel benchmarks: CPU GEMM, Qwen4 QSA/GDN/Norm/RoPE, and MoE gate/MLP.

mod common;

use std::hint::black_box;

use common::{active_filter, bench_sample, fill_f32, print_header};
use dragha_engine::device::{ComputeBackend, CpuCompute, DeviceTensor};
use dragha_engine::model_executor::models::qwen4::gdn::{gdn_recurrent_step, GdnState};
use dragha_engine::model_executor::models::qwen4::moe::{softmax_topk, swiglu_gate_up};
use dragha_engine::model_executor::models::qwen4::norm::qwen4_rmsnorm;
use dragha_engine::model_executor::models::qwen4::qsa::{qsa_index_scores, sparse_gather, topk_groups};
use dragha_engine::model_executor::models::qwen4::rope::{apply_leading_rope, mrope_leading_cos_sin};
use dragha_engine::perf::gemm::{gemm_nt, gemm_nt_micro, Epilogue, GemmConfig};

fn main() -> Result<(), String> {
    let filter = active_filter();
    print_header("kernels");

    // 1. CPU GEMM (gemm_nt)
    for &(m, k, n) in &[
        (128usize, 128usize, 128usize),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 512, 512),
    ] {
        let a = fill_f32(m * k, 0x101);
        let b = fill_f32(n * k, 0x202);
        let mut d = vec![0.0f32; m * n];
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let samples = if m >= 1024 { 5 } else { 11 };
        let label = format!("gemm_nt_{m}x{k}x{n}");
        bench_sample(&label, &filter, 1, samples, flops, "FLOP", || {
            gemm_nt(
                black_box(&a),
                black_box(&b),
                black_box(&mut d),
                None,
                m,
                k,
                n,
                Epilogue::default(),
                GemmConfig::default(),
            )?;
            Ok(d[0])
        })?;
    }

    // Decode micro-kernels
    for &(m, k, n) in &[(1usize, 512usize, 2048usize), (4, 512, 512)] {
        let a = fill_f32(m * k, 0x303);
        let b = fill_f32(n * k, 0x404);
        let mut d = vec![0.0f32; m * n];
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let label = format!("gemm_nt_micro_{m}x{k}x{n}");
        bench_sample(&label, &filter, 3, 15, flops, "FLOP", || {
            gemm_nt_micro(
                black_box(&a),
                black_box(&b),
                black_box(&mut d),
                None,
                m,
                k,
                n,
            );
            Ok(d[0])
        })?;
    }

    // CpuCompute::matmul
    let cpu = CpuCompute;
    for &(m, k, n) in &[(1usize, 512usize, 512usize), (512, 512, 512)] {
        let a = DeviceTensor::new(vec![m, k], fill_f32(m * k, 0x505))?;
        let b = DeviceTensor::new(vec![k, n], fill_f32(k * n, 0x606))?;
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let samples = if m >= 512 { 7 } else { 15 };
        let label = format!("cpu_compute_matmul_{m}x{k}x{n}");
        bench_sample(&label, &filter, 1, samples, flops, "FLOP", || {
            let out = cpu.matmul(black_box(&a), black_box(&b))?;
            Ok(out.data[0])
        })?;
    }

    // 2. Qwen4 QSA Indexer, Leading MRoPE, RMSNorm, and GDN Recurrent Step
    let q_idx = fill_f32(4 * 128, 0x707);
    let (rope_cos, rope_sin) = mrope_leading_cos_sin(17, 64, 1e7);
    let rms_w = fill_f32(256, 0x717);
    for &ctx in &[512usize, 2048usize] {
        let groups = ctx / 4;
        let k_comp = fill_f32(groups * 128, 0x808);
        let qsa_label = format!("qsa_index_topk_gather_ctx{ctx}");
        bench_sample(
            &qsa_label,
            &filter,
            2,
            11,
            ctx as f64,
            "tok",
            || {
                let scores = qsa_index_scores(black_box(&q_idx), black_box(&k_comp));
                let top = topk_groups(&scores, 128);
                let gathered = sparse_gather(&k_comp, &top, 128);
                Ok(gathered[0])
            },
        )?;
    }

    let mut rope_x = fill_f32(16 * 256, 0x909);
    bench_sample(
        "qwen4_leading_mrope_h16_d256",
        &filter,
        2,
        15,
        (16 * 256) as f64,
        "elem",
        || {
            apply_leading_rope(black_box(&mut rope_x), 16, 256, &rope_cos, &rope_sin);
            Ok(rope_x[0])
        },
    )?;

    let rms_x = fill_f32(256, 0x919);
    bench_sample(
        "qwen4_rmsnorm_zero_centered_d256",
        &filter,
        2,
        15,
        256.0,
        "elem",
        || {
            let y = qwen4_rmsnorm(black_box(&rms_x), black_box(&rms_w), 1e-6, Some(128));
            Ok(y[0])
        },
    )?;

    let (v_heads, kd, vd) = (16usize, 128usize, 128usize);
    let mut gdn_state = GdnState::new(v_heads, kd, vd, 0);
    let gdn_q = fill_f32(v_heads * kd, 0x929);
    let gdn_k = fill_f32(v_heads * kd, 0x939);
    let gdn_v = fill_f32(v_heads * vd, 0x949);
    bench_sample(
        "qwen4_gdn_recurrent_step_v16_k128",
        &filter,
        2,
        11,
        (v_heads * kd * vd) as f64,
        "elem",
        || {
            let out = gdn_recurrent_step(
                &mut gdn_state,
                black_box(&gdn_q),
                black_box(&gdn_k),
                black_box(&gdn_v),
                0.5,
                0.95,
                v_heads,
                kd,
                vd,
            );
            Ok(out[0])
        },
    )?;

    // 3. Qwen4 MoE Gate (softmax_topk) + Routed SwiGLU MLP (64 & 256 experts)
    for &n_experts in &[64usize, 256usize] {
        for &num_tokens in &[1usize, 32usize] {
            let logits = fill_f32(num_tokens * n_experts, 0xB0B);
            let label = format!("moe_softmax_topk8_e{n_experts}_t{num_tokens}");
            bench_sample(&label, &filter, 3, 15, num_tokens as f64, "tok", || {
                let mut last_idx = 0usize;
                for t in 0..num_tokens {
                    let row = &logits[t * n_experts..(t + 1) * n_experts];
                    let (idx, _w) = softmax_topk(black_box(row), 8);
                    last_idx = idx[0];
                }
                Ok(last_idx)
            })?;
        }

        let num_tokens = 32usize;
        let hidden_dim = 256usize;
        let inter_dim = 256usize;
        let logits = fill_f32(num_tokens * n_experts, 0xC0C);
        let mut gate_idx = Vec::with_capacity(num_tokens);
        let mut gate_w = Vec::with_capacity(num_tokens);
        for t in 0..num_tokens {
            let (idx, w) = softmax_topk(&logits[t * n_experts..(t + 1) * n_experts], 8);
            gate_idx.push(idx);
            gate_w.push(w);
        }
        let hidden = fill_f32(num_tokens * hidden_dim, 0xD0D);
        let w_gate = fill_f32(n_experts * inter_dim * hidden_dim, 0xE0E);
        let w_up = fill_f32(n_experts * inter_dim * hidden_dim, 0xE1E);
        let w_down = fill_f32(n_experts * hidden_dim * inter_dim, 0xF0F);

        let routed_label = format!("moe_routed_swiglu_e{n_experts}_t{num_tokens}");
        bench_sample(
            &routed_label,
            &filter,
            1,
            9,
            num_tokens as f64,
            "tok",
            || {
                let mut rows_by_expert = vec![Vec::<usize>::new(); n_experts];
                for (t, idx_row) in gate_idx.iter().enumerate() {
                    for &e in idx_row {
                        rows_by_expert[e].push(t);
                    }
                }
                let mut out = vec![0.0f32; num_tokens * hidden_dim];
                let gate_stride = inter_dim * hidden_dim;
                let down_stride = hidden_dim * inter_dim;
                for (expert, rows) in rows_by_expert.iter().enumerate() {
                    if rows.is_empty() {
                        continue;
                    }
                    let mut x = Vec::with_capacity(rows.len() * hidden_dim);
                    for &t in rows {
                        x.extend_from_slice(&hidden[t * hidden_dim..(t + 1) * hidden_dim]);
                    }
                    let mut g = vec![0.0f32; rows.len() * inter_dim];
                    let mut u = vec![0.0f32; rows.len() * inter_dim];
                    gemm_nt(
                        &x,
                        &w_gate[expert * gate_stride..(expert + 1) * gate_stride],
                        &mut g,
                        None,
                        rows.len(),
                        hidden_dim,
                        inter_dim,
                        Epilogue::default(),
                        GemmConfig::default(),
                    )?;
                    gemm_nt(
                        &x,
                        &w_up[expert * gate_stride..(expert + 1) * gate_stride],
                        &mut u,
                        None,
                        rows.len(),
                        hidden_dim,
                        inter_dim,
                        Epilogue::default(),
                        GemmConfig::default(),
                    )?;
                    let act = swiglu_gate_up(&x, &g, &u);
                    let mut y = vec![0.0f32; rows.len() * hidden_dim];
                    gemm_nt(
                        &act,
                        &w_down[expert * down_stride..(expert + 1) * down_stride],
                        &mut y,
                        None,
                        rows.len(),
                        inter_dim,
                        hidden_dim,
                        Epilogue::default(),
                        GemmConfig::default(),
                    )?;
                    for (local_idx, &t) in rows.iter().enumerate() {
                        let slot = gate_idx[t]
                            .iter()
                            .position(|&e| e == expert)
                            .unwrap_or(0);
                        let w = gate_w[t][slot];
                        let dst = &mut out[t * hidden_dim..(t + 1) * hidden_dim];
                        let src = &y[local_idx * hidden_dim..(local_idx + 1) * hidden_dim];
                        for (d, s) in dst.iter_mut().zip(src) {
                            *d += w * *s;
                        }
                    }
                }
                Ok(out[0])
            },
        )?;
    }

    Ok(())
}
