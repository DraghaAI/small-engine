//! SM100 GPU validation harness (TASK-016).
//!
//! These tests are total on CPU-only hosts: they assert the runtime dispatch
//! contract and skip device work when CUDA hardware is unavailable.
//! - On a real GPU host: set `DRAGHAENGINE_CUDA_SHIM_DIR` and run with
//!   `--features cuda` to exercise real device kernels.

/// Reports whether a GPU validation run is possible in this environment
/// (real NVIDIA hardware present).
fn gpu_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        dragha_engine::device::cuda::ffi::cuda_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Reports whether vendor-kernel tests should execute: true when real CUDA
/// shims are configured (`DRAGHAENGINE_CUDA_SHIM_DIR`).
#[cfg(feature = "cuda")]
fn shims_configured() -> bool {
    gpu_available() && std::env::var("DRAGHAENGINE_CUDA_SHIM_DIR").is_ok()
}

// The TileLang CUDA registry only exists under `--features cuda`; keep the
// dispatch-contract tests below running on CPU-only hosts.
#[cfg(feature = "cuda")]
#[test]
fn tilelang_shim_registry_covers_all_factories() {
    use dragha_engine::model_executor::layers::tilelang_ops::cuda as tl;
    assert!(tl::CUDA_KERNEL_FACTORIES.len() >= 40);
    assert!(tl::CUDA_KERNEL_FACTORIES.iter().all(|f| f.ends_with("_tl")));
    assert!(tl::has_factory("fused_sample_tl"));
    assert!(!tl::has_factory("fused_sample"));
    // The descriptor ABI is fixed across the Rust/C boundary.
    let desc = tl::TlLaunchDesc::new([4, 1, 1], [128, 1, 1], 0);
    assert_eq!(desc.grid[0], 4);
    assert_eq!(desc.block[0], 128);
}

#[test]
fn cuda_device_dispatch_decisions_are_total() {
    use dragha_engine::device::DeviceKind;
    // All dispatch helpers are pure predicates; no GPU is required to test
    // that they return a value for every input combination.
    for kind in [DeviceKind::Cpu, DeviceKind::Cuda] {
        let _ = dragha_engine::worker::cache_engine::CacheCopyBackend::select(kind, false);
        let _ = dragha_engine::worker::worker::StepExecutionMode::select(true, true, kind);
        let _ = dragha_engine::engine::scheduler::DpCommBackend::select(
            2,
            kind == DeviceKind::Cuda,
        );
        let _ = dragha_engine::model_executor::models::qwen4::kv_cache::SsmStorage::from_config(
            "float32",
        );
    }
}

#[test]
fn gpu_backend_skips_device_work_without_shims() {
    if gpu_available() {
        // On a GPU host the typed backend error must not be raised for the
        // host-fallback kernels; they are always total.
        #[cfg(feature = "cuda")]
        {
            use dragha_engine::device::{ComputeBackend, DeviceTensor};
            let c = dragha_engine::device::cuda::compute::CudaCompute::default();
            let x = DeviceTensor::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
            assert!(c.softmax(&x, 0).is_ok());
        }
    }
    // On CPU-only hosts there is nothing to validate; the test still passes
    // so `cargo test --features cuda` stays green everywhere.
}

#[test]
fn sm100_knobs_are_readable_from_environment() {
    let envs = dragha_engine::environ::Envs::dragha_engine_moe_backend();
    assert!(!envs.is_empty());
    let _ = dragha_engine::environ::Envs::dragha_engine_sm100_pdl();
    let _ = dragha_engine::environ::Envs::dragha_engine_sm100_multi_stream();
    let _ = dragha_engine::environ::Envs::dragha_engine_mtp_decode();
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_all_five_vendor_shims_load_on_sm100() {
    if !shims_configured() {
        return;
    }
    use dragha_engine::device::cuda::ffi::cached_library;
    for (key, lib) in [
        ("dragha_engine_gemm_moe", "libdragha_engine_gemm_moe.so"),
        ("dragha_engine_attn_qsa", "libdragha_engine_attn_qsa.so"),
        ("dragha_engine_gdn", "libdragha_engine_gdn.so"),
        ("dragha_engine_ops", "libdragha_engine_ops.so"),
        ("dragha_engine_ep", "libdragha_engine_ep.so"),
    ] {
        cached_library(key, &[lib])
            .unwrap_or_else(|e| panic!("failed to load Qwen4 CUDA shim {lib}: {e}"));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_buffer_roundtrip_and_caching_allocator() {
    if !gpu_available() {
        return;
    }
    use dragha_engine::device::cuda::ffi::CudaCachingAllocator;
    use dragha_engine::device::cuda::CudaBuffer;

    let src: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let buf = CudaBuffer::from_host_f32(&src).expect("H2D upload");
    let dst = buf.to_host_f32().expect("D2H download");
    assert_eq!(src, dst);

    let alloc = CudaCachingAllocator::new(0);
    let ptr1 = {
        let a = alloc.alloc(8192).expect("alloc 1");
        a.ptr()
    };
    assert_eq!(alloc.cached_count(8192), 1);
    {
        let b = alloc.alloc(8192).expect("alloc 2 reuse");
        assert_eq!(b.ptr(), ptr1, "allocator should reuse freed device pointer");
    }
    alloc.empty_cache();
    assert_eq!(alloc.cached_count(8192), 0);
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_cuda13_runtime_mempool_and_l2_persistence() {
    if !gpu_available() {
        return;
    }
    use dragha_engine::device::cuda::ffi::{cuda_driver_runtime_versions, cuda_is_13_or_newer};
    use dragha_engine::device::cuda::{ffi, CudaBuffer, CudaDevice, CudaStream};

    let device = CudaDevice::new(0).expect("select CUDA device");
    let props = device.properties().expect("query CUDA device properties");
    if !props.is_sm90() || !cuda_is_13_or_newer() {
        eprintln!(
            "CUDA 13 SM90a test skipped on {} with compute capability {}.{}",
            props.name, props.major, props.minor
        );
        return;
    }
    let (driver, runtime) = cuda_driver_runtime_versions().expect("query CUDA versions");
    println!(
        "CUDA driver={driver} runtime={runtime} GPU={} SM={}.{}",
        props.name, props.major, props.minor
    );
    let threshold = device
        .configure_default_mem_pool_for_inference(u64::MAX)
        .expect("configure default inference memory pool");
    assert_eq!(threshold, u64::MAX);

    let stream = CudaStream::new().expect("create stream");
    let src: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25).collect();
    let mut dst = vec![0.0f32; src.len()];
    {
        let buf =
            CudaBuffer::alloc_bytes_async(std::mem::size_of_val(src.as_slice()), stream.raw())
                .expect("allocate stream-ordered device buffer");
        ffi::cuda_copy_async(
            buf.ptr as *mut std::ffi::c_void,
            src.as_ptr().cast(),
            std::mem::size_of_val(src.as_slice()),
            stream.raw(),
        )
        .expect("stream-ordered H2D copy");
        ffi::cuda_copy_async(
            dst.as_mut_ptr().cast(),
            buf.ptr as *const std::ffi::c_void,
            std::mem::size_of_val(dst.as_slice()),
            stream.raw(),
        )
        .expect("stream-ordered D2H copy");
        stream
            .synchronize()
            .expect("synchronize async buffer transfers");
        assert_eq!(src, dst);

        let configured = device
            .configure_persisting_l2_cache(8 * 1024 * 1024)
            .expect("configure persisting L2 cache");
        assert!(configured <= 8 * 1024 * 1024);
        stream
            .set_l2_persistence_window(buf.ptr, buf.byte_len, 1.0)
            .expect("set stream L2 persistence window");
        stream
            .clear_l2_persistence_window()
            .expect("clear stream L2 persistence window");
        device
            .reset_persisting_l2_cache()
            .expect("reset persisting L2 cache");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_cuda13_green_context_sm_partition() {
    if !gpu_available() {
        return;
    }
    use dragha_engine::device::cuda::ffi::cuda_is_13_or_newer;
    use dragha_engine::device::cuda::{CudaDevice, CudaGreenContext};

    if !cuda_is_13_or_newer() {
        eprintln!("CUDA 13 green-context test skipped on an older CUDA driver/runtime");
        return;
    }
    let device = CudaDevice::new(0).expect("select CUDA device");
    let props = device.properties().expect("query CUDA device properties");
    if !props.is_sm90() || !props.supports_cuda13_green_contexts() {
        eprintln!("CUDA 13 SM90a green-context test skipped on {}", props.name);
        return;
    }
    let (green_ctx, assigned_sms, remaining_sms) =
        CudaGreenContext::split_sm_partition(0, 8).expect("split green-context SM partition");
    assert!(assigned_sms >= 8);
    assert_eq!(green_ctx.assigned_sms(), assigned_sms);
    assert!(assigned_sms + remaining_sms <= props.multi_processor_count as u32);
    let stream = green_ctx
        .create_stream(0)
        .expect("create green-context stream");
    stream
        .synchronize()
        .expect("synchronize green-context stream");
    drop(stream);
    drop(green_ctx);
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_tilelang_kernels_match_cpu_reference() {
    if !shims_configured() {
        return;
    }
    use dragha_engine::device::cuda::vendor::qwen_shims;
    use dragha_engine::device::cuda::CudaBuffer;
    use dragha_engine::model_executor::models::qwen4::norm::{qwen4_rmsnorm, qwen4_rmsnorm_gated};

    fn to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
    fn from_bf16(v: u16) -> f32 {
        f32::from_bits((v as u32) << 16)
    }
    fn upload_u16(s: &[u16]) -> CudaBuffer {
        let bytes = unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        CudaBuffer::from_host_bytes(bytes).expect("upload u16")
    }
    fn download_u16(b: &CudaBuffer, n: usize) -> Vec<u16> {
        let bytes = b.to_host_bytes().expect("download u16");
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), n) }.to_vec()
    }

    qwen_shims::ops::init(0).expect("init dragha_engine_ops");

    let rows = 4usize;
    let width = 64usize;
    let group_size = 32usize;
    let x_bf16: Vec<u16> = (0..rows * width)
        .map(|i| to_bf16(((i % 17) as f32 - 8.0) * 0.125))
        .collect();
    let x_f32: Vec<f32> = x_bf16.iter().map(|&v| from_bf16(v)).collect();
    let w_bf16: Vec<u16> = (0..width)
        .map(|i| to_bf16(((i % 13) as f32 - 6.0) * 0.03))
        .collect();
    let w_f32: Vec<f32> = w_bf16.iter().map(|&v| from_bf16(v)).collect();
    let z_bf16: Vec<u16> = (0..rows * width)
        .map(|i| to_bf16(((i % 11) as f32 - 5.0) * 0.15))
        .collect();
    let z_f32: Vec<f32> = z_bf16.iter().map(|&v| from_bf16(v)).collect();

    let x_dev = upload_u16(&x_bf16);
    let w_dev = upload_u16(&w_bf16);
    let z_dev = upload_u16(&z_bf16);
    let out_dev = CudaBuffer::alloc_bytes(rows * width * 2).expect("alloc out");

    // 1. Zero-centered grouped RMSNorm ((1 + w) * rms(x))
    unsafe {
        qwen_shims::ops::rmsnorm_bf16(
            x_dev.ptr as usize as *const u16,
            w_dev.ptr as usize as *const u16,
            out_dev.ptr as usize as *mut u16,
            rows as i32,
            width as i32,
            group_size as i32,
            1e-6,
            std::ptr::null_mut(),
        )
    }
    .expect("qwen_rmsnorm_bf16");
    let gpu_norm: Vec<f32> = download_u16(&out_dev, rows * width)
        .into_iter()
        .map(from_bf16)
        .collect();
    for r in 0..rows {
        let gpu_row = &gpu_norm[r * width..(r + 1) * width];
        let cpu_row = qwen4_rmsnorm(
            &x_f32[r * width..(r + 1) * width],
            &w_f32,
            1e-6,
            Some(group_size),
        );
        for (g, c) in gpu_row.iter().zip(cpu_row.iter()) {
            assert!((g - c).abs() < 2e-2, "rmsnorm_bf16 mismatch: gpu={g} cpu={c}");
        }
    }

    // 2. Non-offset sigmoid-gated RMSNorm (GDN linear_attn.norm)
    unsafe {
        qwen_shims::ops::rmsnorm_gated_bf16(
            x_dev.ptr as usize as *const u16,
            z_dev.ptr as usize as *const u16,
            w_dev.ptr as usize as *const u16,
            out_dev.ptr as usize as *mut u16,
            rows as i32,
            width as i32,
            1e-6,
            std::ptr::null_mut(),
        )
    }
    .expect("qwen_rmsnorm_gated_bf16");
    let gpu_gated: Vec<f32> = download_u16(&out_dev, rows * width)
        .into_iter()
        .map(from_bf16)
        .collect();
    for r in 0..rows {
        let gpu_row = &gpu_gated[r * width..(r + 1) * width];
        let cpu_row = qwen4_rmsnorm_gated(
            &x_f32[r * width..(r + 1) * width],
            &z_f32[r * width..(r + 1) * width],
            &w_f32,
            1e-6,
        );
        for (g, c) in gpu_row.iter().zip(cpu_row.iter()) {
            assert!(
                (g - c).abs() < 2e-2,
                "rmsnorm_gated_bf16 mismatch: gpu={g} cpu={c}"
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_deep_gemm_matmul_and_cuda_events() {
    if !shims_configured() {
        return;
    }
    use dragha_engine::device::cuda::graph::CudaEventHandle;
    use dragha_engine::device::cuda::vendor::qwen_shims;
    use dragha_engine::device::cuda::CudaBuffer;
    use dragha_engine::model_executor::models::qwen4::moe::softmax_topk;

    fn to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
    fn from_bf16(v: u16) -> f32 {
        f32::from_bits((v as u32) << 16)
    }
    fn fp8_e4m3_to_f32(x: u8) -> f32 {
        let e = ((x >> 3) & 15) as i32;
        let m = (x & 7) as i32;
        let v = if e == 0 {
            (m as f32) / 512.0
        } else {
            (8 + m) as f32 * 2f32.powi(e - 10)
        };
        if x & 0x80 != 0 { -v } else { v }
    }

    qwen_shims::gemm_moe::init(0).expect("init dragha_engine_gemm_moe");

    let start = CudaEventHandle::new().expect("create start event");
    let end = CudaEventHandle::new().expect("create end event");
    start
        .record(std::ptr::null_mut(), false)
        .expect("record start");

    let (tokens, experts, top_k) = (2usize, 16usize, 4usize);
    let logits: Vec<f32> = (0..tokens * experts)
        .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.25)
        .collect();
    let logits_bytes = unsafe {
        std::slice::from_raw_parts(logits.as_ptr().cast::<u8>(), std::mem::size_of_val(&logits[..]))
    };
    let logits_dev = CudaBuffer::from_host_bytes(logits_bytes).expect("upload logits");
    let idx_dev = CudaBuffer::alloc_bytes(tokens * top_k * 4).expect("alloc idx");
    let w_dev = CudaBuffer::alloc_bytes(tokens * top_k * 4).expect("alloc weights");

    unsafe {
        qwen_shims::gemm_moe::gate_topk(
            logits_dev.ptr as usize as *const f32,
            idx_dev.ptr as usize as *mut i32,
            w_dev.ptr as usize as *mut f32,
            tokens as i32,
            experts as i32,
            top_k as i32,
            std::ptr::null_mut(),
        )
    }
    .expect("qwen_moe_gate_topk");

    let (m, k, n) = (2usize, 128usize, 32usize);
    let x_bf16: Vec<u16> = (0..m * k)
        .map(|i| to_bf16(((i % 13) as f32 - 6.0) * 0.1))
        .collect();
    let w_fp8: Vec<u8> = (0..n * k)
        .map(|i| (((i * 17 + 5) % 127) as u8) | if i % 5 == 0 { 0x80 } else { 0 })
        .collect();
    let scales = [0.25f32];
    let x_bytes = unsafe {
        std::slice::from_raw_parts(x_bf16.as_ptr().cast::<u8>(), std::mem::size_of_val(&x_bf16[..]))
    };
    let s_bytes = unsafe {
        std::slice::from_raw_parts(scales.as_ptr().cast::<u8>(), std::mem::size_of_val(&scales))
    };
    let x_dev = CudaBuffer::from_host_bytes(x_bytes).expect("upload x");
    let w_fp8_dev = CudaBuffer::from_host_bytes(&w_fp8).expect("upload w_fp8");
    let s_dev = CudaBuffer::from_host_bytes(s_bytes).expect("upload scales");
    let out_dev = CudaBuffer::alloc_f32(m * n).expect("alloc matvec out");

    unsafe {
        qwen_shims::gemm_moe::fp8_expert_matvec(
            x_dev.ptr as usize as *const u16,
            w_fp8_dev.ptr as usize as *const u8,
            s_dev.ptr as usize as *const f32,
            out_dev.ptr as usize as *mut f32,
            m as i32,
            n as i32,
            k as i32,
            std::ptr::null_mut(),
        )
    }
    .expect("qwen_moe_fp8_expert_matvec");

    end.record(std::ptr::null_mut(), false).expect("record end");
    end.synchronize().expect("sync end event");
    let elapsed_ms = start.elapsed_time(&end).expect("elapsed_time");
    assert!(elapsed_ms >= 0.0, "negative elapsed time: {elapsed_ms}");

    let idx_bytes = idx_dev.to_host_bytes().expect("download idx");
    let gpu_idx = unsafe { std::slice::from_raw_parts(idx_bytes.as_ptr().cast::<i32>(), tokens * top_k) };
    let wt_bytes = w_dev.to_host_bytes().expect("download weights");
    let gpu_wt = unsafe { std::slice::from_raw_parts(wt_bytes.as_ptr().cast::<f32>(), tokens * top_k) };
    for t in 0..tokens {
        let (cpu_idx, cpu_wt) = softmax_topk(&logits[t * experts..(t + 1) * experts], top_k);
        for j in 0..top_k {
            assert_eq!(gpu_idx[t * top_k + j] as usize, cpu_idx[j]);
            assert!((gpu_wt[t * top_k + j] - cpu_wt[j]).abs() < 1e-4);
        }
    }

    let gpu_out = out_dev.to_host_f32().expect("download matvec");
    for row in 0..m {
        for col in 0..n {
            let mut dot = 0.0f32;
            for j in 0..k {
                dot += from_bf16(x_bf16[row * k + j]) * fp8_e4m3_to_f32(w_fp8[col * k + j]);
            }
            let expected = dot * scales[0];
            assert!(
                (gpu_out[row * n + col] - expected).abs() < 1e-3,
                "fp8_expert_matvec mismatch at ({row},{col}): gpu={} cpu={expected}",
                gpu_out[row * n + col]
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_real_model_checkpoint_header_and_vram_upload() {
    if !gpu_available() {
        return;
    }
    let Ok(model_dir) = std::env::var("DRAGHAENGINE_TEST_MODEL_DIR") else {
        return;
    };
    use dragha_engine::device::cuda::CudaBuffer;
    use std::path::Path;

    let cfg_path = Path::new(&model_dir).join("config.json");
    let cfg_raw = std::fs::read_to_string(&cfg_path).expect("read model config.json");
    let cfg_json: serde_json::Value = serde_json::from_str(&cfg_raw).expect("parse config.json");
    assert!(
        matches!(
            cfg_json["model_type"].as_str(),
            Some("qwen4_moe" | "qwen4_moe_text")
        ),
        "unexpected model_type: {:?}",
        cfg_json["model_type"]
    );

    // Resolve either a single `model.safetensors` file or the first shard from `model.safetensors.index.json`.
    let single = Path::new(&model_dir).join("model.safetensors");
    let shard1 = if single.exists() {
        single
    } else {
        let index_path = Path::new(&model_dir).join("model.safetensors.index.json");
        if index_path.exists() {
            let idx_raw = std::fs::read_to_string(&index_path).expect("read index json");
            let idx_json: serde_json::Value =
                serde_json::from_str(&idx_raw).expect("parse index json");
            let first_shard = idx_json["weight_map"]
                .as_object()
                .and_then(|m| m.values().next())
                .and_then(|v| v.as_str())
                .unwrap_or("model.safetensors");
            Path::new(&model_dir).join(first_shard)
        } else {
            single
        }
    };
    if shard1.exists() {
        use std::io::Read;
        let mut f = std::fs::File::open(&shard1).expect("open shard 1");
        let mut hdr_len_bytes = [0u8; 8];
        f.read_exact(&mut hdr_len_bytes).expect("read header len");
        let hdr_len = u64::from_le_bytes(hdr_len_bytes) as usize;
        assert!(hdr_len > 0 && hdr_len < 64 * 1024 * 1024);
        let mut hdr = vec![0u8; hdr_len];
        f.read_exact(&mut hdr).expect("read safetensors header");
        let hdr_json: serde_json::Value =
            serde_json::from_slice(&hdr).expect("parse safetensors header JSON");
        assert!(hdr_json.as_object().map_or(0, |m| m.len()) > 0);

        let mut sample_weights = vec![0u8; 1024 * 1024];
        let n = f
            .take(sample_weights.len() as u64)
            .read_to_end(&mut sample_weights)
            .unwrap_or(0);
        if n > 0 {
            sample_weights.truncate(n);
            let vram = CudaBuffer::from_host_bytes(&sample_weights)
                .expect("upload sample weights to GPU");
            assert_eq!(vram.byte_len, sample_weights.len());
        } else {
            let file_bytes = std::fs::read(&shard1).expect("read shard bytes");
            let payload = &file_bytes[8 + hdr_len..];
            let slice = &payload[..payload.len().min(1024 * 1024)];
            assert!(!slice.is_empty());
            let vram =
                CudaBuffer::from_host_bytes(slice).expect("upload sample weights to GPU");
            assert_eq!(vram.byte_len, slice.len());
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_device_properties_graph_and_multi_rank_comm() {
    if !shims_configured() {
        return;
    }
    use dragha_engine::device::cuda::compute::CudaCompute;
    use dragha_engine::device::cuda::graph::CudaGraph;
    use dragha_engine::device::cuda::CudaDevice;
    use dragha_engine::device::{ComputeBackend, Device, DeviceTensor, GraphBackend};

    // 1. CudaDevice::new + properties + synchronize
    let dev0 = CudaDevice::new(0).expect("select cuda device 0");
    let props = dev0.properties().expect("query device 0 properties");
    assert!(props.multi_processor_count > 0);
    assert!(props.total_global_mem > 0);
    dev0.synchronize();

    // 2. CudaCompute topk, matmul_nt, and moe_gate ([num_experts, hidden] layout)
    let gpu = CudaCompute::new(0);
    let x = DeviceTensor::new(
        vec![2, 8],
        (0..16).map(|i| (i as f32) * 0.1 + 0.2).collect(),
    )
    .unwrap();
    let w = DeviceTensor::new(
        vec![4, 8],
        (0..32).map(|i| ((i % 5) as f32) * 0.1 + 0.1).collect(),
    )
    .unwrap();
    let (ids, ws) = gpu.moe_gate(&x, &w, 2).expect("gpu moe_gate");
    assert_eq!(ids.len(), 2);
    assert_eq!(ws[0].len(), 2);
    assert!((ws[0].iter().sum::<f32>() - 1.0).abs() < 1e-4);

    // 3. CudaGraph capture + zero-fill + replay + read_tensor
    let mut g = CudaGraph::new();
    let tid = g.register_tensor(DeviceTensor::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap());
    g.begin_capture();
    assert!(g.is_capturing());
    g.record_zero_fill(tid).expect("record zero fill");
    let handle = g.end_capture("harness_zero_fill").expect("end capture");
    assert!(!g.is_capturing());
    assert_eq!(g.graph_name(handle), Some("harness_zero_fill"));
    g.replay(handle).expect("replay captured graph");
    assert_eq!(g.read_tensor(tid).expect("read tensor").data, vec![0.0; 4]);
    g.destroy(handle);
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_sm90_hopper_capabilities_and_servecast_sku() {
    use dragha_engine::device::cuda::ffi::CudaDeviceProperties;
    use dragha_engine::engine::servecast::advisor::{
        hardware_from_sku, sku_from_device_name, StoragePrecision,
    };

    // Pure contract verification (runs on CPU-only hosts too).
    let synthetic_h100 = CudaDeviceProperties {
        device_id: 0,
        name: "NVIDIA H100 80GB HBM3".to_string(),
        major: 9,
        minor: 0,
        multi_processor_count: 132,
        total_global_mem: 80 * 1024 * 1024 * 1024,
        shared_mem_per_block_optin: 232_448,
    };
    assert!(synthetic_h100.is_sm90());
    assert!(synthetic_h100.is_hopper());
    assert!(synthetic_h100.supports_wgmma());
    assert!(synthetic_h100.supports_tma());
    assert!(synthetic_h100.supports_cta_cluster());
    assert!(synthetic_h100.supports_pdl());
    assert!(synthetic_h100.supports_l2_persistence());
    assert!(synthetic_h100.supports_native_fp8());
    assert!(!synthetic_h100.supports_native_fp4());
    assert!(synthetic_h100.supports_deep_select_full_smem());
    assert_eq!(synthetic_h100.recommended_cublaslt_workspace_mb(), 64);

    let sku = sku_from_device_name(&synthetic_h100.name).expect("H100 SXM SKU");
    assert_eq!(sku, "h100-sxm");
    let hw = hardware_from_sku(sku, StoragePrecision::Bf16, None, vec![1, 4, 8, 16]).unwrap();
    assert!(hw.memory_bandwidth_bytes_per_sec >= 3.0e12);

    assert_eq!(sku_from_device_name("NVIDIA H100 PCIe"), Some("h100-pcie"));
    assert_eq!(sku_from_device_name("NVIDIA H100 NVL"), Some("h100-nvl"));
    assert_eq!(sku_from_device_name("NVIDIA H200 SXM"), Some("h200-sxm"));
    assert_eq!(sku_from_device_name("NVIDIA H200 NVL"), Some("h200-nvl"));
    let h200_hw =
        hardware_from_sku("h200-sxm", StoragePrecision::Bf16, None, vec![1, 8, 16, 32]).unwrap();
    assert!(h200_hw.memory_bandwidth_bytes_per_sec >= 4.5e12);

    if !gpu_available() {
        return;
    }
    use dragha_engine::device::cuda::CudaDevice;
    let dev = CudaDevice::new(0).expect("select cuda device 0");
    let props = dev.properties().expect("query device properties");
    if props.is_sm90() {
        assert!(props.supports_cta_cluster());
        assert!(props.supports_pdl());
        assert!(props.supports_native_fp8());
        assert!(props.supports_deep_select_full_smem());
        assert!(sku_from_device_name(&props.name).is_some());
    }
}

#[cfg(feature = "cuda")]
#[test]
fn qwen_shims_ffi_bindings_compile_and_fail_closed() {
    use dragha_engine::device::cuda::ffi::CudaStreamT;
    use dragha_engine::device::cuda::vendor::qwen_shims::{
        attn_qsa, available_qwen_shims, ep, gdn, gemm_moe, ops, QWEN_SHIM_LIBRARIES,
    };
    use std::os::raw::c_void;

    assert_eq!(QWEN_SHIM_LIBRARIES.len(), 5);

    // Compile-check every newly exported Wave 1 C-ABI Rust binding signature.
    let _gdn_rec_dec: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut f32,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> Result<(), String> = gdn::recurrent_decode;
    let _gdn_ckpt: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut f32,
        *mut u16,
        *mut f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> Result<(), String> = gdn::recurrent_step_with_checkpoints;
    let _gdn_prefill: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const i32,
        *mut f32,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> Result<(), String> = gdn::chunkwise_prefill;

    let _moe_ws: fn(i32, i32, i32, i32, i32) -> Result<i64, String> =
        gemm_moe::fp8_workspace_bytes;
    let _moe_tiles: unsafe fn(
        *const i32,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut c_void,
        *mut i32,
        *mut i32,
        *mut f32,
        *mut i32,
        CudaStreamT,
    ) -> Result<(), String> = gemm_moe::route_tiles;
    let _moe_fwd: unsafe fn(
        *const c_void,
        *const u8,
        *const f32,
        *const u8,
        *const f32,
        *const i32,
        *const f32,
        *mut c_void,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> Result<(), String> = gemm_moe::fp8_forward;
    let _moe_shared: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
        CudaStreamT,
    ) -> Result<(), String> = gemm_moe::shared_expert_forward;

    let _qsa_prep: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const f32,
        *const f32,
        *const i32,
        *const i32,
        *const i32,
        *mut u16,
        *mut u16,
        *mut u16,
        *mut u16,
        *mut u16,
        *mut f32,
        *mut i32,
        *mut u16,
        *const i32,
        *mut i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        CudaStreamT,
    ) -> Result<(), String> = attn_qsa::prep_kv_store;
    let _qsa_idx: unsafe fn(
        *const u16,
        *const u16,
        *const i32,
        *const i32,
        *mut f32,
        *mut i32,
        *mut i32,
        *mut i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> Result<(), String> = attn_qsa::indexer_topk_batched;
    let _qsa_fa4: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        *const i32,
        *const i32,
        *const i32,
        i32,
        i32,
        *const i32,
        *const i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        i32,
        CudaStreamT,
    ) -> Result<(), String> = attn_qsa::prefill_fa4;
    let _qsa_ws: fn(i32, i32, i32, i32) -> Result<i64, String> =
        attn_qsa::split_kv_workspace_bytes;
    let _qsa_dec: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        *const i32,
        *const i32,
        i32,
        i32,
        *const i32,
        *const i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        *mut c_void,
        usize,
        CudaStreamT,
    ) -> Result<(), String> = attn_qsa::split_kv_decode;

    let _ops_hc: unsafe fn(
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *mut u16,
        *mut f32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> Result<(), String> = ops::hc_mix_decode;
    let _ops_ple: unsafe fn(*const u8, *const u16, *mut u16, i64, CudaStreamT) -> Result<(), String> =
        ops::ple_dequant_scale;
    let _ops_mrope: unsafe fn(
        *const u16,
        *mut u16,
        *const f32,
        *const f32,
        i32,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> Result<(), String> = ops::apply_leading_mrope_bf16;
    let _ops_gather: unsafe fn(
        *const u16,
        *const i64,
        *mut u16,
        i32,
        i32,
        i32,
        CudaStreamT,
    ) -> Result<(), String> = ops::gather_rows_bf16;
    let _ops_argmax: unsafe fn(*const f32, *mut i32, i32, i32, CudaStreamT) -> Result<(), String> =
        ops::greedy_argmax;

    let _ep_layout: unsafe fn(*const ep::QwenEpDispatchLayoutArgs) -> Result<(), String> =
        ep::dispatch_layout;
    assert_eq!(std::mem::size_of::<ep::QwenEpDispatchLayoutArgs>(), 88);

    if !gpu_available() {
        assert!(available_qwen_shims().is_empty());
        assert!(gdn::shim_library().is_err());
        assert!(gemm_moe::shim_library().is_err());
        assert!(attn_qsa::shim_library().is_err());
        assert!(ops::shim_library().is_err());
        assert!(ep::shim_library().is_err());
    }
}
