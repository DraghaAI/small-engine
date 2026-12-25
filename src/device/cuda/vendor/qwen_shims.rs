//! Dynamic `dlopen` C-ABI bindings for the five Qwen4 CUDA shims under
//! `csrc/cuda_shims/`:
//!
//! - [`gdn`]: `libdragha_engine_gdn.so` (`qwen_gdn.hpp`)
//! - [`gemm_moe`]: `libdragha_engine_gemm_moe.so` (`qwen_gemm_moe.hpp`)
//! - [`attn_qsa`]: `libdragha_engine_attn_qsa.so` (`qwen_attn_qsa.hpp`)
//! - [`ops`]: `libdragha_engine_ops.so` (`qwen_ops.hpp`)
//! - [`ep`]: `libdragha_engine_ep.so` (`qwen_ep.hpp`)
//!
//! All libraries are loaded lazily via [`cached_library`] so CPU-only hosts
//! compile cleanly and fail closed with [`DeviceBackendError`](crate::device::DeviceBackendError).
//! Kernel and workspace launches are wrapped in [`call_with_oom_retry`] so
//! cached pool memory is drained before surfacing CUDA OOM errors.

use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::sync::OnceLock;

use crate::device::cuda::ffi::{cached_library, CudaEventT, CudaStreamT, DynLib};
use crate::device::cuda::vendor::deep_gemm::call_with_oom_retry;

/// Canonical `(registry_key, shared_library_filename)` pairs for all 5 Qwen4 shims.
pub const QWEN_SHIM_LIBRARIES: [(&str, &str); 5] = [
    ("dragha_engine_gdn", "libdragha_engine_gdn.so"),
    ("dragha_engine_gemm_moe", "libdragha_engine_gemm_moe.so"),
    ("dragha_engine_attn_qsa", "libdragha_engine_attn_qsa.so"),
    ("dragha_engine_ops", "libdragha_engine_ops.so"),
    ("dragha_engine_ep", "libdragha_engine_ep.so"),
];

fn last_error_message(lib: &DynLib, sym: &str) -> String {
    let Ok(f) = (unsafe { lib.symbol::<unsafe extern "C" fn() -> *const c_char>(sym) }) else {
        return "no error detail symbol".to_string();
    };
    let ptr = unsafe { f() };
    if ptr.is_null() {
        "null error string".to_string()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

fn check_status(lib: &DynLib, last_err_sym: &str, op: &str, status: i32) -> Result<(), String> {
    if status == 0 {
        return Ok(());
    }
    let detail = last_error_message(lib, last_err_sym);
    Err(format!("{op} failed (status {status}): {detail}"))
}

fn launch_with_oom_retry<F>(
    lib: &DynLib,
    last_err_sym: &str,
    op: &str,
    mut call: F,
) -> Result<(), String>
where
    F: FnMut() -> i32,
{
    call_with_oom_retry(|| check_status(lib, last_err_sym, op, call()))
}

fn optional_symbol<T: Copy>(lib: &DynLib, symbol: &str) -> Result<T, String> {
    unsafe { lib.symbol::<T>(symbol) }
}

fn has_symbol(lib: &DynLib, symbol: &str) -> bool {
    unsafe { lib.symbol::<*const c_void>(symbol) }.is_ok()
}

fn cached_shim_lib(
    cache: &OnceLock<&'static DynLib>,
    key: &str,
    candidates: &[&str],
) -> Result<&'static DynLib, String> {
    if let Some(&lib) = cache.get() {
        return Ok(lib);
    }
    let lib = cached_library(key, candidates)?;
    let _ = cache.set(lib);
    Ok(lib)
}

#[inline]
unsafe fn cached_symbol<T: Copy + Send + Sync + 'static>(
    cache: &OnceLock<T>,
    lib: &DynLib,
    symbol: &str,
) -> Result<T, String> {
    if let Some(&f) = cache.get() {
        return Ok(f);
    }
    let f = unsafe { lib.symbol::<T>(symbol)? };
    let _ = cache.set(f);
    Ok(f)
}

/// Which Qwen4 C-ABI shims are loadable at runtime (empty on CPU-only hosts).
pub fn available_qwen_shims() -> Vec<&'static str> {
    let mut out = Vec::new();
    if gdn::shim_library().is_ok() {
        out.push("dragha_engine_gdn");
    }
    if gemm_moe::shim_library().is_ok() {
        out.push("dragha_engine_gemm_moe");
    }
    if attn_qsa::shim_library().is_ok() {
        out.push("dragha_engine_attn_qsa");
    }
    if ops::shim_library().is_ok() {
        out.push("dragha_engine_ops");
    }
    if ep::shim_library().is_ok() {
        out.push("dragha_engine_ep");
    }
    out
}

/// Gated DeltaNet (`libdragha_engine_gdn.so` / `csrc/cuda_shims/qwen_gdn.hpp`).
pub mod gdn {
    use super::*;

    const KEY: &str = "dragha_engine_gdn";
    const ERR_SYM: &str = "qwen_gdn_last_error";

    pub fn shim_library() -> Result<&'static DynLib, String> {
        static LIB: OnceLock<&'static DynLib> = OnceLock::new();
        cached_shim_lib(
            &LIB,
            KEY,
            &[
                "libdragha_engine_gdn.so",
                "libdragha_engine_gdn.dylib",
                "dragha_engine_gdn.dll",
            ],
        )
    }

    pub fn has_optional_symbol(symbol: &str) -> bool {
        shim_library().is_ok_and(|lib| has_symbol(lib, symbol))
    }

    /// Resolve a Phase 3 or optional symbol from `libdragha_engine_gdn`.
    ///
    /// # Safety
    ///
    /// Caller must supply the exact C-ABI function pointer type `T` matching `symbol`.
    pub unsafe fn optional_fn<T: Copy>(symbol: &str) -> Result<T, String> {
        optional_symbol(shim_library()?, symbol)
    }

    /// Invoke an `i32`-returning symbol on `libdragha_engine_gdn` with OOM cache-drain retry.
    pub fn run_with_oom_retry<F>(op: &str, call: F) -> Result<(), String>
    where
        F: FnMut() -> i32,
    {
        let lib = shim_library()?;
        launch_with_oom_retry(lib, ERR_SYM, op, call)
    }

    pub fn init(device: i32) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.symbol("qwen_gdn_init")? };
        check_status(lib, ERR_SYM, "qwen_gdn_init", unsafe { f(device) })
    }

    pub fn last_error() -> Result<String, String> {
        Ok(last_error_message(shim_library()?, ERR_SYM))
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv1d_prefill(
        input: *const u16,
        weights: *const u16,
        conv_state: *mut f32,
        output: *mut u16,
        cu_seqlens: *const i32,
        sequences: i32,
        tokens: i32,
        channels: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *mut f32,
            *mut u16,
            *const i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_gdn_conv1d_prefill")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_conv1d_prefill", || unsafe {
            f(
                input, weights, conv_state, output, cu_seqlens, sequences, tokens, channels, stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv1d_prefill_indexed(
        input: *const u16,
        weights: *const u16,
        conv_state: *mut f32,
        output: *mut u16,
        cu_seqlens: *const i32,
        sequences: i32,
        tokens: i32,
        channels: i32,
        state_indices: *const i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *mut f32,
                *mut u16,
                *const i32,
                i32,
                i32,
                i32,
                *const i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_gdn_conv1d_prefill_indexed")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_conv1d_prefill_indexed", || unsafe {
            f(
                input,
                weights,
                conv_state,
                output,
                cu_seqlens,
                sequences,
                tokens,
                channels,
                state_indices,
                stream,
            )
        })
    }

    pub unsafe fn conv1d_decode(
        input: *const u16,
        weights: *const u16,
        conv_state: *mut f32,
        output: *mut u16,
        batch: i32,
        channels: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *mut f32,
            *mut u16,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_gdn_conv1d_decode")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_conv1d_decode", || unsafe {
            f(input, weights, conv_state, output, batch, channels, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv1d_decode_indexed(
        input: *const u16,
        weights: *const u16,
        conv_state: *mut f32,
        output: *mut u16,
        batch: i32,
        channels: i32,
        state_indices: *const i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *mut f32,
                *mut u16,
                i32,
                i32,
                *const i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_gdn_conv1d_decode_indexed")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_conv1d_decode_indexed", || unsafe {
            f(
                input,
                weights,
                conv_state,
                output,
                batch,
                channels,
                state_indices,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recurrent_step(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        state: *mut f32,
        output: *mut u16,
        intermediate_states: *mut f32,
        batch: i32,
        tokens: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
            f32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_gdn_recurrent_step")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_recurrent_step", || unsafe {
            f(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                norm_weight,
                state,
                output,
                intermediate_states,
                batch,
                tokens,
                qk_heads,
                v_heads,
                key_dim,
                value_dim,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recurrent_step_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        z: *const f32,
        a: *const f32,
        b: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm_weight: *const f32,
        state: *mut f32,
        output: *mut f32,
        intermediate_states: *mut f32,
        batch: i32,
        tokens: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const f32,
            *const f32,
            *const f32,
            *const f32,
            *const f32,
            *const f32,
            *const f32,
            *const f32,
            *const f32,
            *mut f32,
            *mut f32,
            *mut f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            f32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_gdn_recurrent_step_f32")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_recurrent_step_f32", || unsafe {
            f(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                norm_weight,
                state,
                output,
                intermediate_states,
                batch,
                tokens,
                qk_heads,
                v_heads,
                key_dim,
                value_dim,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recurrent_decode(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        state: *mut f32,
        output: *mut u16,
        batch: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_gdn_recurrent_decode")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_recurrent_decode", || unsafe {
            f(
                q, k, v, z, a, b, a_log, dt_bias, norm_weight, state, output, batch, qk_heads,
                v_heads, key_dim, value_dim, epsilon, stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recurrent_decode_indexed(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        state: *mut f32,
        output: *mut u16,
        batch: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        state_indices: *const i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
                *const i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_gdn_recurrent_decode_indexed")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_recurrent_decode_indexed", || unsafe {
            f(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                norm_weight,
                state,
                output,
                batch,
                qk_heads,
                v_heads,
                key_dim,
                value_dim,
                epsilon,
                state_indices,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recurrent_decode_indexed_bf16(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        state: *mut u16,
        output: *mut u16,
        batch: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        state_indices: *const i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *mut u16,
                *mut u16,
                i32,
                i32,
                i32,
                i32,
                i32,
                f32,
                *const i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_gdn_recurrent_decode_indexed_bf16")? };
        launch_with_oom_retry(
            lib,
            ERR_SYM,
            "qwen_gdn_recurrent_decode_indexed_bf16",
            || unsafe {
                f(
                    q,
                    k,
                    v,
                    z,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    norm_weight,
                    state,
                    output,
                    batch,
                    qk_heads,
                    v_heads,
                    key_dim,
                    value_dim,
                    epsilon,
                    state_indices,
                    stream,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recurrent_step_with_checkpoints(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        state: *mut f32,
        output: *mut u16,
        intermediate_states: *mut f32,
        save_intermediate_states: i32,
        batch: i32,
        tokens: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_gdn_recurrent_step_with_checkpoints")? };
        launch_with_oom_retry(
            lib,
            ERR_SYM,
            "qwen_gdn_recurrent_step_with_checkpoints",
            || unsafe {
                f(
                    q,
                    k,
                    v,
                    z,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    norm_weight,
                    state,
                    output,
                    intermediate_states,
                    save_intermediate_states,
                    batch,
                    tokens,
                    qk_heads,
                    v_heads,
                    key_dim,
                    value_dim,
                    epsilon,
                    stream,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn chunkwise_prefill(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        cu_seqlens: *const i32,
        state: *mut f32,
        output: *mut u16,
        sequences: i32,
        tokens: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_gdn_chunkwise_prefill")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_chunkwise_prefill", || unsafe {
            f(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                norm_weight,
                cu_seqlens,
                state,
                output,
                sequences,
                tokens,
                qk_heads,
                v_heads,
                key_dim,
                value_dim,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn chunkwise_prefill_indexed(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        cu_seqlens: *const i32,
        state: *mut f32,
        output: *mut u16,
        sequences: i32,
        tokens: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        state_indices: *const i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
                *const i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_gdn_chunkwise_prefill_indexed")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_chunkwise_prefill_indexed", || unsafe {
            f(
                q,
                k,
                v,
                z,
                a,
                b,
                a_log,
                dt_bias,
                norm_weight,
                cu_seqlens,
                state,
                output,
                sequences,
                tokens,
                qk_heads,
                v_heads,
                key_dim,
                value_dim,
                epsilon,
                state_indices,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn chunkwise_prefill_indexed_bf16(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        z: *const u16,
        a: *const u16,
        b: *const u16,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_weight: *const u16,
        cu_seqlens: *const i32,
        state: *mut u16,
        output: *mut u16,
        sequences: i32,
        tokens: i32,
        qk_heads: i32,
        v_heads: i32,
        key_dim: i32,
        value_dim: i32,
        epsilon: f32,
        state_indices: *const i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
                *mut u16,
                *mut u16,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                f32,
                *const i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_gdn_chunkwise_prefill_indexed_bf16")? };
        launch_with_oom_retry(
            lib,
            ERR_SYM,
            "qwen_gdn_chunkwise_prefill_indexed_bf16",
            || unsafe {
                f(
                    q,
                    k,
                    v,
                    z,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    norm_weight,
                    cu_seqlens,
                    state,
                    output,
                    sequences,
                    tokens,
                    qk_heads,
                    v_heads,
                    key_dim,
                    value_dim,
                    epsilon,
                    state_indices,
                    stream,
                )
            },
        )
    }

    pub unsafe fn self_test(self_test_trace: *mut f32, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*mut f32, CudaStreamT) -> i32 = unsafe {
            lib.symbol("qwen_gdn_self_test")?
        };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gdn_self_test", || unsafe {
            f(self_test_trace, stream)
        })
    }
}

/// FP8 MoE & GEMM (`libdragha_engine_gemm_moe.so` / `csrc/cuda_shims/qwen_gemm_moe.hpp`).
pub mod gemm_moe {
    use super::*;

    const KEY: &str = "dragha_engine_gemm_moe";
    const ERR_SYM: &str = "qwen_gemm_moe_last_error";

    pub fn shim_library() -> Result<&'static DynLib, String> {
        static LIB: OnceLock<&'static DynLib> = OnceLock::new();
        cached_shim_lib(
            &LIB,
            KEY,
            &[
                "libdragha_engine_gemm_moe.so",
                "libdragha_engine_gemm_moe.dylib",
                "dragha_engine_gemm_moe.dll",
            ],
        )
    }

    pub fn has_optional_symbol(symbol: &str) -> bool {
        shim_library().is_ok_and(|lib| has_symbol(lib, symbol))
    }

    /// Resolve a Phase 3 or optional symbol from `libdragha_engine_gemm_moe`.
    ///
    /// # Safety
    ///
    /// Caller must supply the exact C-ABI function pointer type `T` matching `symbol`.
    pub unsafe fn optional_fn<T: Copy>(symbol: &str) -> Result<T, String> {
        optional_symbol(shim_library()?, symbol)
    }

    /// Invoke an `i32`-returning symbol on `libdragha_engine_gemm_moe` with OOM cache-drain retry.
    pub fn run_with_oom_retry<F>(op: &str, call: F) -> Result<(), String>
    where
        F: FnMut() -> i32,
    {
        let lib = shim_library()?;
        launch_with_oom_retry(lib, ERR_SYM, op, call)
    }

    pub fn init(device: i32) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.symbol("qwen_gemm_moe_init")? };
        check_status(lib, ERR_SYM, "qwen_gemm_moe_init", unsafe { f(device) })
    }

    pub fn last_error() -> Result<String, String> {
        Ok(last_error_message(shim_library()?, ERR_SYM))
    }

    pub unsafe fn gate_topk(
        logits: *const f32,
        topk_indices: *mut i32,
        topk_weights: *mut f32,
        tokens: i32,
        experts: i32,
        top_k: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const f32,
                *mut i32,
                *mut f32,
                i32,
                i32,
                i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_moe_gate_topk")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_gate_topk", || unsafe {
            f(
                logits,
                topk_indices,
                topk_weights,
                tokens,
                experts,
                top_k,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_topk(
        activations: *const u16,
        router_weight: *const u16,
        topk_indices: *mut i32,
        topk_weights: *mut f32,
        tokens: i32,
        hidden_size: i32,
        experts: i32,
        top_k: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *mut i32,
                *mut f32,
                i32,
                i32,
                i32,
                i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_moe_router_topk")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_router_topk", || unsafe {
            f(
                activations,
                router_weight,
                topk_indices,
                topk_weights,
                tokens,
                hidden_size,
                experts,
                top_k,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_expert_matvec(
        activations: *const u16,
        weights_fp8: *const u8,
        weight_scale_inv: *const f32,
        output: *mut f32,
        tokens: i32,
        n: i32,
        k: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const f32,
            *mut f32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_moe_fp8_expert_matvec")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_fp8_expert_matvec", || unsafe {
            f(
                activations,
                weights_fp8,
                weight_scale_inv,
                output,
                tokens,
                n,
                k,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_selected_matvec(
        activations: *const u16,
        expert_weights: *const u8,
        expert_scale_inv: *const f32,
        expert_count: i32,
        indices: *const i32,
        selected_weights: *const f32,
        output: *mut f32,
        tokens: i32,
        n: i32,
        k: i32,
        top_k: i32,
        weight_stride: i64,
        scale_stride: i64,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const f32,
            i32,
            *const i32,
            *const f32,
            *mut f32,
            i32,
            i32,
            i32,
            i32,
            i64,
            i64,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_moe_fp8_selected_matvec")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_fp8_selected_matvec", || unsafe {
            f(
                activations,
                expert_weights,
                expert_scale_inv,
                expert_count,
                indices,
                selected_weights,
                output,
                tokens,
                n,
                k,
                top_k,
                weight_stride,
                scale_stride,
                stream,
            )
        })
    }

    pub fn fp8_workspace_bytes(
        tokens: i32,
        hidden: i32,
        inter: i32,
        num_experts: i32,
        top_k: i32,
    ) -> Result<i64, String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut i64) -> i32 =
            unsafe { lib.symbol("qwen_moe_fp8_workspace_bytes")? };
        let mut out_bytes: i64 = 0;
        check_status(lib, ERR_SYM, "qwen_moe_fp8_workspace_bytes", unsafe {
            f(tokens, hidden, inter, num_experts, top_k, &mut out_bytes)
        })?;
        Ok(out_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn route_tiles(
        topk_indices: *const i32,
        topk_weights: *const f32,
        tokens: i32,
        num_experts: i32,
        top_k: i32,
        m_tile: i32,
        expert_counts: *mut i32,
        expert_offsets: *mut i32,
        expert_cursors: *mut i32,
        expert_tile_offsets: *mut i32,
        work_tiles: *mut c_void,
        d_num_tiles: *mut i32,
        grouped_tok: *mut i32,
        grouped_rw: *mut f32,
        slot_to_grouped: *mut i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_moe_route_tiles")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_route_tiles", || unsafe {
            f(
                topk_indices,
                topk_weights,
                tokens,
                num_experts,
                top_k,
                m_tile,
                expert_counts,
                expert_offsets,
                expert_cursors,
                expert_tile_offsets,
                work_tiles,
                d_num_tiles,
                grouped_tok,
                grouped_rw,
                slot_to_grouped,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_forward(
        activations: *const c_void,
        w13_fp8: *const u8,
        w13_scale_inv: *const f32,
        w2_fp8: *const u8,
        w2_scale_inv: *const f32,
        topk_indices: *const i32,
        topk_weights: *const f32,
        output: *mut c_void,
        tokens: i32,
        hidden: i32,
        inter: i32,
        num_experts: i32,
        top_k: i32,
        act_is_fp32: i32,
        out_is_fp32: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_moe_fp8_forward")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_fp8_forward", || unsafe {
            f(
                activations,
                w13_fp8,
                w13_scale_inv,
                w2_fp8,
                w2_scale_inv,
                topk_indices,
                topk_weights,
                output,
                tokens,
                hidden,
                inter,
                num_experts,
                top_k,
                act_is_fp32,
                out_is_fp32,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_forward(
        activations: *const c_void,
        w13_fp4: *const u8,
        w13_block_scales: *const u8,
        w13_global_scales: *const f32,
        w2_fp4: *const u8,
        w2_block_scales: *const u8,
        w2_global_scales: *const f32,
        topk_indices: *const i32,
        topk_weights: *const f32,
        output: *mut c_void,
        tokens: i32,
        hidden: i32,
        inter: i32,
        num_experts: i32,
        top_k: i32,
        act_is_fp32: i32,
        out_is_fp32: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const c_void,
            *const u8,
            *const u8,
            *const f32,
            *const u8,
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
        ) -> i32 = unsafe { lib.symbol("qwen_moe_nvfp4_forward")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_nvfp4_forward", || unsafe {
            f(
                activations,
                w13_fp4,
                w13_block_scales,
                w13_global_scales,
                w2_fp4,
                w2_block_scales,
                w2_global_scales,
                topk_indices,
                topk_weights,
                output,
                tokens,
                hidden,
                inter,
                num_experts,
                top_k,
                act_is_fp32,
                out_is_fp32,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_forward_ptrs(
        activations: *const c_void,
        w13_ptrs: *const *const u8,
        w13_bs_ptrs: *const *const u8,
        w13_gs_ptrs: *const *const f32,
        w2_ptrs: *const *const u8,
        w2_bs_ptrs: *const *const u8,
        w2_gs_ptrs: *const *const f32,
        topk_indices: *const i32,
        topk_weights: *const f32,
        output: *mut c_void,
        tokens: i32,
        hidden: i32,
        inter: i32,
        num_experts: i32,
        top_k: i32,
        act_is_fp32: i32,
        out_is_fp32: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const c_void,
                *const *const u8,
                *const *const u8,
                *const *const f32,
                *const *const u8,
                *const *const u8,
                *const *const f32,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_moe_nvfp4_forward_ptrs")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_nvfp4_forward_ptrs", || unsafe {
            f(
                activations,
                w13_ptrs,
                w13_bs_ptrs,
                w13_gs_ptrs,
                w2_ptrs,
                w2_bs_ptrs,
                w2_gs_ptrs,
                topk_indices,
                topk_weights,
                output,
                tokens,
                hidden,
                inter,
                num_experts,
                top_k,
                act_is_fp32,
                out_is_fp32,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_forward_ptrs(
        activations: *const c_void,
        w13_ptrs: *const *const u8,
        w13_sf_ptrs: *const *const f32,
        w2_ptrs: *const *const u8,
        w2_sf_ptrs: *const *const f32,
        topk_indices: *const i32,
        topk_weights: *const f32,
        output: *mut c_void,
        tokens: i32,
        hidden: i32,
        inter: i32,
        num_experts: i32,
        top_k: i32,
        act_is_fp32: i32,
        out_is_fp32: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const c_void,
                *const *const u8,
                *const *const f32,
                *const *const u8,
                *const *const f32,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_moe_fp8_forward_ptrs")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_fp8_forward_ptrs", || unsafe {
            f(
                activations,
                w13_ptrs,
                w13_sf_ptrs,
                w2_ptrs,
                w2_sf_ptrs,
                topk_indices,
                topk_weights,
                output,
                tokens,
                hidden,
                inter,
                num_experts,
                top_k,
                act_is_fp32,
                out_is_fp32,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quantize_moe_fp8_to_nvfp4(
        w_fp8: *const u8,
        w_scale_inv: *const f32,
        w_fp4: *mut u8,
        w_block_scales: *mut u8,
        global_scales: *mut f32,
        num_experts: i32,
        n: i32,
        k: i32,
        num_halves: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u8,
            *const f32,
            *mut u8,
            *mut u8,
            *mut f32,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_quantize_moe_fp8_to_nvfp4")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_quantize_moe_fp8_to_nvfp4", || unsafe {
            f(
                w_fp8,
                w_scale_inv,
                w_fp4,
                w_block_scales,
                global_scales,
                num_experts,
                n,
                k,
                num_halves,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn shared_expert_forward(
        activations: *const u16,
        gate_up_weight: *const u16,
        down_weight: *const u16,
        shared_gate_weight: *const u16,
        output: *mut u16,
        tokens: i32,
        hidden: i32,
        inter: i32,
        add_to_output: i32,
        primary_stream: CudaStreamT,
        shared_stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_moe_shared_expert_forward")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_shared_expert_forward", || unsafe {
            f(
                activations,
                gate_up_weight,
                down_weight,
                shared_gate_weight,
                output,
                tokens,
                hidden,
                inter,
                add_to_output,
                primary_stream,
                shared_stream,
            )
        })
    }

    pub unsafe fn quantize_bf16_to_fp8_rowwise(
        w_bf16: *const u16,
        w_fp8: *mut u8,
        row_scales: *mut f32,
        n: i32,
        k: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *mut u8,
            *mut f32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_quantize_bf16_to_fp8_rowwise")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_quantize_bf16_to_fp8_rowwise", || unsafe {
            f(w_bf16, w_fp8, row_scales, n, k, stream)
        })
    }

    pub unsafe fn dequant_fp8_rowwise_to_bf16(
        w_fp8: *const u8,
        row_scales: *const f32,
        out_bf16: *mut u16,
        row_offset: i32,
        num_rows: i32,
        k: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u8,
            *const f32,
            *mut u16,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_dequant_fp8_rowwise_to_bf16")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_dequant_fp8_rowwise_to_bf16", || unsafe {
            f(w_fp8, row_scales, out_bf16, row_offset, num_rows, k, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fp8_rowwise_nt(
        x_bf16: *const u16,
        w_fp8: *const u8,
        row_scales: *const f32,
        output: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        out_is_fp32: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const f32,
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_gemm_fp8_rowwise_nt")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gemm_fp8_rowwise_nt", || unsafe {
            f(x_bf16, w_fp8, row_scales, output, m, n, k, out_is_fp32, stream)
        })
    }

    /// FP8 block-128 dense GEMM (Sprint 35.1.2): same C-ABI as
    /// [`gemm_fp8_rowwise_nt`], but `block_scales` is the F32
    /// `[ceil(n/128), ceil(k/128)]` block-scale layout instead of
    /// per-row scales. Callers must not mix the two scale layouts.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fp8_block128_nt(
        x_bf16: *const u16,
        w_fp8: *const u8,
        block_scales: *const f32,
        output: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        out_is_fp32: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const f32,
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_gemm_fp8_block128_nt")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gemm_fp8_block128_nt", || unsafe {
            f(x_bf16, w_fp8, block_scales, output, m, n, k, out_is_fp32, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn shared_expert_fp8_forward(
        activations: *const u16,
        gate_up_fp8: *const u8,
        gate_up_scales: *const f32,
        down_fp8: *const u8,
        down_scales: *const f32,
        shared_gate_weight: *const u16,
        output: *mut u16,
        tokens: i32,
        hidden: i32,
        inter: i32,
        add_to_output: i32,
        primary_stream: CudaStreamT,
        shared_stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const f32,
            *const u8,
            *const f32,
            *const u16,
            *mut u16,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_moe_shared_expert_fp8_forward")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_moe_shared_expert_fp8_forward", || unsafe {
            f(
                activations,
                gate_up_fp8,
                gate_up_scales,
                down_fp8,
                down_scales,
                shared_gate_weight,
                output,
                tokens,
                hidden,
                inter,
                add_to_output,
                primary_stream,
                shared_stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn shared_expert_nvfp4_forward(
        activations: *const u16,
        gate_up_fp4: *const u8,
        gate_up_bs: *const u8,
        gate_up_gs: *const f32,
        down_fp4: *const u8,
        down_bs: *const u8,
        down_gs: *const f32,
        shared_gate_weight: *const u16,
        output: *mut u16,
        tokens: i32,
        hidden: i32,
        inter: i32,
        add_to_output: i32,
        primary_stream: CudaStreamT,
        shared_stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const u8,
            *const f32,
            *const u8,
            *const u8,
            *const f32,
            *const u16,
            *mut u16,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_moe_shared_expert_nvfp4_forward")? };
        launch_with_oom_retry(
            lib,
            ERR_SYM,
            "qwen_moe_shared_expert_nvfp4_forward",
            || unsafe {
                f(
                    activations,
                    gate_up_fp4,
                    gate_up_bs,
                    gate_up_gs,
                    down_fp4,
                    down_bs,
                    down_gs,
                    shared_gate_weight,
                    output,
                    tokens,
                    hidden,
                    inter,
                    add_to_output,
                    primary_stream,
                    shared_stream,
                )
            },
        )
    }

    pub unsafe fn self_test(self_test_trace: *mut f32, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*mut f32, CudaStreamT) -> i32 = unsafe {
            lib.symbol("qwen_gemm_moe_self_test")?
        };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gemm_moe_self_test", || unsafe {
            f(self_test_trace, stream)
        })
    }
}

/// Qwen Sparse Attention (`libdragha_engine_attn_qsa.so` / `csrc/cuda_shims/qwen_attn_qsa.hpp`).
pub mod attn_qsa {
    use super::*;

    const KEY: &str = "dragha_engine_attn_qsa";
    const ERR_SYM: &str = "qwen_attn_qsa_last_error";

    pub fn shim_library() -> Result<&'static DynLib, String> {
        static LIB: OnceLock<&'static DynLib> = OnceLock::new();
        cached_shim_lib(
            &LIB,
            KEY,
            &[
                "libdragha_engine_attn_qsa.so",
                "libdragha_engine_attn_qsa.dylib",
                "dragha_engine_attn_qsa.dll",
            ],
        )
    }

    pub fn has_optional_symbol(symbol: &str) -> bool {
        shim_library().is_ok_and(|lib| has_symbol(lib, symbol))
    }

    /// Resolve a Phase 3 or optional symbol from `libdragha_engine_attn_qsa`.
    ///
    /// # Safety
    ///
    /// Caller must supply the exact C-ABI function pointer type `T` matching `symbol`.
    pub unsafe fn optional_fn<T: Copy>(symbol: &str) -> Result<T, String> {
        optional_symbol(shim_library()?, symbol)
    }

    /// Invoke an `i32`-returning symbol on `libdragha_engine_attn_qsa` with OOM cache-drain retry.
    pub fn run_with_oom_retry<F>(op: &str, call: F) -> Result<(), String>
    where
        F: FnMut() -> i32,
    {
        let lib = shim_library()?;
        launch_with_oom_retry(lib, ERR_SYM, op, call)
    }

    pub fn init(device: i32) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.symbol("qwen_attn_qsa_init")? };
        check_status(lib, ERR_SYM, "qwen_attn_qsa_init", unsafe { f(device) })
    }

    pub fn last_error() -> Result<String, String> {
        Ok(last_error_message(shim_library()?, ERR_SYM))
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_compressed_tail_with_base(
        k_raw: *const u16,
        cos: *const f32,
        sin: *const f32,
        k_norm_weight: *const u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        cu_seqlens: *const i32,
        k_comp: *mut u16,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        head_dim: i32,
        compress_ratio: i32,
        max_groups: i32,
        epsilon: f32,
        group_base: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const f32,
            *const f32,
            *const u16,
            *mut f32,
            *mut i32,
            *const i32,
            *mut u16,
            *mut i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            f32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_prepare_compressed_tail_with_base")? };
        launch_with_oom_retry(
            lib,
            ERR_SYM,
            "qwen_qsa_prepare_compressed_tail_with_base",
            || unsafe {
                f(
                    k_raw,
                    cos,
                    sin,
                    k_norm_weight,
                    tail_state,
                    tail_len,
                    cu_seqlens,
                    k_comp,
                    output_counts,
                    sequences,
                    tokens,
                    head_dim,
                    compress_ratio,
                    max_groups,
                    epsilon,
                    group_base,
                    stream,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_compressed_tail(
        k_raw: *const u16,
        cos: *const f32,
        sin: *const f32,
        k_norm_weight: *const u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        cu_seqlens: *const i32,
        k_comp: *mut u16,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        head_dim: i32,
        compress_ratio: i32,
        max_groups: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const f32,
            *const f32,
            *const u16,
            *mut f32,
            *mut i32,
            *const i32,
            *mut u16,
            *mut i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            f32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_prepare_compressed_tail")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prepare_compressed_tail", || unsafe {
            f(
                k_raw,
                cos,
                sin,
                k_norm_weight,
                tail_state,
                tail_len,
                cu_seqlens,
                k_comp,
                output_counts,
                sequences,
                tokens,
                head_dim,
                compress_ratio,
                max_groups,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_topk(
        q_idx: *const u16,
        k_comp: *const u16,
        scores: *mut f32,
        selected_groups: *mut i32,
        token_indices: *mut i32,
        heads: i32,
        head_dim: i32,
        groups: i32,
        compress_ratio: i32,
        causal_len: i32,
        top_groups: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *mut f32,
            *mut i32,
            *mut i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_indexer_topk")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_indexer_topk", || unsafe {
            f(
                q_idx,
                k_comp,
                scores,
                selected_groups,
                token_indices,
                heads,
                head_dim,
                groups,
                compress_ratio,
                causal_len,
                top_groups,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gqa_causal(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        gate: *const u16,
        out: *mut u16,
        q_heads: i32,
        kv_heads: i32,
        q_len: i32,
        kv_len: i32,
        head_dim: i32,
        scale: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *mut u16,
            i32,
            i32,
            i32,
            i32,
            i32,
            f32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_gqa_causal")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_gqa_causal", || unsafe {
            f(
                q, k, v, gate, out, q_heads, kv_heads, q_len, kv_len, head_dim, scale, stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prep_kv_store(
        qg_proj: *const u16,
        k_proj: *const u16,
        v_proj: *const u16,
        qk_idx_proj: *const u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        q_idx_norm_w: *const u16,
        k_idx_norm_w: *const u16,
        cos: *const f32,
        sin: *const f32,
        slot_mapping: *const i32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        q_out: *mut u16,
        gate_out: *mut u16,
        k_cache: *mut u16,
        v_cache: *mut u16,
        q_idx_out: *mut u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        idx_k_cache: *mut u16,
        idx_k_slots: *const i32,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        rotary_dim: i32,
        rope_stride: i32,
        compress_ratio: i32,
        max_groups: i32,
        group_base: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_prep_kv_store")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prep_kv_store", || unsafe {
            f(
                qg_proj,
                k_proj,
                v_proj,
                qk_idx_proj,
                q_norm_w,
                k_norm_w,
                q_idx_norm_w,
                k_idx_norm_w,
                cos,
                sin,
                slot_mapping,
                cu_seqlens,
                state_indices,
                q_out,
                gate_out,
                k_cache,
                v_cache,
                q_idx_out,
                tail_state,
                tail_len,
                idx_k_cache,
                idx_k_slots,
                output_counts,
                sequences,
                tokens,
                q_heads,
                kv_heads,
                head_dim,
                idx_heads,
                idx_head_dim,
                rotary_dim,
                rope_stride,
                compress_ratio,
                max_groups,
                group_base,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prep_kv_store_fp4(
        qg_proj: *const u16,
        k_proj: *const u16,
        v_proj: *const u16,
        qk_idx_proj: *const u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        q_idx_norm_w: *const u16,
        k_idx_norm_w: *const u16,
        cos: *const f32,
        sin: *const f32,
        slot_mapping: *const i32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        q_out: *mut u16,
        gate_out: *mut u16,
        k_cache: *mut u8,
        v_cache: *mut u8,
        q_idx_out: *mut u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        idx_k_cache: *mut u16,
        idx_k_slots: *const i32,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        rotary_dim: i32,
        rope_stride: i32,
        compress_ratio: i32,
        max_groups: i32,
        group_base: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
                *mut u8,
                *mut u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_prep_kv_store_fp4")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prep_kv_store_fp4", || unsafe {
            f(
                qg_proj,
                k_proj,
                v_proj,
                qk_idx_proj,
                q_norm_w,
                k_norm_w,
                q_idx_norm_w,
                k_idx_norm_w,
                cos,
                sin,
                slot_mapping,
                cu_seqlens,
                state_indices,
                q_out,
                gate_out,
                k_cache,
                v_cache,
                q_idx_out,
                tail_state,
                tail_len,
                idx_k_cache,
                idx_k_slots,
                output_counts,
                sequences,
                tokens,
                q_heads,
                kv_heads,
                head_dim,
                idx_heads,
                idx_head_dim,
                rotary_dim,
                rope_stride,
                compress_ratio,
                max_groups,
                group_base,
                epsilon,
                stream,
            )
        })
    }

    /// FP8 (E4M3) KV-cache variant of `prep_kv_store_fp4`: identical C-ABI
    /// shape, `k_cache`/`v_cache` are `u8` FP8 storage, while
    /// `idx_k_cache`/`q_idx_out` remain BF16 (`u16`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prep_kv_store_fp8(
        qg_proj: *const u16,
        k_proj: *const u16,
        v_proj: *const u16,
        qk_idx_proj: *const u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        q_idx_norm_w: *const u16,
        k_idx_norm_w: *const u16,
        cos: *const f32,
        sin: *const f32,
        slot_mapping: *const i32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        q_out: *mut u16,
        gate_out: *mut u16,
        k_cache: *mut u8,
        v_cache: *mut u8,
        q_idx_out: *mut u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        idx_k_cache: *mut u16,
        idx_k_slots: *const i32,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        rotary_dim: i32,
        rope_stride: i32,
        compress_ratio: i32,
        max_groups: i32,
        group_base: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
                *mut u8,
                *mut u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_prep_kv_store_fp8")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prep_kv_store_fp8", || unsafe {
            f(
                qg_proj,
                k_proj,
                v_proj,
                qk_idx_proj,
                q_norm_w,
                k_norm_w,
                q_idx_norm_w,
                k_idx_norm_w,
                cos,
                sin,
                slot_mapping,
                cu_seqlens,
                state_indices,
                q_out,
                gate_out,
                k_cache,
                v_cache,
                q_idx_out,
                tail_state,
                tail_len,
                idx_k_cache,
                idx_k_slots,
                output_counts,
                sequences,
                tokens,
                q_heads,
                kv_heads,
                head_dim,
                idx_heads,
                idx_head_dim,
                rotary_dim,
                rope_stride,
                compress_ratio,
                max_groups,
                group_base,
                epsilon,
                stream,
            )
        })
    }

    /// INT8-index variant of `prep_kv_store`: identical C-ABI shape,
    /// `k_cache`/`v_cache` stay BF16 (`u16`) while `idx_k_cache` rows are
    /// INT8 codes + inline F32 scale (Sprint 35.3). FP8 (E4M3) KV-cache
    /// variant of `prep_kv_store_fp4`: identical C-ABI
    /// shape, `k_cache`/`v_cache` are `u8` FP8 storage, while
    /// `idx_k_cache`/`q_idx_out` remain BF16 (`u16`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prep_kv_store_int8idx(
        qg_proj: *const u16,
        k_proj: *const u16,
        v_proj: *const u16,
        qk_idx_proj: *const u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        q_idx_norm_w: *const u16,
        k_idx_norm_w: *const u16,
        cos: *const f32,
        sin: *const f32,
        slot_mapping: *const i32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        q_out: *mut u16,
        gate_out: *mut u16,
        k_cache: *mut u16,
        v_cache: *mut u16,
        q_idx_out: *mut u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        idx_k_cache: *mut u16,
        idx_k_slots: *const i32,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        rotary_dim: i32,
        rope_stride: i32,
        compress_ratio: i32,
        max_groups: i32,
        group_base: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_prep_kv_store_int8idx")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prep_kv_store_int8idx", || unsafe {
            f(
                qg_proj,
                k_proj,
                v_proj,
                qk_idx_proj,
                q_norm_w,
                k_norm_w,
                q_idx_norm_w,
                k_idx_norm_w,
                cos,
                sin,
                slot_mapping,
                cu_seqlens,
                state_indices,
                q_out,
                gate_out,
                k_cache,
                v_cache,
                q_idx_out,
                tail_state,
                tail_len,
                idx_k_cache,
                idx_k_slots,
                output_counts,
                sequences,
                tokens,
                q_heads,
                kv_heads,
                head_dim,
                idx_heads,
                idx_head_dim,
                rotary_dim,
                rope_stride,
                compress_ratio,
                max_groups,
                group_base,
                epsilon,
                stream,
            )
        })
    }

    /// FP8 (E4M3) KV-cache variant of `prep_kv_store_fp4`: identical C-ABI
    /// shape, `k_cache`/`v_cache` are `u8` FP8 storage, while
    /// `idx_k_cache`/`q_idx_out` remain BF16 (`u16`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prep_kv_store_fp8_int8idx(
        qg_proj: *const u16,
        k_proj: *const u16,
        v_proj: *const u16,
        qk_idx_proj: *const u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        q_idx_norm_w: *const u16,
        k_idx_norm_w: *const u16,
        cos: *const f32,
        sin: *const f32,
        slot_mapping: *const i32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        q_out: *mut u16,
        gate_out: *mut u16,
        k_cache: *mut u8,
        v_cache: *mut u8,
        q_idx_out: *mut u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        idx_k_cache: *mut u16,
        idx_k_slots: *const i32,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        rotary_dim: i32,
        rope_stride: i32,
        compress_ratio: i32,
        max_groups: i32,
        group_base: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
                *mut u8,
                *mut u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_prep_kv_store_fp8_int8idx")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prep_kv_store_fp8_int8idx", || unsafe {
            f(
                qg_proj,
                k_proj,
                v_proj,
                qk_idx_proj,
                q_norm_w,
                k_norm_w,
                q_idx_norm_w,
                k_idx_norm_w,
                cos,
                sin,
                slot_mapping,
                cu_seqlens,
                state_indices,
                q_out,
                gate_out,
                k_cache,
                v_cache,
                q_idx_out,
                tail_state,
                tail_len,
                idx_k_cache,
                idx_k_slots,
                output_counts,
                sequences,
                tokens,
                q_heads,
                kv_heads,
                head_dim,
                idx_heads,
                idx_head_dim,
                rotary_dim,
                rope_stride,
                compress_ratio,
                max_groups,
                group_base,
                epsilon,
                stream,
            )
        })
    }

    /// `idx_k_cache`/`q_idx_out` remain BF16 (`u16`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prep_kv_store_fp4_int8idx(
        qg_proj: *const u16,
        k_proj: *const u16,
        v_proj: *const u16,
        qk_idx_proj: *const u16,
        q_norm_w: *const u16,
        k_norm_w: *const u16,
        q_idx_norm_w: *const u16,
        k_idx_norm_w: *const u16,
        cos: *const f32,
        sin: *const f32,
        slot_mapping: *const i32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        q_out: *mut u16,
        gate_out: *mut u16,
        k_cache: *mut u8,
        v_cache: *mut u8,
        q_idx_out: *mut u16,
        tail_state: *mut f32,
        tail_len: *mut i32,
        idx_k_cache: *mut u16,
        idx_k_slots: *const i32,
        output_counts: *mut i32,
        sequences: i32,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        rotary_dim: i32,
        rope_stride: i32,
        compress_ratio: i32,
        max_groups: i32,
        group_base: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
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
                *mut u8,
                *mut u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_prep_kv_store_fp4_int8idx")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prep_kv_store_fp4_int8idx", || unsafe {
            f(
                qg_proj,
                k_proj,
                v_proj,
                qk_idx_proj,
                q_norm_w,
                k_norm_w,
                q_idx_norm_w,
                k_idx_norm_w,
                cos,
                sin,
                slot_mapping,
                cu_seqlens,
                state_indices,
                q_out,
                gate_out,
                k_cache,
                v_cache,
                q_idx_out,
                tail_state,
                tail_len,
                idx_k_cache,
                idx_k_slots,
                output_counts,
                sequences,
                tokens,
                q_heads,
                kv_heads,
                head_dim,
                idx_heads,
                idx_head_dim,
                rotary_dim,
                rope_stride,
                compress_ratio,
                max_groups,
                group_base,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_topk_batched(
        q_idx: *const u16,
        k_comp: *const u16,
        k_comp_seq_offsets: *const i32,
        context_lens: *const i32,
        scores_scratch: *mut f32,
        selected_groups: *mut i32,
        token_indices: *mut i32,
        num_selected_tokens: *mut i32,
        sequences: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        compress_ratio: i32,
        top_groups: i32,
        sparse_stride: i32,
        dense_bypass_len: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_indexer_topk_batched")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_indexer_topk_batched", || unsafe {
            f(
                q_idx,
                k_comp,
                k_comp_seq_offsets,
                context_lens,
                scores_scratch,
                selected_groups,
                token_indices,
                num_selected_tokens,
                sequences,
                idx_heads,
                idx_head_dim,
                compress_ratio,
                top_groups,
                sparse_stride,
                dense_bypass_len,
                stream,
            )
        })
    }

    pub unsafe fn indexer_topk_batched_int8idx(
        q_idx: *const u16,
        k_comp: *const u16,
        k_comp_seq_offsets: *const i32,
        context_lens: *const i32,
        scores_scratch: *mut f32,
        selected_groups: *mut i32,
        token_indices: *mut i32,
        num_selected_tokens: *mut i32,
        sequences: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        compress_ratio: i32,
        top_groups: i32,
        sparse_stride: i32,
        dense_bypass_len: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_indexer_topk_batched_int8idx")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_indexer_topk_batched_int8idx", || unsafe {
            f(
                q_idx,
                k_comp,
                k_comp_seq_offsets,
                context_lens,
                scores_scratch,
                selected_groups,
                token_indices,
                num_selected_tokens,
                sequences,
                idx_heads,
                idx_head_dim,
                compress_ratio,
                top_groups,
                sparse_stride,
                dense_bypass_len,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_topk_paged(
        q_idx: *const u16,
        k_comp: *const u16,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        idx_rows_per_block: i32,
        req_indices: *const i32,
        context_lens: *const i32,
        scores_scratch: *mut f32,
        selected_groups: *mut i32,
        token_indices: *mut i32,
        num_selected_tokens: *mut i32,
        num_queries: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        compress_ratio: i32,
        top_groups: i32,
        sparse_stride: i32,
        score_stride: i32,
        dense_bypass_len: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const i32,
            i32,
            i32,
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
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_indexer_topk_paged")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_indexer_topk_paged", || unsafe {
            f(
                q_idx,
                k_comp,
                block_tables,
                max_blocks_per_seq,
                idx_rows_per_block,
                req_indices,
                context_lens,
                scores_scratch,
                selected_groups,
                token_indices,
                num_selected_tokens,
                num_queries,
                idx_heads,
                idx_head_dim,
                compress_ratio,
                top_groups,
                sparse_stride,
                score_stride,
                dense_bypass_len,
                stream,
            )
        })
    }

    pub unsafe fn indexer_topk_paged_int8idx(
        q_idx: *const u16,
        k_comp: *const u16,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        idx_rows_per_block: i32,
        req_indices: *const i32,
        context_lens: *const i32,
        scores_scratch: *mut f32,
        selected_groups: *mut i32,
        token_indices: *mut i32,
        num_selected_tokens: *mut i32,
        num_queries: i32,
        idx_heads: i32,
        idx_head_dim: i32,
        compress_ratio: i32,
        top_groups: i32,
        sparse_stride: i32,
        score_stride: i32,
        dense_bypass_len: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const i32,
            i32,
            i32,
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
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_indexer_topk_paged_int8idx")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_indexer_topk_paged_int8idx", || unsafe {
            f(
                q_idx,
                k_comp,
                block_tables,
                max_blocks_per_seq,
                idx_rows_per_block,
                req_indices,
                context_lens,
                scores_scratch,
                selected_groups,
                token_indices,
                num_selected_tokens,
                num_queries,
                idx_heads,
                idx_head_dim,
                compress_ratio,
                top_groups,
                sparse_stride,
                score_stride,
                dense_bypass_len,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prefill_fa4(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        gate: *const u16,
        out: *mut u16,
        cu_seqlens_q: *const i32,
        cu_seqlens_kv: *const i32,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        token_indices: *const i32,
        num_selected_kv: *const i32,
        sparse_stride: i32,
        sparse_per_query: i32,
        batch_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        rescale_threshold_log2: f32,
        dense_bypass_len: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_prefill_fa4")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prefill_fa4", || unsafe {
            f(
                q,
                k,
                v,
                gate,
                out,
                cu_seqlens_q,
                cu_seqlens_kv,
                block_tables,
                max_blocks_per_seq,
                block_size,
                token_indices,
                num_selected_kv,
                sparse_stride,
                sparse_per_query,
                batch_size,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                rescale_threshold_log2,
                dense_bypass_len,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prefill_fa4_fp4(
        q: *const u16,
        k: *const u8,
        v: *const u8,
        gate: *const u16,
        out: *mut u16,
        cu_seqlens_q: *const i32,
        cu_seqlens_kv: *const i32,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        token_indices: *const i32,
        num_selected_kv: *const i32,
        sparse_stride: i32,
        sparse_per_query: i32,
        batch_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        rescale_threshold_log2: f32,
        dense_bypass_len: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u8,
                *const u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_prefill_fa4_fp4")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prefill_fa4_fp4", || unsafe {
            f(
                q,
                k,
                v,
                gate,
                out,
                cu_seqlens_q,
                cu_seqlens_kv,
                block_tables,
                max_blocks_per_seq,
                block_size,
                token_indices,
                num_selected_kv,
                sparse_stride,
                sparse_per_query,
                batch_size,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                rescale_threshold_log2,
                dense_bypass_len,
                stream,
            )
        })
    }

    /// FP8 (E4M3) KV-cache variant of `prefill_fa4_fp4`: identical C-ABI
    /// shape; `k`/`v` are `u8` FP8 storage pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prefill_fa4_fp8(
        q: *const u16,
        k: *const u8,
        v: *const u8,
        gate: *const u16,
        out: *mut u16,
        cu_seqlens_q: *const i32,
        cu_seqlens_kv: *const i32,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        token_indices: *const i32,
        num_selected_kv: *const i32,
        sparse_stride: i32,
        sparse_per_query: i32,
        batch_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        rescale_threshold_log2: f32,
        dense_bypass_len: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u8,
                *const u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_prefill_fa4_fp8")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_prefill_fa4_fp8", || unsafe {
            f(
                q,
                k,
                v,
                gate,
                out,
                cu_seqlens_q,
                cu_seqlens_kv,
                block_tables,
                max_blocks_per_seq,
                block_size,
                token_indices,
                num_selected_kv,
                sparse_stride,
                sparse_per_query,
                batch_size,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                rescale_threshold_log2,
                dense_bypass_len,
                stream,
            )
        })
    }

    pub fn split_kv_workspace_bytes(
        batch_size: i32,
        q_heads: i32,
        head_dim: i32,
        max_context_len: i32,
    ) -> Result<i64, String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(i32, i32, i32, i32, *mut i64) -> i32 =
            unsafe { lib.symbol("qwen_qsa_split_kv_workspace_bytes")? };
        let mut out_bytes: i64 = 0;
        check_status(lib, ERR_SYM, "qwen_qsa_split_kv_workspace_bytes", unsafe {
            f(
                batch_size,
                q_heads,
                head_dim,
                max_context_len,
                &mut out_bytes,
            )
        })?;
        Ok(out_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_kv_decode(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        gate: *const u16,
        out: *mut u16,
        context_lens: *const i32,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        token_indices: *const i32,
        num_selected_kv: *const i32,
        sparse_stride: i32,
        batch_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        dense_bypass_len: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_qsa_split_kv_decode")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_split_kv_decode", || unsafe {
            f(
                q,
                k,
                v,
                gate,
                out,
                context_lens,
                block_tables,
                max_blocks_per_seq,
                block_size,
                token_indices,
                num_selected_kv,
                sparse_stride,
                batch_size,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                dense_bypass_len,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_kv_decode_fp4(
        q: *const u16,
        k: *const u8,
        v: *const u8,
        gate: *const u16,
        out: *mut u16,
        context_lens: *const i32,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        token_indices: *const i32,
        num_selected_kv: *const i32,
        sparse_stride: i32,
        batch_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        dense_bypass_len: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u8,
                *const u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_split_kv_decode_fp4")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_split_kv_decode_fp4", || unsafe {
            f(
                q,
                k,
                v,
                gate,
                out,
                context_lens,
                block_tables,
                max_blocks_per_seq,
                block_size,
                token_indices,
                num_selected_kv,
                sparse_stride,
                batch_size,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                dense_bypass_len,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    /// QD1a/QD1b: Multi-query (K_VERIFY in [2,4]) shared-KV split-KV target verify for NVFP4 KV.
    /// `blk_row_stride`: 1 for per-seq `[num_seqs, max_blocks]`, `k_verify` for expanded verify table.
    /// `shared_indices`: 0 = exact per-token union hash table (Delta-NLL=0.0), 1 = anchor token 0 shared list.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_kv_verify_multiq_fp4_strided(
        q: *const u16,
        k: *const u8,
        v: *const u8,
        gate: *const u16,
        out: *mut u16,
        context_lens: *const i32,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        token_indices: *const i32,
        num_selected_kv: *const i32,
        sparse_stride: i32,
        num_seqs: i32,
        k_verify: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        dense_bypass_len: i32,
        blk_row_stride: i32,
        shared_indices: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u8,
                *const u8,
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
                i32,
                f32,
                i32,
                i32,
                i32,
                *mut c_void,
                usize,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_split_kv_verify_multiq_fp4_strided")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_split_kv_verify_multiq_fp4_strided", || unsafe {
            f(
                q,
                k,
                v,
                gate,
                out,
                context_lens,
                block_tables,
                max_blocks_per_seq,
                block_size,
                token_indices,
                num_selected_kv,
                sparse_stride,
                num_seqs,
                k_verify,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                dense_bypass_len,
                blk_row_stride,
                shared_indices,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    /// FP8 (E4M3) KV-cache variant of `split_kv_decode_fp4`: identical C-ABI
    /// shape; `k`/`v` are `u8` FP8 storage pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_kv_decode_fp8(
        q: *const u16,
        k: *const u8,
        v: *const u8,
        gate: *const u16,
        out: *mut u16,
        context_lens: *const i32,
        block_tables: *const i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        token_indices: *const i32,
        num_selected_kv: *const i32,
        sparse_stride: i32,
        batch_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        dense_bypass_len: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u8,
                *const u8,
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
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_qsa_split_kv_decode_fp8")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_qsa_split_kv_decode_fp8", || unsafe {
            f(
                q,
                k,
                v,
                gate,
                out,
                context_lens,
                block_tables,
                max_blocks_per_seq,
                block_size,
                token_indices,
                num_selected_kv,
                sparse_stride,
                batch_size,
                q_heads,
                kv_heads,
                head_dim,
                scale,
                dense_bypass_len,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    pub unsafe fn self_test(self_test_trace: *mut f32, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*mut f32, CudaStreamT) -> i32 = unsafe {
            lib.symbol("qwen_attn_qsa_self_test")?
        };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_attn_qsa_self_test", || unsafe {
            f(self_test_trace, stream)
        })
    }
}

/// Norm, HyperConnections, and PLE (`libdragha_engine_ops.so` / `csrc/cuda_shims/qwen_ops.hpp`).
pub mod ops {
    use super::*;

    const KEY: &str = "dragha_engine_ops";
    const ERR_SYM: &str = "qwen_ops_last_error";

    pub fn shim_library() -> Result<&'static DynLib, String> {
        static LIB: OnceLock<&'static DynLib> = OnceLock::new();
        cached_shim_lib(
            &LIB,
            KEY,
            &[
                "libdragha_engine_ops.so",
                "libdragha_engine_ops.dylib",
                "dragha_engine_ops.dll",
            ],
        )
    }

    pub fn has_optional_symbol(symbol: &str) -> bool {
        shim_library().is_ok_and(|lib| has_symbol(lib, symbol))
    }

    /// Resolve a Phase 3 or optional symbol from `libdragha_engine_ops`.
    ///
    /// # Safety
    ///
    /// Caller must supply the exact C-ABI function pointer type `T` matching `symbol`.
    pub unsafe fn optional_fn<T: Copy>(symbol: &str) -> Result<T, String> {
        optional_symbol(shim_library()?, symbol)
    }

    /// Invoke an `i32`-returning symbol on `libdragha_engine_ops` with OOM cache-drain retry.
    pub fn run_with_oom_retry<F>(op: &str, call: F) -> Result<(), String>
    where
        F: FnMut() -> i32,
    {
        let lib = shim_library()?;
        launch_with_oom_retry(lib, ERR_SYM, op, call)
    }

    pub fn init(device: i32) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.symbol("qwen_ops_init")? };
        check_status(lib, ERR_SYM, "qwen_ops_init", unsafe { f(device) })
    }

    pub fn last_error() -> Result<String, String> {
        Ok(last_error_message(shim_library()?, ERR_SYM))
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_bf16(
        x: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        width: i32,
        group_size: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *mut u16,
                i32,
                i32,
                i32,
                f32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_rmsnorm_bf16")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_rmsnorm_bf16", || unsafe {
            f(x, weight, out, rows, width, group_size, epsilon, stream)
        })
    }

    pub unsafe fn rmsnorm_gated_bf16(
        x: *const u16,
        z: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        width: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const u16,
            *mut u16,
            i32,
            i32,
            f32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_rmsnorm_gated_bf16")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_rmsnorm_gated_bf16", || unsafe {
            f(x, z, weight, out, rows, width, epsilon, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_inject_and_norm(
        h: *const u16,
        block_out: *const u16,
        inject: *const f32,
        norm_weight: *const u16,
        h_out: *mut u16,
        h_normed: *mut u16,
        rows: i32,
        streams: i32,
        width: i32,
        group_size: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *const f32,
                *const u16,
                *mut u16,
                *mut u16,
                i32,
                i32,
                i32,
                i32,
                f32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_hc_inject_and_norm")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_hc_inject_and_norm", || unsafe {
            f(
                h,
                block_out,
                inject,
                norm_weight,
                h_out,
                h_normed,
                rows,
                streams,
                width,
                group_size,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv1d_silu(
        input: *const u16,
        weights: *const u16,
        state: *mut f32,
        output: *mut u16,
        cu_seqlens: *const i32,
        sequences: i32,
        tokens: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *mut f32,
            *mut u16,
            *const i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ple_dilated_conv1d_silu")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_dilated_conv1d_silu", || unsafe {
            f(
                input,
                weights,
                state,
                output,
                cu_seqlens,
                sequences,
                tokens,
                channels,
                kernel_size,
                dilation,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv1d_silu_add(
        gv_norm: *const u16,
        gv_out: *const u16,
        weights: *const u16,
        state: *mut f32,
        hidden_hc_inout: *mut u16,
        cu_seqlens: *const i32,
        sequences: i32,
        tokens: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const u16,
            *mut f32,
            *mut u16,
            *const i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ple_dilated_conv1d_silu_add")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_dilated_conv1d_silu_add", || unsafe {
            f(
                gv_norm,
                gv_out,
                weights,
                state,
                hidden_hc_inout,
                cu_seqlens,
                sequences,
                tokens,
                channels,
                kernel_size,
                dilation,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv1d_silu_add_indexed(
        gv_norm: *const u16,
        gv_out: *const u16,
        weights: *const u16,
        state: *mut f32,
        hidden_hc_inout: *mut u16,
        cu_seqlens: *const i32,
        sequences: i32,
        tokens: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        state_indices: *const i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *const u16,
                *mut f32,
                *mut u16,
                *const i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                *const i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_ple_dilated_conv1d_silu_add_indexed")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_dilated_conv1d_silu_add_indexed", || unsafe {
            f(
                gv_norm,
                gv_out,
                weights,
                state,
                hidden_hc_inout,
                cu_seqlens,
                sequences,
                tokens,
                channels,
                kernel_size,
                dilation,
                state_indices,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split4_bf16_rows(
        src: *const u16,
        rows: i32,
        src_stride: i32,
        dst0: *mut u16,
        w0: i32,
        dst1: *mut u16,
        w1: i32,
        dst2: *mut u16,
        w2: i32,
        dst3: *mut u16,
        w3: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                i32,
                i32,
                *mut u16,
                i32,
                *mut u16,
                i32,
                *mut u16,
                i32,
                *mut u16,
                i32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_split4_bf16_rows")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_split4_bf16_rows", || unsafe {
            f(
                src, rows, src_stride, dst0, w0, dst1, w1, dst2, w2, dst3, w3, stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_gate_and_norm(
        k: *const u16,
        q: *const u16,
        v: *const u16,
        norm_weight: *const u16,
        gv_out: *mut u16,
        gv_norm: *mut u16,
        rows: i32,
        streams: i32,
        width: i32,
        epsilon: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *mut u16,
                *mut u16,
                i32,
                i32,
                i32,
                f32,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_ple_gate_and_norm")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_gate_and_norm", || unsafe {
            f(
                k,
                q,
                v,
                norm_weight,
                gv_out,
                gv_norm,
                rows,
                streams,
                width,
                epsilon,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_ngram_hash(
        token_history: *const i64,
        sequence_id: *const i32,
        token_count: i32,
        context_len: i32,
        eos_token_id: i64,
        multipliers: *const i64,
        offsets: *const i64,
        vocab_sizes: *const i64,
        ngram_size: i32,
        heads_per_ngram: i32,
        head_count: i32,
        indices: *mut i64,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const i64,
            *const i32,
            i32,
            i32,
            i64,
            *const i64,
            *const i64,
            *const i64,
            i32,
            i32,
            i32,
            *mut i64,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ple_ngram_hash")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_ngram_hash", || unsafe {
            f(
                token_history,
                sequence_id,
                token_count,
                context_len,
                eos_token_id,
                multipliers,
                offsets,
                vocab_sizes,
                ngram_size,
                heads_per_ngram,
                head_count,
                indices,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix_decode(
        h_normed: *const u16,
        w_down: *const u16,
        w_up: *const u16,
        w_inj: *const u16,
        x_in_out: *mut u16,
        inj_out: *mut f32,
        rows: i32,
        streams: i32,
        dim_per_stream: i32,
        lowrank: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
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
        ) -> i32 = unsafe { lib.symbol("qwen_hc_mix_decode")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_hc_mix_decode", || unsafe {
            f(
                h_normed,
                w_down,
                w_up,
                w_inj,
                x_in_out,
                inj_out,
                rows,
                streams,
                dim_per_stream,
                lowrank,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix_decode_fp8(
        h_normed: *const u16,
        w_down_fp8: *const u8,
        w_down_scales: *const f32,
        w_up_fp8: *const u8,
        w_up_scales: *const f32,
        w_inj_bf16: *const u16,
        x_in_out: *mut u16,
        inj_out: *mut f32,
        rows: i32,
        streams: i32,
        dim_per_stream: i32,
        lowrank: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const f32,
            *const u8,
            *const f32,
            *const u16,
            *mut u16,
            *mut f32,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_hc_mix_decode_fp8")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_hc_mix_decode_fp8", || unsafe {
            f(
                h_normed,
                w_down_fp8,
                w_down_scales,
                w_up_fp8,
                w_up_scales,
                w_inj_bf16,
                x_in_out,
                inj_out,
                rows,
                streams,
                dim_per_stream,
                lowrank,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix_decode_nvfp4(
        h_normed: *const u16,
        w_down_fp4: *const u8,
        w_down_bs: *const u8,
        w_down_gs: *const f32,
        w_up_fp4: *const u8,
        w_up_bs: *const u8,
        w_up_gs: *const f32,
        w_inj_bf16: *const u16,
        x_in_out: *mut u16,
        inj_out: *mut f32,
        rows: i32,
        streams: i32,
        dim_per_stream: i32,
        lowrank: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const u8,
            *const u8,
            *const f32,
            *const u8,
            *const u8,
            *const f32,
            *const u16,
            *mut u16,
            *mut f32,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_hc_mix_decode_nvfp4")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_hc_mix_decode_nvfp4", || unsafe {
            f(
                h_normed,
                w_down_fp4,
                w_down_bs,
                w_down_gs,
                w_up_fp4,
                w_up_bs,
                w_up_gs,
                w_inj_bf16,
                x_in_out,
                inj_out,
                rows,
                streams,
                dim_per_stream,
                lowrank,
                stream,
            )
        })
    }

    pub unsafe fn embed_to_hc_streams_i32(
        embedding: *const u16,
        token_ids: *const i32,
        hc_hidden_out: *mut u16,
        batch_size: i32,
        hc_count: i32,
        hidden_size: i32,
        vocab_size: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const i32,
            *mut u16,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_embed_to_hc_streams_i32")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_embed_to_hc_streams_i32", || unsafe {
            f(
                embedding,
                token_ids,
                hc_hidden_out,
                batch_size,
                hc_count,
                hidden_size,
                vocab_size,
                stream,
            )
        })
    }

    pub unsafe fn build_leading_rope_i32(
        positions: *const i32,
        cos_out: *mut f32,
        sin_out: *mut f32,
        batch_size: i32,
        rotary_dim: i32,
        rope_theta: f32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const i32,
            *mut f32,
            *mut f32,
            i32,
            i32,
            f32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_build_leading_rope_i32")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_build_leading_rope_i32", || unsafe {
            f(
                positions,
                cos_out,
                sin_out,
                batch_size,
                rotary_dim,
                rope_theta,
                stream,
            )
        })
    }

    pub unsafe fn ple_dequant_scale(
        fp8_in: *const u8,
        weight_scale_bf16: *const u16,
        bf16_out: *mut u16,
        num_elems: i64,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u8,
            *const u16,
            *mut u16,
            i64,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ple_dequant_scale")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_dequant_scale", || unsafe {
            f(fp8_in, weight_scale_bf16, bf16_out, num_elems, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dequant_nf4(
        packed_nf4: *const u8,
        block_scales_f16: *const u16,
        channel_scales_f16: *const u16,
        bf16_out: *mut u16,
        rows: i32,
        cols: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(*const u8, *const u16, *const u16, *mut u16, i32, i32, CudaStreamT) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_ple_dequant_nf4")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_dequant_nf4", || unsafe {
            f(packed_nf4, block_scales_f16, channel_scales_f16, bf16_out, rows, cols, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dequant_nf4_interleaved(
        interleaved_rows: *const u8,
        channel_scales_f16: *const u16,
        codebook_f32: *const f32,
        bf16_out: *mut u16,
        rows: i32,
        cols: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(*const u8, *const u16, *const f32, *mut u16, i32, i32, CudaStreamT) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_ple_dequant_nf4_interleaved")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ple_dequant_nf4_interleaved", || unsafe {
            f(
                interleaved_rows,
                channel_scales_f16,
                codebook_f32,
                bf16_out,
                rows,
                cols,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_leading_mrope_bf16(
        input: *const u16,
        output: *mut u16,
        cos: *const f32,
        sin: *const f32,
        rows: i32,
        heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *mut u16,
            *const f32,
            *const f32,
            i32,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_apply_leading_mrope_bf16")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_apply_leading_mrope_bf16", || unsafe {
            f(input, output, cos, sin, rows, heads, head_dim, rotary_dim, stream)
        })
    }

    pub unsafe fn gather_rows_bf16(
        src: *const u16,
        indices: *const i64,
        dst: *mut u16,
        out_rows: i32,
        cols: i32,
        src_rows: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            *const u16,
            *const i64,
            *mut u16,
            i32,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_gather_rows_bf16")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_gather_rows_bf16", || unsafe {
            f(src, indices, dst, out_rows, cols, src_rows, stream)
        })
    }

    pub unsafe fn greedy_argmax(
        logits: *const f32,
        out_ids: *mut i32,
        num_rows: i32,
        vocab_size: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<unsafe extern "C" fn(*const f32, *mut i32, i32, i32, CudaStreamT) -> i32> =
            OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_greedy_argmax")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_greedy_argmax", || unsafe {
            f(logits, out_ids, num_rows, vocab_size, stream)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_fp8_argmax(
        x_bf16: *const u16,
        w_fp8: *const u8,
        row_scales: *const f32,
        out_ids: *mut i32,
        num_rows: i32,
        vocab_size: i32,
        hidden_size: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u8,
                *const f32,
                *mut i32,
                i32,
                i32,
                i32,
                *mut c_void,
                usize,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_lm_head_fp8_argmax")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_lm_head_fp8_argmax", || unsafe {
            f(
                x_bf16,
                w_fp8,
                row_scales,
                out_ids,
                num_rows,
                vocab_size,
                hidden_size,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    /// FP8 block-128 fused lm_head + greedy argmax (Sprint 35.1.2): same
    /// C-ABI as [`lm_head_fp8_argmax`], but `block_scales` is the F32
    /// `[ceil(vocab/128), ceil(hidden/128)]` block-scale layout instead of
    /// per-row scales.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_fp8_block128_argmax(
        x_bf16: *const u16,
        w_fp8: *const u8,
        block_scales: *const f32,
        out_ids: *mut i32,
        num_rows: i32,
        vocab_size: i32,
        hidden_size: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        static FN: OnceLock<
            unsafe extern "C" fn(
                *const u16,
                *const u8,
                *const f32,
                *mut i32,
                i32,
                i32,
                i32,
                *mut c_void,
                usize,
                CudaStreamT,
            ) -> i32,
        > = OnceLock::new();
        let f = unsafe { cached_symbol(&FN, lib, "qwen_lm_head_fp8_block128_argmax")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_lm_head_fp8_block128_argmax", || unsafe {
            f(
                x_bf16,
                w_fp8,
                block_scales,
                out_ids,
                num_rows,
                vocab_size,
                hidden_size,
                workspace,
                workspace_bytes,
                stream,
            )
        })
    }

    pub unsafe fn self_test(self_test_trace: *mut f32, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*mut f32, CudaStreamT) -> i32 = unsafe {
            lib.symbol("qwen_ops_self_test")?
        };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ops_self_test", || unsafe {
            f(self_test_trace, stream)
        })
    }
}

/// Expert-parallel NCCL collectives (`libdragha_engine_ep.so` / `csrc/cuda_shims/qwen_ep.hpp`).
pub mod ep {
    use super::*;

    const KEY: &str = "dragha_engine_ep";
    const ERR_SYM: &str = "qwen_ep_last_error";

    pub type QwenEpComm = *mut c_void;

    pub const DTYPE_FP32: i32 = 0;
    pub const DTYPE_BF16: i32 = 1;
    pub const DTYPE_FP16: i32 = 2;

    pub const REDUCE_SUM: i32 = 0;
    pub const REDUCE_MAX: i32 = 1;

    pub fn shim_library() -> Result<&'static DynLib, String> {
        static LIB: OnceLock<&'static DynLib> = OnceLock::new();
        cached_shim_lib(
            &LIB,
            KEY,
            &[
                "libdragha_engine_ep.so",
                "libdragha_engine_ep.dylib",
                "dragha_engine_ep.dll",
            ],
        )
    }

    pub fn has_optional_symbol(symbol: &str) -> bool {
        shim_library().is_ok_and(|lib| has_symbol(lib, symbol))
    }

    /// Resolve a Phase 3 or optional symbol from `libdragha_engine_ep`.
    ///
    /// # Safety
    ///
    /// Caller must supply the exact C-ABI function pointer type `T` matching `symbol`.
    pub unsafe fn optional_fn<T: Copy>(symbol: &str) -> Result<T, String> {
        optional_symbol(shim_library()?, symbol)
    }

    /// Invoke an `i32`-returning symbol on `libdragha_engine_ep` with OOM cache-drain retry.
    pub fn run_with_oom_retry<F>(op: &str, call: F) -> Result<(), String>
    where
        F: FnMut() -> i32,
    {
        let lib = shim_library()?;
        launch_with_oom_retry(lib, ERR_SYM, op, call)
    }

    pub fn init(device: i32) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(i32) -> i32 = unsafe { lib.symbol("qwen_ep_init")? };
        check_status(lib, ERR_SYM, "qwen_ep_init", unsafe { f(device) })
    }

    pub fn last_error() -> Result<String, String> {
        Ok(last_error_message(shim_library()?, ERR_SYM))
    }

    pub fn nccl_available() -> Result<bool, String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn() -> i32 = unsafe { lib.symbol("qwen_ep_nccl_available")? };
        Ok(unsafe { f() } != 0)
    }

    pub fn nccl_unique_id() -> Result<[u8; 128], String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*mut u8) -> i32 =
            unsafe { lib.symbol("qwen_ep_nccl_unique_id")? };
        let mut id = [0u8; 128];
        check_status(lib, ERR_SYM, "qwen_ep_nccl_unique_id", unsafe {
            f(id.as_mut_ptr())
        })?;
        Ok(id)
    }

    pub fn create_nccl_comm(
        root_unique_id: &[u8; 128],
        rank: i32,
        world_size: i32,
        device: i32,
    ) -> Result<QwenEpComm, String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*const u8, i32, i32, i32, *mut QwenEpComm) -> i32 =
            unsafe { lib.symbol("qwen_ep_create_nccl_comm")? };
        let mut comm: QwenEpComm = std::ptr::null_mut();
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ep_create_nccl_comm", || unsafe {
            f(root_unique_id.as_ptr(), rank, world_size, device, &mut comm)
        })?;
        Ok(comm)
    }

    pub unsafe fn comm_destroy(comm: QwenEpComm) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(QwenEpComm) -> i32 = unsafe { lib.symbol("qwen_ep_comm_destroy")? };
        check_status(lib, ERR_SYM, "qwen_ep_comm_destroy", unsafe { f(comm) })
    }

    pub unsafe fn all_reduce(
        comm: QwenEpComm,
        send: *const c_void,
        receive: *mut c_void,
        count: i64,
        datatype: i32,
        reduce_op: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            QwenEpComm,
            *const c_void,
            *mut c_void,
            i64,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ep_all_reduce")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ep_all_reduce", || unsafe {
            f(comm, send, receive, count, datatype, reduce_op, stream)
        })
    }

    pub unsafe fn all_gather(
        comm: QwenEpComm,
        send: *const c_void,
        receive: *mut c_void,
        count_per_rank: i64,
        datatype: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            QwenEpComm,
            *const c_void,
            *mut c_void,
            i64,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ep_all_gather")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ep_all_gather", || unsafe {
            f(comm, send, receive, count_per_rank, datatype, stream)
        })
    }

    pub unsafe fn reduce_scatter(
        comm: QwenEpComm,
        send: *const c_void,
        receive: *mut c_void,
        count_per_rank: i64,
        datatype: i32,
        reduce_op: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            QwenEpComm,
            *const c_void,
            *mut c_void,
            i64,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ep_reduce_scatter")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ep_reduce_scatter", || unsafe {
            f(
                comm,
                send,
                receive,
                count_per_rank,
                datatype,
                reduce_op,
                stream,
            )
        })
    }

    pub unsafe fn group_start(comm: QwenEpComm) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(QwenEpComm) -> i32 = unsafe { lib.symbol("qwen_ep_group_start")? };
        check_status(lib, ERR_SYM, "qwen_ep_group_start", unsafe { f(comm) })
    }

    pub unsafe fn group_end(comm: QwenEpComm) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(QwenEpComm) -> i32 = unsafe { lib.symbol("qwen_ep_group_end")? };
        check_status(lib, ERR_SYM, "qwen_ep_group_end", unsafe { f(comm) })
    }

    pub unsafe fn send(
        comm: QwenEpComm,
        send: *const c_void,
        count: i64,
        datatype: i32,
        peer_rank: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            QwenEpComm,
            *const c_void,
            i64,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ep_send")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ep_send", || unsafe {
            f(comm, send, count, datatype, peer_rank, stream)
        })
    }

    pub unsafe fn recv(
        comm: QwenEpComm,
        receive: *mut c_void,
        count: i64,
        datatype: i32,
        peer_rank: i32,
        stream: CudaStreamT,
    ) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(
            QwenEpComm,
            *mut c_void,
            i64,
            i32,
            i32,
            CudaStreamT,
        ) -> i32 = unsafe { lib.symbol("qwen_ep_recv")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ep_recv", || unsafe {
            f(comm, receive, count, datatype, peer_rank, stream)
        })
    }

    pub unsafe fn event_create(event: *mut CudaEventT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*mut CudaEventT) -> i32 = unsafe {
            lib.symbol("qwen_ep_event_create")?
        };
        check_status(lib, ERR_SYM, "qwen_ep_event_create", unsafe { f(event) })
    }

    pub unsafe fn event_record(event: CudaEventT, stream: CudaStreamT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(CudaEventT, CudaStreamT) -> i32 = unsafe {
            lib.symbol("qwen_ep_event_record")?
        };
        check_status(lib, ERR_SYM, "qwen_ep_event_record", unsafe { f(event, stream) })
    }

    pub unsafe fn stream_wait_event(stream: CudaStreamT, event: CudaEventT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(CudaStreamT, CudaEventT) -> i32 = unsafe {
            lib.symbol("qwen_ep_stream_wait_event")?
        };
        check_status(lib, ERR_SYM, "qwen_ep_stream_wait_event", unsafe { f(stream, event) })
    }

    pub unsafe fn event_synchronize(event: CudaEventT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(CudaEventT) -> i32 = unsafe {
            lib.symbol("qwen_ep_event_synchronize")?
        };
        check_status(lib, ERR_SYM, "qwen_ep_event_synchronize", unsafe { f(event) })
    }

    pub unsafe fn event_destroy(event: CudaEventT) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(CudaEventT) -> i32 = unsafe { lib.symbol("qwen_ep_event_destroy")? };
        check_status(lib, ERR_SYM, "qwen_ep_event_destroy", unsafe { f(event) })
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct QwenEpDispatchLayoutArgs {
        pub topk_idx: *const c_void,
        pub topk_idx_bits: i32,
        pub num_tokens: i32,
        pub num_topk: i32,
        pub num_experts: i32,
        pub num_ranks: i32,
        pub num_nvl_ranks: i32,
        pub num_tokens_per_rank_out: *mut i32,
        pub num_tokens_per_rdma_rank_out: *mut i32,
        pub num_tokens_per_expert_out: *mut i32,
        pub is_token_in_rank_out: *mut u8,
        pub async_finish: i32,
        pub stream: CudaStreamT,
        pub out_event: CudaEventT,
    }

    pub unsafe fn dispatch_layout(args: *const QwenEpDispatchLayoutArgs) -> Result<(), String> {
        let lib = shim_library()?;
        let f: unsafe extern "C" fn(*const QwenEpDispatchLayoutArgs) -> i32 =
            unsafe { lib.symbol("qwen_ep_dispatch_layout")? };
        launch_with_oom_retry(lib, ERR_SYM, "qwen_ep_dispatch_layout", || unsafe { f(args) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::cuda::ffi::cuda_available;

    #[test]
    fn qwen_shim_manifest_has_all_five_libraries() {
        assert_eq!(QWEN_SHIM_LIBRARIES.len(), 5);
        for (key, so) in QWEN_SHIM_LIBRARIES {
            assert!(key.starts_with("dragha_engine_"));
            assert!(so.starts_with("libdragha_engine_") && so.ends_with(".so"));
        }
    }

    #[test]
    fn qwen_shims_fail_closed_on_cpu_only_hosts() {
        if cuda_available() {
            return;
        }
        assert!(available_qwen_shims().is_empty());
        for err in [
            gdn::shim_library().unwrap_err(),
            gemm_moe::shim_library().unwrap_err(),
            attn_qsa::shim_library().unwrap_err(),
            ops::shim_library().unwrap_err(),
            ep::shim_library().unwrap_err(),
        ] {
            assert!(err.contains("Cuda backend requires"), "{err}");
        }
    }

    #[test]
    fn ep_dispatch_layout_args_matches_c_abi_layout() {
        assert_eq!(
            std::mem::size_of::<ep::QwenEpDispatchLayoutArgs>(),
            88
        );
        assert_eq!(
            std::mem::align_of::<ep::QwenEpDispatchLayoutArgs>(),
            8
        );
        assert_eq!(
            std::mem::offset_of!(ep::QwenEpDispatchLayoutArgs, topk_idx_bits),
            8
        );
        assert_eq!(
            std::mem::offset_of!(ep::QwenEpDispatchLayoutArgs, num_tokens_per_rank_out),
            32
        );
        assert_eq!(
            std::mem::offset_of!(ep::QwenEpDispatchLayoutArgs, async_finish),
            64
        );
        assert_eq!(
            std::mem::offset_of!(ep::QwenEpDispatchLayoutArgs, stream),
            72
        );
        assert_eq!(
            std::mem::offset_of!(ep::QwenEpDispatchLayoutArgs, out_event),
            80
        );
    }
}
