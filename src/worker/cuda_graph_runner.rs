//! CUDA Graph capture & replay runner for Qwen4 decode.
//!
//! Replaces the previous CPU-only stub with real CUDA Graph lifecycle
//! management backed by [`crate::device::cuda::graph::CudaGraph`]
//! (`CUDA_STREAM_CAPTURE_MODE_RELAXED`, `cudaGraphInstantiate`,
//! `cudaGraphLaunch`), pre-allocated static input buffers, a single contiguous
//! zero-allocation [`DecodeWorkspaceArena`], and dual-mode capture buckets
//! (`B in {1, 2, 4, 8, 16, 24, 32, 48, 64}`) for both dense (`L <= 2048`) and
//! sparse (`L > 2048`) QSA modes, gated by `DRAGHAENGINE_CUDA_GRAPH`.

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

use crate::engine::sequence::SequenceMetadata;
use crate::environ::Envs;
use crate::model_executor::model_metadata_utils::InputMetadata;
use crate::model_executor::model_output::CausalLMForwardOutput;

/// Canonical Qwen4 CUDA Graph decode batch-size buckets.
pub const QWEN4_CAPTURE_BUCKETS: &[usize] = &[1, 2, 4, 8, 16, 24, 32, 48, 64];

/// Maximum context length served by the dense QSA bypass (`L <= 2048`).
pub const QSA_DENSE_BYPASS_MAX_LEN: usize = 2048;

/// Alignment of every slice carved out of [`DecodeWorkspaceArena`].
pub const ARENA_ALIGN_BYTES: usize = 256;

/// QSA attention execution mode for a captured CUDA Graph bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QsaGraphMode {
    /// Short-context dense causal QSA (`max_context_len <= 2048`).
    Dense,
    /// Long-context top-k sparse QSA (`max_context_len > 2048`).
    Sparse,
}

impl QsaGraphMode {
    /// Select dense (`L <= 2048`) vs sparse (`L > 2048`) graph variant.
    pub fn from_max_context_len(max_context_len: usize) -> Self {
        if max_context_len <= QSA_DENSE_BYPASS_MAX_LEN {
            Self::Dense
        } else {
            Self::Sparse
        }
    }
}

/// Captured graph state marker exposed on [`CudaGraphData`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaGraph {
    pub captured: bool,
}

/// Capture stream state marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaStream {
    pub created: bool,
}

/// Registered graph handle metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphHandle {
    pub registered: bool,
}

/// Static graph input & output buffer sizing configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticGraphBufferConfig {
    pub max_batch_size: usize,
    pub max_num_blocks_per_seq: usize,
    pub ple_bytes_per_token: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
}

impl Default for StaticGraphBufferConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 64,
            max_num_blocks_per_seq: 128,
            ple_bytes_per_token: 2048,
            hidden_size: 2048,
            vocab_size: 248_320,
        }
    }
}

impl StaticGraphBufferConfig {
    pub fn token_ids_bytes(&self) -> usize {
        self.max_batch_size * std::mem::size_of::<i32>()
    }

    pub fn positions_bytes(&self) -> usize {
        self.max_batch_size * std::mem::size_of::<i32>()
    }

    pub fn slot_mapping_bytes(&self) -> usize {
        self.max_batch_size * std::mem::size_of::<i32>()
    }

    pub fn block_tables_bytes(&self) -> usize {
        self.max_batch_size
            * self.max_num_blocks_per_seq.max(1)
            * std::mem::size_of::<i32>()
    }

    pub fn context_lens_bytes(&self) -> usize {
        self.max_batch_size * std::mem::size_of::<i32>()
    }

    pub fn state_indices_bytes(&self) -> usize {
        self.max_batch_size * std::mem::size_of::<i32>()
    }

    pub fn ple_staged_fp8_bytes(&self) -> usize {
        self.max_batch_size * self.ple_bytes_per_token.max(1)
    }

    pub fn output_hidden_bytes(&self) -> usize {
        self.max_batch_size * self.hidden_size.max(1) * std::mem::size_of::<u16>()
    }

    pub fn output_token_ids_bytes(&self) -> usize {
        self.max_batch_size * std::mem::size_of::<i32>()
    }

    pub fn total_bytes(&self) -> usize {
        self.token_ids_bytes()
            + self.positions_bytes()
            + self.slot_mapping_bytes()
            + self.block_tables_bytes()
            + self.context_lens_bytes()
            + self.state_indices_bytes()
            + self.ple_staged_fp8_bytes()
            + self.output_hidden_bytes()
            + self.output_token_ids_bytes()
    }
}

/// Raw device pointers for all static graph input/output buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaticGraphDevicePtrs {
    pub token_ids: u64,
    pub positions: u64,
    pub slot_mapping: u64,
    pub block_tables: u64,
    pub context_lens: u64,
    pub state_indices: u64,
    pub ple_staged_fp8: u64,
    pub output_hidden: u64,
    pub output_token_ids: u64,
}

/// Host step inputs staged into [`StaticGraphBuffers`] prior to `cudaGraphLaunch`.
#[derive(Clone, Copy, Debug)]
pub struct GraphStepInputs<'a> {
    pub token_ids: &'a [i32],
    pub positions: &'a [i32],
    pub slot_mapping: &'a [i32],
    pub block_tables: &'a [i32],
    pub context_lens: &'a [i32],
    pub state_indices: &'a [i32],
    pub ple_staged_fp8: &'a [u8],
}

/// Pre-allocated static graph input and output buffers (zero dynamic allocation
/// during capture or replay).
#[derive(Debug)]
pub struct StaticGraphBuffers {
    pub config: StaticGraphBufferConfig,
    #[cfg(feature = "cuda")]
    token_ids: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    positions: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    slot_mapping: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    block_tables: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    context_lens: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    state_indices: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    ple_staged_fp8: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    output_hidden: crate::device::cuda::CudaBuffer,
    #[cfg(feature = "cuda")]
    output_token_ids: crate::device::cuda::CudaBuffer,
    allocated_on_device: bool,
}

impl StaticGraphBuffers {
    /// Construct a layout-only descriptor (CPU-safe, performs no GPU allocation).
    pub fn layout_only(config: StaticGraphBufferConfig) -> Self {
        Self {
            config,
            #[cfg(feature = "cuda")]
            token_ids: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.token_ids_bytes(),
            ),
            #[cfg(feature = "cuda")]
            positions: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.positions_bytes(),
            ),
            #[cfg(feature = "cuda")]
            slot_mapping: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.slot_mapping_bytes(),
            ),
            #[cfg(feature = "cuda")]
            block_tables: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.block_tables_bytes(),
            ),
            #[cfg(feature = "cuda")]
            context_lens: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.context_lens_bytes(),
            ),
            #[cfg(feature = "cuda")]
            state_indices: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.state_indices_bytes(),
            ),
            #[cfg(feature = "cuda")]
            ple_staged_fp8: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.ple_staged_fp8_bytes(),
            ),
            #[cfg(feature = "cuda")]
            output_hidden: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.output_hidden_bytes(),
            ),
            #[cfg(feature = "cuda")]
            output_token_ids: crate::device::cuda::CudaBuffer::unallocated_placeholder(
                config.output_token_ids_bytes(),
            ),
            allocated_on_device: false,
        }
    }

    pub fn is_allocated_on_device(&self) -> bool {
        self.allocated_on_device
    }

    /// Allocate all static graph input/output buffers on the active CUDA device.
    #[cfg(feature = "cuda")]
    pub fn allocate_on_device(config: StaticGraphBufferConfig) -> Result<Self, String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_SUCCESS};
        use crate::device::cuda::CudaBuffer;

        let alloc_zero = |bytes: usize| -> Result<CudaBuffer, String> {
            let buf = CudaBuffer::alloc_bytes(bytes.max(4))?;
            let rt = CudaRuntimeApi::load()?;
            let rc = unsafe {
                (rt.cuda_memset_async)(buf.ptr as *mut _, 0, buf.byte_len, std::ptr::null_mut())
            };
            if rc != CUDA_SUCCESS {
                rt.check(rc, "cudaMemsetAsync(StaticGraphBuffers)")?;
            }
            Ok(buf)
        };

        let bufs = Self {
            config,
            token_ids: alloc_zero(config.token_ids_bytes())?,
            positions: alloc_zero(config.positions_bytes())?,
            slot_mapping: alloc_zero(config.slot_mapping_bytes())?,
            block_tables: alloc_zero(config.block_tables_bytes())?,
            context_lens: alloc_zero(config.context_lens_bytes())?,
            state_indices: alloc_zero(config.state_indices_bytes())?,
            ple_staged_fp8: alloc_zero(config.ple_staged_fp8_bytes())?,
            output_hidden: alloc_zero(config.output_hidden_bytes())?,
            output_token_ids: alloc_zero(config.output_token_ids_bytes())?,
            allocated_on_device: true,
        };
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(std::ptr::null_mut()) };
        rt.check(rc, "cudaStreamSynchronize(StaticGraphBuffers)")?;
        Ok(bufs)
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptrs(&self) -> Option<StaticGraphDevicePtrs> {
        if !self.allocated_on_device {
            return None;
        }
        Some(StaticGraphDevicePtrs {
            token_ids: self.token_ids.ptr,
            positions: self.positions.ptr,
            slot_mapping: self.slot_mapping.ptr,
            block_tables: self.block_tables.ptr,
            context_lens: self.context_lens.ptr,
            state_indices: self.state_indices.ptr,
            ple_staged_fp8: self.ple_staged_fp8.ptr,
            output_hidden: self.output_hidden.ptr,
            output_token_ids: self.output_token_ids.ptr,
        })
    }

    /// Stage host decode inputs into static GPU buffers asynchronously on `stream`.
    #[cfg(feature = "cuda")]
    pub fn stage_inputs_async(
        &self,
        inputs: &GraphStepInputs<'_>,
        stream: crate::device::cuda::ffi::CudaStreamT,
    ) -> Result<(), String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};

        if !self.allocated_on_device {
            return Err("StaticGraphBuffers are not allocated on device".into());
        }
        let copy_slice = |dst: &crate::device::cuda::CudaBuffer,
                          src_ptr: *const std::os::raw::c_void,
                          bytes: usize,
                          label: &str|
         -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            if bytes > dst.byte_len {
                return Err(format!(
                    "{label} input ({bytes} B) exceeds static buffer capacity ({} B)",
                    dst.byte_len
                ));
            }
            let rt = CudaRuntimeApi::load()?;
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    dst.ptr as *mut std::os::raw::c_void,
                    src_ptr,
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            };
            rt.check(rc, label)
        };

        copy_slice(
            &self.token_ids,
            inputs.token_ids.as_ptr().cast(),
            std::mem::size_of_val(inputs.token_ids),
            "cudaMemcpyAsync(token_ids)",
        )?;
        copy_slice(
            &self.positions,
            inputs.positions.as_ptr().cast(),
            std::mem::size_of_val(inputs.positions),
            "cudaMemcpyAsync(positions)",
        )?;
        copy_slice(
            &self.slot_mapping,
            inputs.slot_mapping.as_ptr().cast(),
            std::mem::size_of_val(inputs.slot_mapping),
            "cudaMemcpyAsync(slot_mapping)",
        )?;
        copy_slice(
            &self.block_tables,
            inputs.block_tables.as_ptr().cast(),
            std::mem::size_of_val(inputs.block_tables),
            "cudaMemcpyAsync(block_tables)",
        )?;
        copy_slice(
            &self.context_lens,
            inputs.context_lens.as_ptr().cast(),
            std::mem::size_of_val(inputs.context_lens),
            "cudaMemcpyAsync(context_lens)",
        )?;
        copy_slice(
            &self.state_indices,
            inputs.state_indices.as_ptr().cast(),
            std::mem::size_of_val(inputs.state_indices),
            "cudaMemcpyAsync(state_indices)",
        )?;
        copy_slice(
            &self.ple_staged_fp8,
            inputs.ple_staged_fp8.as_ptr().cast(),
            inputs.ple_staged_fp8.len(),
            "cudaMemcpyAsync(ple_staged_fp8)",
        )?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn read_output_token_ids(&self, batch_size: usize) -> Result<Vec<i32>, String> {
        if !self.allocated_on_device {
            return Err("StaticGraphBuffers are not allocated on device".into());
        }
        let bytes = self.output_token_ids.to_host_bytes()?;
        let count = batch_size.min(bytes.len() / std::mem::size_of::<i32>());
        let mut out = Vec::with_capacity(count);
        for chunk in bytes[..count * 4].chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

/// Named sub-allocation inside [`DecodeWorkspaceArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSlice {
    pub name: &'static str,
    pub offset: usize,
    pub bytes: usize,
}

/// Static Zero-Alloc Decode Workspace Arena.
///
/// All decode scratch regions are planned up front with 256-byte alignment and
/// backed by a single persistent `CudaBuffer` so zero `cudaMalloc`/`cudaFree`
/// occurs during graph capture or replay.
#[derive(Debug, Default)]
pub struct DecodeWorkspaceArena {
    cursor: usize,
    capacity: usize,
    slices: Vec<ArenaSlice>,
    #[cfg(feature = "cuda")]
    device_buffer: Option<crate::device::cuda::CudaBuffer>,
}

impl DecodeWorkspaceArena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Carve a 256-byte-aligned named scratch slice during arena planning.
    pub fn carve(&mut self, name: &'static str, bytes: usize) -> Result<ArenaSlice, String> {
        #[cfg(feature = "cuda")]
        if self.device_buffer.is_some() {
            return Err("cannot carve new DecodeWorkspaceArena slices after allocation".into());
        }
        let aligned_offset = self.cursor.div_ceil(ARENA_ALIGN_BYTES) * ARENA_ALIGN_BYTES;
        let end = aligned_offset
            .checked_add(bytes)
            .ok_or_else(|| format!("DecodeWorkspaceArena overflow carving {name}"))?;
        self.cursor = end;
        self.capacity = self.capacity.max(end);
        let slice = ArenaSlice {
            name,
            offset: aligned_offset,
            bytes,
        };
        self.slices.push(slice);
        Ok(slice)
    }

    /// Build a zero-alloc Qwen4 decode workspace plan for `max_batch_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_qwen4_decode(
        max_batch_size: usize,
        hidden_size: usize,
        hc_count: usize,
        q_heads: usize,
        head_dim: usize,
        num_experts_per_tok: usize,
        moe_inter_size: usize,
        vocab_size: usize,
        max_context_len: usize,
    ) -> Result<Self, String> {
        let mut arena = Self::new();
        let b = max_batch_size.max(1);
        let h = hidden_size.max(1);
        let hc = hc_count.max(1);
        // HC multi-stream state & residual buffers (BF16).
        arena.carve("hc_hidden", b * hc * h * 2)?;
        arena.carve("hc_normed", b * hc * h * 2)?;
        arena.carve("layer_tmp", b * h * 4)?;
        // QSA prep + Split-KV + Indexer top-k scratch.
        arena.carve("q_proj", b * q_heads.max(1) * head_dim.max(1) * 2)?;
        arena.carve("gate_proj", b * q_heads.max(1) * head_dim.max(1) * 2)?;
        let num_kv_splits = max_context_len.div_ceil(256).clamp(1, 64);
        arena.carve(
            "qsa_split_kv_scratch",
            b * q_heads.max(1) * num_kv_splits * (head_dim.max(1) + 2) * 4,
        )?;
        let max_groups = max_context_len.div_ceil(4).max(1);
        arena.carve("qsa_indexer_scores", b * max_groups * 4)?;
        arena.carve("qsa_selected_groups", b * 512 * 4)?;
        arena.carve("qsa_token_indices", b * 2048 * 4)?;
        // MoE Regime A scratch (router logits, topk, intermediate).
        arena.carve("moe_router_logits", b * 256 * 4)?;
        arena.carve("moe_topk_ids", b * num_experts_per_tok.max(1) * 4)?;
        arena.carve("moe_topk_weights", b * num_experts_per_tok.max(1) * 4)?;
        arena.carve(
            "moe_act_scratch",
            b * num_experts_per_tok.max(1) * moe_inter_size.max(1) * 4,
        )?;
        // Decode logits scratch (FP32).
        arena.carve("logits_fp32", b * vocab_size.max(1) * 4)?;
        Ok(arena)
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    pub fn slices(&self) -> &[ArenaSlice] {
        &self.slices
    }

    pub fn find_slice(&self, name: &str) -> Option<ArenaSlice> {
        self.slices.iter().copied().find(|s| s.name == name)
    }

    pub fn is_allocated(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.device_buffer.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    #[cfg(feature = "cuda")]
    pub fn allocate(&mut self) -> Result<(), String> {
        use crate::device::cuda::ffi::CudaRuntimeApi;

        if self.device_buffer.is_some() {
            return Ok(());
        }
        let buf = crate::device::cuda::CudaBuffer::alloc_bytes(self.capacity.max(256))?;
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe {
            (rt.cuda_memset_async)(buf.ptr as *mut _, 0, buf.byte_len, std::ptr::null_mut())
        };
        rt.check(rc, "cudaMemsetAsync(DecodeWorkspaceArena)")?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(std::ptr::null_mut()) };
        rt.check(rc, "cudaStreamSynchronize(DecodeWorkspaceArena)")?;
        self.device_buffer = Some(buf);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn base_ptr(&self) -> Option<u64> {
        self.device_buffer.as_ref().map(|b| b.ptr)
    }

    #[cfg(feature = "cuda")]
    pub fn slice_ptr(&self, slice: ArenaSlice) -> Result<u64, String> {
        let buf = self
            .device_buffer
            .as_ref()
            .ok_or("DecodeWorkspaceArena is not allocated on device")?;
        let end = slice
            .offset
            .checked_add(slice.bytes)
            .ok_or("DecodeWorkspaceArena slice offset overflow")?;
        if end > buf.byte_len {
            return Err(format!(
                "DecodeWorkspaceArena slice {} ({end} B) exceeds capacity ({} B)",
                slice.name, buf.byte_len
            ));
        }
        Ok(buf.ptr + slice.offset as u64)
    }
}

/// `CudaGraphData`: one captured bucket with its dense/sparse graph metadata
/// and preparation/execution buffers.
#[derive(Clone, Debug, Default)]
pub struct CudaGraphData {
    pub graph: Option<CudaGraph>,
    pub graph_handle: Option<GraphHandle>,
    pub dense_captured: bool,
    pub sparse_captured: bool,
    pub output: Option<CausalLMForwardOutput>,
    /// Host (or ZOS-shared) input metadata written by `prepare_input_fn`.
    pub input_metadata_source: Option<InputMetadata>,
    /// Device copy staged for capture.
    pub input_metadata_device: Option<InputMetadata>,
}

/// `build_graph_batch_sizes`: powers of two below `interval`, then every
/// `interval` up to `max_size`, then `max_size` itself.
pub fn build_graph_batch_sizes(max_size: usize, interval: usize) -> Vec<usize> {
    if max_size == 0 {
        return Vec::new();
    }
    let interval = interval.min(max_size).max(1);
    let mut batch_sizes = Vec::new();
    let mut size = 1usize;
    while size < interval {
        batch_sizes.push(size);
        size *= 2;
    }
    batch_sizes.extend((interval..max_size).step_by(interval));
    batch_sizes.push(max_size);
    batch_sizes
}

/// Build canonical Qwen4 capture buckets `B in {1, 2, 4, 8, 16, 24, 32, 48, 64}`
/// capped by `max_size`.
pub fn build_qwen4_graph_batch_sizes(max_size: usize) -> Vec<usize> {
    if max_size == 0 {
        return Vec::new();
    }
    let mut buckets: Vec<usize> = QWEN4_CAPTURE_BUCKETS
        .iter()
        .copied()
        .filter(|&b| b <= max_size)
        .collect();
    if !buckets.contains(&max_size) {
        buckets.push(max_size);
    }
    buckets
}

#[cfg(feature = "cuda")]
struct CudaDeviceGraphState {
    backend: crate::device::cuda::graph::CudaGraph,
    static_buffers: StaticGraphBuffers,
    #[allow(dead_code)] // Owns the persistent device buffer backing graph capture/replay.
    workspace_arena: DecodeWorkspaceArena,
    dense_handles: HashMap<usize, crate::device::GraphHandle>,
    sparse_handles: HashMap<usize, crate::device::GraphHandle>,
}

/// `CudaGraphRunner`.
#[derive(Clone, Default)]
pub struct CudaGraphRunner {
    pub max_batch_size: usize,
    pub input_on_device: bool,
    pub batch_sizes: Vec<usize>,
    /// `(batch_size, data)` sorted ascending by batch size.
    pub graphs: Option<Vec<(usize, CudaGraphData)>>,
    pub graph_memory_pool: Option<(u64, u64)>,
    pub graph_stream: Option<CudaStream>,
    pub padding_seq_metadata_list: Option<Vec<SequenceMetadata>>,
    pub static_buffer_config: Option<StaticGraphBufferConfig>,
    pub planned_arena_bytes: usize,
    #[cfg(feature = "cuda")]
    device_state: Option<Arc<Mutex<CudaDeviceGraphState>>>,
}

impl CudaGraphRunner {
    /// Whether CUDA Graph capture/replay is enabled (`DRAGHAENGINE_CUDA_GRAPH=1`
    /// and not `DRAGHAENGINE_ENFORCE_EAGER=1`).
    pub fn is_enabled() -> bool {
        Envs::dragha_engine_cuda_graph() && !Envs::dragha_engine_enforce_eager()
    }

    /// `CudaGraphRunner.__init__`.
    pub fn new(max_batch_size: usize, input_on_device: bool) -> Self {
        let interval = Envs::dragha_engine_cudagraph_batch_size_interval().max(1) as usize;
        let batch_sizes = if interval == 8 {
            build_qwen4_graph_batch_sizes(max_batch_size)
        } else {
            build_graph_batch_sizes(max_batch_size, interval)
        };
        Self {
            max_batch_size,
            input_on_device,
            batch_sizes,
            graphs: None,
            graph_memory_pool: None,
            graph_stream: None,
            padding_seq_metadata_list: None,
            static_buffer_config: None,
            planned_arena_bytes: 0,
            #[cfg(feature = "cuda")]
            device_state: None,
        }
    }

    /// Construct a runner explicitly using the canonical Qwen4 bucket schedule
    /// `{1, 2, 4, 8, 16, 24, 32, 48, 64}` capped at `max_batch_size`.
    pub fn new_qwen4(max_batch_size: usize, input_on_device: bool) -> Self {
        Self {
            max_batch_size,
            input_on_device,
            batch_sizes: build_qwen4_graph_batch_sizes(max_batch_size),
            graphs: None,
            graph_memory_pool: None,
            graph_stream: None,
            padding_seq_metadata_list: None,
            static_buffer_config: None,
            planned_arena_bytes: 0,
            #[cfg(feature = "cuda")]
            device_state: None,
        }
    }

    /// `capture` (CPU / metadata-only capture path used by CPU runner tests).
    pub fn capture(
        &mut self,
        mut allocate_output: impl FnMut(usize) -> CausalLMForwardOutput,
        mut prepare_input: impl FnMut(&[SequenceMetadata]) -> InputMetadata,
        padding_seq_metadata: SequenceMetadata,
    ) {
        self.destroy();
        if !Self::is_enabled() {
            return;
        }
        self.padding_seq_metadata_list = Some(vec![padding_seq_metadata; self.max_batch_size]);
        let padding = self.padding_seq_metadata_list.clone().unwrap();
        let output_full = allocate_output(self.max_batch_size);

        self.graphs = Some(Vec::with_capacity(self.batch_sizes.len()));
        self.graph_stream = Some(CudaStream { created: false });

        for batch_size in self.batch_sizes.iter().rev().copied() {
            let source = prepare_input(&padding[..batch_size]);
            let device = source.cut(batch_size);

            let output = CausalLMForwardOutput {
                hidden_states: output_full.hidden_states[..batch_size * output_full.hidden_size]
                    .to_vec(),
                num_tokens: batch_size,
                hidden_size: output_full.hidden_size,
            };
            let graph = CudaGraph { captured: false };
            self.graphs.as_mut().unwrap().push((
                batch_size,
                CudaGraphData {
                    graph: Some(graph),
                    graph_handle: None,
                    dense_captured: false,
                    sparse_captured: false,
                    output: Some(output),
                    input_metadata_source: Some(source),
                    input_metadata_device: Some(device),
                },
            ));
        }
        self.graphs
            .as_mut()
            .unwrap()
            .sort_by_key(|(batch_size, _)| *batch_size);
    }

    /// Capture real CUDA Graphs for every bucket in `self.batch_sizes` across
    /// both [`QsaGraphMode::Dense`] (`L <= 2048`) and [`QsaGraphMode::Sparse`]
    /// (`L > 2048`), using `CUDA_STREAM_CAPTURE_MODE_RELAXED`,
    /// `cudaGraphInstantiate`, static input buffers, and a zero-alloc workspace arena.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_cuda_graphs<F>(
        &mut self,
        buffer_cfg: StaticGraphBufferConfig,
        mut arena: DecodeWorkspaceArena,
        padding_seq_metadata: SequenceMetadata,
        mut prepare_input: impl FnMut(&[SequenceMetadata]) -> InputMetadata,
        mut launch_step: F,
    ) -> Result<(), String>
    where
        F: FnMut(
            usize,
            QsaGraphMode,
            &StaticGraphDevicePtrs,
            &DecodeWorkspaceArena,
            crate::device::cuda::ffi::CudaStreamT,
        ) -> Result<(), String>,
    {
        use crate::device::cuda::ffi::CudaRuntimeApi;
        use crate::device::GraphBackend;

        self.destroy();
        if !Self::is_enabled() {
            return Ok(());
        }
        if !crate::device::cuda::graph::CudaGraph::is_hardware_available() {
            return Err("CUDA Graph capture requires an available CUDA device".into());
        }

        let static_buffers = StaticGraphBuffers::allocate_on_device(buffer_cfg)?;
        let ptrs = static_buffers
            .device_ptrs()
            .ok_or("StaticGraphBuffers failed to allocate device pointers")?;
        arena.allocate()?;
        let arena_bytes = arena.capacity_bytes();

        let mut backend = crate::device::cuda::graph::CudaGraph::new();
        let stream = backend.ensure_stream()?;
        let rt = CudaRuntimeApi::load()?;

        self.padding_seq_metadata_list = Some(vec![padding_seq_metadata; self.max_batch_size]);
        let padding = self.padding_seq_metadata_list.clone().unwrap();
        self.graphs = Some(Vec::with_capacity(self.batch_sizes.len()));
        self.graph_stream = Some(CudaStream { created: true });
        self.static_buffer_config = Some(buffer_cfg);
        self.planned_arena_bytes = arena_bytes;

        let mut dense_handles = HashMap::new();
        let mut sparse_handles = HashMap::new();

        for batch_size in self.batch_sizes.iter().rev().copied() {
            let source = prepare_input(&padding[..batch_size]);
            let device = source.cut(batch_size);

            {
                use crate::device::cuda::ffi::CUDA_MEMCPY_HOST_TO_DEVICE;
                let cu_seqlens: Vec<i32> = (0..=batch_size as i32).collect();
                let cu_slice = arena
                    .find_slice("cu_seqlens")
                    .ok_or("missing DecodeWorkspaceArena slice 'cu_seqlens'")?;
                let cu_ptr = arena.slice_ptr(cu_slice)?;
                let rc = unsafe {
                    (rt.cuda_memcpy_async)(
                        cu_ptr as *mut std::ffi::c_void,
                        cu_seqlens.as_ptr().cast(),
                        std::mem::size_of_val(cu_seqlens.as_slice()),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                };
                rt.check(rc, "cudaMemcpyAsync(capture cu_seqlens)")?;
                let ctx_lens = vec![1i32; batch_size];
                let rc = unsafe {
                    (rt.cuda_memcpy_async)(
                        ptrs.context_lens as *mut std::ffi::c_void,
                        ctx_lens.as_ptr().cast(),
                        std::mem::size_of_val(ctx_lens.as_slice()),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                };
                rt.check(rc, "cudaMemcpyAsync(capture context_lens)")?;
                let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
                rt.check(rc, "cudaStreamSynchronize(capture dummy staging)")?;
            }

            for mode in [QsaGraphMode::Dense, QsaGraphMode::Sparse] {
                // Warmup launch outside capture so lazy library/SMEM state initializes.
                launch_step(batch_size, mode, &ptrs, &arena, stream)?;
                let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
                rt.check(rc, "cudaStreamSynchronize(graph warmup)")?;

                backend.begin_capture();
                if let Err(err) = launch_step(batch_size, mode, &ptrs, &arena, stream) {
                    let _ = backend.end_capture("aborted");
                    return Err(err);
                }
                let handle = backend.end_capture(&format!("qwen4_{mode:?}_b{batch_size}"))?;
                match mode {
                    QsaGraphMode::Dense => {
                        dense_handles.insert(batch_size, handle);
                    }
                    QsaGraphMode::Sparse => {
                        sparse_handles.insert(batch_size, handle);
                    }
                }
            }

            let output = CausalLMForwardOutput::new(
                vec![0.0; batch_size * buffer_cfg.hidden_size.max(1)],
                buffer_cfg.hidden_size.max(1),
            );
            self.graphs.as_mut().unwrap().push((
                batch_size,
                CudaGraphData {
                    graph: Some(CudaGraph { captured: true }),
                    graph_handle: Some(GraphHandle { registered: true }),
                    dense_captured: true,
                    sparse_captured: true,
                    output: Some(output),
                    input_metadata_source: Some(source),
                    input_metadata_device: Some(device),
                },
            ));
        }

        self.graphs
            .as_mut()
            .unwrap()
            .sort_by_key(|(batch_size, _)| *batch_size);

        self.device_state = Some(Arc::new(Mutex::new(CudaDeviceGraphState {
            backend,
            static_buffers,
            workspace_arena: arena,
            dense_handles,
            sparse_handles,
        })));
        Ok(())
    }

    /// `select(total_q)` -> `(graph_size, bucket_index)`.
    pub fn select(&self, req_cnt: usize) -> Result<(usize, usize), String> {
        if !Self::is_enabled() {
            return Err(
                "CUDA graph capture/replay is disabled (DRAGHAENGINE_CUDA_GRAPH=0 or DRAGHAENGINE_ENFORCE_EAGER=1)"
                    .to_string(),
            );
        }
        let Some(graphs) = &self.graphs else {
            return Err("CUDA graphs have not been captured".to_string());
        };
        if graphs.is_empty() {
            return Err("CUDA graphs have not been captured".to_string());
        }
        let index = self.batch_sizes.partition_point(|&b| b < req_cnt);
        if index == self.batch_sizes.len() {
            return Err(format!(
                "No CUDA graph for {req_cnt} sequences; maximum captured batch size is {}",
                self.batch_sizes.last().copied().unwrap_or(0)
            ));
        }
        let size = self.batch_sizes[index];
        if !Envs::dragha_engine_sm100_cuda_graph_padding() && size != req_cnt {
            return Err(format!(
                "CUDA graph padding disabled: no exact graph for {req_cnt} sequences (nearest {size})"
            ));
        }
        Ok((size, index))
    }

    /// Select bucket `(graph_size, bucket_index, mode)` choosing [`QsaGraphMode::Dense`]
    /// for `max_context_len <= 2048` and [`QsaGraphMode::Sparse`] for `max_context_len > 2048`.
    pub fn select_with_mode(
        &self,
        req_cnt: usize,
        max_context_len: usize,
    ) -> Result<(usize, usize, QsaGraphMode), String> {
        let (size, index) = self.select(req_cnt)?;
        Ok((size, index, QsaGraphMode::from_max_context_len(max_context_len)))
    }

    /// `graphs[batch_size]` lookup (graph bucket data).
    pub fn data(&self, index: usize) -> &CudaGraphData {
        &self.graphs.as_ref().expect("captured")[index].1
    }

    /// Mutable bucket data (metadata source buffers are written in place).
    pub fn data_mut(&mut self, index: usize) -> &mut CudaGraphData {
        &mut self.graphs.as_mut().expect("captured")[index].1
    }

    /// CPU replay fallback returning the staged output buffer when no device
    /// graph state is attached.
    pub fn replay(&self, index: usize) -> Option<CausalLMForwardOutput> {
        if !Self::is_enabled() {
            return None;
        }
        self.graphs
            .as_ref()
            .and_then(|g| g.get(index))
            .and_then(|(_, data)| data.output.clone())
    }

    /// Replay a captured CUDA Graph on the GPU (`cudaMemcpyAsync(H2D)` into
    /// static buffers + `cudaGraphLaunch`).
    #[cfg(feature = "cuda")]
    pub fn replay_cuda(
        &self,
        index: usize,
        mode: QsaGraphMode,
        inputs: &GraphStepInputs<'_>,
        synchronize: bool,
    ) -> Result<(), String> {
        use crate::device::cuda::ffi::CudaRuntimeApi;
        use crate::device::GraphBackend;

        if !Self::is_enabled() {
            return Err("CUDA graph replay is disabled by DRAGHAENGINE_CUDA_GRAPH/ENFORCE_EAGER".into());
        }
        let &(batch_size, _) = self
            .graphs
            .as_ref()
            .and_then(|g| g.get(index))
            .ok_or_else(|| format!("invalid CUDA graph bucket index {index}"))?;
        let state_arc = self
            .device_state
            .as_ref()
            .ok_or("CUDA device graphs have not been captured")?;
        let mut state = state_arc
            .lock()
            .map_err(|_| "CUDA graph device state lock poisoned".to_string())?;
        let handle = match mode {
            QsaGraphMode::Dense => state.dense_handles.get(&batch_size).copied(),
            QsaGraphMode::Sparse => state.sparse_handles.get(&batch_size).copied(),
        }
        .ok_or_else(|| format!("missing captured {mode:?} CUDA graph for batch_size={batch_size}"))?;

        let stream = state.backend.stream();
        state.static_buffers.stage_inputs_async(inputs, stream)?;
        state.backend.replay(handle)?;
        if synchronize {
            let rt = CudaRuntimeApi::load()?;
            let rc = unsafe { (rt.cuda_stream_synchronize)(stream) };
            rt.check(rc, "cudaStreamSynchronize(graph replay)")?;
        }
        Ok(())
    }

    /// Access the runner's dedicated CUDA graph stream.
    #[cfg(feature = "cuda")]
    pub fn graph_stream(&self) -> Option<crate::device::cuda::ffi::CudaStreamT> {
        self.device_state
            .as_ref()
            .and_then(|s| s.lock().ok())
            .map(|s| s.backend.stream())
    }

    /// Synchronize the graph capture/replay CUDA stream.
    #[cfg(feature = "cuda")]
    pub fn synchronize_stream(&self) -> Result<(), String> {
        use crate::device::cuda::ffi::CudaRuntimeApi;

        let state_arc = self
            .device_state
            .as_ref()
            .ok_or("CUDA device graphs have not been captured")?;
        let state = state_arc
            .lock()
            .map_err(|_| "CUDA graph device state lock poisoned".to_string())?;
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe { (rt.cuda_stream_synchronize)(state.backend.stream()) };
        rt.check(rc, "cudaStreamSynchronize(CudaGraphRunner)")
    }

    /// Access raw device pointers for the allocated static buffers.
    #[cfg(feature = "cuda")]
    pub fn static_device_ptrs(&self) -> Option<StaticGraphDevicePtrs> {
        self.device_state
            .as_ref()
            .and_then(|s| s.lock().ok())
            .and_then(|s| s.static_buffers.device_ptrs())
    }

    /// Copy host bytes into a named [`DecodeWorkspaceArena`] slice on the runner stream.
    #[cfg(feature = "cuda")]
    pub fn upload_arena_slice_bytes(&self, slice_name: &str, bytes: &[u8]) -> Result<(), String> {
        use crate::device::cuda::ffi::{CudaRuntimeApi, CUDA_MEMCPY_HOST_TO_DEVICE};

        if bytes.is_empty() {
            return Ok(());
        }
        let state_arc = self
            .device_state
            .as_ref()
            .ok_or("CUDA device graphs have not been captured")?;
        let state = state_arc
            .lock()
            .map_err(|_| "CUDA graph device state lock poisoned".to_string())?;
        let slice = state
            .workspace_arena
            .find_slice(slice_name)
            .ok_or_else(|| format!("missing DecodeWorkspaceArena slice '{slice_name}'"))?;
        if bytes.len() > slice.bytes {
            return Err(format!(
                "upload_arena_slice_bytes('{slice_name}'): {} bytes exceeds slice capacity {} bytes",
                bytes.len(),
                slice.bytes
            ));
        }
        let dst_ptr = state.workspace_arena.slice_ptr(slice)?;
        let rt = CudaRuntimeApi::load()?;
        let rc = unsafe {
            (rt.cuda_memcpy_async)(
                dst_ptr as *mut std::ffi::c_void,
                bytes.as_ptr().cast(),
                bytes.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                state.backend.stream(),
            )
        };
        rt.check(rc, &format!("cudaMemcpyAsync(arena:{slice_name})"))
    }

    /// `destroy`.
    pub fn destroy(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(state_arc) = self.device_state.take() {
            drop(state_arc);
        }
        if let Some(graphs) = self.graphs.take() {
            drop(graphs);
        }
        self.graph_memory_pool = None;
        self.graph_stream = None;
        self.padding_seq_metadata_list = None;
        self.static_buffer_config = None;
        self.planned_arena_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sequence::{SequenceData, PLACEHOLDER_REQUEST_ID};
    use crate::environ::{environment_test_lock, EnvironmentRestore};
    use crate::model_executor::model_metadata_utils::InputMetadataV4;
    use crate::sampling_params::SamplingParams;

    fn padding_seq() -> SequenceMetadata {
        SequenceMetadata {
            request_id: PLACEHOLDER_REQUEST_ID.into(),
            seq_id: 0,
            is_placeholder: true,
            seq_data: SequenceData::new(vec![0]),
            compressed_seq_data: SequenceData::new(vec![0]),
            prompt_tokens: None,
            block_table: vec![0],
            multi_modal_data: None,
            sampling_params: SamplingParams::builder().temperature(0.0).build().unwrap(),
            sampling: SamplingParams::builder()
                .temperature(0.0)
                .build()
                .unwrap()
                .sampling_scalars(),
            is_prompt: false,
            seqlen_q: 1,
            seqlen_k: 1,
            golden_token: None,
            swa_valid_start: 0,
            state_id: -1,
            last_output_token: 0,
            mtp_info_read_slot: 0,
            mtp_info_write_slot: 0,
            mtp_accepted_tokens: Vec::new(),
            mtp_draft_tokens: Vec::new(),
            so_status: 0,
            so_matcher: None,
            prompt_logprobs: None,
        }
    }

    fn pseudo_prepare(seqs: &[SequenceMetadata]) -> InputMetadata {
        let n = seqs.len();
        InputMetadata::V4(InputMetadataV4 {
            is_prompt: false,
            num_reqs: n,
            total_q: n,
            max_seqlen_q: 1,
            max_seqlen_k: 1,
            input_ids: vec![0; n],
            positions: vec![0; n],
            seq_lens_q: vec![1; n],
            seq_lens_k: vec![1; n],
            query_start_loc: (0..=n as i32).collect(),
            block_tables: vec![0; n],
            max_num_blocks: 1,
            context_lens: vec![1; n],
            slot_mapping: vec![0; n],
            state_ids: vec![-1; n],
            swa_valid_starts: vec![0; n],
            so_status: vec![0; n],
            ngram_ids: Vec::new(),
            ..Default::default()
        })
    }

    #[test]
    fn batch_sizes_match_python_algorithm() {
        assert_eq!(build_graph_batch_sizes(10, 8), vec![1, 2, 4, 8, 10]);
        assert_eq!(build_graph_batch_sizes(4, 8), vec![1, 2, 4]);
        assert_eq!(build_graph_batch_sizes(16, 8), vec![1, 2, 4, 8, 16]);
        assert_eq!(build_graph_batch_sizes(8, 4), vec![1, 2, 4, 8]);
        assert!(build_graph_batch_sizes(0, 8).is_empty());
        let sizes = build_graph_batch_sizes(64, 8);
        assert!(sizes.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn qwen4_buckets_and_dense_sparse_qsa_mode_selection() {
        assert_eq!(
            build_qwen4_graph_batch_sizes(64),
            vec![1, 2, 4, 8, 16, 24, 32, 48, 64]
        );
        assert_eq!(build_qwen4_graph_batch_sizes(24), vec![1, 2, 4, 8, 16, 24]);
        assert_eq!(build_qwen4_graph_batch_sizes(12), vec![1, 2, 4, 8, 12]);
        assert_eq!(QsaGraphMode::from_max_context_len(1), QsaGraphMode::Dense);
        assert_eq!(
            QsaGraphMode::from_max_context_len(2048),
            QsaGraphMode::Dense
        );
        assert_eq!(
            QsaGraphMode::from_max_context_len(2049),
            QsaGraphMode::Sparse
        );

        let _lock = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL",
            "DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING",
        ]);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
        std::env::remove_var("DRAGHAENGINE_ENFORCE_EAGER");
        std::env::remove_var("DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL");
        std::env::set_var("DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING", "1");
        Envs::refresh_cache();

        let mut runner = CudaGraphRunner::new(64, false);
        assert_eq!(runner.batch_sizes, vec![1, 2, 4, 8, 16, 24, 32, 48, 64]);
        runner.capture(
            |max| CausalLMForwardOutput::new(vec![0.0; max * 4], 4),
            pseudo_prepare,
            padding_seq(),
        );
        let (size, idx, mode) = runner.select_with_mode(17, 2048).unwrap();
        assert_eq!((size, idx, mode), (24, 5, QsaGraphMode::Dense));
        let (size, idx, mode) = runner.select_with_mode(17, 2049).unwrap();
        assert_eq!((size, idx, mode), (24, 5, QsaGraphMode::Sparse));
    }

    #[test]
    fn dragha_engine_cuda_graph_flag_gates_capture_and_select() {
        let _lock = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL",
        ]);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "0");
        std::env::remove_var("DRAGHAENGINE_ENFORCE_EAGER");
        Envs::refresh_cache();

        assert!(!CudaGraphRunner::is_enabled());
        let mut runner = CudaGraphRunner::new_qwen4(16, false);
        runner.capture(
            |max| CausalLMForwardOutput::new(vec![0.0; max * 2], 2),
            pseudo_prepare,
            padding_seq(),
        );
        assert!(runner.graphs.is_none());
        assert!(runner.select(1).is_err());
        assert!(runner.replay(0).is_none());
    }

    #[test]
    fn static_buffers_and_zero_alloc_arena_align_without_overlap() {
        let cfg = StaticGraphBufferConfig {
            max_batch_size: 64,
            max_num_blocks_per_seq: 64,
            ple_bytes_per_token: 2048,
            hidden_size: 2048,
            vocab_size: 248_320,
        };
        let bufs = StaticGraphBuffers::layout_only(cfg);
        assert!(!bufs.is_allocated_on_device());
        assert_eq!(cfg.token_ids_bytes(), 64 * 4);
        assert_eq!(cfg.positions_bytes(), 64 * 4);
        assert_eq!(cfg.slot_mapping_bytes(), 64 * 4);
        assert_eq!(cfg.block_tables_bytes(), 64 * 64 * 4);
        assert_eq!(cfg.context_lens_bytes(), 64 * 4);
        assert_eq!(cfg.state_indices_bytes(), 64 * 4);
        assert_eq!(cfg.ple_staged_fp8_bytes(), 64 * 2048);
        assert_eq!(cfg.output_hidden_bytes(), 64 * 2048 * 2);
        assert_eq!(cfg.output_token_ids_bytes(), 64 * 4);
        assert!(cfg.total_bytes() > 0);

        let arena =
            DecodeWorkspaceArena::for_qwen4_decode(64, 2048, 4, 16, 256, 8, 512, 248_320, 4096)
                .unwrap();
        assert!(!arena.is_allocated());
        assert!(arena.capacity_bytes() > 0);
        assert_eq!(arena.used_bytes(), arena.capacity_bytes());
        assert!(arena.find_slice("qsa_split_kv_scratch").is_some());
        assert!(arena.find_slice("logits_fp32").is_some());
        for pair in arena.slices().windows(2) {
            assert_eq!(pair[0].offset % ARENA_ALIGN_BYTES, 0);
            assert_eq!(pair[1].offset % ARENA_ALIGN_BYTES, 0);
            assert!(pair[0].offset + pair[0].bytes <= pair[1].offset);
        }
    }

    #[test]
    fn decode_arena_1m_context_stays_compact() {
        let arena =
            DecodeWorkspaceArena::for_qwen4_decode(16, 2048, 4, 16, 256, 8, 512, 248_320, 1_048_576)
                .unwrap();
        let split_kv = arena
            .find_slice("qsa_split_kv_scratch")
            .expect("missing qsa_split_kv_scratch");
        assert!(split_kv.bytes <= 16 * 16 * 64 * (256 + 2) * 4);
        assert!(
            arena.capacity_bytes() < 128 * 1024 * 1024,
            "expected compact decode arena at 1M context, got {} bytes",
            arena.capacity_bytes()
        );
    }

    #[test]
    fn capture_builds_buckets_and_select_uses_bisect() {
        let _lock = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING",
        ]);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
        std::env::set_var("DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL", "4");
        std::env::remove_var("DRAGHAENGINE_ENFORCE_EAGER");
        std::env::set_var("DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING", "1");
        Envs::refresh_cache();

        let mut runner = CudaGraphRunner::new(8, false);
        assert_eq!(runner.batch_sizes, vec![1, 2, 4, 8]);
        runner.capture(
            |max| CausalLMForwardOutput::new(vec![0.0; max * 4], 4),
            pseudo_prepare,
            padding_seq(),
        );
        let graphs = runner.graphs.as_ref().unwrap();
        assert_eq!(graphs.len(), 4);
        assert_eq!(
            graphs.iter().map(|(b, _)| *b).collect::<Vec<_>>(),
            vec![1, 2, 4, 8]
        );

        let (size, index) = runner.select(3).unwrap();
        assert_eq!((size, index), (4, 2));
        assert_eq!(runner.data(index).output.as_ref().unwrap().num_tokens, 4);
        assert_eq!(runner.select(8).unwrap(), (8, 3));
        assert!(runner.select(0).is_ok());
        assert_eq!(runner.select(0).unwrap().0, 1);
        assert!(runner.select(9).is_err());
    }

    #[test]
    fn destroy_and_replay_are_safe() {
        let _lock = environment_test_lock();
        let _restore = EnvironmentRestore::capture(&[
            "DRAGHAENGINE_CUDA_GRAPH",
            "DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL",
            "DRAGHAENGINE_ENFORCE_EAGER",
            "DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING",
        ]);
        std::env::set_var("DRAGHAENGINE_CUDA_GRAPH", "1");
        std::env::set_var("DRAGHAENGINE_CUDAGRAPH_BATCH_SIZE_INTERVAL", "8");
        std::env::remove_var("DRAGHAENGINE_ENFORCE_EAGER");
        std::env::set_var("DRAGHAENGINE_SM100_CUDA_GRAPH_PADDING", "1");
        Envs::refresh_cache();

        let mut runner = CudaGraphRunner::new(4, false);
        runner.capture(
            |max| CausalLMForwardOutput::new(vec![0.0; max * 2], 2),
            pseudo_prepare,
            padding_seq(),
        );
        let (_, index) = runner.select(2).unwrap();
        let out = runner.replay(index).unwrap();
        assert_eq!(out.num_tokens, 2);
        runner.destroy();
        assert!(runner.graphs.is_none());
        assert!(runner.select(1).is_err());
    }
}
