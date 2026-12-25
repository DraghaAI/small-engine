//! CUDA-only expert-slot allocation and asynchronous host-to-device staging.
//!
//! This module provides storage and transfer primitives only. It does not launch
//! kernels or coordinate model execution, routing, or compute-stream lifetimes.

use std::os::raw::c_void;

use crate::device::cuda::ffi::{CudaRuntimeApi, CudaStreamT, CUDA_MEMCPY_HOST_TO_DEVICE};
use crate::device::cuda::{CudaBuffer, CudaEvent, CudaStream, PinnedHostBuffer};

/// Packed per-expert byte sizes, in transfer order: gate-up weights, gate-up
/// scales, down weights, then down scales. Scale components may be empty.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertByteGeometry {
    gate_up_weights: usize,
    gate_up_scales: usize,
    down_weights: usize,
    down_scales: usize,
    gate_up_weights_offset: usize,
    gate_up_scales_offset: usize,
    down_weights_offset: usize,
    down_scales_offset: usize,
    packed_bytes: usize,
    allocation_bytes_per_slot: usize,
}

impl ExpertByteGeometry {
    pub fn new(
        gate_up_weights: usize,
        gate_up_scales: usize,
        down_weights: usize,
        down_scales: usize,
    ) -> Result<Self, String> {
        if gate_up_weights == 0 || down_weights == 0 {
            return Err("expert weight components must have non-zero byte lengths".to_string());
        }

        let gate_up_scales_offset = gate_up_weights;
        let down_weights_offset = gate_up_scales_offset
            .checked_add(gate_up_scales)
            .ok_or_else(|| "expert packed byte geometry overflows usize".to_string())?;
        let down_scales_offset = down_weights_offset
            .checked_add(down_weights)
            .ok_or_else(|| "expert packed byte geometry overflows usize".to_string())?;
        let packed_bytes = down_scales_offset
            .checked_add(down_scales)
            .ok_or_else(|| "expert packed byte geometry overflows usize".to_string())?;

        let allocation_bytes_per_slot = gate_up_weights
            .max(1)
            .checked_add(gate_up_scales.max(1))
            .and_then(|n| n.checked_add(down_weights.max(1)))
            .and_then(|n| n.checked_add(down_scales.max(1)))
            .ok_or_else(|| "expert slot allocation geometry overflows usize".to_string())?;

        Ok(Self {
            gate_up_weights,
            gate_up_scales,
            down_weights,
            down_scales,
            gate_up_weights_offset: 0,
            gate_up_scales_offset,
            down_weights_offset,
            down_scales_offset,
            packed_bytes,
            allocation_bytes_per_slot,
        })
    }

    pub fn gate_up_weights_bytes(&self) -> usize {
        self.gate_up_weights
    }

    pub fn gate_up_scales_bytes(&self) -> usize {
        self.gate_up_scales
    }

    pub fn down_weights_bytes(&self) -> usize {
        self.down_weights
    }

    pub fn down_scales_bytes(&self) -> usize {
        self.down_scales
    }

    pub fn packed_bytes(&self) -> usize {
        self.packed_bytes
    }

    fn allocation_bytes_per_slot(&self) -> usize {
        self.allocation_bytes_per_slot
    }

    /// Block size (`128 x 128`) for Qwen4 FP8 E4M3 `weight_scale_inv` blocks.
    pub const FP8_SCALE_BLOCK: usize = 128;

    /// FP8 E4M3 `[128, 128]` block-scaled routed expert geometry for
    /// `w13` (`[2 * intermediate, hidden]`) and `w2` (`[hidden, intermediate]`)
    /// with `f32` `weight_scale_inv` blocks.
    pub fn fp8_block128(hidden: usize, intermediate: usize) -> Result<Self, String> {
        if hidden == 0 || intermediate == 0 {
            return Err("FP8 expert dimensions must be non-zero".to_string());
        }
        let w13_rows = intermediate
            .checked_mul(2)
            .ok_or_else(|| "FP8 expert w13 rows overflow usize".to_string())?;
        let gate_up_weights = w13_rows
            .checked_mul(hidden)
            .ok_or_else(|| "FP8 expert w13 weight bytes overflow usize".to_string())?;
        let gate_up_scales = w13_rows
            .div_ceil(Self::FP8_SCALE_BLOCK)
            .checked_mul(hidden.div_ceil(Self::FP8_SCALE_BLOCK))
            .and_then(|blocks| blocks.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "FP8 expert w13 scale bytes overflow usize".to_string())?;
        let down_weights = hidden
            .checked_mul(intermediate)
            .ok_or_else(|| "FP8 expert w2 weight bytes overflow usize".to_string())?;
        let down_scales = hidden
            .div_ceil(Self::FP8_SCALE_BLOCK)
            .checked_mul(intermediate.div_ceil(Self::FP8_SCALE_BLOCK))
            .and_then(|blocks| blocks.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "FP8 expert w2 scale bytes overflow usize".to_string())?;
        Self::new(gate_up_weights, gate_up_scales, down_weights, down_scales)
    }

    /// Qwen4-35B-A3B FP8 `[128, 128]` routed expert geometry (`hidden = 2048`,
    /// `intermediate = 512`): `w13` (`2,097,152 B` + `512 B` scales) + `w2`
    /// (`1,048,576 B` + `256 B` scales) = `3,146,496 B` per expert.
    pub fn qwen4_fp8_block128() -> Self {
        Self::fp8_block128(2048, 512).expect("Qwen4-35B-A3B FP8 expert geometry is valid")
    }
}

/// Explicit hard ceilings used when deriving the resident slot capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertStoreLimits {
    pub max_slots: usize,
    pub max_device_bytes: usize,
    pub max_pinned_host_bytes: usize,
}

/// Four device allocations for one resident expert slot.
#[derive(Debug)]
pub struct ExpertSlot {
    gate_up_weights: CudaBuffer,
    gate_up_scales: CudaBuffer,
    down_weights: CudaBuffer,
    down_scales: CudaBuffer,
}

impl ExpertSlot {
    pub fn gate_up_weights(&self) -> &CudaBuffer {
        &self.gate_up_weights
    }

    pub fn gate_up_scales(&self) -> &CudaBuffer {
        &self.gate_up_scales
    }

    pub fn down_weights(&self) -> &CudaBuffer {
        &self.down_weights
    }

    pub fn down_scales(&self) -> &CudaBuffer {
        &self.down_scales
    }
}

/// Per-layer resident expert slots with a bijection between mapped physical
/// experts and occupied slots.
#[derive(Debug)]
pub struct ExpertSlotPool {
    layer_id: usize,
    physical_expert_count: usize,
    geometry: ExpertByteGeometry,
    limits: ExpertStoreLimits,
    slots: Vec<ExpertSlot>,
    gate_up_weights_storage: CudaBuffer,
    gate_up_scales_storage: CudaBuffer,
    down_weights_storage: CudaBuffer,
    down_scales_storage: CudaBuffer,
    physical_to_slot: std::collections::HashMap<usize, usize>,
    slot_to_physical: Vec<Option<usize>>,
    device_bytes: usize,
    pinned_host_bytes: usize,
    occupied_slots: usize,
}

impl ExpertSlotPool {
    /// Allocate as many resident slots as both byte geometry and explicit
    /// device/pinned-memory limits permit, capped by the physical expert count.
    pub fn new(
        layer_id: usize,
        physical_expert_count: usize,
        geometry: ExpertByteGeometry,
        limits: ExpertStoreLimits,
    ) -> Result<Self, String> {
        if physical_expert_count == 0 {
            return Err("physical expert count must be non-zero".to_string());
        }
        if limits.max_slots == 0
            || limits.max_device_bytes == 0
            || limits.max_pinned_host_bytes == 0
        {
            return Err("expert-store allocation limits must all be non-zero".to_string());
        }

        let device_capacity = limits.max_device_bytes / geometry.allocation_bytes_per_slot();
        let pinned_capacity = limits.max_pinned_host_bytes / geometry.packed_bytes();
        let capacity = physical_expert_count
            .min(limits.max_slots)
            .min(device_capacity)
            .min(pinned_capacity);
        if capacity == 0 {
            return Err(format!(
                "expert-store limits cannot fit one slot (device={} bytes, pinned={} bytes; per-slot device={} bytes, pinned={} bytes)",
                limits.max_device_bytes,
                limits.max_pinned_host_bytes,
                geometry.allocation_bytes_per_slot(),
                geometry.packed_bytes(),
            ));
        }

        let device_bytes = capacity
            .checked_mul(geometry.allocation_bytes_per_slot())
            .ok_or_else(|| "expert device allocation size overflows usize".to_string())?;
        let pinned_host_bytes = capacity
            .checked_mul(geometry.packed_bytes())
            .ok_or_else(|| "expert pinned allocation size overflows usize".to_string())?;
        if device_bytes > limits.max_device_bytes
            || pinned_host_bytes > limits.max_pinned_host_bytes
        {
            return Err("derived expert slot capacity exceeds an allocation limit".to_string());
        }

        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|e| format!("could not reserve expert slots: {e}"))?;
        let mut physical_to_slot = std::collections::HashMap::new();
        physical_to_slot
            .try_reserve(capacity)
            .map_err(|e| format!("could not reserve expert mapping: {e}"))?;
        let mut slot_to_physical = Vec::new();
        slot_to_physical
            .try_reserve_exact(capacity)
            .map_err(|e| format!("could not reserve reverse expert mapping: {e}"))?;
        slot_to_physical.resize(capacity, None);

        let gate_up_weights_storage = CudaBuffer::alloc_bytes(capacity * geometry.gate_up_weights)?;
        let gate_up_scales_storage = CudaBuffer::alloc_bytes(capacity * geometry.gate_up_scales)?;
        let down_weights_storage = CudaBuffer::alloc_bytes(capacity * geometry.down_weights)?;
        let down_scales_storage = CudaBuffer::alloc_bytes(capacity * geometry.down_scales)?;
        for slot in 0..capacity {
            slots.push(ExpertSlot {
                gate_up_weights: gate_up_weights_storage
                    .view_bytes(slot * geometry.gate_up_weights, geometry.gate_up_weights)?,
                gate_up_scales: gate_up_scales_storage
                    .view_bytes(slot * geometry.gate_up_scales, geometry.gate_up_scales)?,
                down_weights: down_weights_storage
                    .view_bytes(slot * geometry.down_weights, geometry.down_weights)?,
                down_scales: down_scales_storage
                    .view_bytes(slot * geometry.down_scales, geometry.down_scales)?,
            });
        }

        Ok(Self {
            layer_id,
            physical_expert_count,
            geometry,
            limits,
            slots,
            gate_up_weights_storage,
            gate_up_scales_storage,
            down_weights_storage,
            down_scales_storage,
            physical_to_slot,
            slot_to_physical,
            device_bytes,
            pinned_host_bytes,
            occupied_slots: 0,
        })
    }

    pub fn layer_id(&self) -> usize {
        self.layer_id
    }

    pub fn physical_expert_count(&self) -> usize {
        self.physical_expert_count
    }

    pub fn geometry(&self) -> ExpertByteGeometry {
        self.geometry
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.pinned_host_bytes
    }

    pub fn slot(&self, slot: usize) -> Option<&ExpertSlot> {
        self.slots.get(slot)
    }

    pub fn slot_for_physical(&self, physical_expert: usize) -> Option<usize> {
        self.physical_to_slot.get(&physical_expert).copied()
    }

    /// Packed arrays use a high-water occupied prefix. The physical-to-slot map
    /// may place an expert in any occupied slot; routing IDs are remapped.
    pub fn occupied_slots(&self) -> usize {
        self.occupied_slots
    }

    pub fn contiguous_slot_weights(
        &self,
        hidden: usize,
        intermediate: usize,
    ) -> Result<crate::device::cuda::vendor::deep_gemm::MegaMoeSlotWeights, String> {
        if self.capacity() == 0 || self.occupied_slots > self.capacity() {
            return Err("invalid occupied expert-slot prefix".into());
        }
        if (0..self.occupied_slots).any(|slot| self.slot_to_physical[slot].is_none()) {
            return Err("occupied expert-slot prefix contains an empty slot".into());
        }
        let geometry = self.geometry;
        if hidden % 32 != 0
            || intermediate % 32 != 0
            || geometry.gate_up_weights_bytes() != hidden * intermediate
            || geometry.gate_up_scales_bytes() != hidden * intermediate / 16
            || geometry.down_weights_bytes() != hidden * intermediate / 2
            || geometry.down_scales_bytes() != hidden * intermediate / 32
        {
            return Err("packed expert geometry does not match the CUDA MoE shape".into());
        }
        if geometry.gate_up_weights_bytes() == 0
            || geometry.down_weights_bytes() == 0
            || geometry.gate_up_scales_bytes() == 0
            || geometry.down_scales_bytes() == 0
        {
            return Err("subset MegaMoE requires packed weights and UE8M0 scales".into());
        }
        Ok(crate::device::cuda::vendor::deep_gemm::MegaMoeSlotWeights {
            gate_up: self.gate_up_weights_storage.ptr,
            gate_up_scales: self.gate_up_scales_storage.ptr,
            down: self.down_weights_storage.ptr,
            down_scales: self.down_scales_storage.ptr,
        })
    }

    /// Return base device pointers for contiguous Qwen4 FP8 `[128, 128]`
    /// block-scaled expert slots.
    pub fn contiguous_fp8_slot_weights(
        &self,
        hidden: usize,
        intermediate: usize,
    ) -> Result<crate::device::cuda::vendor::deep_gemm::MegaMoeSlotWeights, String> {
        if self.capacity() == 0 || self.occupied_slots > self.capacity() {
            return Err("invalid occupied expert-slot prefix".into());
        }
        if (0..self.occupied_slots).any(|slot| self.slot_to_physical[slot].is_none()) {
            return Err("occupied expert-slot prefix contains an empty slot".into());
        }
        let expected = ExpertByteGeometry::fp8_block128(hidden, intermediate)?;
        if self.geometry != expected {
            return Err("packed expert geometry does not match Qwen4 FP8 [128, 128] shape".into());
        }
        Ok(crate::device::cuda::vendor::deep_gemm::MegaMoeSlotWeights {
            gate_up: self.gate_up_weights_storage.ptr,
            gate_up_scales: self.gate_up_scales_storage.ptr,
            down: self.down_weights_storage.ptr,
            down_scales: self.down_scales_storage.ptr,
        })
    }

    pub fn physical_for_slot(&self, slot: usize) -> Option<usize> {
        self.slot_to_physical.get(slot).copied().flatten()
    }

    /// Assign a physical expert to a slot, displacing either prior assignment
    /// while keeping both directions of the mapping consistent.
    pub fn map_expert(&mut self, physical_expert: usize, slot: usize) -> Result<(), String> {
        self.validate_target(physical_expert, slot)?;
        if self.physical_to_slot.get(&physical_expert).copied() == Some(slot) {
            return self.validate_mapping();
        }
        if self.physical_to_slot.len() == self.physical_to_slot.capacity()
            && !self.physical_to_slot.contains_key(&physical_expert)
        {
            self.physical_to_slot
                .try_reserve(1)
                .map_err(|e| format!("could not grow expert mapping: {e}"))?;
        }

        if let Some(old_slot) = self.physical_to_slot.remove(&physical_expert) {
            if self.slot_to_physical[old_slot] == Some(physical_expert) {
                self.slot_to_physical[old_slot] = None;
            }
        }
        if let Some(old_physical) = self.slot_to_physical[slot].take() {
            self.physical_to_slot.remove(&old_physical);
        }

        if slot > self.occupied_slots || (0..slot).any(|slot| self.slot_to_physical[slot].is_none())
        {
            return Err("expert slots must occupy a compact prefix".into());
        }
        self.slot_to_physical[slot] = Some(physical_expert);
        self.physical_to_slot.insert(physical_expert, slot);
        self.occupied_slots = (slot + 1).max(self.occupied_slots);
        self.validate_mapping()
    }

    pub fn unmap_slot(&mut self, slot: usize) -> Result<Option<usize>, String> {
        if slot >= self.capacity() {
            return Err(format!(
                "expert slot {slot} is outside capacity {}",
                self.capacity()
            ));
        }
        if slot + 1 != self.occupied_slots {
            return Err(
                "cannot unmap an occupied expert slot with higher occupied successors".into(),
            );
        }
        let physical_expert = self.slot_to_physical[slot].take();
        if let Some(physical_expert) = physical_expert {
            if self.physical_to_slot.get(&physical_expert).copied() == Some(slot) {
                self.physical_to_slot.remove(&physical_expert);
            }
        }
        if physical_expert.is_some() {
            self.occupied_slots = slot;
        }
        Ok(physical_expert)
    }

    /// Check that occupied slots and mapped physical experts form a bijection.
    pub fn validate_mapping(&self) -> Result<(), String> {
        let occupied_slots = self
            .slot_to_physical
            .iter()
            .filter(|entry| entry.is_some())
            .count();
        if occupied_slots != self.physical_to_slot.len() {
            return Err("expert physical-to-slot mapping is not bijective".to_string());
        }

        for (&physical_expert, &slot) in &self.physical_to_slot {
            if physical_expert >= self.physical_expert_count
                || slot >= self.capacity()
                || self.slot_to_physical[slot] != Some(physical_expert)
            {
                return Err("expert physical-to-slot mapping is not bijective".to_string());
            }
        }
        for (slot, physical_expert) in self.slot_to_physical.iter().enumerate() {
            if let Some(physical_expert) = physical_expert {
                if self.physical_to_slot.get(physical_expert).copied() != Some(slot) {
                    return Err("expert slot-to-physical mapping is not bijective".to_string());
                }
            }
        }
        Ok(())
    }

    fn validate_target(&self, physical_expert: usize, slot: usize) -> Result<(), String> {
        if physical_expert >= self.physical_expert_count {
            return Err(format!(
                "physical expert {physical_expert} is outside layer {} expert count {}",
                self.layer_id, self.physical_expert_count
            ));
        }
        if slot >= self.capacity() {
            return Err(format!(
                "expert slot {slot} is outside capacity {}",
                self.capacity()
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct TransferRingEntry {
    staging: PinnedHostBuffer,
    completion: CudaEvent,
    recorded: bool,
    poisoned: bool,
}

/// Asynchronous expert copy queue with one pinned staging buffer and completion
/// event per device slot. The queue uses its own non-default CUDA stream.
#[derive(Debug)]
pub struct ExpertTransport<'a> {
    pool: &'a mut ExpertSlotPool,
    layer_id: usize,
    geometry: ExpertByteGeometry,
    stream: CudaStream,
    ring: Vec<TransferRingEntry>,
    last_recorded: Option<usize>,
    untracked_work: bool,
}

impl<'a> ExpertTransport<'a> {
    pub fn new(pool: &'a mut ExpertSlotPool) -> Result<Self, String> {
        let capacity = pool.capacity();
        let pinned_host_bytes = capacity
            .checked_mul(pool.geometry.packed_bytes())
            .ok_or_else(|| "expert pinned allocation size overflows usize".to_string())?;
        if pinned_host_bytes > pool.limits.max_pinned_host_bytes {
            return Err("expert staging ring exceeds its pinned-memory limit".to_string());
        }

        let stream = CudaStream::new()?;
        let mut ring = Vec::new();
        ring.try_reserve_exact(capacity)
            .map_err(|e| format!("could not reserve expert transfer ring: {e}"))?;
        for _ in 0..capacity {
            ring.push(TransferRingEntry {
                staging: PinnedHostBuffer::new_zeroed(pool.geometry.packed_bytes())?,
                completion: CudaEvent::new()?,
                recorded: false,
                poisoned: false,
            });
        }

        let layer_id = pool.layer_id;
        let geometry = pool.geometry;
        Ok(Self {
            pool,
            layer_id,
            geometry,
            stream,
            ring,
            last_recorded: None,
            untracked_work: false,
        })
    }

    pub fn pool(&self) -> &ExpertSlotPool {
        self.pool
    }

    pub fn transfer_stream(&self) -> CudaStreamT {
        self.stream.raw()
    }

    pub fn is_slot_ready(&self, slot_index: usize) -> Result<bool, String> {
        let entry = self
            .ring
            .get(slot_index)
            .ok_or_else(|| format!("expert slot {slot_index} is outside transfer capacity"))?;
        if entry.poisoned {
            return Err(format!(
                "expert slot {slot_index} transfer ring is poisoned"
            ));
        }
        if !entry.recorded {
            return Ok(true);
        }
        entry.completion.query()
    }

    /// Safely unmap a tail slot (used for one-call transfer-ring slots) once
    /// its asynchronous H2D transfer is no longer in flight.
    pub fn unmap_tail_slot(&mut self, slot_index: usize) -> Result<Option<usize>, String> {
        if !self.is_slot_ready(slot_index)? {
            self.synchronize_pending_transfers()?;
        }
        if let Some(entry) = self.ring.get_mut(slot_index) {
            entry.recorded = false;
        }
        self.pool.unmap_slot(slot_index)
    }

    /// Copy one packed expert into a mapped slot without waiting for the copies
    /// to finish. The input is copied into the slot's owned pinned staging area
    /// before asynchronous H2D copies are queued.
    pub fn stage_expert(
        &mut self,
        physical_expert: usize,
        slot_index: usize,
        packed: &[u8],
    ) -> Result<(), String> {
        let stream = self.stream.raw();
        let pool = &mut *self.pool;
        if pool.layer_id != self.layer_id || pool.geometry != self.geometry {
            return Err("expert transport and slot pool do not match layer geometry".to_string());
        }
        if self.ring.len() != pool.capacity() {
            return Err("expert transport ring and slot-pool capacities differ".to_string());
        }
        pool.validate_mapping()?;
        pool.validate_target(physical_expert, slot_index)?;
        if packed.len() != self.geometry.packed_bytes() {
            return Err(format!(
                "packed expert has {} bytes; expected {}",
                packed.len(),
                self.geometry.packed_bytes()
            ));
        }

        let entry = &self.ring[slot_index];
        if entry.poisoned {
            return Err(format!(
                "expert transfer ring slot {slot_index} is unavailable after an event-record failure"
            ));
        }
        if entry.recorded && !entry.completion.query()? {
            return Err(format!(
                "expert transfer ring slot {slot_index} is still in flight"
            ));
        }

        let rt = CudaRuntimeApi::load()?;
        self.ring[slot_index]
            .staging
            .as_mut_slice()
            .copy_from_slice(packed);
        let host_ptr = self.ring[slot_index].staging.as_slice().as_ptr();
        let slot = pool
            .slot(slot_index)
            .ok_or_else(|| format!("expert slot {slot_index} does not exist"))?;
        let components = [
            (
                slot.gate_up_weights.ptr,
                slot.gate_up_weights.byte_len,
                self.geometry.gate_up_weights_offset,
                self.geometry.gate_up_weights,
            ),
            (
                slot.gate_up_scales.ptr,
                slot.gate_up_scales.byte_len,
                self.geometry.gate_up_scales_offset,
                self.geometry.gate_up_scales,
            ),
            (
                slot.down_weights.ptr,
                slot.down_weights.byte_len,
                self.geometry.down_weights_offset,
                self.geometry.down_weights,
            ),
            (
                slot.down_scales.ptr,
                slot.down_scales.byte_len,
                self.geometry.down_scales_offset,
                self.geometry.down_scales,
            ),
        ];
        for &(device_ptr, device_bytes, offset, bytes) in &components {
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| "expert component range overflows usize".to_string())?;
            if end > self.geometry.packed_bytes() || bytes > device_bytes {
                return Err(
                    "expert component range does not fit validated slot geometry".to_string(),
                );
            }
            if bytes > 0 && device_ptr == 0 {
                return Err("expert slot has a null device allocation".to_string());
            }
        }

        let mut queued_any = false;
        for &(device_ptr, _, offset, bytes) in &components {
            if bytes == 0 {
                continue;
            }
            let source = unsafe { host_ptr.add(offset) } as *const c_void;
            let rc = unsafe {
                (rt.cuda_memcpy_async)(
                    device_ptr as *mut c_void,
                    source,
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            };
            if let Err(copy_error) = rt.check(rc, "cudaMemcpyAsync(expert H2D)") {
                if queued_any {
                    let _ = pool.unmap_slot(slot_index);
                    if let Err(event_error) = record_completion(
                        &mut self.ring,
                        &mut self.last_recorded,
                        &mut self.untracked_work,
                        stream,
                        slot_index,
                    ) {
                        return Err(format!(
                            "{copy_error}; also failed to record partial-copy completion: {event_error}"
                        ));
                    }
                }
                return Err(copy_error);
            }
            queued_any = true;
        }

        if let Err(event_error) = record_completion(
            &mut self.ring,
            &mut self.last_recorded,
            &mut self.untracked_work,
            stream,
            slot_index,
        ) {
            let _ = pool.unmap_slot(slot_index);
            return Err(event_error);
        }
        if let Err(mapping_error) = pool.map_expert(physical_expert, slot_index) {
            let _ = pool.unmap_slot(slot_index);
            return Err(format!(
                "expert copies were queued but slot mapping failed: {mapping_error}"
            ));
        }
        if let Err(mapping_error) = pool.validate_mapping() {
            let _ = pool.unmap_slot(slot_index);
            return Err(format!("expert mapping validation failed: {mapping_error}"));
        }
        Ok(())
    }

    /// Enqueue a dependency in a consumer stream when `cudaStreamWaitEvent` is
    /// available. Older runtimes fall back to the one explicit host-wait path.
    pub fn wait_for_slot_on_stream(
        &mut self,
        slot_index: usize,
        consumer_stream: CudaStreamT,
    ) -> Result<(), String> {
        let entry = self
            .ring
            .get(slot_index)
            .ok_or_else(|| format!("expert slot {slot_index} is outside transfer capacity"))?;
        if entry.poisoned || !entry.recorded {
            return Err(format!(
                "expert slot {slot_index} has no usable completion event"
            ));
        }
        if entry.completion.enqueue_wait(consumer_stream)? {
            return Ok(());
        }
        self.synchronize_pending_transfers()
    }

    /// The single explicit host wait: wait for all copies submitted before the
    /// latest event (or synchronize the stream if event recording previously
    /// failed). This does not synchronize model compute or routing orchestration.
    pub fn synchronize_pending_transfers(&mut self) -> Result<(), String> {
        if self.untracked_work {
            self.stream.synchronize()?;
            self.untracked_work = false;
            for entry in &mut self.ring {
                if entry.poisoned {
                    entry.poisoned = false;
                    entry.recorded = false;
                }
            }
            self.last_recorded = self.ring.iter().rposition(|entry| entry.recorded);
            return Ok(());
        }

        if let Some(slot) = self.last_recorded {
            self.ring[slot].completion.synchronize()?;
        }
        Ok(())
    }
}

fn record_completion(
    ring: &mut [TransferRingEntry],
    last_recorded: &mut Option<usize>,
    untracked_work: &mut bool,
    stream: CudaStreamT,
    slot_index: usize,
) -> Result<(), String> {
    match ring[slot_index].completion.record(stream) {
        Ok(()) => {
            ring[slot_index].recorded = true;
            ring[slot_index].poisoned = false;
            *last_recorded = Some(slot_index);
            Ok(())
        }
        Err(error) => {
            ring[slot_index].poisoned = true;
            *untracked_work = true;
            Err(error)
        }
    }
}

impl Drop for ExpertTransport<'_> {
    fn drop(&mut self) {
        if self.stream.synchronize().is_err() {
            // Do not free host memory that CUDA may still be reading. A failed
            // synchronization is exceptional; leaking these pages is safer.
            for entry in &mut self.ring {
                entry.staging.leak();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_fp8_block128_geometry_matches_verified_byte_budget() {
        let geom = ExpertByteGeometry::qwen4_fp8_block128();
        assert_eq!(geom.gate_up_weights_bytes(), 2_097_152);
        assert_eq!(geom.gate_up_scales_bytes(), 512);
        assert_eq!(geom.down_weights_bytes(), 1_048_576);
        assert_eq!(geom.down_scales_bytes(), 256);
        assert_eq!(geom.packed_bytes(), 3_146_496);
    }

    #[test]
    fn fp8_block128_geometry_rounds_up_partial_blocks_and_rejects_zero() {
        assert!(ExpertByteGeometry::fp8_block128(0, 512).is_err());
        assert!(ExpertByteGeometry::fp8_block128(2048, 0).is_err());

        // hidden = 130 (2 blocks), intermediate = 70 -> w13 rows = 140 (2 blocks).
        let geom = ExpertByteGeometry::fp8_block128(130, 70).unwrap();
        assert_eq!(geom.gate_up_weights_bytes(), 140 * 130);
        assert_eq!(geom.gate_up_scales_bytes(), 2 * 2 * 4);
        assert_eq!(geom.down_weights_bytes(), 130 * 70);
        assert_eq!(geom.down_scales_bytes(), 2 * 1 * 4);
    }
}
