//! Ported from C++: `include/cutlass/gemm/kernel/stream_k.hpp`,
//! `include/cutlass/gemm/threadblock/*`, `include/cutlass/gemm/warp/*`
//! (`NVIDIA/cutlass`).
//!
//! Tiling and work decomposition:
//!
//! * [`TileShape`] — the threadblock → warp → instruction hierarchy plus the
//!   K-tile and pipeline depth, with the divisibility invariants CUTLASS
//!   enforces at compile time (`CTA_M % WARP_M == 0`, `... % INSTR_M == 0`);
//! * [`TileScheduler`] — persistent-threadblock style enumeration of output
//!   tiles (CUTLASS `PersistentTileScheduler`), with predication for ragged
//!   `M`/`N`;
//! * [`StreamKScheduler`] — Stream-K / split-K: the `(tile, k-range)` work units
//!   that let every worker stay busy even when `M*N` yields fewer tiles than
//!   there are workers (CUTLASS `StreamKScheduler`).

/// CUTLASS `GemmShape<CTA_M, CTA_N, CTA_K>` plus warp/instruction shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileShape {
    /// Threadblock tile `(M, N, K)`.
    pub threadblock: (usize, usize, usize),
    /// Warp tile `(M, N, K)`.
    pub warp: (usize, usize, usize),
    /// Instruction (scalar block) tile `(M, N, K)`.
    pub instruction: (usize, usize, usize),
    /// `StageCount` of the mainloop pipeline.
    pub stages: usize,
}

impl TileShape {
    /// `GemmShape` defaults for an `f32` GEMM on a CPU: `128x128x32` CTA,
    /// `64x64x32` warp, `4x4x1` "instruction", 3 pipeline stages.
    pub const fn f32_default() -> Self {
        Self {
            threadblock: (128, 128, 32),
            warp: (64, 64, 32),
            instruction: (4, 4, 1),
            stages: 3,
        }
    }

    /// A cache-resident configuration for the reference benchmark: the
    /// accumulator `CTA_M * CTA_N * 4B` must stay inside a 32 KiB L1 slice.
    pub fn l1_resident() -> Self {
        Self {
            threadblock: (64, 64, 32),
            warp: (32, 32, 32),
            instruction: (4, 4, 1),
            stages: 3,
        }
    }

    /// Hopper SM90 FP8 1D/2D block-scaled WGMMA preset (`128x128x128`, 4 stages).
    pub const fn sm90_fp8_1d2d() -> Self {
        Self {
            threadblock: (128, 128, 128),
            warp: (64, 128, 32),
            instruction: (64, 128, 32),
            stages: 4,
        }
    }

    /// Blackwell B200 SM100 2-CTA `tcgen05` UMMA preset (`256x128x128`, 4 stages).
    pub const fn sm100_tcgen05_2sm() -> Self {
        Self {
            threadblock: (256, 128, 128),
            warp: (128, 128, 32),
            instruction: (128, 64, 32),
            stages: 4,
        }
    }

    /// Blackwell Ultra B300 SM103 MXFP4 circular AB SMEM preset (`256x128x96`, 6 stages).
    pub const fn sm103_mxf4_k96() -> Self {
        Self {
            threadblock: (256, 128, 96),
            warp: (128, 64, 32),
            instruction: (128, 64, 32),
            stages: 6,
        }
    }

    /// Blackwell workstation SM120 (RTX 5090 / RTX PRO 6000) 1×1×1 cluster
    /// ping-pong preset (`128x128x64`, 3 stages) used for BF16/FP8 GEMM.
    pub const fn sm120_pingpong_1cta() -> Self {
        Self {
            threadblock: (128, 128, 64),
            warp: (64, 64, 32),
            instruction: (16, 8, 32),
            stages: 3,
        }
    }

    /// Blackwell workstation SM120 `mma.sync` block-scaled FP4/MXFP4 preset.
    ///
    /// Workstation Blackwell has no TMEM/`tcgen05`, so the MMA is issued by
    /// warps directly. The deeper K tile (`128`) lets `cp.async`/TMA keep the
    /// FP4 operand pipeline fed while 4 stages cover the ~4 µs HBM latency.
    pub const fn sm120_fp4_mma_1cta() -> Self {
        Self {
            threadblock: (128, 128, 128),
            warp: (64, 64, 64),
            instruction: (16, 8, 64),
            stages: 4,
        }
    }

    /// Ampere SM80 (`A100` / `A10`) `mma.sync` preset (`128x128x64`, 3 stages).
    pub const fn sm80_ampere_mma() -> Self {
        Self {
            threadblock: (128, 128, 64),
            warp: (64, 64, 32),
            instruction: (16, 8, 16),
            stages: 3,
        }
    }

    /// Volta SM70 (`V100`) FP16 `mma.sync.m16n8k8` preset (`128x128x32`, 2 stages).
    /// Volta has no `cp.async`, so only double-buffering is modelled.
    pub const fn sm70_volta_mma() -> Self {
        Self {
            threadblock: (128, 128, 32),
            warp: (64, 64, 8),
            instruction: (16, 8, 8),
            stages: 2,
        }
    }

    /// Skinny CPU decode GEMV preset optimized for `M <= 16` with long K streaming
    /// (`16x64x128`, 2 stages, 4 KiB L1-resident accumulator).
    pub const fn cpu_decode_gemv() -> Self {
        Self {
            threadblock: (16, 64, 128),
            warp: (8, 32, 64),
            instruction: (4, 8, 1),
            stages: 2,
        }
    }

    /// Select the optimal GPU CUTLASS/CuTe tile shape for a target SM architecture.
    ///
    /// On Blackwell Ultra (`SM 10.3+`), FP4/MXFP4 workloads dispatch to the deep-K
    /// (`K=96`, 6-stage circular AB SMEM) `tcgen05.mma.kind::mxf4nvf4` tile, while
    /// BF16/FP8 workloads use the 2-CTA `256x128x128` `tcgen05` tile.
    ///
    /// Workstation Blackwell (`SM 12.x`) has no TMEM, so FP4 workloads use the
    /// warp-issued `mma.sync` block-scaled preset and everything else keeps the
    /// 1-CTA ping-pong tile. Ampere and Volta get their `mma.sync` presets, and
    /// pre-Volta (or unknown) architectures fall back to the portable f32 tile.
    pub const fn for_sm_arch(major: i32, minor: i32, is_fp4: bool) -> Self {
        if major == 10 && minor >= 3 && is_fp4 {
            Self::sm103_mxf4_k96()
        } else if major == 10 {
            Self::sm100_tcgen05_2sm()
        } else if major >= 12 {
            if is_fp4 {
                Self::sm120_fp4_mma_1cta()
            } else {
                Self::sm120_pingpong_1cta()
            }
        } else if major == 9 {
            Self::sm90_fp8_1d2d()
        } else if major == 8 {
            Self::sm80_ampere_mma()
        } else if major == 7 {
            Self::sm70_volta_mma()
        } else {
            Self::f32_default()
        }
    }

    /// CUTLASS's `static_assert` ladder, reproduced as a runtime check.
    pub fn validate(&self) -> Result<(), String> {
        let (cm, cn, ck) = self.threadblock;
        let (wm, wn, wk) = self.warp;
        let (im, in_, ik) = self.instruction;
        for (name, v) in [
            ("CTA_M", cm),
            ("CTA_N", cn),
            ("CTA_K", ck),
            ("WARP_M", wm),
            ("WARP_N", wn),
            ("WARP_K", wk),
            ("INSTR_M", im),
            ("INSTR_N", in_),
            ("INSTR_K", ik),
            ("stages", self.stages),
        ] {
            if v == 0 {
                return Err(format!("TileShape::{name} must be > 0"));
            }
        }
        if cm % wm != 0 || cn % wn != 0 {
            return Err(format!(
                "CTA tile ({cm},{cn}) must be a multiple of the warp tile ({wm},{wn})"
            ));
        }
        if wm % im != 0 || wn % in_ != 0 {
            return Err(format!(
                "warp tile ({wm},{wn}) must be a multiple of the instruction tile ({im},{in_})"
            ));
        }
        if ck % wk != 0 {
            return Err(format!("CTA_K ({ck}) must be a multiple of WARP_K ({wk})"));
        }
        if self.stages < 2 {
            return Err("a pipelined mainloop needs at least 2 stages".to_string());
        }
        Ok(())
    }

    /// Warps per threadblock (`(WARP_M, WARP_N)` grid).
    pub fn warps_per_cta(&self) -> (usize, usize) {
        (
            self.threadblock.0 / self.warp.0.max(1),
            self.threadblock.1 / self.warp.1.max(1),
        )
    }

    /// Accumulator registers (floats) held by one threadblock tile.
    pub fn accumulator_elements(&self) -> usize {
        self.threadblock.0 * self.threadblock.1
    }

    /// Bytes of the A and B staging buffers for one pipeline stage.
    pub fn stage_bytes(&self) -> usize {
        let (cm, cn, ck) = self.threadblock;
        (cm * ck + ck * cn) * std::mem::size_of::<f32>()
    }

    /// Total "shared memory" footprint of the multi-stage pipeline.
    pub fn shared_memory_bytes(&self) -> usize {
        self.stage_bytes() * self.stages
    }
}

/// One unit of GEMM work: an output tile plus the K range it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkUnit {
    /// Linear index of the output tile in `TileScheduler`.
    pub tile_idx: usize,
    /// Output tile row coordinate.
    pub m_tile: usize,
    /// Output tile column coordinate.
    pub n_tile: usize,
    /// Inclusive start of the K iteration range.
    pub k_begin: usize,
    /// Exclusive end of the K iteration range.
    pub k_end: usize,
    /// Whether this unit owns the first K chunk (writes `beta * C`).
    pub is_start: bool,
}

/// Persistent-threadblock tile enumeration with boundary predication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileScheduler {
    /// Total output rows `M`.
    pub m: usize,
    /// Total output columns `N`.
    pub n: usize,
    /// Tile height `CTA_M`.
    pub tile_m: usize,
    /// Tile width `CTA_N`.
    pub tile_n: usize,
}

impl TileScheduler {
    /// Creates a tile scheduler for an `m x n` output grid with `(tile_m, tile_n)` tiles.
    pub fn new(m: usize, n: usize, tile_m: usize, tile_n: usize) -> Result<Self, String> {
        if tile_m == 0 || tile_n == 0 {
            return Err("tile sizes must be > 0".to_string());
        }
        if m == 0 || n == 0 {
            return Err("problem sizes must be > 0".to_string());
        }
        Ok(Self {
            m,
            n,
            tile_m,
            tile_n,
        })
    }

    /// Number of tiles along each axis (ceil-div, i.e. predicated edges).
    pub fn grid(&self) -> (usize, usize) {
        (self.m.div_ceil(self.tile_m), self.n.div_ceil(self.tile_n))
    }

    /// Total number of output tiles across the `(M, N)` grid.
    pub fn num_tiles(&self) -> usize {
        let (gm, gn) = self.grid();
        gm * gn
    }

    /// `(m_tile, n_tile)` for a linear tile index.
    pub fn tile_coord(&self, tile_idx: usize) -> (usize, usize) {
        let (_, gn) = self.grid();
        (tile_idx / gn, tile_idx % gn)
    }

    /// Predicated `(rows, cols)` actually owned by the tile.
    pub fn tile_extent(&self, tile_idx: usize) -> (usize, usize) {
        let (mt, nt) = self.tile_coord(tile_idx);
        (
            self.tile_m.min(self.m - mt * self.tile_m),
            self.tile_n.min(self.n - nt * self.tile_n),
        )
    }
}

/// CUTLASS `StreamKScheduler`: turn `num_workers` workers into `(tile, k-range)`
/// work units so no worker idles when there are fewer tiles than workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamKScheduler {
    /// Total output tiles.
    pub num_tiles: usize,
    /// Number of K-dimension tiles per output tile.
    pub k_iters: usize,
    /// Number of Stream-K virtual workers.
    pub num_workers: usize,
}

impl StreamKScheduler {
    /// Validates and constructs a Stream-K work decomposition scheduler.
    pub fn new(num_tiles: usize, k_iters: usize, num_workers: usize) -> Result<Self, String> {
        if num_tiles == 0 || k_iters == 0 || num_workers == 0 {
            return Err("Stream-K needs positive tiles, k iterations and workers".to_string());
        }
        Ok(Self {
            num_tiles,
            k_iters,
            num_workers,
        })
    }

    /// Total work items (tile × k-iteration).
    pub fn total_iterations(&self) -> usize {
        self.num_tiles * self.k_iters
    }

    /// Units per worker, as Stream-K balances them.
    pub fn iters_per_worker(&self) -> usize {
        self.total_iterations().div_ceil(self.num_workers)
    }

    /// Enumerate every worker's work units.
    ///
    /// A tile is split across workers only when the iteration budget crosses a
    /// tile boundary; the first unit of each tile carries `is_start`.
    pub fn work_units(&self) -> Vec<Vec<WorkUnit>> {
        let per = self.iters_per_worker();
        let total = self.total_iterations();
        let mut out: Vec<Vec<WorkUnit>> = vec![Vec::new(); self.num_workers];
        for (w, worker_out) in out.iter_mut().enumerate() {
            let begin = w * per;
            let end = (begin + per).min(total);
            let mut it = begin;
            while it < end {
                let tile = it / self.k_iters;
                let k_begin = it % self.k_iters;
                let k_end = end.min((tile + 1) * self.k_iters) - tile * self.k_iters;
                let is_start = k_begin == 0;
                worker_out.push(WorkUnit {
                    tile_idx: tile,
                    m_tile: 0,
                    n_tile: 0,
                    k_begin,
                    k_end,
                    is_start,
                });
                it = tile * self.k_iters + k_end;
            }
        }
        out
    }

    /// Appends all work units in monotonic `tile_idx` order into `out` (after
    /// clearing `out`), populating `m_tile` and `n_tile` from `scheduler`.
    ///
    /// Avoids per-worker vector allocations on split-K GEMM dispatches.
    pub fn work_units_into(&self, scheduler: &TileScheduler, out: &mut Vec<WorkUnit>) {
        out.clear();
        let per = self.iters_per_worker();
        let total = self.total_iterations();
        for w in 0..self.num_workers {
            let begin = w * per;
            if begin >= total {
                break;
            }
            let end = (begin + per).min(total);
            let mut it = begin;
            while it < end {
                let tile = it / self.k_iters;
                let k_begin = it % self.k_iters;
                let k_end = end.min((tile + 1) * self.k_iters) - tile * self.k_iters;
                let (m_tile, n_tile) = scheduler.tile_coord(tile);
                out.push(WorkUnit {
                    tile_idx: tile,
                    m_tile,
                    n_tile,
                    k_begin,
                    k_end,
                    is_start: k_begin == 0,
                });
                it = tile * self.k_iters + k_end;
            }
        }
    }

    /// Whether every tile/chunk is covered exactly once (a scheduler invariant).
    pub fn is_complete(&self) -> bool {
        let mut covered = vec![0usize; self.num_tiles];
        let mut units = 0usize;
        for worker in self.work_units() {
            for u in worker {
                covered[u.tile_idx] += u.k_end - u.k_begin;
                units += 1;
            }
        }
        units > 0 && covered.iter().all(|&c| c == self.k_iters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_shape_validates_the_cutlass_assert_ladder() {
        assert!(TileShape::f32_default().validate().is_ok());
        assert!(TileShape::l1_resident().validate().is_ok());
        let bad = TileShape {
            threadblock: (96, 128, 32),
            ..TileShape::f32_default()
        };
        assert!(bad
            .validate()
            .unwrap_err()
            .contains("multiple of the warp tile"));
        let bad = TileShape {
            stages: 1,
            ..TileShape::f32_default()
        };
        assert!(bad.validate().unwrap_err().contains("2 stages"));
    }

    #[test]
    fn tile_shape_derived_sizes() {
        let t = TileShape::l1_resident();
        assert_eq!(t.warps_per_cta(), (2, 2));
        assert_eq!(t.accumulator_elements(), 4096);
        assert_eq!(t.stage_bytes(), (64 * 32 + 32 * 64) * 4);
        assert_eq!(t.shared_memory_bytes(), 3 * t.stage_bytes());
        // 64x64 f32 accumulators = 16 KiB, comfortably L1-resident.
        assert_eq!(t.accumulator_elements() * 4, 16 * 1024);
    }

    #[test]
    fn sm_and_cpu_decode_presets_validate_and_match_architecture() {
        let sm90 = TileShape::sm90_fp8_1d2d();
        assert!(sm90.validate().is_ok());
        assert_eq!(sm90.threadblock, (128, 128, 128));
        assert_eq!(sm90.stages, 4);

        let sm100 = TileShape::sm100_tcgen05_2sm();
        assert!(sm100.validate().is_ok());
        assert_eq!(sm100.threadblock, (256, 128, 128));
        assert_eq!(sm100.stages, 4);

        let sm103 = TileShape::sm103_mxf4_k96();
        assert!(sm103.validate().is_ok());
        assert_eq!(sm103.threadblock, (256, 128, 96));
        assert_eq!(sm103.stages, 6);

        let sm120 = TileShape::sm120_pingpong_1cta();
        assert!(sm120.validate().is_ok());
        assert_eq!(sm120.threadblock, (128, 128, 64));
        assert_eq!(sm120.stages, 3);

        let sm120_fp4 = TileShape::sm120_fp4_mma_1cta();
        assert!(sm120_fp4.validate().is_ok());
        assert_eq!(sm120_fp4.threadblock, (128, 128, 128));
        assert_eq!(sm120_fp4.stages, 4);

        let sm80 = TileShape::sm80_ampere_mma();
        assert!(sm80.validate().is_ok());
        assert_eq!(sm80.threadblock, (128, 128, 64));

        let sm70 = TileShape::sm70_volta_mma();
        assert!(sm70.validate().is_ok());
        assert_eq!(sm70.instruction, (16, 8, 8));

        let decode = TileShape::cpu_decode_gemv();
        assert!(decode.validate().is_ok());
        assert!(decode.threadblock.0 <= 16);
        assert!(decode.accumulator_elements() * 4 <= 8 * 1024);

        assert_eq!(TileShape::for_sm_arch(10, 3, true), sm103);
        assert_eq!(TileShape::for_sm_arch(10, 3, false), sm100);
        assert_eq!(TileShape::for_sm_arch(10, 0, true), sm100);
        assert_eq!(TileShape::for_sm_arch(12, 0, true), sm120_fp4);
        assert_eq!(TileShape::for_sm_arch(12, 0, false), sm120);
        assert_eq!(TileShape::for_sm_arch(9, 0, false), sm90);
        assert_eq!(TileShape::for_sm_arch(8, 0, false), sm80);
        assert_eq!(TileShape::for_sm_arch(7, 0, false), sm70);
        assert_eq!(
            TileShape::for_sm_arch(6, 0, false),
            TileShape::f32_default()
        );
    }

    #[test]
    fn tile_scheduler_predicates_edges() {
        let s = TileScheduler::new(100, 70, 64, 64).unwrap();
        assert_eq!(s.grid(), (2, 2));
        assert_eq!(s.num_tiles(), 4);
        assert_eq!(s.tile_coord(3), (1, 1));
        assert_eq!(s.tile_extent(0), (64, 64));
        assert_eq!(s.tile_extent(1), (64, 6));
        assert_eq!(s.tile_extent(2), (36, 64));
        assert_eq!(s.tile_extent(3), (36, 6));
        assert!(TileScheduler::new(0, 4, 64, 64).is_err());
    }

    #[test]
    fn stream_k_balances_and_covers_every_chunk() {
        // 2 tiles x 8 k-iters = 16 iterations over 4 workers: perfectly balanced.
        let s = StreamKScheduler::new(2, 8, 4).unwrap();
        assert_eq!(s.total_iterations(), 16);
        assert_eq!(s.iters_per_worker(), 4);
        assert!(s.is_complete(), "{:?}", s.work_units());
        let units = s.work_units();
        assert!(units.iter().all(|u| !u.is_empty()), "no worker idles");
        // Exactly one start unit per tile.
        let starts = units.iter().flatten().filter(|u| u.is_start).count();
        assert_eq!(starts, 2);

        // More workers than iterations is still complete (spare capacity).
        let over = StreamKScheduler::new(2, 8, 5).unwrap();
        assert!(over.is_complete());
    }

    #[test]
    fn stream_k_splits_a_single_tile_across_workers() {
        let s = StreamKScheduler::new(1, 16, 4).unwrap();
        let units = s.work_units();
        assert!(units.iter().all(|u| u.len() == 1));
        assert!(s.is_complete());
    }
}
