//! Ported from C++: `include/cute/swizzle.hpp` (`NVIDIA/cutlass`).
//!
//! `Swizzle<B, M, S>` — the XOR address permutation CUTLASS applies to
//! shared-memory layouts so that a warp's simultaneous accesses land in
//! distinct memory banks (on CPU: distinct cache sets / no false sharing).
//!
//! ```text
//! offset ^ ((offset & (((1 << B) - 1) << (M + S))) >> S)
//! ```
//!
//! The map is an involution for stride-aligned layouts, so it can be applied on
//! both the store and the load side with no bookkeeping — which is exactly why
//! CUTLASS can swizzle a `TensorOpMultiplicand` layout and still hand out a
//! plain `Layout` to consumers.

/// CUTLASS `Swizzle<B, M, S>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Swizzle {
    /// Number of bits that participate in the XOR.
    pub bits: u32,
    /// Offset (in bits) of the swizzled mode above the base.
    pub base: u32,
    /// Shift applied to the mask before XOR-ing.
    pub shift: u32,
}

impl Swizzle {
    /// `Swizzle<B, M, S>` with the CUTLASS invariants (`B > 0`, `B+M+S <= 32`).
    pub fn new(bits: u32, base: u32, shift: u32) -> Result<Self, String> {
        if bits == 0 {
            return Err("Swizzle requires B > 0".to_string());
        }
        if bits + base + shift > 32 {
            return Err(format!(
                "Swizzle<{bits},{base},{shift}> exceeds the 32-bit address space"
            ));
        }
        Ok(Self { bits, base, shift })
    }

    /// `Swizzle<3, 3, 3>` — the classic 64B TMA / `TensorOpMultiplicand` swizzle.
    pub const fn b64() -> Self {
        Self {
            bits: 3,
            base: 3,
            shift: 3,
        }
    }

    /// `Swizzle<4, 4, 4>` — the 128B swizzle used by `Swizzle<4,4,4>` TMA maps.
    pub const fn b128() -> Self {
        Self {
            bits: 4,
            base: 4,
            shift: 4,
        }
    }

    /// `Swizzle<2, 2, 2>` — 32B.
    pub const fn b32() -> Self {
        Self {
            bits: 2,
            base: 2,
            shift: 2,
        }
    }

    /// `Swizzle<0, 4, 3>` — identity (`_0` swizzle, the "no swizzle" TMA mode).
    pub const fn identity() -> Self {
        Self {
            bits: 0,
            base: 0,
            shift: 0,
        }
    }

    /// `yyy_msk_` = `((1 << B) - 1) << (M + S)`.
    pub fn mask(&self) -> usize {
        if self.bits == 0 {
            0
        } else {
            ((1usize << self.bits) - 1) << (self.base + self.shift)
        }
    }

    /// `swizzle.apply(offset)`.
    #[inline]
    pub fn apply(&self, offset: usize) -> usize {
        offset ^ ((offset & self.mask()) >> self.shift)
    }

    /// The inverse permutation (`apply` is an involution on swizzle-aligned
    /// spans, so the inverse is `apply` itself).
    #[inline]
    pub fn invert(&self, offset: usize) -> usize {
        self.apply(offset)
    }

    /// Whether `apply` is a bijection over `[0, span)`.
    ///
    /// True exactly when `span` is a multiple of the swizzle period.
    pub fn is_permutation_over(&self, span: usize) -> bool {
        let mut seen = vec![false; span];
        for i in 0..span {
            let j = self.apply(i);
            if j >= span || seen[j] {
                return false;
            }
            seen[j] = true;
        }
        true
    }

    /// The swizzle period in elements (`1 << (B + M + S)`).
    pub fn period(&self) -> usize {
        if self.bits == 0 {
            1
        } else {
            1usize << (self.bits + self.base + self.shift)
        }
    }

    /// Number of distinct "banks" (the `1 << (M + S)` low bits are preserved).
    pub fn bank_count(&self) -> usize {
        1usize << (self.base + self.shift)
    }

    /// Count the maximum number of elements of `spans` (a strided row of a
    /// shared-memory tile) that map to the same bank. Lower is better; a dense
    /// row hits 1.
    pub fn max_bank_conflicts(&self, spans: &[usize]) -> usize {
        let banks = self.bank_count();
        let mut counts = vec![0usize; banks];
        for &offset in spans {
            counts[self.apply(offset) % banks] += 1;
        }
        counts.into_iter().max().unwrap_or(0)
    }
}

/// Build the element offsets of a `rows x cols` tile stored with `row_stride`
/// (the analogue of a shared-memory tile view).
pub fn tile_offsets(rows: usize, cols: usize, row_stride: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            out.push(r * row_stride + c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_is_a_permutation_over_its_period() {
        for s in [Swizzle::b32(), Swizzle::b64(), Swizzle::b128()] {
            let period = s.period();
            assert!(s.is_permutation_over(period), "{s:?} period {period}");
            for i in 0..period {
                assert_eq!(s.invert(s.apply(i)), i, "involution at {i}");
            }
        }
    }

    #[test]
    fn swizzle_removes_bank_conflicts_for_strided_tiles() {
        // A 8x8 f32 tile with a 32-element row stride: without swizzle every
        // row starts on the same bank, so column accesses conflict 8-way.
        let rows = 8;
        let cols = 8;
        let stride = 32;
        let offsets = tile_offsets(rows, cols, stride);

        let identity = Swizzle::identity();
        let unswizzled = {
            let banks = 32;
            let mut counts = vec![0usize; banks];
            for &o in &offsets {
                counts[o % banks] += 1;
            }
            counts.into_iter().max().unwrap()
        };
        assert_eq!(identity.apply(0), 0);
        assert_eq!(unswizzled, rows, "strided tile conflicts {rows}-way");

        let sw = Swizzle::b64();
        let swizzled = sw.max_bank_conflicts(&offsets);
        assert!(
            swizzled < unswizzled,
            "swizzle should reduce conflicts ({swizzled} < {unswizzled})"
        );
    }

    #[test]
    fn swizzle_constants_match_cutlass() {
        assert_eq!(Swizzle::b64().mask(), ((1usize << 3) - 1) << 6);
        assert_eq!(Swizzle::b128().mask(), ((1usize << 4) - 1) << 8);
        assert_eq!(Swizzle::identity().mask(), 0);
        assert!(Swizzle::new(0, 0, 0).is_err());
        assert!(Swizzle::new(8, 16, 16).is_err());
        assert_eq!(Swizzle::b64().apply(0x40), 0x40 ^ 8);
    }
}
