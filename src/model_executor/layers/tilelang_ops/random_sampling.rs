//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/random_sampling.py
//!
//! Deterministic weighted sampling: hash (seq_seed, sample_position, case) with
//! SplitMix64 into a uniform in [0, 1), then invert the fp64 CDF of the row
//! probabilities. The int64 emulation in Python is reproduced with wrapping
//! u64 arithmetic here; Python's urshift is a plain logical shift on the
//! underlying u64 bits. Output does not depend on batch size or row order, and
//! zero-probability columns are never selected because the CDF test is strict.
//! FIXME(gpu): ops.random_sampling_tl(vocab_size, is_nextn_predict) JIT kernel
//! and CUDA/NPU allocation are unavailable; DeviceTensor carries f32 probs and
//! crate::sampling_params::SamplingParams supplies seq_seed in production.

use crate::device::{ComputeBackend, DeviceRuntime, DeviceTensor};
#[cfg(test)]
use crate::device::{CpuCompute, DeviceKind};
use crate::model_executor::layers::tilelang_ops::common::REJECTION_MAX_MASS;
use crate::sampling_params::SamplingParams;

/// SplitMix64 gamma.
pub const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// Placeholder token id used by MTP padding on some platforms.
pub const PAD_QUERY_INDEX: i32 = 998_244_353;

/// Python i64(x): interpret the unsigned literal as a signed int64 bit pattern.
fn as_i64(x: u64) -> i64 {
    x as i64
}

/// hash_to_uniform(seed): SplitMix64 finalizer scaled to [0, 1) with 53 bits.
pub fn hash_to_uniform(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(GOLDEN_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

/// Python combined seed: seq_seeds + (seq ^ (seq * (1 << 13))) where
/// seq = (3 * position + case) * GOLDEN_GAMMA, all in wrapping int64.
pub fn combined_seed(seq_seed: u64, sample_position: i32, is_nextn_predict: bool) -> u64 {
    let case = if is_nextn_predict { 1i64 } else { 0i64 };
    let seq = (as_i64(sample_position as i64 as u64)
        .wrapping_mul(3)
        .wrapping_add(case))
    .wrapping_mul(as_i64(GOLDEN_GAMMA)) as u64;
    seq_seed.wrapping_add(seq ^ seq.wrapping_mul(1 << 13))
}

/// Invert the fp64 CDF for one row. Returns the first column with cdf > target,
/// or 0 when no column qualifies (torch argmax of an all-false mask).
fn invert_cdf(probs: &[f32], uniform: f64) -> usize {
    let mut total = 0.0f64;
    for &p in probs {
        total += p as f64;
    }
    let target = uniform * total;
    let mut acc = 0.0f64;
    for (c, &p) in probs.iter().enumerate() {
        acc += p as f64;
        if acc > target && p > 0.0 {
            return c;
        }
    }
    0
}

/// random_sampling_ref: hash and fp64 cumsum, as in the Python reference.
pub fn random_sampling_ref(
    probs: &[f32],
    vocab_size: usize,
    seq_seeds: &[u64],
    sample_positions: &[i32],
    is_nextn_predict: bool,
) -> Result<Vec<i32>, String> {
    let rows = seq_seeds.len();
    if vocab_size == 0 || probs.len() != rows * vocab_size || sample_positions.len() != rows {
        return Err(format!(
            "random_sampling: expected probs [{rows}, {vocab_size}], seeds [{rows}] and positions [{rows}]"
        ));
    }
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let combined = combined_seed(seq_seeds[row], sample_positions[row], is_nextn_predict);
        let u = hash_to_uniform(combined);
        let col = invert_cdf(&probs[row * vocab_size..(row + 1) * vocab_size], u);
        out.push(col as i32);
    }
    Ok(out)
}

/// random_sampling: the production entry point. probs may be strided in Python;
/// Rust takes an explicit row-major vocab_size instead.
pub fn random_sampling(
    probs: &[f32],
    vocab_size: usize,
    seq_seeds: &[u64],
    sample_positions: &[i32],
    is_nextn_predict: bool,
) -> Result<Vec<i32>, String> {
    random_sampling_ref(
        probs,
        vocab_size,
        seq_seeds,
        sample_positions,
        is_nextn_predict,
    )
}

/// Sampling RNG mode: `Seed` uses Philox4x32-10, `Rng` uses caller-supplied test draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingMode {
    Seed,
    Rng,
}

/// CUDA/CPU test-only tiling and scale overrides for exhaustive RNG enumeration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplingDebugConfig {
    pub vocab_size: usize,
    pub threads: usize,
    pub bd: usize,
    pub scale_bits: u32,
}

impl Default for SamplingDebugConfig {
    fn default() -> Self {
        Self {
            vocab_size: 512,
            threads: 64,
            bd: 128,
            scale_bits: 14,
        }
    }
}

impl SamplingDebugConfig {
    pub fn new(
        vocab_size: usize,
        threads: usize,
        bd: usize,
        scale_bits: u32,
    ) -> Result<Self, String> {
        let cfg = Self {
            vocab_size,
            threads,
            bd,
            scale_bits,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 {
            return Err("SamplingDebugConfig: vocab_size must be > 0".to_string());
        }
        if !(32..=1024).contains(&self.threads) || !self.threads.is_power_of_two() {
            return Err(format!(
                "SamplingDebugConfig: threads {} must be a power of two in 32..=1024",
                self.threads
            ));
        }
        if self.bd == 0 || !self.bd.is_power_of_two() {
            return Err(format!(
                "SamplingDebugConfig: bd {} must be a positive power of two",
                self.bd
            ));
        }
        if !(1..=31).contains(&self.scale_bits) {
            return Err(format!(
                "SamplingDebugConfig: scale_bits {} must be in 1..=31",
                self.scale_bits
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn scale(&self) -> u64 {
        1u64 << self.scale_bits
    }
}

/// Default debug sampling config (`vocab_size=512, threads=64, bd=128, scale_bits=14`).
pub fn sampling_debug_config_tl() -> SamplingDebugConfig {
    SamplingDebugConfig::default()
}

/// Two-level sampling layout shared by ordinary, rejection, and fused sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplingConfig {
    pub vocab_size: usize,
    pub threads: usize,
    pub bd: usize,
    pub scale_bits: u32,
}

impl SamplingConfig {
    #[inline]
    pub fn acc_slots(&self) -> usize {
        self.bd
    }

    #[inline]
    pub fn n_chunks(&self) -> usize {
        (self.vocab_size + self.bd - 1) / self.bd
    }

    #[inline]
    pub fn n_slots(&self) -> usize {
        self.n_chunks()
    }

    #[inline]
    pub fn scale(&self) -> f64 {
        (1u64 << self.scale_bits) as f64
    }
}

/// Select group order and thread configuration matching `sampling_config_tl`.
pub fn sampling_config_tl(
    vocab_size: usize,
    debug_config: Option<&SamplingDebugConfig>,
) -> Result<SamplingConfig, String> {
    if vocab_size == 0 {
        return Err("sampling_config_tl: vocab_size must be > 0".to_string());
    }
    if let Some(cfg) = debug_config {
        cfg.validate()?;
        if cfg.vocab_size != vocab_size {
            return Err(format!(
                "sampling_config_tl: vocab_size {vocab_size} != debug_config.vocab_size {}",
                cfg.vocab_size
            ));
        }
        return Ok(SamplingConfig {
            vocab_size,
            threads: cfg.threads,
            bd: cfg.bd,
            scale_bits: cfg.scale_bits,
        });
    }
    if vocab_size >= 8192 {
        Ok(SamplingConfig {
            vocab_size,
            threads: 256,
            bd: 2048,
            scale_bits: 31,
        })
    } else {
        let bd = vocab_size.next_power_of_two();
        Ok(SamplingConfig {
            vocab_size,
            threads: bd.clamp(32, 128),
            bd,
            scale_bits: 31,
        })
    }
}

/// Scale fp32 probabilities by `2^scale_bits`, floor, and clamp to `[0, i32::MAX]`.
pub fn float_to_fixed_ref(probs: &[f32], scale_bits: u32) -> Vec<i64> {
    assert!(
        (1..=31).contains(&scale_bits),
        "float_to_fixed_ref: scale_bits {scale_bits} must be in 1..=31"
    );
    let scale = (1u64 << scale_bits) as f64;
    let max_val = i32::MAX as f64;
    probs
        .iter()
        .map(|&p| {
            if p.is_nan() {
                0
            } else {
                ((p as f64) * scale).floor().clamp(0.0, max_val) as i64
            }
        })
        .collect()
}

/// Emulate cuRAND `Philox4_32_10` returning four consecutive `u32` words.
pub fn philox4x32_ref(seed: u64, seq: i64, counter: u64) -> [u32; 4] {
    let mut c0 = (counter & 0xFFFF_FFFF) as u32;
    let mut c1 = (counter >> 32) as u32;
    let seq_u = seq as u64;
    let mut c2 = (seq_u & 0xFFFF_FFFF) as u32;
    let mut c3 = (seq_u >> 32) as u32;
    let mut k0 = (seed & 0xFFFF_FFFF) as u32;
    let mut k1 = (seed >> 32) as u32;
    for _ in 0..10 {
        let m0 = (c0 as u64).wrapping_mul(0xD251_1F53);
        let m1 = (c2 as u64).wrapping_mul(0xCD9E_8D57);
        let nc0 = ((m1 >> 32) as u32) ^ c1 ^ k0;
        let nc1 = m1 as u32;
        let nc2 = ((m0 >> 32) as u32) ^ c3 ^ k1;
        let nc3 = m0 as u32;
        c0 = nc0;
        c1 = nc1;
        c2 = nc2;
        c3 = nc3;
        k0 = k0.wrapping_add(0x9E37_79B9);
        k1 = k1.wrapping_add(0xBB67_AE85);
    }
    [c0, c1, c2, c3]
}

/// Reproduce unbiased 64-bit rejection-modulo draws in `[0, mass)` using
/// `seq = sample_position * 3 + 2` with Philox4_32_10.
pub fn rejection_target_ref(mass: i64, seq_seed: u64, sample_position: i32) -> i64 {
    assert!(mass > 0, "rejection_target_ref: mass must be > 0, got {mass}");
    let m = mass as u64;
    let cutoff = (u64::MAX / m) * m;
    let seq = (sample_position as i64).wrapping_mul(3).wrapping_add(2);
    let mut attempt = 0u64;
    let mut words = [0u32; 4];
    loop {
        if attempt % 2 == 0 {
            words = philox4x32_ref(seq_seed, seq, attempt / 2);
        }
        let offset = ((attempt % 2) * 2) as usize;
        let draw = ((words[offset] as u64) << 32) | (words[offset + 1] as u64);
        if draw < cutoff {
            return (draw % m) as i64;
        }
        attempt += 1;
    }
}

/// Exact integer rejection sampling reference matching `rejection_sampling_ref`.
#[allow(clippy::too_many_arguments)]
pub fn rejection_sampling_ref(
    probs: &[f32],
    draft_probs: &[f32],
    vocab_size: usize,
    draft_token_ids: &[i32],
    seq_seeds: &[u64],
    sample_positions: Option<&[i32]>,
    draft_outside_mass: Option<&[u32]>,
    mode: SamplingMode,
    debug_config: Option<&SamplingDebugConfig>,
) -> Result<Vec<i32>, String> {
    let n = draft_token_ids.len();
    if vocab_size == 0 {
        return Err("rejection_sampling: vocab_size must be > 0".to_string());
    }
    if probs.len() != n * vocab_size || draft_probs.len() != n * vocab_size || seq_seeds.len() != n {
        return Err(format!(
            "rejection_sampling: expected probs/draft [{n}, {vocab_size}], draft_token_ids [{n}], seq_seeds [{n}]"
        ));
    }
    if mode == SamplingMode::Seed && sample_positions.map_or(true, |p| p.len() != n) {
        return Err("rejection_sampling: sample_positions required in Seed mode".to_string());
    }
    if let Some(om) = draft_outside_mass {
        if om.len() != n {
            return Err("rejection_sampling: draft_outside_mass length mismatch".to_string());
        }
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let cfg = sampling_config_tl(vocab_size, debug_config)?;
    let groups = cfg.acc_slots();
    let n_chunks = (vocab_size + groups - 1) / groups;
    let slots = n_chunks.next_power_of_two();
    let size = groups * slots;
    let has_outside = draft_outside_mass.is_some();
    let tree_size = size * if has_outside { 2 } else { 1 };
    let levels = tree_size.trailing_zeros() as usize;

    let mut out = Vec::with_capacity(n);
    let mut heights = vec![0i64; size + 1 + usize::from(has_outside)];

    for row in 0..n {
        let p = float_to_fixed_ref(
            &probs[row * vocab_size..(row + 1) * vocab_size],
            cfg.scale_bits,
        );
        let q = float_to_fixed_ref(
            &draft_probs[row * vocab_size..(row + 1) * vocab_size],
            cfg.scale_bits,
        );
        let outside = draft_outside_mass.map(|v| v[row] as i64).unwrap_or(0);
        let zp: i64 = p.iter().sum();
        let zq: i64 = q.iter().sum::<i64>() + outside;
        if !(0 < zp && zp <= REJECTION_MAX_MASS && 0 < zq && zq <= REJECTION_MAX_MASS) {
            return Err(format!(
                "rejection_sampling: row {row} masses out of (0, {REJECTION_MAX_MASS}]: zp={zp}, zq={zq}"
            ));
        }

        let x = draft_token_ids[row];
        if x < -1 || (x >= 0 && (x as usize) >= vocab_size) {
            return Err(format!(
                "rejection_sampling: draft token {x} out of range [-1, {vocab_size})"
            ));
        }

        let p_star = zq * if x < 0 { 0 } else { p[x as usize] };
        let q_star = zp * if x < 0 { outside } else { q[x as usize] };
        if q_star <= 0 {
            return Err(format!(
                "rejection_sampling: candidate draft weight must be positive at row {row} (q_star={q_star})"
            ));
        }

        let s = match mode {
            SamplingMode::Seed => {
                let pos = sample_positions.expect("checked above")[row];
                rejection_target_ref(q_star, seq_seeds[row], pos)
            }
            SamplingMode::Rng => {
                let draw = seq_seeds[row] as i64;
                if !(0 <= draw && draw < q_star) {
                    return Err(format!(
                        "rejection_sampling: rng draw {draw} out of [0, {q_star}) at row {row}"
                    ));
                }
                draw
            }
        };

        if s < p_star {
            out.push(x);
            continue;
        }

        // Build ordered prefix differences: heights[0] = 0, heights[t+1] = zq * cum_p - zp * cum_q,
        // and optional trailing 0 at heights[size + 1] for the virtual outside leaf.
        heights[0] = 0;
        let mut cum_p = 0i64;
        let mut cum_q = 0i64;
        for t in 0..size {
            let orig = (t % slots) * groups + (t / slots);
            if orig < vocab_size {
                cum_p += p[orig];
                cum_q += q[orig];
            }
            heights[t + 1] = zq * cum_p - zp * cum_q;
        }
        if has_outside {
            heights[size + 1] = 0;
        }

        let leaf = if x < 0 {
            size
        } else {
            let xu = x as usize;
            (xu % groups) * slots + (xu / groups)
        };
        let h = heights[leaf + 1] + (s - p_star);
        let mut lo = leaf;
        let mut hi = leaf + 1;
        let mut found = false;
        for level in 0..levels {
            let width = 1usize << level;
            let left = (leaf / (2 * width)) * (2 * width);
            let is_left = (leaf & width) == 0;
            let outer = if is_left { left + 2 * width } else { left };
            let endpoint = heights[outer.min(heights.len() - 1)];
            let matched = if is_left { endpoint > h } else { endpoint <= h };
            if matched {
                lo = if is_left { left + width } else { left };
                hi = if is_left { left + 2 * width } else { left + width };
                found = true;
                break;
            }
        }
        if !found {
            return Err("rejection_sampling: failed to find paired interval".to_string());
        }
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            let endpoint = heights[mid.min(heights.len() - 1)];
            if endpoint > h {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let selected = (lo / slots) + (lo % slots) * groups;
        out.push(selected as i32);
    }

    Ok(out)
}

/// Production entry point for exact integer rejection sampling.
#[allow(clippy::too_many_arguments)]
pub fn rejection_sampling(
    probs: &[f32],
    draft_probs: &[f32],
    vocab_size: usize,
    draft_token_ids: &[i32],
    seq_seeds: &[u64],
    sample_positions: Option<&[i32]>,
    draft_outside_mass: Option<&[u32]>,
    mode: SamplingMode,
    debug_config: Option<&SamplingDebugConfig>,
) -> Result<Vec<i32>, String> {
    rejection_sampling_ref(
        probs,
        draft_probs,
        vocab_size,
        draft_token_ids,
        seq_seeds,
        sample_positions,
        draft_outside_mass,
        mode,
        debug_config,
    )
}

/// Typed stand-in for ops.random_sampling_tl(vocab_size, is_nextn_predict).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomSamplingKernel {
    pub vocab_size: usize,
    pub is_nextn_predict: bool,
}

impl RandomSamplingKernel {
    pub fn call(
        &self,
        probs: &[f32],
        seq_seeds: &[u64],
        sample_positions: &[i32],
        out: &mut [i32],
    ) -> Result<(), String> {
        let got = random_sampling(
            probs,
            self.vocab_size,
            seq_seeds,
            sample_positions,
            self.is_nextn_predict,
        )?;
        if out.len() != got.len() {
            return Err(format!(
                "random_sampling kernel: expected out[{}], got {}",
                got.len(),
                out.len()
            ));
        }
        out.copy_from_slice(&got);
        Ok(())
    }

    pub fn call_tensor(
        &self,
        probs: &DeviceTensor,
        seq_seeds: &[u64],
        sample_positions: &[i32],
    ) -> Result<DeviceTensor, String> {
        if probs.shape.len() != 2 || probs.shape[1] != self.vocab_size {
            return Err(format!(
                "random_sampling kernel: unexpected shape {:?}",
                probs.shape
            ));
        }
        let out = random_sampling(
            &probs.data,
            self.vocab_size,
            seq_seeds,
            sample_positions,
            self.is_nextn_predict,
        )?;
        DeviceTensor::new(vec![out.len()], out.iter().map(|&v| v as f32).collect())
    }
}

/// ops.random_sampling_tl(vocab_size, is_nextn_predict) factory.
pub fn random_sampling_tl(
    vocab_size: usize,
    is_nextn_predict: bool,
) -> Result<RandomSamplingKernel, String> {
    if vocab_size == 0 {
        return Err("random_sampling_tl: vocab_size must be positive".to_string());
    }
    Ok(RandomSamplingKernel {
        vocab_size,
        is_nextn_predict,
    })
}

/// _seeds(n, seed): seed + arange(n), as uint64.
pub fn seeds(n: usize, seed: u64) -> Vec<u64> {
    (0..n as u64).map(|i| seed.wrapping_add(i)).collect()
}

/// _pos(n): zero sample positions.
pub fn positions(n: usize) -> Vec<i32> {
    vec![0; n]
}

/// Seeds sourced from crate::sampling_params (Python passes seq_seed per request).
pub fn seeds_from_sampling_params(params: &[SamplingParams]) -> Vec<u64> {
    params.iter().map(|p| p.seq_seed).collect()
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): random_sampling needs a {:?} TileLang kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

/// Backend-aware entry point.
pub fn random_sampling_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    probs: &[f32],
    vocab_size: usize,
    seq_seeds: &[u64],
    sample_positions: &[i32],
    is_nextn_predict: bool,
) -> Result<Vec<i32>, String> {
    ensure_cpu(compute)?;
    random_sampling(
        probs,
        vocab_size,
        seq_seeds,
        sample_positions,
        is_nextn_predict,
    )
}

/// Same through a DeviceRuntime; the output tensor uses the crate f32 carrier.
pub fn random_sampling_with_runtime(
    runtime: &DeviceRuntime,
    probs: &DeviceTensor,
    seq_seeds: &[u64],
    sample_positions: &[i32],
    is_nextn_predict: bool,
) -> Result<DeviceTensor, String> {
    ensure_cpu(runtime.compute.as_ref())?;
    let kernel = random_sampling_tl(probs.cols(), is_nextn_predict)?;
    kernel.call_tensor(probs, seq_seeds, sample_positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normalize(rows: Vec<Vec<f64>>) -> Vec<f32> {
        let vocab = rows[0].len();
        let nrows = rows.len();
        let mut out = Vec::new();
        for row in rows {
            let sum: f64 = row.iter().sum();
            for v in row {
                out.push((v / sum) as f32);
            }
        }
        assert_eq!(out.len(), nrows * vocab);
        out
    }

    #[test]
    fn splitmix64_matches_known_vectors() {
        // SplitMix64 of seed 0: 0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4.
        let mut z = 0u64.wrapping_add(GOLDEN_GAMMA);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let first = z ^ (z >> 31);
        assert_eq!(first, 0xE220_A839_7B1D_CDAF);
        let u = hash_to_uniform(0);
        assert!(u >= 0.0 && u < 1.0);
        assert_eq!(u, (first >> 11) as f64 * (1.0 / ((1u64 << 53) as f64)));
    }

    #[test]
    fn combined_seed_is_position_and_case_dependent() {
        assert_eq!(combined_seed(0, 0, false), 0);
        assert_ne!(combined_seed(1234, 0, false), combined_seed(5678, 0, false));
        assert_ne!(combined_seed(1234, 0, false), combined_seed(1234, 1, false));
        assert_ne!(combined_seed(1234, 0, false), combined_seed(1234, 0, true));
    }

    #[test]
    fn degenerate_rows_sample_the_only_nonzero_column() {
        let vocab = 16;
        let mut probs = vec![0.0f32; 4 * vocab];
        probs[3] = 1.0;
        probs[vocab + 7] = 0.5;
        probs[2 * vocab + 2] = 1e-9;
        probs[3 * vocab + 5] = 1e-4;
        for seed in [1u64, 42, 1234] {
            let out =
                random_sampling(&probs, vocab, &seeds(4, seed), &positions(4), false).unwrap();
            assert_eq!(out, vec![3, 7, 2, 5], "seed={seed}");
        }
    }

    #[test]
    fn determinism_batch_invariance_and_nextn_case() {
        let vocab = 32;
        let rows: Vec<Vec<f64>> = (0..12)
            .map(|r| {
                (0..vocab)
                    .map(|c| 1.0 / (1.0 + ((c + r) % 7) as f64))
                    .collect()
            })
            .collect();
        let probs = normalize(rows);
        let seq_seeds = seeds(12, 1234);
        let pos = vec![0i32; 12];
        let out = random_sampling(&probs, vocab, &seq_seeds, &pos, false).unwrap();
        assert_eq!(
            out,
            random_sampling(&probs, vocab, &seq_seeds, &pos, false).unwrap()
        );
        assert_eq!(
            out,
            random_sampling_ref(&probs, vocab, &seq_seeds, &pos, false).unwrap()
        );
        assert_ne!(
            out,
            random_sampling(&probs, vocab, &seeds(12, 5678), &pos, false).unwrap()
        );
        // Row order must not change the sampled column of a given seed.
        let perm: Vec<usize> = (0..12).rev().collect();
        let p2: Vec<f32> = perm
            .iter()
            .flat_map(|&i| probs[i * vocab..(i + 1) * vocab].to_vec())
            .collect();
        let s2: Vec<u64> = perm.iter().map(|&i| seq_seeds[i]).collect();
        let q2: Vec<i32> = perm.iter().map(|&i| pos[i]).collect();
        let out2 = random_sampling(&p2, vocab, &s2, &q2, false).unwrap();
        for (k, &i) in perm.iter().enumerate() {
            assert_eq!(out2[k], out[i]);
        }
        // Nonzero sample positions and the nextn case change the hash input.
        let pos2: Vec<i32> = (0..12).map(|i| i % 7).collect();
        assert_ne!(
            out,
            random_sampling(&probs, vocab, &seq_seeds, &pos2, false).unwrap()
        );
        assert_ne!(
            out,
            random_sampling(&probs, vocab, &seq_seeds, &pos, true).unwrap()
        );
    }

    #[test]
    fn zero_probability_columns_are_never_sampled() {
        let vocab = 64;
        let mut probs = vec![0.0f32; 8 * vocab];
        for r in 0..8 {
            for c in 0..16 {
                probs[r * vocab + c] = (c + 1) as f32;
            }
        }
        let out = random_sampling(&probs, vocab, &seeds(8, 7), &positions(8), false).unwrap();
        for (r, &c) in out.iter().enumerate() {
            assert!(
                (c as usize) < 16,
                "row {r} sampled zero-probability column {c}"
            );
            assert!(probs[r * vocab + c as usize] > 0.0);
        }
    }

    #[test]
    fn kernel_factory_and_device_plumbing() {
        let k = random_sampling_tl(8, true).unwrap();
        assert!(k.is_nextn_predict);
        let probs = vec![0.125f32; 16];
        let mut out = vec![0i32; 2];
        k.call(&probs, &seeds(2, 3), &positions(2), &mut out)
            .unwrap();
        assert_eq!(
            out,
            random_sampling(&probs, 8, &seeds(2, 3), &positions(2), true).unwrap()
        );
        assert!(random_sampling_tl(0, false).is_err());
        let t = DeviceTensor::new(vec![2, 8], probs.clone()).unwrap();
        let rt = DeviceRuntime::cpu();
        let got = random_sampling_with_runtime(&rt, &t, &seeds(2, 3), &positions(2), true).unwrap();
        assert_eq!(got.shape, vec![2]);
        assert!(
            random_sampling_on(&CpuCompute, &probs, 8, &seeds(2, 3), &positions(2), false).is_ok()
        );
        let gpu = DeviceRuntime::for_kind(DeviceKind::Ascend);
        assert!(
            random_sampling_with_runtime(&gpu, &t, &seeds(2, 3), &positions(2), false)
                .unwrap_err()
                .contains("FIXME(gpu)")
        );
    }

    #[test]
    fn seeds_come_from_sampling_params() {
        let a = SamplingParams::builder()
            .seq_seed(Some(99))
            .build()
            .unwrap();
        let b = SamplingParams::builder()
            .seq_seed(Some(100))
            .build()
            .unwrap();
        assert_eq!(seeds_from_sampling_params(&[a, b]), vec![99, 100]);
    }

    #[test]
    fn malformed_inputs_are_rejected() {
        assert!(random_sampling(&[1.0], 2, &[0], &[0], false).is_err());
        assert!(random_sampling(&[1.0, 1.0], 2, &[0, 1], &[0], false).is_err());
        let mut out = vec![0i32; 2];
        assert!(random_sampling_tl(2, false)
            .unwrap()
            .call(&[1.0, 1.0], &[0], &[0], &mut out)
            .is_err());
    }

    #[test]
    fn sampling_config_and_debug_config_match_upstream() {
        let dbg = sampling_debug_config_tl();
        assert_eq!(dbg.vocab_size, 512);
        assert_eq!(dbg.threads, 64);
        assert_eq!(dbg.bd, 128);
        assert_eq!(dbg.scale_bits, 14);
        assert_eq!(dbg.scale(), 16384);
        assert!(SamplingDebugConfig::new(512, 16, 128, 14).is_err());
        assert!(SamplingDebugConfig::new(512, 64, 100, 14).is_err());
        assert!(SamplingDebugConfig::new(512, 64, 128, 32).is_err());

        let small = sampling_config_tl(100, None).unwrap();
        assert_eq!(small.bd, 128);
        assert_eq!(small.acc_slots(), 128);
        assert_eq!(small.threads, 128);
        assert_eq!(small.scale_bits, 31);

        let tiny = sampling_config_tl(8, None).unwrap();
        assert_eq!(tiny.bd, 8);
        assert_eq!(tiny.threads, 32);

        let large = sampling_config_tl(129280, None).unwrap();
        assert_eq!(large.bd, 2048);
        assert_eq!(large.threads, 256);
        assert_eq!(large.scale_bits, 31);
    }

    #[test]
    fn philox_and_rejection_target_are_deterministic_and_bounded() {
        let w1 = philox4x32_ref(0x1234_5678_9ABC_DEF0, 5, 0);
        let w2 = philox4x32_ref(0x1234_5678_9ABC_DEF0, 5, 0);
        assert_eq!(w1, w2);
        assert_ne!(w1, philox4x32_ref(0x1234_5678_9ABC_DEF0, 5, 1));
        assert_ne!(w1, philox4x32_ref(0x1234_5678_9ABC_DEF0, 8, 0));

        for mass in [1i64, 7, 1_000_000_007, REJECTION_MAX_MASS] {
            let draw = rejection_target_ref(mass, 42, -3);
            assert!(0 <= draw && draw < mass, "draw={draw} out of [0, {mass})");
        }
    }

    #[test]
    fn rejection_sampling_exhaustive_preserves_target_and_outside_mass() {
        let cfg = SamplingDebugConfig::new(8, 32, 4, 4).unwrap(); // scale = 16
        let p = [3.0 / 16.0, 5.0 / 16.0, 0.0, 2.0 / 16.0, 0.0, 0.0, 4.0 / 16.0, 0.0];
        let q = [1.0 / 16.0, 2.0 / 16.0, 4.0 / 16.0, 0.0, 3.0 / 16.0, 0.0, 1.0 / 16.0, 0.0];
        let outside = 5u32; // zq = 11 + 5 = 16, zp = 14
        let p_fixed = float_to_fixed_ref(&p, cfg.scale_bits);
        let q_fixed = float_to_fixed_ref(&q, cfg.scale_bits);
        let zp: i64 = p_fixed.iter().sum();
        let zq: i64 = q_fixed.iter().sum::<i64>() + outside as i64;
        assert_eq!(zp, 14);
        assert_eq!(zq, 16);

        let mut total_counts = vec![0i64; cfg.vocab_size];
        let mut total_rejected = 0i64;
        let mut candidates_table: Vec<(i32, i64)> = q_fixed
            .iter()
            .enumerate()
            .filter(|(_, &w)| w > 0)
            .map(|(t, &w)| (t as i32, w))
            .collect();
        candidates_table.push((-1, outside as i64));

        for &(token, qx) in &candidates_table {
            let limit = (zp * qx) as usize;
            let p_batch = p.repeat(limit);
            let q_batch = q.repeat(limit);
            let cand_batch = vec![token; limit];
            let rng_batch: Vec<u64> = (0..limit as u64).collect();
            let outside_batch = vec![outside; limit];
            let out = rejection_sampling(
                &p_batch,
                &q_batch,
                cfg.vocab_size,
                &cand_batch,
                &rng_batch,
                None,
                Some(&outside_batch),
                SamplingMode::Rng,
                Some(&cfg),
            )
            .unwrap();
            let mut accepted = 0i64;
            for &sel in &out {
                total_counts[sel as usize] += 1;
                if token >= 0 && sel == token {
                    accepted += 1;
                }
            }
            if token >= 0 {
                assert_eq!(accepted, (zq * p_fixed[token as usize]).min(limit as i64));
            } else {
                assert_eq!(accepted, 0);
            }
            total_rejected += limit as i64 - accepted;
        }

        let expected_counts: Vec<i64> = p_fixed.iter().map(|&w| w * zq).collect();
        assert_eq!(total_counts, expected_counts);
        let expected_rejected = zp * zq
            - p_fixed
                .iter()
                .zip(q_fixed.iter())
                .map(|(&pw, &qw)| (pw * zq).min(qw * zp))
                .sum::<i64>();
        assert_eq!(total_rejected, expected_rejected);
    }

    #[test]
    fn rejection_sampling_enforces_max_mass() {
        let probs = [1.0f32, 0.0, 0.0, 0.0];
        let draft = [1.0f32, 0.0, 0.0, 0.0];
        // zp = i32::MAX = 2_147_483_647 <= REJECTION_MAX_MASS (3e9), ok.
        assert!(rejection_sampling(
            &probs,
            &draft,
            4,
            &[0],
            &[123],
            Some(&[0]),
            None,
            SamplingMode::Seed,
            None,
        )
        .is_ok());

        // Four entries of 1.0 give zp = 4 * i32::MAX > REJECTION_MAX_MASS.
        let big = [1.0f32, 1.0, 1.0, 1.0];
        let err = rejection_sampling(
            &big,
            &big,
            4,
            &[0],
            &[123],
            Some(&[0]),
            None,
            SamplingMode::Seed,
            None,
        )
        .unwrap_err();
        assert!(err.contains("3000000000"), "{err}");
    }
}
