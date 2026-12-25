//! Pure-Rust, zero-dependency dtype codecs and `const`-initialized lookup tables.
//!
//! Centralizes BF16, IEEE-754 F16, FP8 (`float8_e4m3fn`), UE8M0 (`float8_e8m0`), and
//! NF4 block-32 scalar and batch slice decoders/encoders so weight loading, CPU reference paths,
//! and CUDA fallback paths share identical, bit-accurate numerical semantics without
//! runtime `powi()` calls.

/// Precomputed 65,536-entry IEEE-754 binary16 -> `f32` lookup table (256 KiB `.rodata`).
pub static F16_LUT: [f32; 65_536] = build_f16_lut();

/// Precomputed 256-entry NVIDIA/OCP `float8_e4m3fn` -> `f32` lookup table (1 KiB `.rodata`).
pub static FP8_E4M3_LUT: [f32; 256] = build_fp8_e4m3_lut();

/// Precomputed 256-entry `float8_e8m0` (UE8M0) -> `f32` lookup table (1 KiB `.rodata`).
pub static UE8M0_LUT: [f32; 256] = build_ue8m0_lut();

// Reference constants allow `const fn` decoders to index `.rodata` without
// copying the backing array onto the stack under `opt-level = 0`.
const F16_LUT_REF: &[f32; 65_536] = &build_f16_lut();
const FP8_E4M3_LUT_REF: &[f32; 256] = &build_fp8_e4m3_lut();
const UE8M0_LUT_REF: &[f32; 256] = &build_ue8m0_lut();

/// `const fn` reference decoder for IEEE-754 binary16 (`u16`) -> `f32`.
///
/// Preserves `+-0.0`, subnormals (`exp = -14`), `+-inf`, and quiet NaN payloads.
#[inline]
pub const fn f16_bits_to_f32_const(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^s * mant * 2^-24 = (-1)^s * (mant / 2^10) * 2^-14.
        let mut m = mant;
        let mut biased_exp = 127u32 - 14u32; // 113
        while (m & 0x0400) == 0 {
            m <<= 1;
            biased_exp -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (biased_exp << 23) | (m << 13));
    }

    if exp == 0x1F {
        let f_mant = if mant != 0 {
            (mant << 13) | 0x0040_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }

    let biased_exp = exp + (127 - 15);
    f32::from_bits(sign | (biased_exp << 23) | (mant << 13))
}

/// `const fn` reference decoder for `float8_e4m3fn` (`u8`) -> `f32`.
///
/// Format: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no Inf;
/// `0x7F` (`+NaN`) and `0xFF` (`-NaN`) map to quiet `NaN`; `-0.0` (`0x80`) is preserved.
#[inline]
pub const fn fp8_e4m3_to_f32_const(byte: u8) -> f32 {
    let sign = ((byte & 0x80) as u32) << 24;
    let exp = ((byte >> 3) & 0x0F) as u32;
    let mant = (byte & 0x07) as u32;

    if exp == 0x0F && mant == 0x07 {
        return f32::from_bits(sign | 0x7FC0_0000);
    }

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^s * (mant / 8) * 2^-6.
        let mut m = mant;
        let mut biased_exp = 127u32 - 6u32; // 121
        while (m & 0x08) == 0 {
            m <<= 1;
            biased_exp -= 1;
        }
        m &= 0x07;
        return f32::from_bits(sign | (biased_exp << 23) | (m << 20));
    }

    let biased_exp = exp + (127 - 7);
    f32::from_bits(sign | (biased_exp << 23) | (mant << 20))
}

/// `const fn` reference decoder for UE8M0 (`u8`) -> `f32`.
///
/// Exact match to `2.0f32.powi(bits as i32 - 127)`:
/// - `0` -> `2^-127` (`f32::from_bits(0x0040_0000)`, subnormal)
/// - `1..=254` -> `2^(bits - 127)` (`f32::from_bits((bits as u32) << 23)`)
/// - `255` -> `+inf` (`f32::INFINITY`, `0x7F80_0000`)
#[inline]
pub const fn ue8m0_to_f32_const(byte: u8) -> f32 {
    if byte == 0 {
        f32::from_bits(0x0040_0000)
    } else if byte == 255 {
        f32::from_bits(0x7F80_0000)
    } else {
        f32::from_bits((byte as u32) << 23)
    }
}

const fn build_f16_lut() -> [f32; 65_536] {
    let mut lut = [0.0f32; 65_536];
    let mut i = 0usize;
    while i < 65_536 {
        lut[i] = f16_bits_to_f32_const(i as u16);
        i += 1;
    }
    lut
}

const fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = fp8_e4m3_to_f32_const(i as u8);
        i += 1;
    }
    lut
}

const fn build_ue8m0_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = ue8m0_to_f32_const(i as u8);
        i += 1;
    }
    lut
}

/// Decode a single IEEE/Google `bfloat16` (`u16`) to `f32`.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Decode a single IEEE-754 binary16 (`u16`) to `f32` via [`F16_LUT`].
#[inline]
pub const fn f16_to_f32(bits: u16) -> f32 {
    F16_LUT_REF[bits as usize]
}

/// Decode a single `float8_e4m3fn` (`u8`) to `f32` via [`FP8_E4M3_LUT`].
#[inline]
pub const fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    FP8_E4M3_LUT_REF[byte as usize]
}

/// Decode a single UE8M0 (`u8`) scale factor to `f32` via [`UE8M0_LUT`].
#[inline]
pub const fn ue8m0_to_f32(byte: u8) -> f32 {
    UE8M0_LUT_REF[byte as usize]
}

/// Encode an `f32` to `bfloat16` (`u16`) using round-to-nearest-even (RNE).
///
/// `NaN` encodes to canonical quiet `0x7FC0`; `+-0.0` and `+-inf` are preserved.
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7FC0;
    }
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Encode an `f32` to IEEE-754 binary16 (`u16`) using round-to-nearest-even (RNE).
///
/// `NaN` encodes to the canonical quiet `0x7E00`; `+-inf` and the sign of `+-0.0` are
/// preserved. Magnitudes past the RNE overflow threshold encode to `+-inf`; tiny
/// magnitudes round to subnormals or signed zero.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7E00;
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00;
    }
    if exp == 0 {
        // Zero or an f32 subnormal: far below the F16 rounding threshold.
        return sign;
    }
    let e = exp - 127;
    if e >= 16 {
        return sign | 0x7C00;
    }
    if e >= -14 {
        let mut exp16 = (e + 15) as u16;
        let mut mant16 = (mant >> 13) as u16;
        let rem = mant & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && mant16 & 1 == 1) {
            mant16 += 1;
            if mant16 == 0x0400 {
                mant16 = 0;
                exp16 += 1;
            }
        }
        return sign | (exp16 << 10) | mant16;
    }
    if e <= -26 {
        return sign;
    }
    // Subnormal: round the 24-bit significand to a multiple of 2^-24.
    let significand = mant | 0x0080_0000;
    let shift = (-e - 1) as u32;
    let mut result = significand >> shift;
    let rem = significand & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && result & 1 == 1) {
        result += 1;
    }
    sign | result as u16
}

/// Encode an `f32` to `float8_e4m3fn` (`u8`), saturating to `+-448.0`.
#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs = val.abs().min(448.0);
    if abs == 0.0 {
        return sign;
    }
    if abs < 2.0f32.powi(-6) {
        let m = (abs / 2.0f32.powi(-9)).round_ties_even();
        if m >= 8.0 {
            return sign | 0x08;
        }
        return sign | (m.max(0.0) as u8);
    }
    let exp_unbiased = abs.log2().floor() as i32;
    let exp_biased = (exp_unbiased + 7).clamp(1, 15);
    let step = 2.0f32.powi(exp_biased - 7);
    let mant = ((abs / step - 1.0) * 8.0).round_ties_even();
    let (final_exp, final_mant) = if mant >= 8.0 {
        if exp_biased == 15 {
            (15, 6)
        } else {
            (exp_biased + 1, 0)
        }
    } else {
        (exp_biased, mant.clamp(0.0, 7.0) as u8)
    };
    if final_exp == 15 && final_mant == 7 {
        return sign | (15 << 3) | 6;
    }
    sign | ((final_exp as u8) << 3) | final_mant
}

/// Decode little-endian `BF16` bytes (`src.len() == dst.len() * 2`) into `dst`.
pub fn decode_bf16_slice_into(src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let expected = dst
        .len()
        .checked_mul(2)
        .ok_or_else(|| "BF16 byte length overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "BF16 slice length mismatch: got {} bytes for {} f32 elements",
            src.len(),
            dst.len()
        ));
    }
    let (chunks, _) = src.as_chunks::<2>();
    for (chunk, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = bf16_to_f32(u16::from_le_bytes(*chunk));
    }
    Ok(())
}

/// Decode little-endian IEEE `F16` bytes (`src.len() == dst.len() * 2`) into `dst`.
pub fn decode_f16_slice_into(src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let expected = dst
        .len()
        .checked_mul(2)
        .ok_or_else(|| "F16 byte length overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "F16 slice length mismatch: got {} bytes for {} f32 elements",
            src.len(),
            dst.len()
        ));
    }
    let (chunks, _) = src.as_chunks::<2>();
    for (chunk, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = F16_LUT[u16::from_le_bytes(*chunk) as usize];
    }
    Ok(())
}

/// Decode `UE8M0` scale bytes (`src.len() == dst.len()`) into `dst`.
pub fn decode_ue8m0_slice_into(src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    if src.len() != dst.len() {
        return Err(format!(
            "UE8M0 slice length mismatch: got {} bytes for {} f32 elements",
            src.len(),
            dst.len()
        ));
    }
    for (&byte, out) in src.iter().zip(dst.iter_mut()) {
        *out = UE8M0_LUT[byte as usize];
    }
    Ok(())
}

/// Decode `F8_E4M3` bytes (`src.len() == dst.len()`) and apply 1D/scalar/elementwise scales.
///
/// Scaling rules:
/// - `scales.len() == 1`: uniform scalar multiplier `scales[0]` (also valid when `src.is_empty()`).
/// - `scales.len() == src.len()`: per-element multiplier `scales[i]` (also allows `scales.is_empty()` when `src.is_empty()`).
/// - `1 < scales.len() < src.len()`: chunked 1D blocks of size `src.len().div_ceil(scales.len())`.
/// - `scales.is_empty()` when `!src.is_empty()`, or `scales.len() > src.len()` when `scales.len() != 1`: returns `Err`.
pub fn decode_fp8_scaled_into(src: &[u8], scales: &[f32], dst: &mut [f32]) -> Result<(), String> {
    if src.len() != dst.len() {
        return Err(format!(
            "FP8 slice length mismatch: got {} bytes for {} f32 elements",
            src.len(),
            dst.len()
        ));
    }
    if scales.is_empty() {
        if src.is_empty() {
            return Ok(());
        }
        return Err("FP8 scale slice cannot be empty for non-empty input".to_string());
    }
    if scales.len() != 1 && scales.len() > src.len() {
        return Err(format!(
            "FP8 scale length mismatch: got {} scales for {} elements",
            scales.len(),
            src.len()
        ));
    }
    if src.is_empty() {
        return Ok(());
    }
    if scales.len() == 1 {
        decode_fp8_uniform_scale_unrolled(src, scales[0], dst);
    } else if scales.len() == src.len() {
        let (src_chunks, src_rem) = src.as_chunks::<8>();
        let (sc_chunks, sc_rem) = scales.as_chunks::<8>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
        for ((sb, ss), db) in src_chunks
            .iter()
            .zip(sc_chunks.iter())
            .zip(dst_chunks.iter_mut())
        {
            db[0] = FP8_E4M3_LUT[sb[0] as usize] * ss[0];
            db[1] = FP8_E4M3_LUT[sb[1] as usize] * ss[1];
            db[2] = FP8_E4M3_LUT[sb[2] as usize] * ss[2];
            db[3] = FP8_E4M3_LUT[sb[3] as usize] * ss[3];
            db[4] = FP8_E4M3_LUT[sb[4] as usize] * ss[4];
            db[5] = FP8_E4M3_LUT[sb[5] as usize] * ss[5];
            db[6] = FP8_E4M3_LUT[sb[6] as usize] * ss[6];
            db[7] = FP8_E4M3_LUT[sb[7] as usize] * ss[7];
        }
        for ((&b, &s), out) in src_rem.iter().zip(sc_rem.iter()).zip(dst_rem.iter_mut()) {
            *out = FP8_E4M3_LUT[b as usize] * s;
        }
    } else {
        let chunk = src.len().div_ceil(scales.len()).max(1);
        for (block_idx, (src_chunk, dst_chunk)) in
            src.chunks(chunk).zip(dst.chunks_mut(chunk)).enumerate()
        {
            decode_fp8_uniform_scale_unrolled(src_chunk, scales[block_idx], dst_chunk);
        }
    }
    Ok(())
}

#[inline]
fn decode_fp8_uniform_scale_unrolled(src: &[u8], s: f32, dst: &mut [f32]) {
    let (src_chunks, src_rem) = src.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
    for (sb, db) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        db[0] = FP8_E4M3_LUT[sb[0] as usize] * s;
        db[1] = FP8_E4M3_LUT[sb[1] as usize] * s;
        db[2] = FP8_E4M3_LUT[sb[2] as usize] * s;
        db[3] = FP8_E4M3_LUT[sb[3] as usize] * s;
        db[4] = FP8_E4M3_LUT[sb[4] as usize] * s;
        db[5] = FP8_E4M3_LUT[sb[5] as usize] * s;
        db[6] = FP8_E4M3_LUT[sb[6] as usize] * s;
        db[7] = FP8_E4M3_LUT[sb[7] as usize] * s;
    }
    for (&b, out) in src_rem.iter().zip(dst_rem.iter_mut()) {
        *out = FP8_E4M3_LUT[b as usize] * s;
    }
}

/// Decode a 2D `[rows, cols]` `F8_E4M3` tensor with `[scale_rows, scale_cols]` block scales.
pub fn decode_fp8_block_scaled_into(
    src: &[u8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    scale_rows: usize,
    scale_cols: usize,
    dst: &mut [f32],
) -> Result<(), String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "FP8 tensor dimensions overflow".to_string())?;
    if src.len() != expected || dst.len() != expected {
        return Err(format!(
            "FP8 2D tensor length mismatch: rows={rows}, cols={cols}, src={}, dst={}",
            src.len(),
            dst.len()
        ));
    }
    if scale_rows == 0 || scale_cols == 0 {
        return Err("scale_rows and scale_cols must be > 0".to_string());
    }
    let expected_scales = scale_rows
        .checked_mul(scale_cols)
        .ok_or_else(|| "FP8 scale dimensions overflow".to_string())?;
    if scales.len() != expected_scales {
        return Err(format!(
            "FP8 scale length mismatch: expected {expected_scales}, got {}",
            scales.len()
        ));
    }
    if expected == 0 {
        return Ok(());
    }

    let block_r = rows.div_ceil(scale_rows).max(1);
    let block_c = cols.div_ceil(scale_cols).max(1);
    for r in 0..rows {
        let sr = (r / block_r).min(scale_rows - 1);
        let scale_row = &scales[sr * scale_cols..(sr + 1) * scale_cols];
        let src_row = &src[r * cols..(r + 1) * cols];
        let dst_row = &mut dst[r * cols..(r + 1) * cols];
        for (sc, (src_blk, dst_blk)) in src_row
            .chunks(block_c)
            .zip(dst_row.chunks_mut(block_c))
            .enumerate()
        {
            let s = scale_row[sc.min(scale_cols - 1)];
            for (&b, out) in src_blk.iter().zip(dst_blk.iter_mut()) {
                *out = FP8_E4M3_LUT[b as usize] * s;
            }
        }
    }
    Ok(())
}

/// Encode `f32` values into little-endian `BF16` bytes (`dst.len() == src.len() * 2`).
pub fn f32_to_bf16_slice_into(src: &[f32], dst: &mut [u8]) -> Result<(), String> {
    let expected = src
        .len()
        .checked_mul(2)
        .ok_or_else(|| "BF16 output length overflow".to_string())?;
    if dst.len() != expected {
        return Err(format!(
            "BF16 output slice length mismatch: got {} bytes for {} f32 elements",
            dst.len(),
            src.len()
        ));
    }
    let (chunks, _) = dst.as_chunks_mut::<2>();
    for (&val, chunk) in src.iter().zip(chunks.iter_mut()) {
        *chunk = f32_to_bf16(val).to_le_bytes();
    }
    Ok(())
}

/// Number of elements sharing one NF4 block scale.
pub const NF4_BLOCK_SIZE: usize = 32;

/// Standard bitsandbytes NormalFloat4 codebook, in ascending order.
///
/// Index 7 is the exact numeric zero (the converter-wide zero code); the
/// neighboring entries are asymmetric (-0.09105... at index 6, +0.07958... at index 8).
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// Codebook index of numeric zero; the code emitted for zero blocks.
pub const NF4_ZERO_CODE_INDEX: usize = 7;

/// Packed bytes in one NF4 row of `dim` elements: `ceil(dim / 2)`.
#[inline]
pub fn nf4_packed_row_bytes(dim: usize) -> usize {
    dim.div_ceil(2)
}

/// F16 block scales in one NF4 row of `dim` elements: `ceil(dim / 32)`.
#[inline]
pub fn nf4_block_scales_per_row(dim: usize) -> usize {
    dim.div_ceil(NF4_BLOCK_SIZE)
}

/// Byte offset of the F16 block-scale tail inside one interleaved NF4 row.
///
/// Rounded up to 2 bytes so the F16 block scales are always 2-byte aligned and
/// the total interleaved row stride is always even (compatible with 16-bit row
/// gather kernels). For every `dim % 4 == 0` (including production `dim = 128`
/// and tiny-fixture `dim = 8`), there is zero padding (`64` and `4` bytes).
#[inline]
pub fn nf4_interleaved_scale_offset(dim: usize) -> usize {
    nf4_packed_row_bytes(dim).next_multiple_of(2)
}

/// Total byte stride of one interleaved NF4 block-32 row:
/// `[packed nibbles (ceil(dim/2) B) | optional 1B pad | block_scales_f16 (2*ceil(dim/32) B)]`.
///
/// For `dim = 128`, this is `64 + 8 = 72` bytes/row (~10.73 GiB for 160M rows).
#[inline]
pub fn nf4_interleaved_row_bytes(dim: usize) -> usize {
    nf4_interleaved_scale_offset(dim) + nf4_block_scales_per_row(dim) * 2
}

#[inline]
fn f16_bits_from_le(bytes: &[u8], index: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]])
}

#[inline]
fn put_f16_bits_le(bytes: &mut [u8], index: usize, bits: u16) {
    bytes[2 * index..2 * index + 2].copy_from_slice(&bits.to_le_bytes());
}

fn validate_nf4_channel_scales(channel_scales_f16_le: &[u8], dim: usize) -> Result<(), String> {
    for dim_index in 0..dim {
        let bits = f16_bits_from_le(channel_scales_f16_le, dim_index);
        let scale = f16_to_f32(bits);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!(
                "NF4 channel scale at dimension {dim_index} must be positive and finite, got F16 bits 0x{bits:04x}"
            ));
        }
    }
    Ok(())
}

/// Amax of `src_block / channel_scale`; channel scales must already be validated.
fn nf4_block_amax(
    src_block: &[f32],
    channel_scales_f16_le: &[u8],
    block_start: usize,
) -> Result<f32, String> {
    let mut amax = 0.0f32;
    for (offset, &value) in src_block.iter().enumerate() {
        let dim_index = block_start + offset;
        if !value.is_finite() {
            return Err(format!(
                "NF4 source value at dimension {dim_index} must be finite, got {value}"
            ));
        }
        let channel_scale = f16_to_f32(f16_bits_from_le(channel_scales_f16_le, dim_index));
        let normalized = value / channel_scale;
        if !normalized.is_finite() {
            return Err(format!(
                "NF4 normalized value at dimension {dim_index} is non-finite after channel normalization"
            ));
        }
        amax = amax.max(normalized.abs());
    }
    Ok(amax)
}

#[inline]
fn nearest_code_in_codebook(value: f32, codebook: &[f32; 16]) -> u8 {
    // Strict "<" keeps the lowest codebook index on an exact distance tie.
    let mut best_code = 0u8;
    let mut best_distance = f32::INFINITY;
    for (code_index, &codebook_value) in codebook.iter().enumerate() {
        let distance = (value - codebook_value).abs();
        if distance < best_distance {
            best_distance = distance;
            best_code = code_index as u8;
        }
    }
    best_code
}

fn validate_nf4_codebook(codebook: &[f32; 16]) -> Result<(), String> {
    for (idx, &v) in codebook.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("NF4 codebook entry {idx} must be finite, got {v}"));
        }
    }
    Ok(())
}

/// Encode one NF4 block-32 row from `src` into `packed` and `block_scales_f16_le`,
/// using the standard bitsandbytes [`NF4_CODEBOOK`].
pub fn encode_nf4_block32_row_into(
    src: &[f32],
    channel_scales_f16_le: &[u8],
    packed: &mut [u8],
    block_scales_f16_le: &mut [u8],
) -> Result<(), String> {
    encode_nf4_block32_row_with_codebook_into(
        src,
        channel_scales_f16_le,
        &NF4_CODEBOOK,
        packed,
        block_scales_f16_le,
    )
}

/// Encode one 4-bit block-32 row with channel normalization using an explicit
/// 16-entry `codebook` (e.g. [`NF4_CODEBOOK`] or a data-driven k-means LUT).
///
/// Layout (all lengths are exact for `dim = src.len()`):
/// - `packed.len() == ceil(dim / 2)`: element `2 * i` in the low nibble of byte `i`,
///   element `2 * i + 1` in the high nibble. On encode the unused high nibble of the
///   final byte (odd `dim`) is zero.
/// - `block_scales_f16_le.len() == 2 * ceil(dim / 32)`: little-endian F16 bit patterns,
///   one per 32-element block (the last block may be a tail shorter than 32).
/// - `channel_scales_f16_le.len() == 2 * dim`: little-endian F16 bit patterns, one
///   positive per-dimension scale supplied by the caller.
pub fn encode_nf4_block32_row_with_codebook_into(
    src: &[f32],
    channel_scales_f16_le: &[u8],
    codebook: &[f32; 16],
    packed: &mut [u8],
    block_scales_f16_le: &mut [u8],
) -> Result<(), String> {
    validate_nf4_codebook(codebook)?;
    let dim = src.len();
    let expected_channel_bytes = dim
        .checked_mul(2)
        .ok_or_else(|| "NF4 channel scale length overflow".to_string())?;
    if channel_scales_f16_le.len() != expected_channel_bytes {
        return Err(format!(
            "NF4 channel scale length mismatch: got {} bytes for {dim} dimensions",
            channel_scales_f16_le.len()
        ));
    }
    let expected_packed_bytes = nf4_packed_row_bytes(dim);
    if packed.len() != expected_packed_bytes {
        return Err(format!(
            "NF4 packed row length mismatch: got {} bytes for {dim} dimensions",
            packed.len()
        ));
    }
    let block_count = nf4_block_scales_per_row(dim);
    let expected_block_bytes = block_count
        .checked_mul(2)
        .ok_or_else(|| "NF4 block scale length overflow".to_string())?;
    if block_scales_f16_le.len() != expected_block_bytes {
        return Err(format!(
            "NF4 block scale length mismatch: got {} bytes for {dim} dimensions, expected {expected_block_bytes}",
            block_scales_f16_le.len()
        ));
    }
    validate_nf4_channel_scales(channel_scales_f16_le, dim)?;

    // Validate every block before writing any output.
    let mut block_start = 0usize;
    for (block_idx, src_block) in src.chunks(NF4_BLOCK_SIZE).enumerate() {
        let amax = nf4_block_amax(src_block, channel_scales_f16_le, block_start)?;
        if amax > 0.0 && !f16_to_f32(f32_to_f16(amax)).is_finite() {
            return Err(format!(
                "NF4 block scale overflow in block {block_idx}: normalized amax {amax} exceeds the F16 range"
            ));
        }
        block_start += src_block.len();
    }

    let zero_code = nearest_code_in_codebook(0.0, codebook);
    packed.fill(0);
    let mut block_start = 0usize;
    for (block_idx, src_block) in src.chunks(NF4_BLOCK_SIZE).enumerate() {
        let amax = nf4_block_amax(src_block, channel_scales_f16_le, block_start)?;
        let scale_bits = f32_to_f16(amax);
        put_f16_bits_le(block_scales_f16_le, block_idx, scale_bits);
        let stored_scale = f16_to_f32(scale_bits);
        for (offset, &value) in src_block.iter().enumerate() {
            let dim_index = block_start + offset;
            let code = if stored_scale == 0.0 {
                zero_code
            } else {
                let channel_scale = f16_to_f32(f16_bits_from_le(channel_scales_f16_le, dim_index));
                nearest_code_in_codebook((value / channel_scale) / stored_scale, codebook)
            };
            let byte_index = dim_index / 2;
            if dim_index % 2 == 0 {
                packed[byte_index] = (packed[byte_index] & 0xF0) | code;
            } else {
                packed[byte_index] = (packed[byte_index] & 0x0F) | (code << 4);
            }
        }
        block_start += src_block.len();
    }
    Ok(())
}

/// Decode one NF4 block-32 row from `packed` and `block_scales_f16_le` into `dst`,
/// using the standard [`NF4_CODEBOOK`].
pub fn decode_nf4_block32_row_into(
    packed: &[u8],
    block_scales_f16_le: &[u8],
    channel_scales_f16_le: &[u8],
    dst: &mut [f32],
) -> Result<(), String> {
    decode_nf4_block32_row_with_codebook_into(
        packed,
        block_scales_f16_le,
        channel_scales_f16_le,
        &NF4_CODEBOOK,
        dst,
    )
}

/// Decode one 4-bit block-32 row with channel normalization using an explicit
/// 16-entry `codebook`.
///
/// Each output is computed in `f32` as `(codebook[code] * block_scale) * channel_scale`,
/// matching the CUDA BF16 dequant kernel. All validation completes before `dst` is written.
pub fn decode_nf4_block32_row_with_codebook_into(
    packed: &[u8],
    block_scales_f16_le: &[u8],
    channel_scales_f16_le: &[u8],
    codebook: &[f32; 16],
    dst: &mut [f32],
) -> Result<(), String> {
    validate_nf4_codebook(codebook)?;
    let dim = dst.len();
    let expected_channel_bytes = dim
        .checked_mul(2)
        .ok_or_else(|| "NF4 channel scale length overflow".to_string())?;
    if channel_scales_f16_le.len() != expected_channel_bytes {
        return Err(format!(
            "NF4 channel scale length mismatch: got {} bytes for {dim} dimensions",
            channel_scales_f16_le.len()
        ));
    }
    let expected_packed_bytes = nf4_packed_row_bytes(dim);
    if packed.len() != expected_packed_bytes {
        return Err(format!(
            "NF4 packed row length mismatch: got {} bytes for {dim} dimensions",
            packed.len()
        ));
    }
    let block_count = nf4_block_scales_per_row(dim);
    let expected_block_bytes = block_count
        .checked_mul(2)
        .ok_or_else(|| "NF4 block scale length overflow".to_string())?;
    if block_scales_f16_le.len() != expected_block_bytes {
        return Err(format!(
            "NF4 block scale length mismatch: got {} bytes for {dim} dimensions, expected {expected_block_bytes}",
            block_scales_f16_le.len()
        ));
    }
    validate_nf4_channel_scales(channel_scales_f16_le, dim)?;
    for block_idx in 0..block_count {
        let bits = f16_bits_from_le(block_scales_f16_le, block_idx);
        let scale = f16_to_f32(bits);
        if scale.is_sign_negative() || !scale.is_finite() {
            return Err(format!(
                "NF4 block scale in block {block_idx} must be finite and non-negative, got F16 bits 0x{bits:04x}"
            ));
        }
    }

    let mut block_start = 0usize;
    for (block_idx, dst_block) in dst.chunks_mut(NF4_BLOCK_SIZE).enumerate() {
        let block_scale = f16_to_f32(f16_bits_from_le(block_scales_f16_le, block_idx));
        for (offset, out) in dst_block.iter_mut().enumerate() {
            let dim_index = block_start + offset;
            let byte = packed[dim_index / 2];
            let code = if dim_index % 2 == 0 {
                byte & 0x0F
            } else {
                byte >> 4
            };
            let channel_scale = f16_to_f32(f16_bits_from_le(channel_scales_f16_le, dim_index));
            *out = (codebook[code as usize] * block_scale) * channel_scale;
        }
        block_start += dst_block.len();
    }
    Ok(())
}

/// Encode one row into the interleaved runtime PLE NF4 layout:
/// `[packed nibbles | optional 1B zero pad | block_scales_f16]`.
pub fn encode_nf4_interleaved_row_into(
    src: &[f32],
    channel_scales_f16_le: &[u8],
    codebook: &[f32; 16],
    out_row: &mut [u8],
) -> Result<(), String> {
    let dim = src.len();
    let expected = nf4_interleaved_row_bytes(dim);
    if out_row.len() != expected {
        return Err(format!(
            "NF4 interleaved row length mismatch: got {} bytes for {dim} dimensions, expected {expected}",
            out_row.len()
        ));
    }
    let packed_len = nf4_packed_row_bytes(dim);
    let scale_off = nf4_interleaved_scale_offset(dim);
    out_row.fill(0);
    let (head, scales) = out_row.split_at_mut(scale_off);
    encode_nf4_block32_row_with_codebook_into(
        src,
        channel_scales_f16_le,
        codebook,
        &mut head[..packed_len],
        scales,
    )
}

/// Decode one row from the interleaved runtime PLE NF4 layout into `dst`.
pub fn decode_nf4_interleaved_row_into(
    interleaved_row: &[u8],
    channel_scales_f16_le: &[u8],
    codebook: &[f32; 16],
    dst: &mut [f32],
) -> Result<(), String> {
    let dim = dst.len();
    let expected = nf4_interleaved_row_bytes(dim);
    if interleaved_row.len() != expected {
        return Err(format!(
            "NF4 interleaved row length mismatch: got {} bytes for {dim} dimensions, expected {expected}",
            interleaved_row.len()
        ));
    }
    let packed_len = nf4_packed_row_bytes(dim);
    let scale_off = nf4_interleaved_scale_offset(dim);
    decode_nf4_block32_row_with_codebook_into(
        &interleaved_row[..packed_len],
        &interleaved_row[scale_off..],
        channel_scales_f16_le,
        codebook,
        dst,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_f16(bits: u16) -> f32 {
        let sign = if (bits & 0x8000) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        let exp = (bits >> 10) & 0x1F;
        let mant = bits & 0x03FF;
        if exp == 0 {
            if mant == 0 {
                return if (bits & 0x8000) != 0 { -0.0 } else { 0.0 };
            }
            return sign * (mant as f32) * 2.0f32.powi(-24);
        }
        if exp == 31 {
            return if mant == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            };
        }
        sign * (1.0 + (mant as f32) / 1024.0) * 2.0f32.powi(exp as i32 - 15)
    }

    fn reference_fp8_e4m3(byte: u8) -> f32 {
        let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (byte >> 3) & 0x0F;
        let mant = byte & 0x07;
        if exp == 0x0F && mant == 0x07 {
            return f32::NAN;
        }
        if exp == 0 {
            return sign * (mant as f32 / 8.0) * 2.0f32.powi(-6);
        }
        sign * (1.0 + mant as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }

    #[test]
    fn exhaustive_f16_lut_matches_ieee754() {
        for bits in 0u16..=u16::MAX {
            let got = f16_to_f32(bits);
            let want = reference_f16(bits);
            if want.is_nan() {
                assert!(got.is_nan(), "f16 0x{bits:04x} expected NaN, got {got}");
                assert!(is_quiet_nan(got));
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "f16 mismatch at 0x{bits:04x}: got {got} (0x{:08x}), want {want} (0x{:08x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
        // Specific subnormal check: smallest positive subnormal = 2^-24, largest = 1023 * 2^-24.
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    }

    fn is_quiet_nan(val: f32) -> bool {
        val.is_nan() && (val.to_bits() & 0x0040_0000) != 0
    }

    #[test]
    fn exhaustive_fp8_e4m3_lut_matches_reference() {
        for byte in 0u8..=u8::MAX {
            let got = fp8_e4m3_to_f32(byte);
            let want = reference_fp8_e4m3(byte);
            if want.is_nan() {
                assert!(got.is_nan(), "fp8 0x{byte:02x} expected NaN, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "fp8 mismatch at 0x{byte:02x}: got {got} (0x{:08x}), want {want} (0x{:08x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
        assert_eq!(fp8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0);
    }

    #[test]
    fn exhaustive_ue8m0_lut_matches_powi() {
        for byte in 0u8..=u8::MAX {
            let got = ue8m0_to_f32(byte);
            let want = 2.0f32.powi(byte as i32 - 127);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "ue8m0 mismatch at {byte}: got 0x{:08x}, want 0x{:08x}",
                got.to_bits(),
                want.to_bits()
            );
        }
        assert_eq!(ue8m0_to_f32(0).to_bits(), 0x0040_0000);
        assert_eq!(ue8m0_to_f32(255), f32::INFINITY);
    }

    #[test]
    fn bf16_roundtrip_and_batch_helpers() {
        let vals = [
            0.0f32,
            -0.0,
            1.0,
            -3.5,
            448.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut encoded = vec![0u8; vals.len() * 2];
        f32_to_bf16_slice_into(&vals, &mut encoded).unwrap();
        let mut decoded = vec![0.0f32; vals.len()];
        decode_bf16_slice_into(&encoded, &mut decoded).unwrap();
        for (a, b) in vals.iter().zip(&decoded) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());

        // FP8 encode + scaled decode + 2D block scaled decode
        let q = [
            f32_to_fp8_e4m3(1.5),
            f32_to_fp8_e4m3(-2.0),
            f32_to_fp8_e4m3(0.5),
            f32_to_fp8_e4m3(4.0),
        ];
        let mut out = [0.0f32; 4];
        decode_fp8_scaled_into(&q, &[0.5, 2.0], &mut out).unwrap();
        assert_eq!(out, [0.75, -1.0, 1.0, 8.0]);

        decode_fp8_block_scaled_into(&q, 2, 2, &[1.0, 2.0, 3.0, 4.0], 2, 2, &mut out).unwrap();
        assert_eq!(out, [1.5, -4.0, 1.5, 16.0]);
    }

    #[test]
    fn small_stack_thread_decodes_f16_without_overflow() {
        let handle = std::thread::Builder::new()
            .stack_size(192 * 1024)
            .spawn(|| {
                let mut acc = 0.0f32;
                for bits in [0x3C00u16, 0x4000, 0xBC00, 0x0001, 0x7BFF] {
                    acc += std::hint::black_box(f16_to_f32(std::hint::black_box(bits)));
                }
                acc += std::hint::black_box(fp8_e4m3_to_f32(std::hint::black_box(0x38)));
                acc += std::hint::black_box(ue8m0_to_f32(std::hint::black_box(127)));
                acc
            })
            .expect("spawn small-stack thread");
        let sum = handle
            .join()
            .expect("192 KiB thread must not overflow stack");
        assert!(sum.is_finite());
    }

    #[test]
    fn fp8_e4m3_subnormal_carry_rne_ties_and_full_roundtrip() {
        assert_eq!(f32_to_fp8_e4m3(0.015624), 0x08);
        assert_eq!(f32_to_fp8_e4m3(-0.015624), 0x88);
        assert_eq!(f32_to_fp8_e4m3(0.015136719), 0x08);
        assert_eq!(f32_to_fp8_e4m3(0.0146484375), 0x08);
        assert_eq!(f32_to_fp8_e4m3(-0.0146484375), 0x88);
        assert_eq!(f32_to_fp8_e4m3(0.0009765625), 0x00);
        assert_eq!(f32_to_fp8_e4m3(-0.0009765625), 0x80);
        // Normal RNE ties: 1.0625 (midpoint 0x38/0x39 -> 0x38 even), 1.1875 (midpoint 0x39/0x3A -> 0x3A even)
        assert_eq!(f32_to_fp8_e4m3(1.0625), 0x38);
        assert_eq!(f32_to_fp8_e4m3(1.1875), 0x3A);

        for byte in 0u8..=u8::MAX {
            let v = fp8_e4m3_to_f32(byte);
            let encoded = f32_to_fp8_e4m3(v);
            if v.is_nan() {
                assert_eq!(encoded, 0x7F);
            } else {
                assert_eq!(encoded, byte, "FP8 roundtrip failed at 0x{byte:02x}");
            }
        }
    }

    #[test]
    fn f16_ue8m0_and_fp8_slice_validation() {
        // decode_f16_slice_into roundtrip & mismatch
        let f16_bits = [0x0000u16, 0x8000, 0x3C00, 0xC000, 0x0001, 0x7BFF];
        let mut f16_bytes = Vec::with_capacity(f16_bits.len() * 2);
        for b in f16_bits {
            f16_bytes.extend_from_slice(&b.to_le_bytes());
        }
        let mut out_f16 = vec![0.0f32; f16_bits.len()];
        decode_f16_slice_into(&f16_bytes, &mut out_f16).unwrap();
        for (&b, &v) in f16_bits.iter().zip(&out_f16) {
            assert_eq!(v.to_bits(), f16_to_f32(b).to_bits());
        }
        assert!(decode_f16_slice_into(&f16_bytes[..f16_bytes.len() - 1], &mut out_f16).is_err());

        // decode_ue8m0_slice_into roundtrip & mismatch
        let ue_bytes = [0u8, 1, 126, 127, 128, 254, 255];
        let mut out_ue = vec![0.0f32; ue_bytes.len()];
        decode_ue8m0_slice_into(&ue_bytes, &mut out_ue).unwrap();
        for (&b, &v) in ue_bytes.iter().zip(&out_ue) {
            assert_eq!(v.to_bits(), ue8m0_to_f32(b).to_bits());
        }
        assert!(decode_ue8m0_slice_into(&ue_bytes[..2], &mut out_ue).is_err());

        // decode_fp8_scaled_into strict scale validation
        let mut out4 = [0.0f32; 4];
        assert!(decode_fp8_scaled_into(&[0x38; 4], &[1.0, 2.0, 3.0, 4.0, 5.0], &mut out4).is_err());
        assert!(decode_fp8_scaled_into(&[0x38; 4], &[], &mut out4).is_err());
        let mut out0 = [];
        assert!(decode_fp8_scaled_into(&[], &[], &mut out0).is_ok());
        assert!(decode_fp8_scaled_into(&[], &[1.0], &mut out0).is_ok());
        assert!(decode_fp8_scaled_into(&[], &[1.0, 2.0], &mut out0).is_err());

        // decode_fp8_block_scaled_into validates scale dims even when expected == 0
        assert!(decode_fp8_block_scaled_into(&[], 0, 5, &[], 0, 0, &mut out0).is_err());
        assert!(decode_fp8_block_scaled_into(&[], 0, 5, &[1.0], 1, 1, &mut out0).is_ok());
    }

    fn f16_le_bytes(bits: &[u16]) -> Vec<u8> {
        bits.iter().flat_map(|b| b.to_le_bytes()).collect()
    }

    #[test]
    fn f32_to_f16_rne_ties_overflow_and_subnormals() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65519.0), 0x7BFF);
        // 65520 is the RNE tie between 65504 and overflow, and overflow wins.
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(70000.0), 0x7C00);
        assert_eq!(f32_to_f16(-70000.0), 0xFC00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16(f32::NAN), 0x7E00);
        assert_eq!(f32_to_f16(-f32::NAN), 0x7E00);

        // Subnormals and the subnormal/normal boundary.
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(-2.0f32.powi(-25)), 0x8000);
        assert_eq!(f32_to_f16(1.5 * 2.0f32.powi(-24)), 0x0002);
        assert_eq!(f32_to_f16(1023.5 * 2.0f32.powi(-24)), 0x0400);

        // Normal RNE ties go to the even mantissa; the last case carries exponents.
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);
        assert_eq!(f32_to_f16(2.0 - 2.0f32.powi(-11)), 0x4000);

        // Every finite/inf F16 value round-trips exactly; every NaN canonicalizes.
        for bits in 0u16..=u16::MAX {
            let encoded = f32_to_f16(f16_to_f32(bits));
            if bits & 0x7C00 == 0x7C00 && bits & 0x03FF != 0 {
                assert_eq!(encoded, 0x7E00, "f16 NaN 0x{bits:04x} must canonicalize");
            } else {
                assert_eq!(encoded, bits, "f16 roundtrip mismatch at 0x{bits:04x}");
            }
        }
        // Midpoints between adjacent positive finite codes round to the even code.
        for bits in 0u16..0x7BFF {
            let lo = f16_to_f32(bits);
            let hi = f16_to_f32(bits + 1);
            let want = if bits % 2 == 0 { bits } else { bits + 1 };
            assert_eq!(
                f32_to_f16((lo + hi) / 2.0),
                want,
                "f16 midpoint above 0x{bits:04x} must round to even"
            );
        }
    }

    #[test]
    fn nf4_codebook_zero_and_packed_tail_round_trip() {
        assert_eq!(NF4_CODEBOOK.len(), 16);
        assert_eq!(
            NF4_CODEBOOK[NF4_ZERO_CODE_INDEX].to_bits(),
            0.0f32.to_bits()
        );
        assert!(NF4_CODEBOOK.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(nf4_packed_row_bytes(5), 3);
        assert_eq!(nf4_block_scales_per_row(5), 1);
        assert_eq!(nf4_block_scales_per_row(32), 1);
        assert_eq!(nf4_block_scales_per_row(33), 2);

        // Exact codebook values at unity channel/block scales exercise the codes
        // 0, 1, 7, 8, 15 and the odd-dimension packed tail byte.
        let one = 0x3C00u16;
        let channel = f16_le_bytes(&vec![one; 5]);
        let src = [-1.0, -0.6961928009986877, 0.0, 0.07958029955625534, 1.0];
        let mut packed = vec![0u8; nf4_packed_row_bytes(5)];
        let mut block_scales = vec![0u8; 2];
        encode_nf4_block32_row_into(&src, &channel, &mut packed, &mut block_scales).unwrap();
        // Even indices in low nibbles, odd indices in high nibbles; final high
        // nibble is zero padding.
        assert_eq!(packed, [0x10, 0x87, 0x0F]);
        assert_eq!(block_scales, [0x00, 0x3C]);

        let mut dst = [0.0f32; 5];
        decode_nf4_block32_row_into(&packed, &block_scales, &channel, &mut dst).unwrap();
        for (got, want) in dst.iter().zip(&src) {
            assert_eq!(got.to_bits(), want.to_bits());
        }

        // The padding nibble is ignored on decode.
        packed[2] = 0xFF;
        let mut dst = [0.0f32; 5];
        decode_nf4_block32_row_into(&packed, &block_scales, &channel, &mut dst).unwrap();
        for (got, want) in dst.iter().zip(&src) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn nf4_block32_tail_and_channel_scales() {
        // 33 dimensions: a full block of 32 plus a 1-element tail block, with a
        // distinct channel scale (2.0) on the tail element.
        let mut channel_bits = vec![0x3C00u16; 33];
        channel_bits[32] = 0x4000;
        let channel = f16_le_bytes(&channel_bits);
        let mut src = vec![0.0f32; 33];
        src[0] = 2.0;
        src[32] = 8.0;

        let mut packed = vec![0u8; nf4_packed_row_bytes(33)];
        let mut block_scales = vec![0u8; 2 * nf4_block_scales_per_row(33)];
        encode_nf4_block32_row_into(&src, &channel, &mut packed, &mut block_scales).unwrap();
        // Block amax values are 2.0 and 8.0 / 2.0 = 4.0.
        assert_eq!(block_scales, [0x00, 0x40, 0x00, 0x44]);
        assert_eq!(packed[0], 0x7F);
        assert_eq!(packed[1], 0x77);
        assert_eq!(packed[16], 0x0F);

        let mut dst = vec![0.0f32; 33];
        decode_nf4_block32_row_into(&packed, &block_scales, &channel, &mut dst).unwrap();
        assert_eq!(dst[0].to_bits(), 2.0f32.to_bits());
        assert_eq!(dst[32].to_bits(), 8.0f32.to_bits());
        assert!(dst[1..32].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn nf4_encodes_against_stored_f16_block_scale() {
        // The block amax 1.0004 rounds to the stored F16 scale 1.0. Against the
        // unrounded amax, 0.8617 would pick code 14 (0.7229...); against the stored
        // scale it is past the code-14/code-15 midpoint (0.861478...) and picks 15.
        let channel = f16_le_bytes(&[0x3C00; 2]);
        let src = [1.0004, 0.8617];
        let mut packed = [0u8; 1];
        let mut block_scales = [0u8; 2];
        encode_nf4_block32_row_into(&src, &channel, &mut packed, &mut block_scales).unwrap();
        assert_eq!(block_scales, [0x00, 0x3C]);
        assert_eq!(packed, [0xFF]);

        let mut dst = [0.0f32; 2];
        decode_nf4_block32_row_into(&packed, &block_scales, &channel, &mut dst).unwrap();
        assert_eq!(dst, [1.0, 1.0]);
    }

    #[test]
    fn nf4_zero_block_and_f16_underflow() {
        let channel = f16_le_bytes(&[0x3C00; 3]);
        let mut packed = vec![0u8; 2];
        let mut block_scales = vec![0u8; 2];
        encode_nf4_block32_row_into(&[0.0; 3], &channel, &mut packed, &mut block_scales).unwrap();
        assert_eq!(packed, [0x77, 0x07]);
        assert_eq!(block_scales, [0x00, 0x00]);
        let mut dst = [1.0f32; 3];
        decode_nf4_block32_row_into(&packed, &block_scales, &channel, &mut dst).unwrap();
        assert_eq!(dst, [0.0; 3]);

        // A nonzero amax below half the smallest F16 subnormal flushes to a zero
        // block scale with the zero code, rather than emitting an infinite scale.
        let channel1 = f16_le_bytes(&[0x3C00]);
        let mut packed1 = [0u8; 1];
        let mut block1 = [0u8; 2];
        encode_nf4_block32_row_into(&[1e-9], &channel1, &mut packed1, &mut block1).unwrap();
        assert_eq!(packed1, [0x07]);
        assert_eq!(block1, [0x00, 0x00]);

        // Just above that threshold the stored scale is the F16 subnormal 0x0002
        // and encoding proceeds against it (ratio 0.75 picks code 14).
        let src = [1.5 * 2.0f32.powi(-24)];
        encode_nf4_block32_row_into(&src, &channel1, &mut packed1, &mut block1).unwrap();
        assert_eq!(block1, [0x02, 0x00]);
        assert_eq!(packed1, [0x0E]);
        let mut dst1 = [0.0f32; 1];
        decode_nf4_block32_row_into(&packed1, &block1, &channel1, &mut dst1).unwrap();
        let want = (NF4_CODEBOOK[14] * f16_to_f32(0x0002)) * 1.0;
        assert_eq!(dst1[0].to_bits(), want.to_bits());
    }

    #[test]
    fn nf4_decode_multiplies_code_block_channel_in_order() {
        // Code 13 with these block/channel scales: (code * block) * channel differs
        // in the last bit from code * (block * channel), locking the decode order.
        let packed = [0x0D];
        let block_scales = f16_le_bytes(&[0x407E]);
        let channel = f16_le_bytes(&[0x2C26]);
        let mut dst = [0.0f32; 1];
        decode_nf4_block32_row_into(&packed, &block_scales, &channel, &mut dst).unwrap();
        let want = (NF4_CODEBOOK[13] * f16_to_f32(0x407E)) * f16_to_f32(0x2C26);
        let reassociated = NF4_CODEBOOK[13] * (f16_to_f32(0x407E) * f16_to_f32(0x2C26));
        assert_eq!(dst[0].to_bits(), want.to_bits());
        assert_ne!(dst[0].to_bits(), reassociated.to_bits());
    }

    #[test]
    fn nf4_rejects_invalid_inputs_without_writing_outputs() {
        let one = f16_le_bytes(&[0x3C00; 2]);

        // Length mismatches, with sentinel outputs left untouched.
        let mut packed = [0xABu8; 1];
        let mut block_scales = [0xCDu8; 2];
        assert!(encode_nf4_block32_row_into(
            &[1.0, 2.0],
            &one[..2],
            &mut packed,
            &mut block_scales
        )
        .is_err());
        assert_eq!(packed, [0xAB]);
        assert_eq!(block_scales, [0xCD, 0xCD]);
        assert!(
            encode_nf4_block32_row_into(&[1.0, 2.0], &one, &mut [0u8; 2], &mut block_scales)
                .is_err()
        );
        assert!(
            encode_nf4_block32_row_into(&[1.0, 2.0], &one, &mut packed, &mut [0u8; 4]).is_err()
        );

        // Non-finite source values.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut p = [0u8; 1];
            let mut b = [0u8; 2];
            assert!(encode_nf4_block32_row_into(&[bad, 0.0], &one, &mut p, &mut b).is_err());
        }

        // Channel scales must be positive and finite: +0, -0, negative, inf, NaN.
        for bits in [0x0000u16, 0x8000, 0xBC00, 0x7C00, 0x7E00] {
            let channel = f16_le_bytes(&[bits]);
            let mut p = [0u8; 1];
            let mut b = [0u8; 2];
            assert!(
                encode_nf4_block32_row_into(&[1.0], &channel, &mut p, &mut b).is_err(),
                "channel bits 0x{bits:04x} must be rejected on encode"
            );
        }

        // Finite inputs whose normalized value overflows f32, and whose block amax
        // overflows the F16 block scale, are both errors rather than Inf scales.
        let tiny_channel = f16_le_bytes(&[0x0001]);
        let mut p = [0u8; 1];
        let mut b = [0u8; 2];
        let err =
            encode_nf4_block32_row_into(&[f32::MAX], &tiny_channel, &mut p, &mut b).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
        let unit_channel = f16_le_bytes(&[0x3C00]);
        let err =
            encode_nf4_block32_row_into(&[70000.0], &unit_channel, &mut p, &mut b).unwrap_err();
        assert!(err.contains("overflow"), "{err}");

        // Empty rows are valid when every slice is correspondingly empty.
        assert!(encode_nf4_block32_row_into(&[], &[], &mut [], &mut []).is_ok());
        assert!(decode_nf4_block32_row_into(&[], &[], &[], &mut []).is_ok());

        // Decode length mismatches.
        let mut dst = [9.0f32; 2];
        assert!(decode_nf4_block32_row_into(&[0x77], &block_scales, &one[..2], &mut dst).is_err());
        assert!(decode_nf4_block32_row_into(&[0x77, 0x77], &block_scales, &one, &mut dst).is_err());
        assert!(decode_nf4_block32_row_into(&[0x77], &[0u8; 4], &one, &mut dst).is_err());
        assert_eq!(dst, [9.0, 9.0]);

        // Invalid block scales (-0, negative, inf, NaN) and channel scales leave
        // the destination untouched; a zero block scale remains valid.
        for bits in [0x8000u16, 0xBC00, 0x7C00, 0x7E00] {
            let bad_block = f16_le_bytes(&[bits]);
            let channel = f16_le_bytes(&[0x3C00]);
            let mut out = [9.0f32; 1];
            assert!(
                decode_nf4_block32_row_into(&[0x00], &bad_block, &channel, &mut out).is_err(),
                "block bits 0x{bits:04x} must be rejected on decode"
            );
            assert_eq!(out, [9.0]);
        }
        for bits in [0x0000u16, 0x8000, 0xBC00, 0x7C00, 0x7E00] {
            let bad_channel = f16_le_bytes(&[bits]);
            let good_block = f16_le_bytes(&[0x3C00]);
            let mut out = [9.0f32; 1];
            assert!(
                decode_nf4_block32_row_into(&[0x00], &good_block, &bad_channel, &mut out).is_err(),
                "channel bits 0x{bits:04x} must be rejected on decode"
            );
            assert_eq!(out, [9.0]);
        }
        let zero_block = f16_le_bytes(&[0x0000]);
        let channel1 = f16_le_bytes(&[0x3C00]);
        let mut out = [9.0f32; 1];
        decode_nf4_block32_row_into(&[0x00], &zero_block, &channel1, &mut out).unwrap();
        assert_eq!(out, [0.0]);
    }

    #[test]
    fn nf4_interleaved_and_custom_codebook_roundtrip() {
        assert_eq!(nf4_interleaved_scale_offset(8), 4);
        assert_eq!(nf4_interleaved_row_bytes(8), 6);
        assert_eq!(nf4_interleaved_scale_offset(128), 64);
        assert_eq!(nf4_interleaved_row_bytes(128), 72);
        // Odd dim and dim % 4 == 2 pad scale offset to 2 bytes so row_bytes is always even.
        assert_eq!(nf4_interleaved_scale_offset(5), 4);
        assert_eq!(nf4_interleaved_row_bytes(5), 6);
        assert_eq!(nf4_interleaved_scale_offset(6), 4);
        assert_eq!(nf4_interleaved_row_bytes(6), 6);

        let custom_cb: [f32; 16] = [
            -1.0, -0.8, -0.6, -0.45, -0.3, -0.18, -0.07, 0.0, 0.07, 0.18, 0.3, 0.45, 0.6, 0.8,
            0.9, 1.0,
        ];
        for dim in [5usize, 8, 128] {
            let ch_bits: Vec<u16> = (0..dim)
                .map(|i| f32_to_f16(0.25 + 0.05 * ((i % 7) as f32)))
                .collect();
            let ch_le = f16_le_bytes(&ch_bits);
            let src: Vec<f32> = (0..dim)
                .map(|i| {
                    let s = ((i as f32) * 0.37).sin();
                    s * f16_to_f32(ch_bits[i])
                })
                .collect();

            // Interleaved NF4 must match split NF4 bit-for-bit.
            let mut packed = vec![0u8; nf4_packed_row_bytes(dim)];
            let mut bscales = vec![0u8; nf4_block_scales_per_row(dim) * 2];
            encode_nf4_block32_row_into(&src, &ch_le, &mut packed, &mut bscales).unwrap();
            let mut interleaved = vec![0u8; nf4_interleaved_row_bytes(dim)];
            encode_nf4_interleaved_row_into(&src, &ch_le, &NF4_CODEBOOK, &mut interleaved).unwrap();
            assert_eq!(&interleaved[..packed.len()], packed.as_slice());
            assert_eq!(
                &interleaved[nf4_interleaved_scale_offset(dim)..],
                bscales.as_slice()
            );

            let mut out_split = vec![0.0f32; dim];
            let mut out_inter = vec![0.0f32; dim];
            decode_nf4_block32_row_into(&packed, &bscales, &ch_le, &mut out_split).unwrap();
            decode_nf4_interleaved_row_into(&interleaved, &ch_le, &NF4_CODEBOOK, &mut out_inter)
                .unwrap();
            assert_eq!(out_split, out_inter);

            // Custom codebook roundtrip.
            let mut inter_custom = vec![0u8; nf4_interleaved_row_bytes(dim)];
            encode_nf4_interleaved_row_into(&src, &ch_le, &custom_cb, &mut inter_custom).unwrap();
            let mut out_custom = vec![0.0f32; dim];
            decode_nf4_interleaved_row_into(&inter_custom, &ch_le, &custom_cb, &mut out_custom)
                .unwrap();
            let mut max_err = 0.0f32;
            for (a, b) in src.iter().zip(out_custom.iter()) {
                max_err = max_err.max((a - b).abs());
            }
            assert!(max_err < 0.15, "dim={dim} custom codebook max_err={max_err}");
        }
    }
}
