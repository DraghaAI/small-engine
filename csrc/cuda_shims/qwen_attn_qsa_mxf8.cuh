#pragma once

// P3: SM120a Native Mixed FP8 x FP4 (kind::mxf8f6f4 e4m3 x e2m1) QK^T Helper
// Uses qwen_sm120_tma.cuh primitives (verified 0 B stack, 0 B spill,
// max_rel=0.000e+00 on RTX PRO 6000 Blackwell).
//
// Lets QSA sparse FP4 attention feed packed E2M1 KV blocks directly into
// SM120 5th-gen Tensor Cores at 2x peak FLOPS over FP16 m16n8k16 (avoiding
// per-element E2M1 -> FP16 register dequant on the hot K tile).

#include "qwen_sm120_tma.cuh"

#include <cstdint>

namespace qwen::qsa_mxf8 {

// Convert FP16/BF16 Q scale or row max into nearest >= UE8M0 power-of-two byte.
// Returned byte b in [0, 254] represents 2^(b - 127).
__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float scale) {
    const float clamped = fmaxf(scale, 1e-37f);
    const uint32_t bits = __float_as_uint(clamped);
    const uint32_t exp_raw = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint32_t exp_ceil = exp_raw + ((mant != 0u) ? 1u : 0u);
    return static_cast<uint8_t>((exp_ceil > 254u) ? 254u : exp_ceil);
}

// Compute QK^T tile [16 x 8] for K=32 directly in SM120 kind::mxf8f6f4 Tensor Cores.
//   a_e4m3:    16 E4M3 Q bytes packed into 4 uint32_t registers (m16n8k32 A layout)
//   b_e2m1_4b: 8 E2M1 K nibbles (low 4 bits per byte) packed into 2 uint32_t registers
//              (shifted left by 2 internally to match PTX [5:2] format!)
//   sfa_ue8m0: packed UE8M0 byte for A row ((lane&1)<<3)|(lane>>2)
//   sfb_ue8m0: packed UE8M0 byte for B col (lane>>2)
__device__ __forceinline__ void qk_dot_m16n8k32_e4m3_e2m1(
    float (&acc)[4],
    const uint32_t (&a_e4m3)[4],
    const uint32_t (&b_e2m1_raw)[2],
    uint32_t sfa_ue8m0,
    uint32_t sfb_ue8m0
) {
    const uint32_t b_fmt[2] = {
        qwen::sm120::e2m1_p64_to_mxf8f6f4_reg(b_e2m1_raw[0]),
        qwen::sm120::e2m1_p64_to_mxf8f6f4_reg(b_e2m1_raw[1]),
    };
    qwen::sm120::mma_m16n8k32_e4m3_e2m1_ue8m0(
        acc, a_e4m3, b_fmt, acc, sfa_ue8m0, sfb_ue8m0, 0, 0, 0, 0);
}

}  // namespace qwen::qsa_mxf8