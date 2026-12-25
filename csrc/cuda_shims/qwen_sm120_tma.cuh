#pragma once

// SM120 (RTX PRO 6000 Blackwell, sm_120a / sm_120f) verified PTX helpers:
//   - .shared::cta-ONLY TMA (cp.async.bulk + mbarrier) — NEVER .shared::cluster!
//     (On sm_12x, .shared::cluster triggers a ptxas syscall fallback inflating
//      per-thread stack to ~14.6 KiB and pinning GiBs of local memory.)
//   - Warp-specialized register reallocation (setmaxnreg.inc / setmaxnreg.dec).
//   - Native kind::mxf8f6f4 mixed FP8 x FP4 (e4m3 x e2m1) m16n8k32 MMA with
//     hardware ldmatrix.m8n16.b8x16.b4x16_p64 (note: e2m1 occupies bits [5:2],
//     requiring (v << 2) after unpack).
//   - Offline/online 128x4 swizzled UE8M0 scale layout helper for MXFP8 MoE.

#include <cstdint>
#include <cstddef>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define QWEN_SM120A_HW 1
#else
#define QWEN_SM120A_HW 0
#endif

namespace qwen::sm120 {

// ---------------------------------------------------------------------------
// Shared-memory CTA address conversion (always .shared::cta)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t to_cta_saddr(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
#endif
}

// ---------------------------------------------------------------------------
// mbarrier (.shared::cta ONLY)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mbarrier_init_cta(uint32_t bar_saddr, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(bar_saddr), "r"(arrive_count)
                 : "memory");
#else
    (void)bar_saddr; (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_expect_tx_cta(uint32_t bar_saddr, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar_saddr), "r"(tx_bytes)
                 : "memory");
#else
    (void)bar_saddr; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_cta(uint32_t bar_saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
                 :: "r"(bar_saddr)
                 : "memory");
#else
    (void)bar_saddr;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity_cta(uint32_t bar_saddr, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "MB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra MB_WAIT_%=;\n"
        "}\n"
        :: "r"(bar_saddr), "r"(parity)
        : "memory");
#else
    (void)bar_saddr; (void)parity;
#endif
}

// ---------------------------------------------------------------------------
// Bulk TMA copy (.shared::cta ONLY, NO .shared::cluster!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_bulk_g2s_cta(
    uint32_t dst_saddr,
    const void* src_gmem,
    uint32_t bytes,
    uint32_t bar_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(dst_saddr), "l"(src_gmem), "r"(bytes), "r"(bar_saddr)
        : "memory");
#else
    (void)dst_saddr; (void)src_gmem; (void)bytes; (void)bar_saddr;
#endif
}

__device__ __forceinline__ void cp_async_bulk_g2s_cta_evict_first(
    uint32_t dst_saddr,
    const void* src_gmem,
    uint32_t bytes,
    uint32_t bar_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;"
        :: "r"(dst_saddr), "l"(src_gmem), "r"(bytes), "r"(bar_saddr), "l"(pol)
        : "memory");
#else
    cp_async_bulk_g2s_cta(dst_saddr, src_gmem, bytes, bar_saddr);
#endif
}

__device__ __forceinline__ void fence_proxy_async_cta() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Warp-specialized register reallocation (SM90+/SM120)
// ---------------------------------------------------------------------------
template <uint32_t kNumRegs>
__device__ __forceinline__ void setmaxnreg_inc() {
    static_assert((kNumRegs % 8u) == 0u && kNumRegs >= 24u && kNumRegs <= 256u,
                  "setmaxnreg requires a multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(kNumRegs));
#endif
}

template <uint32_t kNumRegs>
__device__ __forceinline__ void setmaxnreg_dec() {
    static_assert((kNumRegs % 8u) == 0u && kNumRegs >= 24u && kNumRegs <= 256u,
                  "setmaxnreg requires a multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(kNumRegs));
#endif
}

// ---------------------------------------------------------------------------
// Hardware 4-bit -> 8-bit unpack + kind::mxf8f6f4 mixed e4m3 x e2m1 MMA
// ---------------------------------------------------------------------------
// Unpacks 4 packed E2M1 bytes per thread into 4 bytes in [5:2] format for
// kind::mxf8f6f4 .e2m1 operands. Each nibble 0bABCD maps to 0b00ABCD00.
__device__ __forceinline__ uint32_t e2m1_p64_to_mxf8f6f4_reg(uint32_t packed_e2m1_4b) {
    // Hardware ldmatrix.m8n16.b8x16.b4x16_p64 puts nibbles in low bits [3:0]
    // of each byte; shifting left by 2 aligns them into bits [5:2].
    return (packed_e2m1_4b & 0x0F0F0F0Fu) << 2;
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_e2m1_ue8m0(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4],
    uint32_t sfa,
    uint32_t sfb,
    uint16_t bid_a = 0,
    uint16_t tid_a = 0,
    uint16_t bid_b = 0,
    uint16_t tid_b = 0
) {
#if QWEN_SM120A_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b));
#else
    (void)a; (void)b; (void)sfa; (void)sfb;
    (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// ---------------------------------------------------------------------------
// 128x4 swizzled UE8M0 scale-factor offset for MXFP8 MoE (CUTLASS SM120 atom)
// Atom shape: [128 rows, 4 k-blocks] laid out as (32, 4, 4) -> 512 bytes:
//   row_outer = row / 128, k_outer = kb / 4
//   row_mid   = (row % 128) / 32 (0..3), row_in = row % 32 (0..31), k_in = kb % 4 (0..3)
//   offset_in_atom = row_in * 16 + row_mid * 4 + k_in
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ size_t swizzle_ue8m0_128x4_offset(
    int32_t row,
    int32_t kb,
    int32_t k_blocks_padded_4
) {
    const int32_t k_atoms = k_blocks_padded_4 >> 2;
    const int32_t row_outer = row >> 7;
    const int32_t row_rem = row & 127;
    const int32_t row_mid = row_rem >> 5;
    const int32_t row_in = row_rem & 31;
    const int32_t k_outer = kb >> 2;
    const int32_t k_in = kb & 3;
    const size_t atom_idx = static_cast<size_t>(row_outer) * k_atoms + k_outer;
    return atom_idx * 512u + static_cast<size_t>(row_in) * 16u +
           static_cast<size_t>(row_mid) * 4u + static_cast<size_t>(k_in);
}

}  // namespace qwen::sm120