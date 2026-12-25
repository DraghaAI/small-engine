#!/usr/bin/env python3
"""Static layout/pipeline model checks for qwen_moe_fp8_bk128.cuh.

Mirrors the constants and index formulas in the CUDA header without executing
any GPU code. Run: python3 benches/sm120_bk128/verify_layout.py
"""
from __future__ import annotations

BM = 64
BK = 128
THREADS = 256


def smem_bytes(kbn: int, stages: int, is_fc1: bool) -> int:
    stage_a = BM * BK
    stage_sfa = BM * 4
    stage_b = kbn * BK
    return stages * (stage_a + stage_sfa + stage_b + (stage_b if is_fc1 else 0))


def swiz(row: int, chunk16: int) -> int:
    return (row << 7) + ((chunk16 ^ (row & 7)) << 4)


def check_smem_layouts() -> None:
    expected = {(32, 2, True): 33280, (32, 3, True): 49920,
                (64, 2, False): 33280, (64, 3, False): 49920}
    for (kbn, stages, is_fc1), want in expected.items():
        got = smem_bytes(kbn, stages, is_fc1)
        assert got == want, (kbn, stages, is_fc1, got, want)
        assert got <= 101376
        a0 = 0
        sfa0 = stages * BM * BK
        b0_0 = sfa0 + stages * BM * 4
        b1_0 = b0_0 + stages * kbn * BK
        regions = [(a0, stages * BM * BK, "A"),
                   (sfa0, stages * BM * 4, "SFA"),
                   (b0_0, stages * kbn * BK, "B0")]
        if is_fc1:
            regions.append((b1_0, stages * kbn * BK, "B1"))
        else:
            assert b1_0 == got
        cursor = 0
        for start, length, name in regions:
            assert start == cursor, (name, start, cursor)
            cursor += length
        assert cursor == got, (cursor, got)


def check_swizzle_and_loads() -> None:
    for rows in (16, 32, 64):
        seen = set()
        for r in range(rows):
            for c in range(8):
                off = swiz(r, c)
                assert off % 16 == 0
                assert 0 <= off < rows * 128
                for b in range(16):
                    seen.add(off + b)
        assert len(seen) == rows * 128
    for kbn, is_fc1 in ((32, True), (64, False)):
        loaded = set()
        for tid in range(THREADS):
            idx = tid
            while idx < BM * 8:
                row, c8 = idx >> 3, idx & 7
                loaded.add((row, c8))
                idx += THREADS
        assert len(loaded) == BM * 8
        b_loaded = []
        for tid in range(THREADS):
            idx = tid
            while idx < kbn * 8:
                row, c8 = idx >> 3, idx & 7
                b_loaded.append((row, c8))
                idx += THREADS
        assert len(b_loaded) == kbn * 8 and len(set(b_loaded)) == kbn * 8
        assert is_fc1 == (kbn == 32)


def check_mma_fragment_mapping() -> None:
    # A: 2 m16 atoms per warp, 4 k_steps. Every (row, 16B chunk) is fetched once.
    for m_warp in (0, 32):
        for k_step in range(4):
            covered = set()
            for lane in range(32):
                mat_id = lane >> 3
                row_in_mat = lane & 7
                a_row_local = ((mat_id & 1) << 3) + row_in_mat
                a_kc = mat_id >> 1
                for ma in range(2):
                    row = m_warp + ma * 16 + a_row_local
                    chunk = (k_step << 1) + a_kc
                    covered.add((row, chunk))
            want = {(r, c) for r in range(m_warp, m_warp + 32)
                    for c in (k_step * 2, k_step * 2 + 1)}
            assert covered == want
    # FC1 B: one n8 atom of gate + one of up per warp, n_warp in {0,8,16,24}.
    for n_warp in (0, 8, 16, 24):
        for k_step in range(4):
            b0, b1 = set(), set()
            for lane in range(32):
                mat_id = lane >> 3
                row_in_mat = lane & 7
                b_kc = mat_id & 1
                chunk = (k_step << 1) + b_kc
                row = n_warp + row_in_mat
                (b0 if mat_id < 2 else b1).add((row, chunk))
            want = {(r, c) for r in range(n_warp, n_warp + 8)
                    for c in (k_step * 2, k_step * 2 + 1)}
            assert b0 == want and b1 == want
    # FC2 B: two n8 atoms per warp, n_warp in {0,16,32,48}.
    for n_warp in (0, 16, 32, 48):
        for k_step in range(4):
            na0, na1 = set(), set()
            for lane in range(32):
                mat_id = lane >> 3
                row_in_mat = lane & 7
                b_kc = mat_id & 1
                b_row = n_warp + ((mat_id >> 1) << 3) + row_in_mat
                chunk = (k_step << 1) + b_kc
                (na0 if mat_id < 2 else na1).add((b_row, chunk))
            want0 = {(r, c) for r in range(n_warp, n_warp + 8)
                     for c in (k_step * 2, k_step * 2 + 1)}
            want1 = {(r, c) for r in range(n_warp + 8, n_warp + 16)
                     for c in (k_step * 2, k_step * 2 + 1)}
            assert na0 == want0 and na1 == want1


def check_scale_blocks() -> None:
    for N in (128, 256, 512, 2048):
        for kbn, is_fc1 in ((32, True), (64, False)):
            assert N % kbn == 0
            for n_base in range(0, N, kbn):
                gate_blocks = {(n_base + r) >> 7 for r in range(kbn)}
                assert gate_blocks == {n_base >> 7}
                if is_fc1:
                    up_blocks = {(N + n_base + r) >> 7 for r in range(kbn)}
                    assert up_blocks == {(N + n_base) >> 7}
                    for r in range(kbn):
                        col = n_base + r
                        assert (col >> 7) == (n_base >> 7)
                        assert ((N + col) >> 7) == ((N + n_base) >> 7)
    # Check output tile coverage: 8 warps cover every (row, col) of a 64 x kBN tile once.
    for kbn in (32, 64):
        covered = set()
        for warp in range(8):
            warp_m, warp_n = warp // 4, warp % 4
            m_warp = warp_m * 32
            n_warp = warp_n * (kbn // 4)
            # partner lanes cover 2 columns per group and 2 rows per lane pair
            for lane in range(32):
                group_id, tid_in_grp = lane >> 2, lane & 3
                for ma in range(2):
                    for na in range(kbn // 32):
                        r0 = m_warp + ma * 16 + group_id
                        r1 = r0 + 8
                        c0 = n_warp + na * 8 + tid_in_grp * 2
                        for r in (r0, r1):
                            for c in (c0, c0 + 1):
                                assert (r, c) not in covered
                                covered.add((r, c))
        assert covered == {(r, c) for r in range(64) for c in range(kbn)}


def simulate_pipeline(stages: int, num_k_stages: int) -> None:
    """Model cp.async groups, slot visibility and overwrite safety."""
    groups = []  # [stage_id, done]
    state = ["empty"] * stages  # "empty" | ("loading", stage) | ("loaded", stage) | ("reading", stage)
    computed_at = []

    def commit(stage: int) -> None:
        groups.append([stage, False])

    def wait_keep(newest: int) -> None:
        pending = [g for g in groups if not g[1]]
        for g in pending[:max(0, len(pending) - newest)]:
            g[1] = True

    def group_done(stage: int) -> bool:
        seen = False
        for g in groups:
            if g[0] == stage:
                seen = True
                if not g[1]:
                    return False
        return seen

    def barrier() -> None:
        for s in range(stages):
            st = state[s]
            if isinstance(st, tuple):
                kind, stage = st
                if kind == "reading":
                    state[s] = ("loaded", stage)
                elif kind == "loading" and group_done(stage):
                    state[s] = ("loaded", stage)

    def load(stage: int, slot: int, cur_stage: int) -> None:
        st = state[slot]
        if isinstance(st, tuple):
            kind, old = st
            assert kind not in ("loading", "reading"), (stage, slot, st)
            assert old < cur_stage, (stage, slot, st)
        state[slot] = ("loading", stage)
        commit(stage)

    def compute(stage: int, slot: int) -> None:
        st = state[slot]
        assert isinstance(st, tuple) and st == ("loaded", stage), (stage, slot, st)
        state[slot] = ("reading", stage)
        computed_at.append(stage)

    # Prologue
    load(0, 0, 0)
    if stages == 3:
        if num_k_stages > 1:
            load(1, 1, 0)
            wait_keep(1)
        else:
            wait_keep(0)
    else:
        wait_keep(0)
    barrier()

    for stage in range(num_k_stages):
        cur_slot = stage % stages
        if stages == 3:
            if stage + 2 < num_k_stages:
                pf = stage + 2
                load(pf, pf % stages, stage)
        else:
            if stage + 1 < num_k_stages:
                pf = stage + 1
                load(pf, pf % stages, stage)
        compute(stage, cur_slot)
        if stage + 1 < num_k_stages:
            if stages == 3:
                wait_keep(1 if (stage + 2 < num_k_stages) else 0)
            else:
                wait_keep(0)
            barrier()
    assert computed_at == list(range(num_k_stages))


def main() -> None:
    check_smem_layouts()
    check_swizzle_and_loads()
    check_mma_fragment_mapping()
    check_scale_blocks()
    for stages in (2, 3):
        for num_k in range(1, 20):
            simulate_pipeline(stages, num_k)
    print("verify_layout.py: all static layout/pipeline checks passed")


if __name__ == "__main__":
    main()
