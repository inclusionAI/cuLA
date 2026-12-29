# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 persistent IEEE-FP32 affine boundary summary composer.

Computes the exact causal left-to-right (forward) or right-to-left (backward)
composition of ``R`` dense FP32 boundary summaries:

    S = state_updates[first]
    for r in remaining_causal_order:
        S = S @ transitions[r] + state_updates[r]

Architecture (Hopper SM90, K=V=128, strictly IEEE FP32 ``FFMA``):
  - Adaptive CTA tiling keyed by effective head count ``eff_h`` (``H`` for
    single state composition, ``2 * H`` for fused ``compose_affine_pair_sm90``):
    ``BM = 64`` (2 CTAs/head, 256 threads = 8 warps = 2 warps/SMSP, ``4 x 8``
    micro-tile) for ``eff_h >= 20``, ``BM = 32`` (4 CTAs/head, 256 threads =
    8 warps = 2 warps/SMSP, ``4 x 4`` micro-tile) for ``10 < eff_h < 20``, and
    ``BM = 16`` (8 CTAs/head, 128 threads = 4 warps, ``4 x 4`` micro-tile) for
    ``eff_h <= 10``. All three tiers keep 4 rows/lane with register
    double-buffering for 100% vectorized ``LDS.128`` / ``STS.128`` SMEM traffic
    and zero register spills.
  - Transposed padded state ``sS_T[D, BM + 4]`` stays resident in SMEM across
    all ``R`` ranks (zero HBM state round-trips, 16-byte aligned bank-conflict-
    free ``LDS.128`` on both ``A`` and ``B``, only 2 CTA barriers per rank).
  - Full-matrix ``128 x 128`` double-buffered TMA ``sM[2]`` + overlapped TMA
    ``sH`` prefetch across ranks -> zero barriers inside the 128-K GEMM loop
    and 100% TMA global memory traffic (G2S loads + S2G epilogue store).
  - Strictly causal IEEE FP32 arithmetic (never TF32, no associative
    re-ordering), config-only ``(device_index, H, pair_mode)`` compile cache,
    and CUDA-Graph capture safe.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.kda.sm90.cp.summary_fwd import _make_smem_allocator
from cula.ops.kda.sm90.k2 import D, _get_current_custream

_M_HALF = 64  # each 128x128 transition matrix loaded as two 64x128 TMA tiles
_STAGES = 2  # full-matrix double buffering across ranks (2 x 64 KB = 128 KB)

_COMPOSE_CACHE: dict[tuple[int, int, bool], object] = {}
_COMPOSE_CACHE_MAXSIZE = 64


@cute.kernel
def compose_affine_sm90_kernel(
    tma_atom_m: cute.CopyAtom,
    tma_tensor_m: cute.Tensor,
    tma_atom_m_row: cute.CopyAtom,
    tma_tensor_m_row: cute.Tensor,
    tma_atom_h: cute.CopyAtom,
    tma_tensor_h: cute.Tensor,
    tma_atom_out: cute.CopyAtom,
    tma_tensor_out: cute.Tensor,
    tma_atom_out_m: cute.CopyAtom,
    tma_tensor_out_m: cute.Tensor,
    H: cutlass.Constexpr[int],
    BM: cutlass.Constexpr[int],
    PAIR_MODE: cutlass.Constexpr[bool],
    num_ranks: cutlass.Int32,
    reverse: cutlass.Int32,
):
    """Persistent IEEE-FP32 state composer: grid=(D // BM, H * (2 if PAIR_MODE else 1), 1)."""
    row_tile, head_idx, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx & cutlass.Int32(31)

    is_m_role = (head_idx >= cutlass.Int32(H)) if cutlass.const_expr(PAIR_MODE) else cutlass.Int32(0)
    real_h = (head_idx - cutlass.Int32(H)) if (cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0)) else head_idx

    TWO_N: cutlass.Constexpr[bool] = BM == 64
    RN_TOT: cutlass.Constexpr[int] = 8 if TWO_N else 4

    # 8-warp (2 warps/SMSP) for BM=64 (4x2 warps, 4x8 tile) and BM=32 (2x4 warps, 4x4 tile);
    # 4-warp (1 warp/SMSP) for BM=16 (1x4 warps, 4x4 tile, 8 CTAs/head for H <= 10).
    # All three configs keep RM=4 rows/lane for 100% vectorized LDS.128 / STS.128 on both A and B!
    ty_w = lane >> cutlass.Int32(3)  # 0..3 (4 rows/lane)
    tx_w = lane & cutlass.Int32(7)  # 0..7 (4 cols/lane per N-half)
    if cutlass.const_expr(BM == 64):
        wy = warp_idx >> cutlass.Int32(1)  # 0..3
        wx = warp_idx & cutlass.Int32(1)  # 0..1
        m_lo = wy * cutlass.Int32(16) + ty_w * cutlass.Int32(4)
        n_lo = wx * cutlass.Int32(64) + tx_w * cutlass.Int32(4)
    elif cutlass.const_expr(BM == 32):
        wy = warp_idx >> cutlass.Int32(2)  # 0..1
        wx = warp_idx & cutlass.Int32(3)  # 0..3
        m_lo = wy * cutlass.Int32(16) + ty_w * cutlass.Int32(4)
        n_lo = wx * cutlass.Int32(32) + tx_w * cutlass.Int32(4)
    else:
        m_lo = ty_w * cutlass.Int32(4)
        n_lo = warp_idx * cutlass.Int32(32) + tx_w * cutlass.Int32(4)
    n_hi = n_lo + cutlass.Int32(32)

    smem = _make_smem_allocator()

    # sS_T: [D, BM] padded stride BM + 4 (16-byte aligned for LDS.128, 0 bank conflicts).
    # sM:   [D, D, 2] full transition matrices double-buffered across ranks (128 KB).
    # sH:   [BM, D] staging buffer for state_updates[r] G2S and final out S2G (16-32 KB).
    sST_stride: cutlass.Constexpr[int] = BM + 4

    @cute.struct
    class ComposeStorage:
        buf_st: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, D * sST_stride], 128]
        buf_m: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, D * D * _STAGES], 128]
        buf_h: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BM * D], 128]
        bar_m: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, _STAGES], 16]
        bar_h: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 16]

    storage = smem.allocate(ComposeStorage)
    sS_T = storage.buf_st.get_tensor(cute.make_layout((D, BM), stride=(sST_stride, 1)))
    sM = storage.buf_m.get_tensor(cute.make_layout((D, D, _STAGES), stride=(D, 1, D * D)))
    sM_halves = storage.buf_m.get_tensor(cute.make_layout((_M_HALF, D, 2, _STAGES), stride=(D, 1, _M_HALF * D, D * D)))
    sH = storage.buf_h.get_tensor(cute.make_layout((BM, D), stride=(D, 1)))
    sMbarM_ptr = storage.bar_m.data_ptr()
    sMbarH_ptr = storage.bar_h.data_ptr()

    if warp_idx == 0:
        with cute.arch.elect_one():
            for s in cutlass.range_constexpr(_STAGES):
                cute.arch.mbarrier_init(sMbarM_ptr + cutlass.Int32(s), cutlass.Int32(1))
            cute.arch.mbarrier_init(sMbarH_ptr, cutlass.Int32(1))
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    gSrc_m = cute.local_tile(tma_tensor_m, (_M_HALF, D), (None, None, None))
    tMs, tMg = cpasync.tma_partition(
        tma_atom_m, 0, cute.make_layout(1), cute.group_modes(sM_halves, 0, 2), cute.group_modes(gSrc_m, 0, 2)
    )
    gSrc_m_row = cute.local_tile(tma_tensor_m_row, (BM, D), (None, None, None))
    tMrows, tMrowg = cpasync.tma_partition(
        tma_atom_m_row, 0, cute.make_layout(1), cute.group_modes(sH, 0, 2), cute.group_modes(gSrc_m_row, 0, 2)
    )
    gSrc_h = cute.local_tile(tma_tensor_h, (BM, D), (None, None, None))
    tHs, tHg = cpasync.tma_partition(
        tma_atom_h, 0, cute.make_layout(1), cute.group_modes(sH, 0, 2), cute.group_modes(gSrc_h, 0, 2)
    )
    gDst_out = cute.local_tile(tma_tensor_out, (BM, D), (None, None, None))
    tOs, tOg = cpasync.tma_partition(
        tma_atom_out, 0, cute.make_layout(1), cute.group_modes(sH, 0, 2), cute.group_modes(gDst_out, 0, 2)
    )
    gDst_out_m = cute.local_tile(tma_tensor_out_m, (BM, D), (None, None, None))
    tOms, tOmg = cpasync.tma_partition(
        tma_atom_out_m, 0, cute.make_layout(1), cute.group_modes(sH, 0, 2), cute.group_modes(gDst_out_m, 0, 2)
    )

    TMA_M_BYTES: cutlass.Constexpr[int] = D * D * 4
    TMA_H_BYTES: cutlass.Constexpr[int] = BM * D * 4

    # Persistent FP32 accumulator + double-buffered LDS.128 operand registers per thread.
    acc = cute.make_rmem_tensor(cute.make_layout((4, RN_TOT), stride=(RN_TOT, 1)), cutlass.Float32)
    ra0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
    rb0 = cute.make_rmem_tensor(cute.make_layout((RN_TOT,), stride=(1,)), cutlass.Float32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
    rb1 = cute.make_rmem_tensor(cute.make_layout((RN_TOT,), stride=(1,)), cutlass.Float32)

    # Prologue: TMA-load state_updates[first_r] (or transitions[first_r] for M-role) into sH, transpose into sS_T.
    first_r = (num_ranks - cutlass.Int32(1)) if reverse != cutlass.Int32(0) else cutlass.Int32(0)
    slot0 = first_r * cutlass.Int32(H) + real_h
    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(sMbarH_ptr, cutlass.Int32(TMA_H_BYTES))
        if cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0):
            cute.copy(
                tma_atom_m_row, tMrowg[(None, row_tile, cutlass.Int32(0), slot0)], tMrows[(None,)], tma_bar_ptr=sMbarH_ptr
            )
        else:
            cute.copy(tma_atom_h, tHg[(None, row_tile, cutlass.Int32(0), slot0)], tHs[(None,)], tma_bar_ptr=sMbarH_ptr)
    cute.arch.mbarrier_wait(sMbarH_ptr, cutlass.Int32(0))
    phase_h = cutlass.Int32(1)

    for rm in cutlass.range_constexpr(4):
        r0 = m_lo + cutlass.Int32(rm)
        for j in cutlass.range_constexpr(4):
            acc[rm, j] = sH[r0, n_lo + cutlass.Int32(j)]
            if cutlass.const_expr(TWO_N):
                acc[rm, 4 + j] = sH[r0, n_hi + cutlass.Int32(j)]
    for j in cutlass.range_constexpr(4):
        c0 = n_lo + cutlass.Int32(j)
        c1 = n_hi + cutlass.Int32(j)
        for rm in cutlass.range_constexpr(4):
            sS_T[c0, m_lo + cutlass.Int32(rm)] = acc[rm, j]
            if cutlass.const_expr(TWO_N):
                sS_T[c1, m_lo + cutlass.Int32(rm)] = acc[rm, 4 + j]
    cute.arch.barrier()

    # Prefetch step = 0: M[r1] into sM[0] and (for H-role) state_updates[r1] into sH.
    num_steps = num_ranks - cutlass.Int32(1)
    r_first_step = (num_ranks - cutlass.Int32(2)) if reverse != cutlass.Int32(0) else cutlass.Int32(1)
    slot_first = r_first_step * cutlass.Int32(H) + real_h
    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(sMbarM_ptr, cutlass.Int32(TMA_M_BYTES))
            if not (cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0)):
                cute.arch.mbarrier_arrive_and_expect_tx(sMbarH_ptr, cutlass.Int32(TMA_H_BYTES))
        cute.copy(
            tma_atom_m,
            tMg[(None, cutlass.Int32(0), cutlass.Int32(0), slot_first)],
            tMs[(None, cutlass.Int32(0), cutlass.Int32(0))],
            tma_bar_ptr=sMbarM_ptr,
        )
        cute.copy(
            tma_atom_m,
            tMg[(None, cutlass.Int32(1), cutlass.Int32(0), slot_first)],
            tMs[(None, cutlass.Int32(1), cutlass.Int32(0))],
            tma_bar_ptr=sMbarM_ptr,
        )
        if not (cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0)):
            cute.copy(
                tma_atom_h,
                tHg[(None, row_tile, cutlass.Int32(0), slot_first)],
                tHs[(None,)],
                tma_bar_ptr=sMbarH_ptr,
            )

    cur_s = cutlass.Int32(0)
    phase_m = cutlass.Int32(0)

    for step in cutlass.range(num_steps, unroll=1):
        # 1. Load state_updates[r_idx] from sH into registers (or zero-init for M-role).
        if cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0):
            acc.fill(0.0)
        else:
            cute.arch.mbarrier_wait(sMbarH_ptr, phase_h)
            phase_h = phase_h ^ cutlass.Int32(1)
            for rm in cutlass.range_constexpr(4):
                r0 = m_lo + cutlass.Int32(rm)
                for j in cutlass.range_constexpr(4):
                    acc[rm, j] = sH[r0, n_lo + cutlass.Int32(j)]
                    if cutlass.const_expr(TWO_N):
                        acc[rm, 4 + j] = sH[r0, n_hi + cutlass.Int32(j)]
        # Synchronizes sH reads, previous-step sM[next_s] reads, AND previous-step sS_T writes!
        cute.arch.barrier()

        # 2. Immediately prefetch next rank's full M and (for H-role) H into sM[next_s] and sH!
        next_s = cutlass.Int32(1) - cur_s
        if step + cutlass.Int32(1) < num_steps:
            r_next = (num_ranks - cutlass.Int32(3) - step) if reverse != cutlass.Int32(0) else (step + cutlass.Int32(2))
            slot_next = r_next * cutlass.Int32(H) + real_h
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(sMbarM_ptr + next_s, cutlass.Int32(TMA_M_BYTES))
                    if not (cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0)):
                        cute.arch.mbarrier_arrive_and_expect_tx(sMbarH_ptr, cutlass.Int32(TMA_H_BYTES))
                cute.copy(
                    tma_atom_m,
                    tMg[(None, cutlass.Int32(0), cutlass.Int32(0), slot_next)],
                    tMs[(None, cutlass.Int32(0), next_s)],
                    tma_bar_ptr=sMbarM_ptr + next_s,
                )
                cute.copy(
                    tma_atom_m,
                    tMg[(None, cutlass.Int32(1), cutlass.Int32(0), slot_next)],
                    tMs[(None, cutlass.Int32(1), next_s)],
                    tma_bar_ptr=sMbarM_ptr + next_s,
                )
                if not (cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0)):
                    cute.copy(
                        tma_atom_h,
                        tHg[(None, row_tile, cutlass.Int32(0), slot_next)],
                        tHs[(None,)],
                        tma_bar_ptr=sMbarH_ptr,
                    )

        # 3. Wait for current rank's M[r_idx] and run register-double-buffered 128-K IEEE-FP32 GEMM!
        cute.arch.mbarrier_wait(sMbarM_ptr + cur_s, phase_m)

        for j in cutlass.range_constexpr(4):
            ra0[j] = sS_T[cutlass.Int32(0), m_lo + cutlass.Int32(j)]
            rb0[j] = sM[cutlass.Int32(0), n_lo + cutlass.Int32(j), cur_s]
            if cutlass.const_expr(TWO_N):
                rb0[4 + j] = sM[cutlass.Int32(0), n_hi + cutlass.Int32(j), cur_s]

        for k_outer in cutlass.range(0, D, 4, unroll=1):
            k1 = k_outer + cutlass.Int32(1)
            for j in cutlass.range_constexpr(4):
                ra1[j] = sS_T[k1, m_lo + cutlass.Int32(j)]
                rb1[j] = sM[k1, n_lo + cutlass.Int32(j), cur_s]
                if cutlass.const_expr(TWO_N):
                    rb1[4 + j] = sM[k1, n_hi + cutlass.Int32(j), cur_s]
            for rm in cutlass.range_constexpr(4):
                a_val = ra0[rm]
                for cn in cutlass.range_constexpr(RN_TOT):
                    acc[rm, cn] = a_val * rb0[cn] + acc[rm, cn]

            k2 = k_outer + cutlass.Int32(2)
            for j in cutlass.range_constexpr(4):
                ra0[j] = sS_T[k2, m_lo + cutlass.Int32(j)]
                rb0[j] = sM[k2, n_lo + cutlass.Int32(j), cur_s]
                if cutlass.const_expr(TWO_N):
                    rb0[4 + j] = sM[k2, n_hi + cutlass.Int32(j), cur_s]
            for rm in cutlass.range_constexpr(4):
                a_val = ra1[rm]
                for cn in cutlass.range_constexpr(RN_TOT):
                    acc[rm, cn] = a_val * rb1[cn] + acc[rm, cn]

            k3 = k_outer + cutlass.Int32(3)
            for j in cutlass.range_constexpr(4):
                ra1[j] = sS_T[k3, m_lo + cutlass.Int32(j)]
                rb1[j] = sM[k3, n_lo + cutlass.Int32(j), cur_s]
                if cutlass.const_expr(TWO_N):
                    rb1[4 + j] = sM[k3, n_hi + cutlass.Int32(j), cur_s]
            for rm in cutlass.range_constexpr(4):
                a_val = ra0[rm]
                for cn in cutlass.range_constexpr(RN_TOT):
                    acc[rm, cn] = a_val * rb0[cn] + acc[rm, cn]

            k4 = k_outer + cutlass.Int32(4)
            if k4 < cutlass.Int32(D):
                for j in cutlass.range_constexpr(4):
                    ra0[j] = sS_T[k4, m_lo + cutlass.Int32(j)]
                    rb0[j] = sM[k4, n_lo + cutlass.Int32(j), cur_s]
                    if cutlass.const_expr(TWO_N):
                        rb0[4 + j] = sM[k4, n_hi + cutlass.Int32(j), cur_s]
            for rm in cutlass.range_constexpr(4):
                a_val = ra1[rm]
                for cn in cutlass.range_constexpr(RN_TOT):
                    acc[rm, cn] = a_val * rb1[cn] + acc[rm, cn]

        # 4. Update sS_T in-place via STS.128 (next iteration's step-1 barrier guards sS_T reads!).
        cute.arch.barrier()
        if step + cutlass.Int32(1) < num_steps:
            for j in cutlass.range_constexpr(4):
                c0 = n_lo + cutlass.Int32(j)
                c1 = n_hi + cutlass.Int32(j)
                for rm in cutlass.range_constexpr(4):
                    sS_T[c0, m_lo + cutlass.Int32(rm)] = acc[rm, j]
                    if cutlass.const_expr(TWO_N):
                        sS_T[c1, m_lo + cutlass.Int32(rm)] = acc[rm, 4 + j]

        cur_s = next_s
        if cur_s == cutlass.Int32(0):
            phase_m = phase_m ^ cutlass.Int32(1)

    # Epilogue: stage final acc [BM, D] directly into idle sH via STS.128 and TMA S2G store!
    for rm in cutlass.range_constexpr(4):
        r0 = m_lo + cutlass.Int32(rm)
        for j in cutlass.range_constexpr(4):
            sH[r0, n_lo + cutlass.Int32(j)] = acc[rm, j]
            if cutlass.const_expr(TWO_N):
                sH[r0, n_hi + cutlass.Int32(j)] = acc[rm, 4 + j]
    cute.arch.fence_view_async_shared()
    cute.arch.barrier()
    if warp_idx == 0:
        if cutlass.const_expr(PAIR_MODE) and is_m_role != cutlass.Int32(0):
            cute.copy(tma_atom_out_m, tOms[(None,)], tOmg[(None, row_tile, cutlass.Int32(0), real_h)])
        else:
            cute.copy(tma_atom_out, tOs[(None,)], tOg[(None, row_tile, cutlass.Int32(0), real_h)])
        with cute.arch.elect_one():
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)


@cute.jit
def run_compose_affine_sm90(
    state_updates: cute.Tensor,
    transitions: cute.Tensor,
    out: cute.Tensor,
    out_m: cute.Tensor,
    H: cutlass.Constexpr[int],
    BM: cutlass.Constexpr[int],
    PAIR_MODE: cutlass.Constexpr[bool],
    num_ranks: cutlass.Int32,
    reverse: cutlass.Int32,
    stream: cuda_drv.CUstream,
):
    m_smem_layout = cute.make_layout((_M_HALF, D), stride=(D, 1))
    m_view = cute.make_tensor(
        transitions.iterator,
        cute.make_layout((D, D, num_ranks * H), stride=(D, 1, D * D)),
    )
    tma_atom_m, tma_tensor_m = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), m_view, m_smem_layout, (_M_HALF, D)
    )

    h_smem_layout = cute.make_layout((BM, D), stride=(D, 1))
    tma_atom_m_row, tma_tensor_m_row = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), m_view, h_smem_layout, (BM, D)
    )
    h_view = cute.make_tensor(
        state_updates.iterator,
        cute.make_layout((D, D, num_ranks * H), stride=(D, 1, D * D)),
    )
    tma_atom_h, tma_tensor_h = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), h_view, h_smem_layout, (BM, D))

    out_view = cute.make_tensor(
        out.iterator,
        cute.make_layout((D, D, H), stride=(D, 1, D * D)),
    )
    tma_atom_out, tma_tensor_out = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), out_view, h_smem_layout, (BM, D)
    )
    out_m_view = cute.make_tensor(
        out_m.iterator,
        cute.make_layout((D, D, H), stride=(D, 1, D * D)),
    )
    tma_atom_out_m, tma_tensor_out_m = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), out_m_view, h_smem_layout, (BM, D)
    )

    smem_bytes = 200 * 1024 if cutlass.const_expr(BM == 64) else (168 * 1024 if cutlass.const_expr(BM == 32) else 152 * 1024)
    block_threads: cutlass.Constexpr[int] = 256 if cutlass.const_expr(BM >= 32) else 128
    grid_h: cutlass.Constexpr[int] = (2 * H) if cutlass.const_expr(PAIR_MODE) else H
    compose_affine_sm90_kernel(
        tma_atom_m,
        tma_tensor_m,
        tma_atom_m_row,
        tma_tensor_m_row,
        tma_atom_h,
        tma_tensor_h,
        tma_atom_out,
        tma_tensor_out,
        tma_atom_out_m,
        tma_tensor_out_m,
        H,
        BM,
        PAIR_MODE,
        num_ranks,
        reverse,
    ).launch(
        grid=(D // BM, grid_h, 1),
        block=[block_threads, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


def _compile_compose_sm90(H: int, pair_mode: bool):
    sym_in = cute.sym_int()
    sym_out = cute.sym_int()
    eff_h = (2 * H) if pair_mode else H
    bm = 64 if eff_h >= 20 else (32 if eff_h > 10 else 16)
    return cute.compile(
        run_compose_affine_sm90,
        make_fake_compact_tensor(cutlass.Float32, (sym_in,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_in,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_out,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_out,), assumed_align=16),
        H,
        bm,
        pair_mode,
        cutlass.Int32(2),
        cutlass.Int32(0),
        make_fake_stream(),
        options="--enable-tvm-ffi --opt-level=3",
    )


def _get_compiled_compose(device_index: int, H: int, pair_mode: bool = False):
    key = (device_index, H, pair_mode)
    cached = _COMPOSE_CACHE.get(key)
    if cached is None:
        if len(_COMPOSE_CACHE) >= _COMPOSE_CACHE_MAXSIZE:
            _COMPOSE_CACHE.pop(next(iter(_COMPOSE_CACHE)))
        cached = _compile_compose_sm90(H, pair_mode)
        _COMPOSE_CACHE[key] = cached
    return cached


def compose_affine_summaries_sm90(
    state_updates: torch.Tensor,
    transitions: torch.Tensor,
    *,
    reverse: bool,
) -> torch.Tensor:
    """Fuse strict causal IEEE-FP32 affine composition on Hopper SM90.

    Expects contiguous CUDA FP32 tensors with shapes ``[R, H, 128, 128]``.
    """
    if state_updates.ndim != 4 or transitions.ndim != 4:
        raise ValueError("compose_affine_summaries_sm90 expects [R, H, 128, 128] tensors")
    R, H, V_dim, K_dim = state_updates.shape
    if V_dim != D or K_dim != D or transitions.shape != (R, H, D, D):
        raise ValueError(
            f"compose_affine_summaries_sm90 requires [R, H, {D}, {D}] tensors; "
            f"got state_updates={tuple(state_updates.shape)}, transitions={tuple(transitions.shape)}"
        )
    if not (state_updates.is_cuda and transitions.is_cuda):
        raise TypeError("compose_affine_summaries_sm90 requires CUDA tensors")
    if state_updates.device != transitions.device:
        raise ValueError("state_updates and transitions must be on the same CUDA device")
    if state_updates.dtype != torch.float32 or transitions.dtype != torch.float32:
        raise TypeError("compose_affine_summaries_sm90 requires float32 tensors")
    if R == 0:
        return state_updates.new_zeros((H, D, D))
    if R == 1:
        return state_updates[0].clone(memory_format=torch.contiguous_format)

    su_c = state_updates.contiguous()
    tr_c = transitions.contiguous()
    device = su_c.device
    out = torch.empty((H, D, D), dtype=torch.float32, device=device)
    dev_idx = device.index if device.index is not None else 0
    with torch.cuda.device(device):
        fn = _get_compiled_compose(dev_idx, H, False)
        stream = _get_current_custream(device)
        out_flat = out.reshape(-1)
        fn(su_c.reshape(-1), tr_c.reshape(-1), out_flat, out_flat, R, 1 if reverse else 0, stream)
    return out


def compose_affine_pair_sm90(
    state_updates: torch.Tensor,
    transitions: torch.Tensor,
    *,
    reverse: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse causal IEEE-FP32 ``(H_out, M_out)`` segment composition in one SM90 launch.

    Returns contiguous ``[H, 128, 128]`` FP32 tensors ``(h_out, m_out)`` where
    ``h_out`` is the affine composition and ``m_out`` is the causal transition
    product in the same order.
    """
    if state_updates.ndim != 4 or transitions.ndim != 4:
        raise ValueError("compose_affine_pair_sm90 expects [R, H, 128, 128] tensors")
    R, H, V_dim, K_dim = state_updates.shape
    if V_dim != D or K_dim != D or transitions.shape != (R, H, D, D):
        raise ValueError(
            f"compose_affine_pair_sm90 requires [R, H, {D}, {D}] tensors; "
            f"got state_updates={tuple(state_updates.shape)}, transitions={tuple(transitions.shape)}"
        )
    if R == 1:
        return (
            state_updates[0].clone(memory_format=torch.contiguous_format),
            transitions[0].clone(memory_format=torch.contiguous_format),
        )
    su_c = state_updates.contiguous()
    tr_c = transitions.contiguous()
    device = su_c.device
    out_h = torch.empty((H, D, D), dtype=torch.float32, device=device)
    out_m = torch.empty((H, D, D), dtype=torch.float32, device=device)
    dev_idx = device.index if device.index is not None else 0
    with torch.cuda.device(device):
        fn = _get_compiled_compose(dev_idx, H, True)
        stream = _get_current_custream(device)
        fn(su_c.reshape(-1), tr_c.reshape(-1), out_h.reshape(-1), out_m.reshape(-1), R, 1 if reverse else 0, stream)
    return out_h, out_m
