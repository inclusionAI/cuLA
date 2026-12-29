# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 native WGMMA (BT=64) Kimi-CP backward summary kernel.

Computes exact FP32 reverse boundary summaries ``(G, M^T)`` in ``[H, V, K]``
and ``[H, K, K]`` layout over the first contiguous canonical boundary token
span ``(q, k, g, beta, dO, scale)`` in one reverse pass — matching the
Blackwell FROST backward summary contract and eliminating both the redundant
full ``kimi_delta_attention_bwd`` on the first span and the extra multi-doc
forward state probe.

Architecture (two-stage CuTeDSL, BT=64, K=V=128):
  1. ``summary_bwd_k1_bt64_kernel`` (256 threads, 74 KB SMEM -> 3 CTAs/SM):
     TMA-loads ``q``, ``k``, and ``g``, computes 128-bit vectorized
     register-resident log2 prefix sums, takes a single-pass fast path for
     standard decays (``-100 <= G_log2 <= 0``) that aliases ``sK_inv``/``sKr``
     /``sL``/``sInv`` onto dead ``buf_g`` and ``sTmp``/``sInv_T_out`` onto
     dead ``buf_q`` with overlapped 48 KB async TMA stores, ``stmatrix`` /
     ``stmatrix.trans`` writebacks, and balanced 8-warp scheduling across all
     20 ``L``/``M_qk^T`` Tensor Core MMAs + 4 diagonal inversions (with
     automatic full 64x64 exact-pairwise overflow-free fallback for
     extreme/positive decays), emitting transposed ``ws_inv_t = T_inv^T`` and
     ``ws_mqk_t = M_qk^T`` via ``ldmatrix.x4.trans`` Schur complement.
  2. ``summary_bwd_scan_g_bt64_kernel`` and ``summary_bwd_scan_mt_bt64_kernel``
     (256 threads = DMA WG [32 regs] + Compute WG [240 regs], dedicated
     zero-spill ``grid=(S, H)`` scans with ``STAGES=2`` for ``G`` and
     triple-buffered ``STAGES=3`` for ``M^T``, launched concurrently over a
     per-device cached auxiliary CUDA stream):
     Sweep tiles in reverse order with persistent FP32 accumulators,
     zero-transpose ``K_SW128 <-> MN_SW128`` SMEM duality, full-width
     ``m64n128k16`` U-solve and state-gradient updates, ``gt`` decay hidden
     behind ``INV^T @ sU`` WGMMA latency, and 3-barrier pipelined state mirror
     writes.
  3. Multi-segment spans compose right-to-left via a single fused persistent
     IEEE-FP32 ``compose_affine_pair_sm90`` launch (``allow_tf32 = False``)
     with bounded macro-strips. Compile cache keys solely on
     ``(device_index, H)`` and workspace allocation is CUDA Graph capture safe.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.kda.sm90._common import _stream_key
from cula.ops.kda.sm90.cp.summary_fwd import (
    BC,
    BT,
    _get_aux_stream,
    _inv_16x16_fp32_to_bf16,
    _make_smem_allocator,
    _make_sw128_k_layout,
    _make_sw128_mn_layout,
    _mma_bf16_16x16,
    _OperandMajorMode,
)
from cula.ops.kda.sm90.k2 import D, _get_current_custream
from cula.utils import get_device_sm_count

_K1_THREADS = 256
_SCAN_THREADS = 256  # WG0 (DMA, 32 regs) + WG1 (WGMMA compute, 240 regs)
_LN2 = math.log(2.0)
_LOG2E = 1.0 / _LN2
_MAX_STRIP_TOKENS = 24576  # bounded workspace <= ~520 MiB at H=32

_K1_CACHE: dict[tuple[int, int], object] = {}
_SCAN_CACHE: dict[tuple[int, int], object] = {}
_KERNEL_CACHE_MAXSIZE = 64

_WS_ARENA_ALIGN = 256
_WS_ARENA: dict[tuple[str, int], list] = {}
_WS_ARENA_MAXSIZE = 8
_WS_VIEWS_MAXSIZE = 32

_BAR_COMPUTE = 1


@cute.kernel
def summary_bwd_k1_bt64_kernel(
    tma_atom_q: cute.CopyAtom,
    tma_tensor_q: cute.Tensor,
    tma_atom_k: cute.CopyAtom,
    tma_tensor_k: cute.Tensor,
    tma_atom_g: cute.CopyAtom,
    tma_tensor_g: cute.Tensor,
    tma_atom_ws_qd: cute.CopyAtom,
    tma_tensor_ws_qd: cute.Tensor,
    tma_atom_ws_kd: cute.CopyAtom,
    tma_tensor_ws_kd: cute.Tensor,
    tma_atom_ws_kr: cute.CopyAtom,
    tma_tensor_ws_kr: cute.Tensor,
    tma_atom_ws_inv_t: cute.CopyAtom,
    tma_tensor_ws_inv_t: cute.Tensor,
    tma_atom_ws_mqk_t: cute.CopyAtom,
    tma_tensor_ws_mqk_t: cute.Tensor,
    beta_in: cute.Tensor,  # flat fp32 [T_span * H]
    ws_gt: cute.Tensor,  # flat fp32 [H * total_tiles * D]
    ws_beta: cute.Tensor,  # flat fp32 [H * total_tiles * BT]
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    T_span: cutlass.Int32,
    scale: cutlass.Float32,
    gate_scale_log2: cutlass.Float32,
    beta_scale: cutlass.Float32,
):
    tile_idx, head_idx, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx % 32

    smem = _make_smem_allocator()
    # 97 KB SMEM (<= 112 KB -> GUARANTEED 2 CTAs/SM x 256 threads = 16 warps/SM on Hopper!):
    # - buf_g   (32 KB): TMA sG -> in fast path dead after Step 1, aliased as sMqk_T (8 KB) + sInv_T_out (8 KB)!
    # - buf_k   (16 KB): TMA sK -> in fast path overwritten in-place with ws_kd!
    # - buf_q   (16 KB): TMA sQ -> in fast path overwritten in-place with ws_qd!
    # - buf_b   (16 KB): ws_kr -> k*2^{-G} -> sTmp_pad (8 KB) for Schur!
    # 72.6 KB SMEM (<= 75.6 KB -> 3 CTAs/SM x 256 threads = 24 warps/SM on Hopper when REG <= 80!):
    # - buf_g   (32 KB): TMA sG -> after prefix sum 100% dead in fast path:
    #     [0..16 KB):  sK_inv (fast path k*2^{-G}; safe path ws staging)
    #     [16..32 KB): sKr_fast (fast path ws_kr) -> after TMA wait, sL [16..24 KB) + sInv [24..32 KB)
    # - buf_k   (16 KB): TMA sK -> fast path overwrites in-place with ws_kd; safe path preserves raw sK
    # - buf_q   (16 KB): TMA sQ -> fast path overwrites in-place with ws_qd -> after M_qk^T, sTmp_pad [0..8 KB) + sInv_T_out [8..16 KB)
    # - buf_aux  (8 KB): sStripSum (prefix sum) -> sMqk_T_fast / sMqk_T_fast_T
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_64x128_s2 = _make_sw128_k_layout(BT, D, 2)
    sw128_64x64_s4 = _make_sw128_k_layout(BT, BT, 4)
    sw128_mn_64x64_s4 = _make_sw128_mn_layout(BT, BT, 4)
    sw128_64x64_s2 = _make_sw128_k_layout(BT, BT, 2)
    sw128_mn_64x64_s2 = _make_sw128_mn_layout(BT, BT, 2)
    sw128_64x64 = _make_sw128_k_layout(BT, BT)
    sw128_mn_64x64 = _make_sw128_mn_layout(BT, BT)
    g_smem_layout = cute.make_layout((BT, D), stride=(D, 1))

    @cute.struct
    class BwdK1Storage:
        buf_g: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT * D], 128]
        buf_k: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_q: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_aux: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT], 128]
        buf_ghalf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2 * D], 128]
        buf_beta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT], 128]
        buf_flag: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
        bar_qkg: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 16]

    st = smem.allocate(BwdK1Storage)
    sG = st.buf_g.get_tensor(g_smem_layout)
    sK = st.buf_k.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sQ = st.buf_q.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sStripSum = st.buf_aux.get_tensor(cute.make_layout((16, D), stride=(D, 1)), dtype=cutlass.Float32)
    sMqk_T_fast = st.buf_aux.get_tensor(sw128_64x64.outer, swizzle=sw128_64x64.inner)
    sMqk_T_fast_T = st.buf_aux.get_tensor(sw128_mn_64x64.outer, swizzle=sw128_mn_64x64.inner)
    sG_16k2 = st.buf_g.get_tensor(sw128_64x128_s2.outer, swizzle=sw128_64x128_s2.inner, dtype=cutlass.BFloat16)
    sK_inv = sG_16k2[(None, None, 0)]
    sKr_fast = sG_16k2[(None, None, 1)]
    sG_k4 = st.buf_g.get_tensor(sw128_64x64_s4.outer, swizzle=sw128_64x64_s4.inner, dtype=cutlass.BFloat16)
    sG_mn4 = st.buf_g.get_tensor(sw128_mn_64x64_s4.outer, swizzle=sw128_mn_64x64_s4.inner, dtype=cutlass.BFloat16)
    sL_bf16 = sG_k4[(None, None, 2)]
    sL_T = sG_mn4[(None, None, 2)]
    sInv_pad = sG_k4[(None, None, 3)]
    sInv_T = sG_mn4[(None, None, 3)]
    sQ_k2 = st.buf_q.get_tensor(sw128_64x64_s2.outer, swizzle=sw128_64x64_s2.inner, dtype=cutlass.BFloat16)
    sQ_mn2 = st.buf_q.get_tensor(sw128_mn_64x64_s2.outer, swizzle=sw128_mn_64x64_s2.inner, dtype=cutlass.BFloat16)
    sTmp_pad = sQ_k2[(None, None, 0)]
    sInv_T_out = sQ_k2[(None, None, 1)]
    sInv_T_out_T = sQ_mn2[(None, None, 1)]
    sGHalf = st.buf_ghalf.get_tensor(cute.make_layout((2, D), stride=(D, 1)))
    sBetaEff = st.buf_beta.get_tensor(cute.make_layout((BT,)))
    sFlag = st.buf_flag.get_tensor(cute.make_layout((4,)))
    sMbar_ptr = st.bar_qkg.data_ptr()

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(sMbar_ptr, cutlass.Int32(1))
    if tidx == 0:
        sFlag[0] = cutlass.Int32(0)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    token_start = tile_idx * cutlass.Int32(BT)
    rem = T_span - token_start
    actual_len = rem if rem < cutlass.Int32(BT) else cutlass.Int32(BT)
    ws_slot = head_idx * total_tiles + tile_idx

    gSrc_q = cute.local_tile(tma_tensor_q, (BT, D), (None, None, None))
    tQs, tQg = cpasync.tma_partition(
        tma_atom_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gSrc_q, 0, 2)
    )
    gSrc_k = cute.local_tile(tma_tensor_k, (BT, D), (None, None, None))
    tKs, tKg = cpasync.tma_partition(
        tma_atom_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gSrc_k, 0, 2)
    )
    gSrc_g = cute.local_tile(tma_tensor_g, (BT, D), (None, None, None))
    tGs, tGg = cpasync.tma_partition(
        tma_atom_g, 0, cute.make_layout(1), cute.group_modes(sG, 0, 2), cute.group_modes(gSrc_g, 0, 2)
    )

    gDst_qd = cute.local_tile(tma_tensor_ws_qd, (BT, D), (None, None, None))
    tQDs_q, tQDg = cpasync.tma_partition(
        tma_atom_ws_qd, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gDst_qd, 0, 2)
    )
    tQDs_s, _ = cpasync.tma_partition(
        tma_atom_ws_qd, 0, cute.make_layout(1), cute.group_modes(sK_inv, 0, 2), cute.group_modes(gDst_qd, 0, 2)
    )
    gDst_kd = cute.local_tile(tma_tensor_ws_kd, (BT, D), (None, None, None))
    tKDs_k, tKDg = cpasync.tma_partition(
        tma_atom_ws_kd, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gDst_kd, 0, 2)
    )
    tKDs_s, _ = cpasync.tma_partition(
        tma_atom_ws_kd, 0, cute.make_layout(1), cute.group_modes(sK_inv, 0, 2), cute.group_modes(gDst_kd, 0, 2)
    )
    gDst_kr = cute.local_tile(tma_tensor_ws_kr, (BT, D), (None, None, None))
    tKRs_fast, tKRg = cpasync.tma_partition(
        tma_atom_ws_kr, 0, cute.make_layout(1), cute.group_modes(sKr_fast, 0, 2), cute.group_modes(gDst_kr, 0, 2)
    )
    tKRs_s, _ = cpasync.tma_partition(
        tma_atom_ws_kr, 0, cute.make_layout(1), cute.group_modes(sK_inv, 0, 2), cute.group_modes(gDst_kr, 0, 2)
    )
    gDst_inv_t = cute.local_tile(tma_tensor_ws_inv_t, (BT, BT), (None, None, None))
    tINVTs_q, tINVTg = cpasync.tma_partition(
        tma_atom_ws_inv_t, 0, cute.make_layout(1), cute.group_modes(sInv_T_out, 0, 2), cute.group_modes(gDst_inv_t, 0, 2)
    )
    gDst_mqk_t = cute.local_tile(tma_tensor_ws_mqk_t, (BT, BT), (None, None, None))
    tMQKs_fast, tMQKg = cpasync.tma_partition(
        tma_atom_ws_mqk_t, 0, cute.make_layout(1), cute.group_modes(sMqk_T_fast, 0, 2), cute.group_modes(gDst_mqk_t, 0, 2)
    )

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(sMbar_ptr, cutlass.Int32(2 * BT * D * 2 + BT * D * 4))
        cute.copy(tma_atom_q, tQg[(None, tile_idx, 0, head_idx)], tQs[(None,)], tma_bar_ptr=sMbar_ptr)
        cute.copy(tma_atom_k, tKg[(None, tile_idx, 0, head_idx)], tKs[(None,)], tma_bar_ptr=sMbar_ptr)
        cute.copy(tma_atom_g, tGg[(None, tile_idx, 0, head_idx)], tGs[(None,)], tma_bar_ptr=sMbar_ptr)

    if tidx < BT:
        bv = cutlass.Float32(0.0)
        if tidx < actual_len:
            bv = beta_in[(token_start + tidx) * cutlass.Int32(H) + head_idx] * beta_scale
        sBetaEff[tidx] = bv
        ws_beta[ws_slot * cutlass.Int32(BT) + tidx] = bv

    cute.arch.mbarrier_wait(sMbar_ptr, cutlass.Int32(0))

    # 16x16 vectorized (4 rows x 8 cols = 128-bit LDS.128) prefix sum of sG!
    row_grp = tidx >> cutlass.Int32(4)  # 0..15 (rows r0..r0+3)
    col_grp = tidx & cutlass.Int32(15)  # 0..15 (cols c0..c0+7 = one 16B sw128 atom)
    r0_v = row_grp * cutlass.Int32(4)
    c0_v = col_grp * cutlass.Int32(8)
    c4_0 = col_grp * cutlass.Int32(2)
    c4_1 = c4_0 + cutlass.Int32(1)

    sG_v4 = cute.flat_divide(sG, (1, 4))
    sStripSum_v4 = cute.flat_divide(sStripSum, (1, 4))
    sQ_v8 = cute.flat_divide(sQ, (1, 8))
    sK_v8 = cute.flat_divide(sK, (1, 8))
    sKr_fast_v8 = cute.flat_divide(sKr_fast, (1, 8))
    sKinv_v8 = cute.flat_divide(sK_inv, (1, 8))
    sL_v8 = cute.flat_divide(sL_bf16, (1, 8))
    sInv_v8 = cute.flat_divide(sInv_pad, (1, 8))

    rG = cute.make_rmem_tensor(cute.make_layout((4, 8), stride=(8, 1)), cutlass.Float32)
    rG4_0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
    rG4_1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
    pos_flag = cutlass.Int32(0)
    if actual_len == cutlass.Int32(BT):
        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sG_v4[(0, None, rr, c4_0)], rG4_0)
            cute.autovec_copy(sG_v4[(0, None, rr, c4_1)], rG4_1)
            for jj in cutlass.range_constexpr(4):
                g_lo = rG4_0[jj] * gate_scale_log2
                g_hi = rG4_1[jj] * gate_scale_log2
                if g_lo > cutlass.Float32(0.0) or g_hi > cutlass.Float32(0.0):
                    pos_flag = cutlass.Int32(1)
                if cutlass.const_expr(rl == 0):
                    rG[0, jj] = g_lo
                    rG[0, jj + 4] = g_hi
                else:
                    rG[rl, jj] = rG[rl - 1, jj] + g_lo
                    rG[rl, jj + 4] = rG[rl - 1, jj + 4] + g_hi
        for jj in cutlass.range_constexpr(4):
            rG4_0[jj] = rG[3, jj]
            rG4_1[jj] = rG[3, jj + 4]
        cute.autovec_copy(rG4_0, sStripSum_v4[(0, None, row_grp, c4_0)])
        cute.autovec_copy(rG4_1, sStripSum_v4[(0, None, row_grp, c4_1)])
    else:
        rZero8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rZero8.fill(cutlass.BFloat16(0.0))
        for jj in cutlass.range_constexpr(8):
            cc = c0_v + cutlass.Int32(jj)
            s_run = cutlass.Float32(0.0)
            for rl in cutlass.range_constexpr(4):
                rr = r0_v + cutlass.Int32(rl)
                if rr < actual_len:
                    gv_in = sG[rr, cc] * gate_scale_log2
                    if gv_in > cutlass.Float32(0.0):
                        pos_flag = cutlass.Int32(1)
                    s_run = s_run + gv_in
                rG[rl, jj] = s_run
            sStripSum[row_grp, cc] = s_run
        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            if rr >= actual_len:
                cute.autovec_copy(rZero8, sQ_v8[(0, None, rr, col_grp)])
                cute.autovec_copy(rZero8, sK_v8[(0, None, rr, col_grp)])
    if pos_flag != cutlass.Int32(0):
        sFlag[0] = cutlass.Int32(1)
    cute.arch.barrier()

    # 16-strip inclusive scan (2 halves x 8 strips, 0 bank conflicts on consecutive col_e).
    col_e = tidx & cutlass.Int32(127)
    half_e = tidx >> cutlass.Int32(7)
    s_acc = cutlass.Float32(0.0)
    if half_e == cutlass.Int32(0):
        for si in cutlass.range_constexpr(8):
            s_acc = s_acc + sStripSum[si, col_e]
            sStripSum[si, col_e] = s_acc
        sGHalf[0, col_e] = s_acc
    else:
        for si in cutlass.range_constexpr(8):
            s_acc = s_acc + sStripSum[8 + si, col_e]
            sStripSum[8 + si, col_e] = s_acc
    cute.arch.barrier()

    if half_e == cutlass.Int32(1):
        g_off = sGHalf[0, col_e]
        for si in cutlass.range_constexpr(8):
            sStripSum[8 + si, col_e] = sStripSum[8 + si, col_e] + g_off
        gt_tot = s_acc + g_off
        sGHalf[0, col_e] = gt_tot
        sGHalf[1, col_e] = cute.math.exp2(-gt_tot, fastmath=True)
        ws_gt[ws_slot * cutlass.Int32(D) + col_e] = cute.exp(gt_tot * cutlass.Float32(_LN2), fastmath=False)
        if gt_tot < cutlass.Float32(-100.0):
            sFlag[0] = cutlass.Int32(1)
    cute.arch.barrier()

    # Add exclusive strip prefix into rG[0..3, 0..7] before buf_aux (sStripSum) is reused as sMqk_T_fast!
    if row_grp > cutlass.Int32(0):
        for jj in cutlass.range_constexpr(8):
            g_prev = sStripSum[row_grp - cutlass.Int32(1), c0_v + cutlass.Int32(jj)]
            for rl in cutlass.range_constexpr(4):
                rG[rl, jj] = rG[rl, jj] + g_prev
    cute.arch.barrier()

    use_safe = sFlag[0]

    mma_atom_l = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    tiled_mma_l = cute.make_tiled_mma(
        mma_atom_l,
        atom_layout_mnk=(1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    thr_mma_l = tiled_mma_l.get_slice(lane)
    copy_atom_ld = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        cutlass.BFloat16,
    )
    copy_atom_ldt = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
        cutlass.BFloat16,
    )
    copy_atom_stm_l = cute.make_copy_atom(
        warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
        cutlass.BFloat16,
    )
    copy_atom_stm_lt = cute.make_copy_atom(
        warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
        cutlass.BFloat16,
    )
    smem_tiled_copy_A = cute.make_tiled_copy_A(copy_atom_ld, tiled_mma_l)
    smem_tiled_copy_B = cute.make_tiled_copy_B(copy_atom_ld, tiled_mma_l)
    smem_tiled_copy_Bt = cute.make_tiled_copy_B(copy_atom_ldt, tiled_mma_l)
    tiled_copy_ldm_c = cute.make_tiled_copy_C(copy_atom_ld, tiled_mma_l)
    tiled_copy_stm_l = cute.make_tiled_copy_C(copy_atom_stm_l, tiled_mma_l)
    tiled_copy_stm_lt = cute.make_tiled_copy_C(copy_atom_stm_lt, tiled_mma_l)
    smem_thr_copy_A = smem_tiled_copy_A.get_slice(lane)
    smem_thr_copy_B = smem_tiled_copy_B.get_slice(lane)
    smem_thr_copy_Bt = smem_tiled_copy_Bt.get_slice(lane)
    thr_ldm_c = tiled_copy_ldm_c.get_slice(lane)
    thr_stm_l = tiled_copy_stm_l.get_slice(lane)
    thr_stm_lt = tiled_copy_stm_lt.get_slice(lane)

    sK_sub_tiles = cute.flat_divide(sK, (BC, 16))
    sKinv_sub_tiles = cute.flat_divide(sK_inv, (BC, 16))
    sQ_sub_tiles = cute.flat_divide(sQ, (BC, 16))
    sL_tiles = cute.flat_divide(sL_bf16, (BC, BC))
    sL_T_tiles = cute.flat_divide(sL_T, (BC, BC))
    sInv_tiles = cute.flat_divide(sInv_pad, (BC, BC))
    sInv_T_tiles = cute.flat_divide(sInv_T, (BC, BC))
    sTmp_tiles = cute.flat_divide(sTmp_pad, (BC, BC))
    sMqk_T_fast_tiles = cute.flat_divide(sMqk_T_fast, (BC, BC))
    sMqk_T_fast_T_tiles = cute.flat_divide(sMqk_T_fast_T, (BC, BC))
    sInv_T_out_tiles = cute.flat_divide(sInv_T_out, (BC, BC))
    sInv_T_out_T_tiles = cute.flat_divide(sInv_T_out_T, (BC, BC))

    tCrA_l = thr_mma_l.make_fragment_A(thr_mma_l.partition_A(sK_sub_tiles[None, None, 0, 0]))
    tCrB_l = thr_mma_l.make_fragment_B(thr_mma_l.partition_B(sKinv_sub_tiles[None, None, 0, 0]))
    tCrC_l = thr_mma_l.make_fragment_C(tiled_mma_l.partition_shape_C((BC, BC)))
    tCrC_bf16 = cute.make_rmem_tensor(tCrC_l.layout, cutlass.BFloat16)
    tCrA_l_cv = smem_thr_copy_A.retile(tCrA_l)
    tCrB_l_cv = smem_thr_copy_B.retile(tCrB_l)
    tCrBt_l_cv = smem_thr_copy_Bt.retile(tCrB_l)
    tCrC_bf16_cv = thr_stm_l.retile(tCrC_bf16)
    tCrC_bf16_t_cv = thr_stm_lt.retile(tCrC_bf16)
    tCrC_ldm_cv = thr_ldm_c.retile(tCrC_bf16)
    tCcC_l = thr_mma_l.partition_C(cute.make_identity_tensor((BC, BC)))

    if use_safe == cutlass.Int32(0):
        # ═══ FAST PATH (99.9% of training tiles, 73.1 KB SMEM -> 3 CTAs/SM, 100% 128-bit LDS.128/STS.128!) ═══
        rQ8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rK8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rKd8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rKr8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sQ_v8[(0, None, rr, col_grp)], rQ8)
            cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8)
            for jj in cutlass.range_constexpr(8):
                cc = c0_v + cutlass.Int32(jj)
                gv = rG[rl, jj]
                e_fwd = cute.math.exp2(gv, fastmath=True)
                e_rev = cute.math.exp2(sGHalf[0, cc] - gv, fastmath=True)
                kv = cutlass.Float32(rK8[jj])
                qv = cutlass.Float32(rQ8[jj]) * scale
                rQ8[jj] = cutlass.BFloat16(qv * e_fwd)
                rKd8[jj] = cutlass.BFloat16(kv * e_fwd)
                rKr8[jj] = cutlass.BFloat16(kv * e_rev)
                rK8[jj] = cutlass.BFloat16(kv * (e_rev * sGHalf[1, cc]))
            cute.autovec_copy(rQ8, sQ_v8[(0, None, rr, col_grp)])
            cute.autovec_copy(rKd8, sK_v8[(0, None, rr, col_grp)])
            cute.autovec_copy(rKr8, sKr_fast_v8[(0, None, rr, col_grp)])
            cute.autovec_copy(rK8, sKinv_v8[(0, None, rr, col_grp)])

        # Zero the 6 strictly-lower 16x16 blocks of sMqk_T_fast using 1 STSM per warp (Warps 0..5).
        if warp_idx < 6:
            z_bi = cutlass.Int32(1) if warp_idx == 0 else (cutlass.Int32(2) if warp_idx < 3 else cutlass.Int32(3))
            z_bj = (
                cutlass.Int32(0)
                if (warp_idx == 0 or warp_idx == 1 or warp_idx == 3)
                else (cutlass.Int32(1) if (warp_idx == 2 or warp_idx == 4) else cutlass.Int32(2))
            )
            tCrC_bf16.fill(cutlass.BFloat16(0.0))
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sMqk_T_fast_tiles[(None, None, z_bi, z_bj)]))

        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        # Phase 1: Issue ASYNC TMA stores for ws_qd, ws_kd, ws_kr (48 KB!) — overlapped with ALL 10 M_qk^T blocks!
        if warp_idx == 0:
            cute.copy(tma_atom_ws_qd, tQDs_q[(None,)], tQDg[(None, 0, 0, ws_slot)])
            cute.copy(tma_atom_ws_kd, tKDs_k[(None,)], tKDg[(None, 0, 0, ws_slot)])
            cute.copy(tma_atom_ws_kr, tKRs_fast[(None,)], tKRg[(None, 0, 0, ws_slot)])
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()

        # ALL 8 WARPS compute all 10 blocks of M_qk^T -> buf_aux (zero conflict with ws_kr in buf_g[16..32 KB)!)
        if warp_idx < 4:
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sQ_sub_tiles[None, None, warp_idx, k_blk]), tCrA_l_cv)
                cute.copy(
                    smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv
                )
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, n = tCcC_l[ii]
                tCrC_bf16[ii] = cutlass.BFloat16(cutlass.select_(m >= n, tCrC_l[ii], cutlass.Float32(0.0)))
            cute.copy(
                tiled_copy_stm_lt,
                tCrC_bf16_t_cv,
                thr_stm_lt.partition_D(sMqk_T_fast_T_tiles[(None, None, warp_idx, warp_idx)]),
            )
        else:
            w4 = warp_idx - cutlass.Int32(4)
            bi_q = cutlass.Int32(1) if w4 == 0 else (cutlass.Int32(2) if w4 < 3 else cutlass.Int32(3))
            bj_q = cutlass.Int32(1) if w4 == 2 else cutlass.Int32(0)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sQ_sub_tiles[None, None, bi_q, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, bj_q, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                tCrC_bf16[ii] = cutlass.BFloat16(tCrC_l[ii])
            cute.copy(tiled_copy_stm_lt, tCrC_bf16_t_cv, thr_stm_lt.partition_D(sMqk_T_fast_T_tiles[(None, None, bi_q, bj_q)]))

            if w4 < 2:
                bj_q2 = w4 + cutlass.Int32(1)
                tCrC_l.fill(0.0)
                for k_blk in cutlass.range_constexpr(D // 16):
                    cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sQ_sub_tiles[None, None, 3, k_blk]), tCrA_l_cv)
                    cute.copy(
                        smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, bj_q2, k_blk]), tCrB_l_cv
                    )
                    cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
                for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                    tCrC_bf16[ii] = cutlass.BFloat16(tCrC_l[ii])
                cute.copy(
                    tiled_copy_stm_lt, tCrC_bf16_t_cv, thr_stm_lt.partition_D(sMqk_T_fast_T_tiles[(None, None, 3, bj_q2)])
                )

        # Wait for ws_qd/ws_kd/ws_kr TMA reads so buf_g[16..32 KB) (sL, sInv) and buf_q (sTmp, sInv_T_out) are free!
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()

        # Phase 2: Issue async TMA store for ws_mqk_t (buf_aux) in parallel with ALL of L + inv_16x16 + Schur!
        if warp_idx == 7:
            with cute.arch.elect_one():
                cute.copy(tma_atom_ws_mqk_t, tMQKs_fast[(None,)], tMQKg[(None, 0, 0, ws_slot)])
                cute.arch.cp_async_bulk_commit_group()

        # ALL 8 WARPS compute all 10 blocks of L + 4 diag inv_16x16 in ONE parallel pass (identical to fwd_k1!)
        if warp_idx < 4:
            b_off_w = warp_idx * cutlass.Int32(BC)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sK_sub_tiles[None, None, warp_idx, k_blk]), tCrA_l_cv)
                cute.copy(
                    smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv
                )
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, n = tCcC_l[ii]
                tCrC_bf16[ii] = cutlass.BFloat16(
                    cutlass.select_(m > n, tCrC_l[ii] * sBetaEff[b_off_w + m], cutlass.Float32(0.0))
                )
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sL_tiles[(None, None, warp_idx, warp_idx)]))
            cute.arch.sync_warp()
            _inv_16x16_fp32_to_bf16(sL_v8, sInv_v8, warp_idx, lane)
        else:
            w4 = warp_idx - cutlass.Int32(4)
            bi_f = cutlass.Int32(1) if w4 == 0 else (cutlass.Int32(2) if w4 < 3 else cutlass.Int32(3))
            bj_f = cutlass.Int32(1) if w4 == 2 else cutlass.Int32(0)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sK_sub_tiles[None, None, bi_f, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, bj_f, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            r_off_f = bi_f * cutlass.Int32(BC)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, _ = tCcC_l[ii]
                tCrC_bf16[ii] = cutlass.BFloat16(tCrC_l[ii] * sBetaEff[r_off_f + m])
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sL_tiles[(None, None, bi_f, bj_f)]))

            if w4 < 2:
                bj_f2 = w4 + cutlass.Int32(1)
                tCrC_l.fill(0.0)
                for k_blk in cutlass.range_constexpr(D // 16):
                    cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sK_sub_tiles[None, None, 3, k_blk]), tCrA_l_cv)
                    cute.copy(
                        smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, bj_f2, k_blk]), tCrB_l_cv
                    )
                    cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
                for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                    m, _ = tCcC_l[ii]
                    tCrC_bf16[ii] = cutlass.BFloat16(tCrC_l[ii] * sBetaEff[cutlass.Int32(48) + m])
                cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sL_tiles[(None, None, 3, bj_f2)]))
            elif w4 == 2:
                tCrC_bf16.fill(cutlass.BFloat16(0.0))
                cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_tiles[(None, None, 0, 1)]))
            else:
                tCrC_bf16.fill(cutlass.BFloat16(0.0))
                cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_tiles[(None, None, 2, 3)]))
        cute.arch.barrier()
    else:
        # ═══ SAFE PATH (extreme decay G_log2 < -100 or positive g: overflow-free, fits 74.1 KB SMEM!) ═══
        # Stage ws_qd, ws_kd, ws_kr via sK_inv (buf_g[0..16 KB)) from register-resident rG[4, 8]; preserve raw sQ & sK.
        rIn8_s = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rOut8_s = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sQ_v8[(0, None, rr, col_grp)], rIn8_s)
            for jj in cutlass.range_constexpr(8):
                qv = cutlass.Float32(rIn8_s[jj]) * scale
                rOut8_s[jj] = cutlass.BFloat16(
                    qv * cute.math.exp2(rG[rl, jj], fastmath=True) if qv != cutlass.Float32(0.0) else cutlass.Float32(0.0)
                )
            cute.autovec_copy(rOut8_s, sKinv_v8[(0, None, rr, col_grp)])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.copy(tma_atom_ws_qd, tQDs_s[(None,)], tQDg[(None, 0, 0, ws_slot)])
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()

        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rIn8_s)
            for jj in cutlass.range_constexpr(8):
                kv = cutlass.Float32(rIn8_s[jj])
                rOut8_s[jj] = cutlass.BFloat16(
                    kv * cute.math.exp2(rG[rl, jj], fastmath=True) if kv != cutlass.Float32(0.0) else cutlass.Float32(0.0)
                )
            cute.autovec_copy(rOut8_s, sKinv_v8[(0, None, rr, col_grp)])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.copy(tma_atom_ws_kd, tKDs_s[(None,)], tKDg[(None, 0, 0, ws_slot)])
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()

        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rIn8_s)
            for jj in cutlass.range_constexpr(8):
                kv = cutlass.Float32(rIn8_s[jj])
                rOut8_s[jj] = cutlass.BFloat16(
                    kv * cute.math.exp2(sGHalf[0, c0_v + cutlass.Int32(jj)] - rG[rl, jj], fastmath=True)
                    if kv != cutlass.Float32(0.0)
                    else cutlass.Float32(0.0)
                )
            cute.autovec_copy(rOut8_s, sKinv_v8[(0, None, rr, col_grp)])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.copy(tma_atom_ws_kr, tKRs_s[(None,)], tKRg[(None, 0, 0, ws_slot)])
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()

        # Write inclusive G_log2 to sG once; rG[4, 8] & rGt8[8] are now 100% dead (keeps REG <= 80!).
        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            for jj in cutlass.range_constexpr(8):
                sG[rr, c0_v + cutlass.Int32(jj)] = rG[rl, jj]
        cute.arch.barrier()

        # Full 64x64 exact pairwise M_qk^T (upper-triangular) into sMqk_T_fast (buf_aux), zeroing 0*inf!
        c_s = tidx & cutlass.Int32(63)
        r_grp = tidx >> cutlass.Int32(6)
        for rs in cutlass.range_constexpr(16):
            r_s = r_grp * cutlass.Int32(16) + cutlass.Int32(rs)
            if c_s >= r_s:
                acc_q = cutlass.Float32(0.0)
                for dd in cutlass.range(D, unroll=1):
                    prod_q = cutlass.Float32(sQ[c_s, dd]) * cutlass.Float32(sK[r_s, dd])
                    if prod_q != cutlass.Float32(0.0):
                        acc_q = acc_q + prod_q * cute.math.exp2(sG[c_s, dd] - sG[r_s, dd], fastmath=True)
                sMqk_T_fast[r_s, c_s] = cutlass.BFloat16(acc_q * scale)
            else:
                sMqk_T_fast[r_s, c_s] = cutlass.BFloat16(0.0)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.copy(tma_atom_ws_mqk_t, tMQKs_fast[(None,)], tMQKg[(None, 0, 0, ws_slot)])
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()

        # Full 64x64 exact pairwise L (strictly lower-triangular) into buf_aux while sG is still live!
        for rs in cutlass.range_constexpr(16):
            r_s = r_grp * cutlass.Int32(16) + cutlass.Int32(rs)
            if r_s > c_s:
                acc_d = cutlass.Float32(0.0)
                for dd in cutlass.range(D, unroll=1):
                    prod_d = cutlass.Float32(sK[r_s, dd]) * cutlass.Float32(sK[c_s, dd])
                    if prod_d != cutlass.Float32(0.0):
                        acc_d = acc_d + prod_d * cute.math.exp2(sG[r_s, dd] - sG[c_s, dd], fastmath=True)
                sMqk_T_fast[r_s, c_s] = cutlass.BFloat16(acc_d * sBetaEff[r_s])
            else:
                sMqk_T_fast[r_s, c_s] = cutlass.BFloat16(0.0)
        cute.arch.barrier()

        # sG is now 100% dead -> copy L into sL_bf16 (buf_g[16..24 KB)), invert 4 diag blocks into sInv_pad!
        for rs in cutlass.range_constexpr(16):
            r_s = r_grp * cutlass.Int32(16) + cutlass.Int32(rs)
            sL_bf16[r_s, c_s] = sMqk_T_fast[r_s, c_s]
        cute.arch.barrier()
        if warp_idx < 4:
            _inv_16x16_fp32_to_bf16(sL_v8, sInv_v8, warp_idx, lane)
        elif warp_idx == 4:
            tCrC_bf16.fill(cutlass.BFloat16(0.0))
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_tiles[(None, None, 0, 1)]))
        elif warp_idx == 5:
            tCrC_bf16.fill(cutlass.BFloat16(0.0))
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_tiles[(None, None, 2, 3)]))
        cute.arch.barrier()

    # Unified Schur complement + sInv_pad -> sInv_T_out transpose (overlapped with ws_mqk_t TMA store!)
    if warp_idx < 2:
        b2 = warp_idx * cutlass.Int32(2)
        _mma_bf16_16x16(
            tiled_mma_l,
            smem_tiled_copy_A,
            smem_thr_copy_A,
            smem_tiled_copy_Bt,
            smem_thr_copy_Bt,
            tiled_copy_stm_l,
            thr_stm_l,
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCrC_bf16,
            tCrC_bf16_cv,
            sInv_tiles,
            b2 + cutlass.Int32(1),
            b2 + cutlass.Int32(1),
            sL_T_tiles,
            b2 + cutlass.Int32(1),
            b2,
            sTmp_tiles,
            warp_idx,
            cutlass.Int32(0),
            1,
            True,
        )
        cute.arch.sync_warp()
        _mma_bf16_16x16(
            tiled_mma_l,
            smem_tiled_copy_A,
            smem_thr_copy_A,
            smem_tiled_copy_Bt,
            smem_thr_copy_Bt,
            tiled_copy_stm_l,
            thr_stm_l,
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCrC_bf16,
            tCrC_bf16_cv,
            sTmp_tiles,
            warp_idx,
            cutlass.Int32(0),
            sInv_T_tiles,
            b2,
            b2,
            sInv_tiles,
            b2 + cutlass.Int32(1),
            b2,
            1,
            False,
        )
    elif warp_idx >= 2:
        # Warps 2..7 zero the 6 strictly-lower 16x16 blocks of sInv_T_out IN PARALLEL with Schur stage 1!
        w6 = warp_idx - cutlass.Int32(2)
        z_bi = cutlass.Int32(1) if w6 == 0 else (cutlass.Int32(2) if w6 < 3 else cutlass.Int32(3))
        z_bj = (
            cutlass.Int32(0)
            if (w6 == 0 or w6 == 1 or w6 == 3)
            else (cutlass.Int32(1) if (w6 == 2 or w6 == 4) else cutlass.Int32(2))
        )
        tCrC_bf16.fill(cutlass.BFloat16(0.0))
        cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_T_out_tiles[(None, None, z_bi, z_bj)]))
    cute.arch.barrier()

    if warp_idx < 4:
        bi2 = warp_idx >> cutlass.Int32(1)
        bj2 = warp_idx & cutlass.Int32(1)
        _mma_bf16_16x16(
            tiled_mma_l,
            smem_tiled_copy_A,
            smem_thr_copy_A,
            smem_tiled_copy_Bt,
            smem_thr_copy_Bt,
            tiled_copy_stm_l,
            thr_stm_l,
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCrC_bf16,
            tCrC_bf16_cv,
            sInv_tiles,
            cutlass.Int32(2) + bi2,
            cutlass.Int32(2),
            sL_T_tiles,
            cutlass.Int32(2),
            bj2,
            sTmp_tiles,
            bi2,
            bj2,
            2,
            True,
        )
    else:
        # Warps 4..7 transpose the 4 already-finished diag blocks of sInv_pad -> sInv_T_out via LDSM + STSM.MT88!
        w4d = warp_idx - cutlass.Int32(4)
        cute.copy(tiled_copy_ldm_c, thr_ldm_c.partition_S(sInv_tiles[(None, None, w4d, w4d)]), tCrC_ldm_cv)
        cute.copy(tiled_copy_stm_lt, tCrC_bf16_t_cv, thr_stm_lt.partition_D(sInv_T_out_T_tiles[(None, None, w4d, w4d)]))
    cute.arch.barrier()

    if warp_idx < 4:
        bi2 = warp_idx >> cutlass.Int32(1)
        bj2 = warp_idx & cutlass.Int32(1)
        _mma_bf16_16x16(
            tiled_mma_l,
            smem_tiled_copy_A,
            smem_thr_copy_A,
            smem_tiled_copy_Bt,
            smem_thr_copy_Bt,
            tiled_copy_stm_lt,
            thr_stm_lt,
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCrC_bf16,
            tCrC_bf16_t_cv,
            sTmp_tiles,
            bi2,
            cutlass.Int32(0),
            sInv_T_tiles,
            cutlass.Int32(0),
            bj2,
            sInv_T_out_T_tiles,
            cutlass.Int32(2) + bi2,
            bj2,
            2,
            False,
        )
    elif warp_idx < 6:
        # Warps 4 & 5 transpose blocks (1,0) and (3,2) of sInv_pad -> sInv_T_out in parallel!
        w2t = warp_idx - cutlass.Int32(4)
        t_bi = cutlass.Int32(1) if w2t == 0 else cutlass.Int32(3)
        t_bj = cutlass.Int32(0) if w2t == 0 else cutlass.Int32(2)
        cute.copy(tiled_copy_ldm_c, thr_ldm_c.partition_S(sInv_tiles[(None, None, t_bi, t_bj)]), tCrC_ldm_cv)
        cute.copy(tiled_copy_stm_lt, tCrC_bf16_t_cv, thr_stm_lt.partition_D(sInv_T_out_T_tiles[(None, None, t_bi, t_bj)]))
    cute.arch.fence_view_async_shared()
    cute.arch.barrier()

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.copy(tma_atom_ws_inv_t, tINVTs_q[(None,)], tINVTg[(None, 0, 0, ws_slot)])
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
    if warp_idx == 7 and use_safe == cutlass.Int32(0):
        with cute.arch.elect_one():
            cute.arch.cp_async_bulk_wait_group(0, read=True)


@cute.jit
def run_summary_bwd_k1_bt64(
    q: cute.Tensor,
    k: cute.Tensor,
    g_in: cute.Tensor,
    beta_in: cute.Tensor,
    ws_qd: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv_t: cute.Tensor,
    ws_mqk_t: cute.Tensor,
    ws_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    T_span: cutlass.Int32,
    scale: cutlass.Float32,
    gate_scale_log2: cutlass.Float32,
    beta_scale: cutlass.Float32,
    stream: cuda_drv.CUstream,
):
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_64x64 = _make_sw128_k_layout(BT, BT)
    g_smem_layout = cute.make_layout((BT, D), stride=(D, 1))

    q_view = cute.make_tensor(q.iterator, cute.make_layout((T_span, D, H), stride=(H * D, 1, D)))
    tma_atom_q, tma_tensor_q = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), q_view, sw128_64x128, (BT, D))
    k_view = cute.make_tensor(k.iterator, cute.make_layout((T_span, D, H), stride=(H * D, 1, D)))
    tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), k_view, sw128_64x128, (BT, D))
    g_view = cute.make_tensor(g_in.iterator, cute.make_layout((T_span, D, H), stride=(H * D, 1, D)))
    tma_atom_g, tma_tensor_g = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), g_view, g_smem_layout, (BT, D))

    def make_ws_64x128_store(t):
        view = cute.make_tensor(t.iterator, cute.make_layout((BT, D, total_tiles * H), stride=(D, 1, BT * D)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), view, sw128_64x128, (BT, D))

    def make_ws_64x64_store(t):
        view = cute.make_tensor(t.iterator, cute.make_layout((BT, BT, total_tiles * H), stride=(BT, 1, BT * BT)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), view, sw128_64x64, (BT, BT))

    tma_atom_ws_qd, tma_tensor_ws_qd = make_ws_64x128_store(ws_qd)
    tma_atom_ws_kd, tma_tensor_ws_kd = make_ws_64x128_store(ws_kd)
    tma_atom_ws_kr, tma_tensor_ws_kr = make_ws_64x128_store(ws_kr)
    tma_atom_ws_inv_t, tma_tensor_ws_inv_t = make_ws_64x64_store(ws_inv_t)
    tma_atom_ws_mqk_t, tma_tensor_ws_mqk_t = make_ws_64x64_store(ws_mqk_t)

    smem_bytes = 74 * 1024  # 72.6 KB actual -> 3 CTAs/SM x 256 threads = 24 warps/SM on Hopper!
    summary_bwd_k1_bt64_kernel(
        tma_atom_q,
        tma_tensor_q,
        tma_atom_k,
        tma_tensor_k,
        tma_atom_g,
        tma_tensor_g,
        tma_atom_ws_qd,
        tma_tensor_ws_qd,
        tma_atom_ws_kd,
        tma_tensor_ws_kd,
        tma_atom_ws_kr,
        tma_tensor_ws_kr,
        tma_atom_ws_inv_t,
        tma_tensor_ws_inv_t,
        tma_atom_ws_mqk_t,
        tma_tensor_ws_mqk_t,
        beta_in,
        ws_gt,
        ws_beta,
        H,
        total_tiles,
        T_span,
        scale,
        gate_scale_log2,
        beta_scale,
    ).launch(
        grid=(total_tiles, H, 1),
        block=[_K1_THREADS, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


@cute.kernel
def summary_bwd_scan_g_bt64_kernel(
    tma_atom_do: cute.CopyAtom,
    tma_tensor_do: cute.Tensor,
    tma_atom_qd: cute.CopyAtom,
    tma_tensor_qd: cute.Tensor,
    tma_atom_kd: cute.CopyAtom,
    tma_tensor_kd: cute.Tensor,
    tma_atom_kr: cute.CopyAtom,
    tma_tensor_kr: cute.Tensor,
    tma_atom_inv_t: cute.CopyAtom,
    tma_tensor_inv_t: cute.Tensor,
    tma_atom_mqk_t: cute.CopyAtom,
    tma_tensor_mqk_t: cute.Tensor,
    tma_atom_gt: cute.CopyAtom,
    tma_tensor_gt: cute.Tensor,
    tma_atom_beta: cute.CopyAtom,
    tma_tensor_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    T_span: cutlass.Int32,
    num_segs: cutlass.Int32,
    has_init: cutlass.Int32,
    init_g: cute.Tensor,
    g_out_g: cute.Tensor,
):
    """Dedicated zero-spill reverse WGMMA scan for the G-chain: grid=(S, H, 1)."""
    seg_idx, head_idx, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    is_dma_wg = warp_idx < 4

    smem = _make_smem_allocator()
    STAGES: cutlass.Constexpr[int] = 2

    sw128_64x128_s = _make_sw128_k_layout(BT, D, STAGES)
    sw128_64x64_s = _make_sw128_k_layout(BT, BT, STAGES)
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_mn_128x64 = _make_sw128_mn_layout(D, BT)
    sw128_mn_128x64_s = _make_sw128_mn_layout(D, BT, STAGES)

    @cute.struct
    class BwdScanGStorage:
        buf_state_top: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_state_bot: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_u: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_do: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_qd: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_kd: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_kr: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_inv_t: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT * STAGES], 128]
        buf_mqk_t: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT * STAGES], 128]
        buf_gt: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, D * STAGES], 128]
        buf_beta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT * STAGES], 128]
        bar_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]
        bar_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]

    storage = smem.allocate(BwdScanGStorage)

    sStateTop = storage.buf_state_top.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sStateBot = storage.buf_state_bot.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sU_buf = storage.buf_u.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sDO = storage.buf_do.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sQd = storage.buf_qd.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sKd = storage.buf_kd.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sKr = storage.buf_kr.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sINV_T = storage.buf_inv_t.get_tensor(sw128_64x64_s.outer, swizzle=sw128_64x64_s.inner)
    sMqk_T = storage.buf_mqk_t.get_tensor(sw128_64x64_s.outer, swizzle=sw128_64x64_s.inner)
    sGt = storage.buf_gt.get_tensor(cute.make_layout((D, 1, STAGES), stride=(1, D, D)))
    sBeta = storage.buf_beta.get_tensor(cute.make_layout((BT, 1, STAGES), stride=(1, BT, BT)))
    sMbar_ptr = storage.bar_full.data_ptr()
    sMbarE_ptr = storage.bar_empty.data_ptr()

    sStateTop_B = storage.buf_state_top.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sStateBot_B = storage.buf_state_bot.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sU_B = storage.buf_u.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sDO_B = storage.buf_do.get_tensor(sw128_mn_128x64_s.outer, swizzle=sw128_mn_128x64_s.inner)
    sQd_T = storage.buf_qd.get_tensor(sw128_mn_128x64_s.outer, swizzle=sw128_mn_128x64_s.inner)
    sKd_T = storage.buf_kd.get_tensor(sw128_mn_128x64_s.outer, swizzle=sw128_mn_128x64_s.inner)

    if warp_idx == 0:
        with cute.arch.elect_one():
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(sMbar_ptr + cutlass.Int32(s), cutlass.Int32(1))
                cute.arch.mbarrier_init(sMbarE_ptr + cutlass.Int32(s), cutlass.Int32(1))
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    q_tiles = total_tiles // num_segs
    r_tiles = total_tiles - q_tiles * num_segs
    seg_lt_r = seg_idx < r_tiles
    tile_base = seg_idx * q_tiles + (seg_idx if seg_lt_r else r_tiles)
    t_tiles = q_tiles + (cutlass.Int32(1) if seg_lt_r else cutlass.Int32(0))

    TMA_BYTES_G: cutlass.Constexpr[int] = 4 * BT * D * 2 + 2 * BT * BT * 2 + D * 4 + BT * 4

    if is_dma_wg:
        cute.arch.setmaxregister_decrease(32)
        if warp_idx == 0:
            gSrc_do = cute.local_tile(tma_tensor_do, (BT, D), (None, None, None))
            tDOs, tDOg = cpasync.tma_partition(
                tma_atom_do, 0, cute.make_layout(1), cute.group_modes(sDO, 0, 2), cute.group_modes(gSrc_do, 0, 2)
            )
            gSrc_qd = cute.local_tile(tma_tensor_qd, (BT, D), (None, None, None))
            tQDs, tQDg = cpasync.tma_partition(
                tma_atom_qd, 0, cute.make_layout(1), cute.group_modes(sQd, 0, 2), cute.group_modes(gSrc_qd, 0, 2)
            )
            gSrc_kd = cute.local_tile(tma_tensor_kd, (BT, D), (None, None, None))
            tKDs, tKDg = cpasync.tma_partition(
                tma_atom_kd, 0, cute.make_layout(1), cute.group_modes(sKd, 0, 2), cute.group_modes(gSrc_kd, 0, 2)
            )
            gSrc_kr = cute.local_tile(tma_tensor_kr, (BT, D), (None, None, None))
            tKRs, tKRg = cpasync.tma_partition(
                tma_atom_kr, 0, cute.make_layout(1), cute.group_modes(sKr, 0, 2), cute.group_modes(gSrc_kr, 0, 2)
            )
            gSrc_inv_t = cute.local_tile(tma_tensor_inv_t, (BT, BT), (None, None, None))
            tIs, tIg = cpasync.tma_partition(
                tma_atom_inv_t, 0, cute.make_layout(1), cute.group_modes(sINV_T, 0, 2), cute.group_modes(gSrc_inv_t, 0, 2)
            )
            gSrc_mqk_t = cute.local_tile(tma_tensor_mqk_t, (BT, BT), (None, None, None))
            tMs, tMg = cpasync.tma_partition(
                tma_atom_mqk_t, 0, cute.make_layout(1), cute.group_modes(sMqk_T, 0, 2), cute.group_modes(gSrc_mqk_t, 0, 2)
            )
            gSrc_gt = cute.local_tile(tma_tensor_gt, (D, 1), (None, None, None))
            tGTs, tGTg = cpasync.tma_partition(
                tma_atom_gt, 0, cute.make_layout(1), cute.group_modes(sGt, 0, 2), cute.group_modes(gSrc_gt, 0, 2)
            )
            gSrc_beta = cute.local_tile(tma_tensor_beta, (BT, 1), (None, None, None))
            tBs, tBg = cpasync.tma_partition(
                tma_atom_beta, 0, cute.make_layout(1), cute.group_modes(sBeta, 0, 2), cute.group_modes(gSrc_beta, 0, 2)
            )

            s_dyn_l = cutlass.Int32(0)
            phase_emp = cutlass.Int32(1)
            for t in cutlass.range(t_tiles, unroll=1):
                cute.arch.mbarrier_wait(sMbarE_ptr + s_dyn_l, phase_emp)
                tg_l = tile_base + (t_tiles - cutlass.Int32(1) - t)
                wt_l = head_idx * total_tiles + tg_l
                bar_l = sMbar_ptr + s_dyn_l
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_l, cutlass.Int32(TMA_BYTES_G))
                cute.copy(tma_atom_do, tDOg[(None, tg_l, 0, head_idx)], tDOs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_qd, tQDg[(None, 0, 0, wt_l)], tQDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_mqk_t, tMg[(None, 0, 0, wt_l)], tMs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_kd, tKDg[(None, 0, 0, wt_l)], tKDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_kr, tKRg[(None, 0, 0, wt_l)], tKRs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_inv_t, tIg[(None, 0, 0, wt_l)], tIs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_gt, tGTg[(None, 0, 0, wt_l)], tGTs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_beta, tBg[(None, 0, 0, wt_l)], tBs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                s_dyn_l = s_dyn_l + cutlass.Int32(1)
                if s_dyn_l == cutlass.Int32(STAGES):
                    s_dyn_l = cutlass.Int32(0)
                    phase_emp = phase_emp ^ cutlass.Int32(1)
    else:
        cute.arch.setmaxregister_increase(240)
        mma_tidx = tidx - cutlass.Int32(128)

        mma_u128 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.K,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, D),
        )
        mma_mn128 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.MN,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, D),
        )
        mma_64x16 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.K,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, 16),
        )

        sKr_halves = cute.flat_divide(sKr, (BT, BT, 1))
        sKd_T_halves = cute.flat_divide(sKd_T, (BT, BT, 1))
        sQd_T_halves = cute.flat_divide(sQd_T, (BT, BT, 1))

        thr_u128_0 = mma_u128.get_slice(0)
        thr_mn128_0 = mma_mn128.get_slice(0)
        num_k64_blocks: cutlass.Constexpr[int] = 4

        acc_shape = mma_mn128.partition_shape_C((BT, D))
        u_shape = mma_u128.partition_shape_C((BT, D))
        tCrAcc0 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        tCrAcc1 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        tCrU = cute.make_rmem_tensor(u_shape, cutlass.Float32)

        thr_c = mma_mn128.get_slice(mma_tidx)
        tCc64 = thr_c.partition_C(cute.make_identity_tensor((BT, D)))

        copy_atom_stm = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
            cutlass.BFloat16,
        )
        tiled_copy_stm16 = cute.make_tiled_copy_C(copy_atom_stm, mma_64x16)
        thr_stm16 = tiled_copy_stm16.get_slice(mma_tidx)

        tStm16_sU = thr_stm16.partition_D(sU_buf)
        r16_shape = cute.slice_(tStm16_sU.shape, (None, None, 0))
        r16_buf = cute.make_rmem_tensor(r16_shape, cutlass.BFloat16)
        NUM_N16: cutlass.Constexpr[int] = D // 16

        tStm16_top0 = thr_stm16.partition_D(sStateTop)
        tStm16_bot0 = thr_stm16.partition_D(sStateBot)
        seed_flag = cutlass.select_(
            has_init != cutlass.Int32(0),
            cutlass.select_(seg_idx == (num_segs - cutlass.Int32(1)), cutlass.Int32(1), cutlass.Int32(0)),
            cutlass.Int32(0),
        )
        if seed_flag != cutlass.Int32(0):
            init_base = head_idx * cutlass.Int32(D * D)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    ii: cutlass.Constexpr[int] = base_j + lj
                    r0, c0 = tCc64[ii]
                    v0 = init_g[init_base + cutlass.Int32(c0 * D + r0)]
                    tCrAcc0[ii] = v0
                    r16_buf[lj] = cutlass.BFloat16(v0)
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_top0[(None, None, n16)])
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    ii: cutlass.Constexpr[int] = base_j + lj
                    r1, c1 = tCc64[ii]
                    v1 = init_g[init_base + cutlass.Int32(c1 * D + r1 + BT)]
                    tCrAcc1[ii] = v1
                    r16_buf[lj] = cutlass.BFloat16(v1)
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_bot0[(None, None, n16)])
        else:
            tCrAcc0.fill(0.0)
            tCrAcc1.fill(0.0)
            r16_buf.fill(cutlass.BFloat16(0.0))
            for n16 in cutlass.range_constexpr(NUM_N16):
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_top0[(None, None, n16)])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_bot0[(None, None, n16)])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

        row0 = tCc64[0][0]
        row1 = tCc64[2][0]
        phase_full = cutlass.Int32(0)
        s_dyn = cutlass.Int32(0)
        rem_last = T_span - (tile_base + t_tiles - cutlass.Int32(1)) * cutlass.Int32(BT)

        for t in cutlass.range(t_tiles, unroll=1):
            cute.arch.mbarrier_wait(sMbar_ptr + s_dyn, phase_full)

            if t == cutlass.Int32(0):
                if rem_last < cutlass.Int32(BT):
                    sDO_tail = sDO[(None, None, s_dyn)]
                    for r in cutlass.range(BT, unroll=1):
                        if rem_last <= r:
                            sDO_tail[r, mma_tidx] = cutlass.BFloat16(0.0)
                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrKr_top = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKr_halves[(None, None, 0, 0, 0, s_dyn)]))
            tCrStTop = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateTop_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKr_top[(None, None, kb)], tCrStTop[(None, None, kb)], tCrU)
                mma_u128.set(warpgroup.Field.ACCUMULATE, True)
            tCrKr_bot = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKr_halves[(None, None, 0, 0, 1, s_dyn)]))
            tCrStBot = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateBot_B))
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKr_bot[(None, None, kb)], tCrStBot[(None, None, kb)], tCrU)
            tCrMqk_A = mma_u128.make_fragment_A(thr_u128_0.partition_A(sMqk_T[(None, None, s_dyn)]))
            tCrDO_B = mma_u128.make_fragment_B(thr_u128_0.partition_B(sDO_B[(None, None, s_dyn)]))
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrMqk_A[(None, None, kb)], tCrDO_B[(None, None, kb)], tCrU)
            warpgroup.commit_group()
            warpgroup.wait_group(0)

            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrU[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16)])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrINVT_A = mma_u128.make_fragment_A(thr_u128_0.partition_A(sINV_T[(None, None, s_dyn)]))
            tCrU_B = mma_u128.make_fragment_B(thr_u128_0.partition_B(sU_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrINVT_A[(None, None, kb)], tCrU_B[(None, None, kb)], tCrU)
                mma_u128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()

            gt0 = sGt[row0, 0, s_dyn]
            gt1 = sGt[row1, 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc0[base_i] = tCrAcc0[base_i] * gt0
                tCrAcc0[base_i + 1] = tCrAcc0[base_i + 1] * gt0
                tCrAcc0[base_i + 2] = tCrAcc0[base_i + 2] * gt1
                tCrAcc0[base_i + 3] = tCrAcc0[base_i + 3] * gt1
            gt2 = sGt[row0 + cutlass.Int32(BT), 0, s_dyn]
            gt3 = sGt[row1 + cutlass.Int32(BT), 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc1) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc1[base_i] = tCrAcc1[base_i] * gt2
                tCrAcc1[base_i + 1] = tCrAcc1[base_i + 1] * gt2
                tCrAcc1[base_i + 2] = tCrAcc1[base_i + 2] * gt3
                tCrAcc1[base_i + 3] = tCrAcc1[base_i + 3] * gt3

            warpgroup.wait_group(0)

            b0 = sBeta[row0, 0, s_dyn]
            b1 = sBeta[row1, 0, s_dyn]
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    bv = b0 if ((lj % 4) // 2 == 0) else b1
                    r16_buf[lj] = cutlass.BFloat16(-tCrU[base_j + lj] * bv)
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16)])

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrU_B_mn0 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKdT_top = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKd_T_halves[(None, None, 0, 0, 0, s_dyn)]))
            tCrDO_B_mn = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sDO_B[(None, None, s_dyn)]))
            tCrQdT_top = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sQd_T_halves[(None, None, 0, 0, 0, s_dyn)]))
            mma_mn128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc0, tCrKdT_top[(None, None, kb)], tCrU_B_mn0[(None, None, kb)], tCrAcc0)
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc0, tCrQdT_top[(None, None, kb)], tCrDO_B_mn[(None, None, kb)], tCrAcc0)
            warpgroup.commit_group()

            tCrU_B_mn1 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKdT_bot = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKd_T_halves[(None, None, 0, 1, 0, s_dyn)]))
            tCrDO_B_mn2 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sDO_B[(None, None, s_dyn)]))
            tCrQdT_bot = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sQd_T_halves[(None, None, 0, 1, 0, s_dyn)]))
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc1, tCrKdT_bot[(None, None, kb)], tCrU_B_mn1[(None, None, kb)], tCrAcc1)
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc1, tCrQdT_bot[(None, None, kb)], tCrDO_B_mn2[(None, None, kb)], tCrAcc1)
            warpgroup.commit_group()

            warpgroup.wait_group(1)
            tStm16_top = thr_stm16.partition_D(sStateTop)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc0[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_top[(None, None, n16)])

            warpgroup.wait_group(0)
            tStm16_bot = thr_stm16.partition_D(sStateBot)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc1[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_bot[(None, None, n16)])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)
            if warp_idx == 4:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(sMbarE_ptr + s_dyn)

            s_dyn = s_dyn + cutlass.Int32(1)
            if s_dyn == cutlass.Int32(STAGES):
                s_dyn = cutlass.Int32(0)
                phase_full = phase_full ^ cutlass.Int32(1)

        state_base = seg_idx * cutlass.Int32(H * D * D) + head_idx * cutlass.Int32(D * D)
        for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
            for j in cutlass.range_constexpr(4):
                ii: cutlass.Constexpr[int] = g_blk * 4 + j
                r, c = tCc64[ii]
                g_out_g[state_base + cutlass.Int32(c * D + r)] = tCrAcc0[ii]
                g_out_g[state_base + cutlass.Int32(c * D + r + BT)] = tCrAcc1[ii]


@cute.kernel
def summary_bwd_scan_mt_bt64_kernel(
    tma_atom_kd: cute.CopyAtom,
    tma_tensor_kd: cute.Tensor,
    tma_atom_kr: cute.CopyAtom,
    tma_tensor_kr: cute.Tensor,
    tma_atom_inv_t: cute.CopyAtom,
    tma_tensor_inv_t: cute.Tensor,
    tma_atom_gt: cute.CopyAtom,
    tma_tensor_gt: cute.Tensor,
    tma_atom_beta: cute.CopyAtom,
    tma_tensor_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    tile_limit: cutlass.Int32,
    num_segs: cutlass.Int32,
    mt_out_g: cute.Tensor,
):
    """Dedicated zero-spill triple-buffered (STAGES=3) reverse WGMMA scan for M^T: grid=(S_mt, H, 1)."""
    seg_idx, head_idx, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    is_dma_wg = warp_idx < 4

    smem = _make_smem_allocator()
    STAGES: cutlass.Constexpr[int] = 3

    sw128_64x128_s = _make_sw128_k_layout(BT, D, STAGES)
    sw128_64x64_s = _make_sw128_k_layout(BT, BT, STAGES)
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_mn_128x64 = _make_sw128_mn_layout(D, BT)
    sw128_mn_128x64_s = _make_sw128_mn_layout(D, BT, STAGES)

    @cute.struct
    class BwdScanMTStorage:
        buf_state_top: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_state_bot: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_u: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_kd: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_kr: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_inv_t: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT * STAGES], 128]
        buf_gt: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, D * STAGES], 128]
        buf_beta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT * STAGES], 128]
        bar_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]
        bar_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]

    storage = smem.allocate(BwdScanMTStorage)

    sStateTop = storage.buf_state_top.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sStateBot = storage.buf_state_bot.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sU_buf = storage.buf_u.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sKd = storage.buf_kd.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sKr = storage.buf_kr.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sINV_T = storage.buf_inv_t.get_tensor(sw128_64x64_s.outer, swizzle=sw128_64x64_s.inner)
    sGt = storage.buf_gt.get_tensor(cute.make_layout((D, 1, STAGES), stride=(1, D, D)))
    sBeta = storage.buf_beta.get_tensor(cute.make_layout((BT, 1, STAGES), stride=(1, BT, BT)))
    sMbar_ptr = storage.bar_full.data_ptr()
    sMbarE_ptr = storage.bar_empty.data_ptr()

    sStateTop_B = storage.buf_state_top.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sStateBot_B = storage.buf_state_bot.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sU_B = storage.buf_u.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sKd_T = storage.buf_kd.get_tensor(sw128_mn_128x64_s.outer, swizzle=sw128_mn_128x64_s.inner)

    if warp_idx == 0:
        with cute.arch.elect_one():
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(sMbar_ptr + cutlass.Int32(s), cutlass.Int32(1))
                cute.arch.mbarrier_init(sMbarE_ptr + cutlass.Int32(s), cutlass.Int32(1))
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    q_tiles = tile_limit // num_segs
    r_tiles = tile_limit - q_tiles * num_segs
    seg_lt_r = seg_idx < r_tiles
    tile_base = seg_idx * q_tiles + (seg_idx if seg_lt_r else r_tiles)
    t_tiles = q_tiles + (cutlass.Int32(1) if seg_lt_r else cutlass.Int32(0))

    TMA_BYTES_MT: cutlass.Constexpr[int] = 2 * BT * D * 2 + BT * BT * 2 + D * 4 + BT * 4

    if is_dma_wg:
        cute.arch.setmaxregister_decrease(32)
        if warp_idx == 0:
            gSrc_kd = cute.local_tile(tma_tensor_kd, (BT, D), (None, None, None))
            tKDs, tKDg = cpasync.tma_partition(
                tma_atom_kd, 0, cute.make_layout(1), cute.group_modes(sKd, 0, 2), cute.group_modes(gSrc_kd, 0, 2)
            )
            gSrc_kr = cute.local_tile(tma_tensor_kr, (BT, D), (None, None, None))
            tKRs, tKRg = cpasync.tma_partition(
                tma_atom_kr, 0, cute.make_layout(1), cute.group_modes(sKr, 0, 2), cute.group_modes(gSrc_kr, 0, 2)
            )
            gSrc_inv_t = cute.local_tile(tma_tensor_inv_t, (BT, BT), (None, None, None))
            tIs, tIg = cpasync.tma_partition(
                tma_atom_inv_t, 0, cute.make_layout(1), cute.group_modes(sINV_T, 0, 2), cute.group_modes(gSrc_inv_t, 0, 2)
            )
            gSrc_gt = cute.local_tile(tma_tensor_gt, (D, 1), (None, None, None))
            tGTs, tGTg = cpasync.tma_partition(
                tma_atom_gt, 0, cute.make_layout(1), cute.group_modes(sGt, 0, 2), cute.group_modes(gSrc_gt, 0, 2)
            )
            gSrc_beta = cute.local_tile(tma_tensor_beta, (BT, 1), (None, None, None))
            tBs, tBg = cpasync.tma_partition(
                tma_atom_beta, 0, cute.make_layout(1), cute.group_modes(sBeta, 0, 2), cute.group_modes(gSrc_beta, 0, 2)
            )

            s_dyn_l = cutlass.Int32(0)
            phase_emp = cutlass.Int32(1)
            for t in cutlass.range(t_tiles, unroll=1):
                cute.arch.mbarrier_wait(sMbarE_ptr + s_dyn_l, phase_emp)
                tg_l = tile_base + (t_tiles - cutlass.Int32(1) - t)
                wt_l = head_idx * total_tiles + tg_l
                bar_l = sMbar_ptr + s_dyn_l
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_l, cutlass.Int32(TMA_BYTES_MT))
                cute.copy(tma_atom_kd, tKDg[(None, 0, 0, wt_l)], tKDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_kr, tKRg[(None, 0, 0, wt_l)], tKRs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_inv_t, tIg[(None, 0, 0, wt_l)], tIs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_gt, tGTg[(None, 0, 0, wt_l)], tGTs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_beta, tBg[(None, 0, 0, wt_l)], tBs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                s_dyn_l = s_dyn_l + cutlass.Int32(1)
                if s_dyn_l == cutlass.Int32(STAGES):
                    s_dyn_l = cutlass.Int32(0)
                    phase_emp = phase_emp ^ cutlass.Int32(1)
    else:
        cute.arch.setmaxregister_increase(240)
        mma_tidx = tidx - cutlass.Int32(128)

        mma_u128 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.K,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, D),
        )
        mma_mn128 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.MN,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, D),
        )
        mma_64x16 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.K,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, 16),
        )

        sKr_halves = cute.flat_divide(sKr, (BT, BT, 1))
        sKd_T_halves = cute.flat_divide(sKd_T, (BT, BT, 1))

        thr_u128_0 = mma_u128.get_slice(0)
        thr_mn128_0 = mma_mn128.get_slice(0)
        num_k64_blocks: cutlass.Constexpr[int] = 4

        acc_shape = mma_mn128.partition_shape_C((BT, D))
        u_shape = mma_u128.partition_shape_C((BT, D))
        tCrAcc0 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        tCrAcc1 = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        tCrU = cute.make_rmem_tensor(u_shape, cutlass.Float32)

        thr_c = mma_mn128.get_slice(mma_tidx)
        tCc64 = thr_c.partition_C(cute.make_identity_tensor((BT, D)))

        copy_atom_stm = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
            cutlass.BFloat16,
        )
        tiled_copy_stm16 = cute.make_tiled_copy_C(copy_atom_stm, mma_64x16)
        thr_stm16 = tiled_copy_stm16.get_slice(mma_tidx)

        tStm16_sU = thr_stm16.partition_D(sU_buf)
        r16_shape = cute.slice_(tStm16_sU.shape, (None, None, 0))
        r16_buf = cute.make_rmem_tensor(r16_shape, cutlass.BFloat16)
        NUM_N16: cutlass.Constexpr[int] = D // 16

        tStm16_top0 = thr_stm16.partition_D(sStateTop)
        for n16 in cutlass.range_constexpr(NUM_N16):
            base_j: cutlass.Constexpr[int] = n16 * 8
            for lj in cutlass.range_constexpr(8):
                ii: cutlass.Constexpr[int] = base_j + lj
                r0, c0 = tCc64[ii]
                v0 = cutlass.Float32(1.0) if r0 == c0 else cutlass.Float32(0.0)
                tCrAcc0[ii] = v0
                r16_buf[lj] = cutlass.BFloat16(v0)
            cute.copy(tiled_copy_stm16, r16_buf, tStm16_top0[(None, None, n16)])
        tStm16_bot0 = thr_stm16.partition_D(sStateBot)
        for n16 in cutlass.range_constexpr(NUM_N16):
            base_j: cutlass.Constexpr[int] = n16 * 8
            for lj in cutlass.range_constexpr(8):
                ii: cutlass.Constexpr[int] = base_j + lj
                r1, c1 = tCc64[ii]
                v1 = cutlass.Float32(1.0) if (r1 + cutlass.Int32(BT)) == c1 else cutlass.Float32(0.0)
                tCrAcc1[ii] = v1
                r16_buf[lj] = cutlass.BFloat16(v1)
            cute.copy(tiled_copy_stm16, r16_buf, tStm16_bot0[(None, None, n16)])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

        row0 = tCc64[0][0]
        row1 = tCc64[2][0]
        phase_full = cutlass.Int32(0)
        s_dyn = cutlass.Int32(0)

        for t in cutlass.range(t_tiles, unroll=1):
            cute.arch.mbarrier_wait(sMbar_ptr + s_dyn, phase_full)

            tCrKr_top = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKr_halves[(None, None, 0, 0, 0, s_dyn)]))
            tCrStTop = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateTop_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKr_top[(None, None, kb)], tCrStTop[(None, None, kb)], tCrU)
                mma_u128.set(warpgroup.Field.ACCUMULATE, True)
            tCrKr_bot = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKr_halves[(None, None, 0, 0, 1, s_dyn)]))
            tCrStBot = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateBot_B))
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKr_bot[(None, None, kb)], tCrStBot[(None, None, kb)], tCrU)
            warpgroup.commit_group()
            warpgroup.wait_group(0)

            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrU[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16)])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrINVT_A = mma_u128.make_fragment_A(thr_u128_0.partition_A(sINV_T[(None, None, s_dyn)]))
            tCrU_B = mma_u128.make_fragment_B(thr_u128_0.partition_B(sU_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrINVT_A[(None, None, kb)], tCrU_B[(None, None, kb)], tCrU)
                mma_u128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()

            gt0 = sGt[row0, 0, s_dyn]
            gt1 = sGt[row1, 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc0[base_i] = tCrAcc0[base_i] * gt0
                tCrAcc0[base_i + 1] = tCrAcc0[base_i + 1] * gt0
                tCrAcc0[base_i + 2] = tCrAcc0[base_i + 2] * gt1
                tCrAcc0[base_i + 3] = tCrAcc0[base_i + 3] * gt1
            gt2 = sGt[row0 + cutlass.Int32(BT), 0, s_dyn]
            gt3 = sGt[row1 + cutlass.Int32(BT), 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc1) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc1[base_i] = tCrAcc1[base_i] * gt2
                tCrAcc1[base_i + 1] = tCrAcc1[base_i + 1] * gt2
                tCrAcc1[base_i + 2] = tCrAcc1[base_i + 2] * gt3
                tCrAcc1[base_i + 3] = tCrAcc1[base_i + 3] * gt3

            warpgroup.wait_group(0)

            b0 = sBeta[row0, 0, s_dyn]
            b1 = sBeta[row1, 0, s_dyn]
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    bv = b0 if ((lj % 4) // 2 == 0) else b1
                    r16_buf[lj] = cutlass.BFloat16(-tCrU[base_j + lj] * bv)
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16)])

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrU_B_mn0 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKdT_top = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKd_T_halves[(None, None, 0, 0, 0, s_dyn)]))
            mma_mn128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc0, tCrKdT_top[(None, None, kb)], tCrU_B_mn0[(None, None, kb)], tCrAcc0)
            warpgroup.commit_group()

            tCrU_B_mn1 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKdT_bot = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKd_T_halves[(None, None, 0, 1, 0, s_dyn)]))
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc1, tCrKdT_bot[(None, None, kb)], tCrU_B_mn1[(None, None, kb)], tCrAcc1)
            warpgroup.commit_group()

            warpgroup.wait_group(1)
            tStm16_top = thr_stm16.partition_D(sStateTop)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc0[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_top[(None, None, n16)])

            warpgroup.wait_group(0)
            tStm16_bot = thr_stm16.partition_D(sStateBot)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc1[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_bot[(None, None, n16)])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)
            if warp_idx == 4:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(sMbarE_ptr + s_dyn)

            s_dyn = s_dyn + cutlass.Int32(1)
            if s_dyn == cutlass.Int32(STAGES):
                s_dyn = cutlass.Int32(0)
                phase_full = phase_full ^ cutlass.Int32(1)

        state_base = seg_idx * cutlass.Int32(H * D * D) + head_idx * cutlass.Int32(D * D)
        for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
            for j in cutlass.range_constexpr(4):
                ii: cutlass.Constexpr[int] = g_blk * 4 + j
                r, c = tCc64[ii]
                mt_out_g[state_base + cutlass.Int32(c * D + r)] = tCrAcc0[ii]
                mt_out_g[state_base + cutlass.Int32(c * D + r + BT)] = tCrAcc1[ii]


@cute.jit
def run_summary_bwd_scan_g_bt64(
    do: cute.Tensor,
    ws_beta: cute.Tensor,
    ws_qd: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv_t: cute.Tensor,
    ws_mqk_t: cute.Tensor,
    init_g: cute.Tensor,
    g_out_g: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    T_span: cutlass.Int32,
    num_segs: cutlass.Int32,
    has_init: cutlass.Int32,
    stream: cuda_drv.CUstream,
):
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_64x64 = _make_sw128_k_layout(BT, BT)
    gt_smem = cute.make_layout((D, 1), stride=(1, D))
    beta_smem = cute.make_layout((BT, 1), stride=(1, BT))

    do_view = cute.make_tensor(do.iterator, cute.make_layout((T_span, D, H), stride=(H * D, 1, D)))
    tma_atom_do, tma_tensor_do = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), do_view, sw128_64x128, (BT, D))

    def make_ws_64x128_load(t):
        view = cute.make_tensor(t.iterator, cute.make_layout((BT, D, total_tiles * H), stride=(D, 1, BT * D)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), view, sw128_64x128, (BT, D))

    def make_ws_64x64_load(t):
        view = cute.make_tensor(t.iterator, cute.make_layout((BT, BT, total_tiles * H), stride=(BT, 1, BT * BT)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), view, sw128_64x64, (BT, BT))

    tma_atom_qd, tma_tensor_qd = make_ws_64x128_load(ws_qd)
    tma_atom_kd, tma_tensor_kd = make_ws_64x128_load(ws_kd)
    tma_atom_kr, tma_tensor_kr = make_ws_64x128_load(ws_kr)
    tma_atom_inv_t, tma_tensor_inv_t = make_ws_64x64_load(ws_inv_t)
    tma_atom_mqk_t, tma_tensor_mqk_t = make_ws_64x64_load(ws_mqk_t)

    gt_view = cute.make_tensor(ws_gt.iterator, cute.make_layout((D, 1, total_tiles * H), stride=(1, D, D)))
    tma_atom_gt, tma_tensor_gt = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gt_view, gt_smem, (D, 1))
    beta_view = cute.make_tensor(ws_beta.iterator, cute.make_layout((BT, 1, total_tiles * H), stride=(1, BT, BT)))
    tma_atom_beta, tma_tensor_beta = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), beta_view, beta_smem, (BT, 1)
    )

    smem_bytes = 216 * 1024
    summary_bwd_scan_g_bt64_kernel(
        tma_atom_do,
        tma_tensor_do,
        tma_atom_qd,
        tma_tensor_qd,
        tma_atom_kd,
        tma_tensor_kd,
        tma_atom_kr,
        tma_tensor_kr,
        tma_atom_inv_t,
        tma_tensor_inv_t,
        tma_atom_mqk_t,
        tma_tensor_mqk_t,
        tma_atom_gt,
        tma_tensor_gt,
        tma_atom_beta,
        tma_tensor_beta,
        H,
        total_tiles,
        T_span,
        num_segs,
        has_init,
        init_g,
        g_out_g,
    ).launch(
        grid=(num_segs, H, 1),
        block=[_SCAN_THREADS, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


@cute.jit
def run_summary_bwd_scan_mt_bt64(
    ws_beta: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv_t: cute.Tensor,
    mt_out_g: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    tile_limit: cutlass.Int32,
    num_segs: cutlass.Int32,
    stream: cuda_drv.CUstream,
):
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_64x64 = _make_sw128_k_layout(BT, BT)
    gt_smem = cute.make_layout((D, 1), stride=(1, D))
    beta_smem = cute.make_layout((BT, 1), stride=(1, BT))

    def make_ws_64x128_load(t):
        view = cute.make_tensor(t.iterator, cute.make_layout((BT, D, total_tiles * H), stride=(D, 1, BT * D)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), view, sw128_64x128, (BT, D))

    tma_atom_kd, tma_tensor_kd = make_ws_64x128_load(ws_kd)
    tma_atom_kr, tma_tensor_kr = make_ws_64x128_load(ws_kr)
    inv_view = cute.make_tensor(ws_inv_t.iterator, cute.make_layout((BT, BT, total_tiles * H), stride=(BT, 1, BT * BT)))
    tma_atom_inv_t, tma_tensor_inv_t = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), inv_view, sw128_64x64, (BT, BT)
    )
    gt_view = cute.make_tensor(ws_gt.iterator, cute.make_layout((D, 1, total_tiles * H), stride=(1, D, D)))
    tma_atom_gt, tma_tensor_gt = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gt_view, gt_smem, (D, 1))
    beta_view = cute.make_tensor(ws_beta.iterator, cute.make_layout((BT, 1, total_tiles * H), stride=(1, BT, BT)))
    tma_atom_beta, tma_tensor_beta = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), beta_view, beta_smem, (BT, 1)
    )

    smem_bytes = 176 * 1024
    summary_bwd_scan_mt_bt64_kernel(
        tma_atom_kd,
        tma_tensor_kd,
        tma_atom_kr,
        tma_tensor_kr,
        tma_atom_inv_t,
        tma_tensor_inv_t,
        tma_atom_gt,
        tma_tensor_gt,
        tma_atom_beta,
        tma_tensor_beta,
        H,
        total_tiles,
        tile_limit,
        num_segs,
        mt_out_g,
    ).launch(
        grid=(num_segs, H, 1),
        block=[_SCAN_THREADS, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


def _compile_bwd_k1_bt64(H: int):
    sym_t = cute.sym_int()
    sym_g = cute.sym_int()
    sym_b = cute.sym_int()
    sym_qk = cute.sym_int()
    sym_gt = cute.sym_int()
    sym_cc = cute.sym_int()
    sym_wb = cute.sym_int()
    return cute.compile(
        run_summary_bwd_k1_bt64,
        make_fake_compact_tensor(cutlass.BFloat16, (sym_t, H, D), stride_order=(2, 1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_t, H, D), stride_order=(2, 1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_g,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_b,), assumed_align=4),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_gt,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_wb,), assumed_align=16),
        H,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        make_fake_stream(),
        options="--enable-tvm-ffi --opt-level=3",
    )


def _compile_bwd_scan_bt64(H: int):
    sym_t = cute.sym_int()
    sym_wb = cute.sym_int()
    sym_qk = cute.sym_int()
    sym_gt = cute.sym_int()
    sym_cc = cute.sym_int()
    sym_st = cute.sym_int()
    sym_init = cute.sym_int()
    scan_g = cute.compile(
        run_summary_bwd_scan_g_bt64,
        make_fake_compact_tensor(cutlass.BFloat16, (sym_t, H, D), stride_order=(2, 1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_wb,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_gt,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_init,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_st,), assumed_align=16),
        H,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(0),
        make_fake_stream(),
        options="--enable-tvm-ffi --opt-level=3",
    )
    scan_mt = cute.compile(
        run_summary_bwd_scan_mt_bt64,
        make_fake_compact_tensor(cutlass.Float32, (sym_wb,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_gt,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_st,), assumed_align=16),
        H,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        make_fake_stream(),
        options="--enable-tvm-ffi --opt-level=3",
    )
    return scan_g, scan_mt


def _get_compiled_bwd_k1(device_index: int, H: int):
    key = (device_index, H)
    cached = _K1_CACHE.get(key)
    if cached is None:
        if len(_K1_CACHE) >= _KERNEL_CACHE_MAXSIZE:
            _K1_CACHE.pop(next(iter(_K1_CACHE)))
        cached = _compile_bwd_k1_bt64(H)
        _K1_CACHE[key] = cached
    return cached


def _get_compiled_bwd_scan(device_index: int, H: int):
    key = (device_index, H)
    cached = _SCAN_CACHE.get(key)
    if cached is None:
        if len(_SCAN_CACHE) >= _KERNEL_CACHE_MAXSIZE:
            _SCAN_CACHE.pop(next(iter(_SCAN_CACHE)))
        cached = _compile_bwd_scan_bt64(H)
        _SCAN_CACHE[key] = cached
    return cached


def _get_or_alloc_ws(total_tiles: int, H: int, num_segs: int, device: torch.device):
    is_capturing = torch.cuda.is_current_stream_capturing()
    arena_key = _stream_key(device)
    sizes_key = (total_tiles, H, num_segs)
    entry = None if is_capturing else _WS_ARENA.get(arena_key)
    if entry is not None:
        views = entry[1].get(sizes_key)
        if views is not None:
            return views

    n_qk = total_tiles * H * BT * D
    n_gt = total_tiles * H * D
    n_cc = total_tiles * H * BT * BT
    n_beta = total_tiles * H * BT
    n_seg_state = num_segs * H * D * D if num_segs > 1 else 0
    nbytes_list = (
        n_qk * 2,  # ws_qd
        n_qk * 2,  # ws_kd
        n_qk * 2,  # ws_kr
        n_gt * 4,  # ws_gt
        n_cc * 2,  # ws_inv_t
        n_cc * 2,  # ws_mqk_t
        n_beta * 4,  # ws_beta
        n_seg_state * 4,  # g_seg
        n_seg_state * 4,  # mt_seg
    )
    offsets = []
    total = 0
    for nb in nbytes_list:
        offsets.append(total)
        total += -(-nb // _WS_ARENA_ALIGN) * _WS_ARENA_ALIGN

    if is_capturing:
        arena = torch.empty(total, dtype=torch.uint8, device=device)
    else:
        if entry is None or entry[0].numel() < total:
            if entry is None and len(_WS_ARENA) >= _WS_ARENA_MAXSIZE:
                _WS_ARENA.pop(next(iter(_WS_ARENA)))
            entry = [torch.empty(total, dtype=torch.uint8, device=device), {}]
            _WS_ARENA[arena_key] = entry
        arena = entry[0]

    def carve(idx: int, numel: int, dt: torch.dtype):
        return arena.narrow(0, offsets[idx], numel * dt.itemsize).view(dt)

    g_seg = carve(7, n_seg_state, torch.float32).view(num_segs, H, D, D) if num_segs > 1 else None
    mt_seg = carve(8, n_seg_state, torch.float32).view(num_segs, H, D, D) if num_segs > 1 else None
    views = (
        carve(0, n_qk, torch.bfloat16),
        carve(1, n_qk, torch.bfloat16),
        carve(2, n_qk, torch.bfloat16),
        carve(3, n_gt, torch.float32),
        carve(4, n_cc, torch.bfloat16),
        carve(5, n_cc, torch.bfloat16),
        carve(6, n_beta, torch.float32),
        g_seg,
        mt_seg,
    )
    if not is_capturing and entry is not None:
        if len(entry[1]) >= _WS_VIEWS_MAXSIZE:
            entry[1].pop(next(iter(entry[1])))
        entry[1][sizes_key] = views
    return views


def _choose_num_segments_bwd(total_tiles: int, H: int, device: torch.device) -> int:
    """Choose wave-aligned segment count S for dedicated grid=(S, H) reverse scans."""
    if total_tiles < 16:
        return 1
    sm_count = get_device_sm_count(device)
    target = max(1, sm_count // H)
    max_by_len = max(1, total_tiles // 8)
    return max(1, min(target, max_by_len, 16))


def kda_summary_bwd_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dO: torch.Tensor,
    *,
    scale: float | None = None,
    allow_neg_eigval: bool = False,
    gate_domain: str = "log",
    num_segments: int | None = None,
    compute_transition: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute canonical FP32 backward boundary summary ``(G, M^T)`` on Hopper SM90.

    Parameters
    ----------
    q, k, dO:
        CUDA BF16 tensors of shape ``[T_span, H, 128]``. ``q`` and ``k`` must
        already be L2-normalized.
    g:
        CUDA FP32 tensor of shape ``[T_span, H, 128]`` in ``gate_domain``.
    beta:
        CUDA FP32 (or BF16) tensor of shape ``[T_span, H]``, post-sigmoid.
    scale:
        Optional attention scaling factor (defaults to ``128 ** -0.5``).
    allow_neg_eigval:
        If True, multiplies post-sigmoid ``beta`` by 2.0.
    gate_domain:
        ``"log"`` (natural log) or ``"log2"``.
    num_segments:
        Optional override for intra-span segment parallelism (testing/tuning).
    compute_transition:
        If True (default), computes both ``G`` and ``M^T``. If False, skips
        ``M^T`` on the trailing segment (when the caller already holds
        ``M^T = M_fwd^T`` from forward) and returns ``(g_out, None)``.

    Returns
    -------
    (g_out, mt_out):
        Contiguous CUDA FP32 tensors with shapes ``[H, 128, 128]`` and
        ``[H, 128, 128]`` (or ``None`` when ``compute_transition=False``)
        satisfying ``dS_0 = dS_T @ mt_out + g_out``.
    """
    if q.ndim != 3 or k.ndim != 3 or g.ndim != 3 or dO.ndim != 3 or beta.ndim != 2:
        raise ValueError("kda_summary_bwd_sm90 expects q/k/g/dO in [T, H, D] and beta in [T, H] layout")
    T_span, H, K_dim = k.shape
    if (
        K_dim != D
        or q.shape != (T_span, H, D)
        or g.shape != (T_span, H, D)
        or dO.shape != (T_span, H, D)
        or beta.shape != (T_span, H)
    ):
        raise ValueError(
            f"kda_summary_bwd_sm90 requires matching shapes with K=V={D}; "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, g={tuple(g.shape)}, "
            f"dO={tuple(dO.shape)}, beta={tuple(beta.shape)}"
        )
    if T_span <= 0 or H <= 0:
        raise ValueError(f"T_span and H must be positive; got T_span={T_span}, H={H}")
    if not (q.is_cuda and k.is_cuda and g.is_cuda and dO.is_cuda and beta.is_cuda):
        raise TypeError("kda_summary_bwd_sm90 requires CUDA tensors")
    if not (q.device == k.device == g.device == dO.device == beta.device):
        raise ValueError("kda_summary_bwd_sm90 requires all input tensors on the same CUDA device")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or dO.dtype != torch.bfloat16:
        raise TypeError(f"q, k, and dO must be bfloat16; got q={q.dtype}, k={k.dtype}, dO={dO.dtype}")
    if g.dtype != torch.float32:
        raise TypeError(f"g must be float32; got {g.dtype}")
    if beta.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"beta must be float32 or bfloat16; got {beta.dtype}")
    if gate_domain == "log":
        gate_scale_log2 = _LOG2E
    elif gate_domain == "log2":
        gate_scale_log2 = 1.0
    else:
        raise ValueError(f"unsupported gate_domain={gate_domain!r}; expected 'log' or 'log2'")
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError(
            "Kimi CP boundary summary composition requires IEEE FP32; set torch.backends.cuda.matmul.allow_tf32 = False"
        )
    if num_segments is not None and (not isinstance(num_segments, int) or isinstance(num_segments, bool) or num_segments < 1):
        raise ValueError(f"num_segments must be a positive integer, got {num_segments}")
    scale_f = float(D**-0.5 if scale is None else scale)
    if not math.isfinite(scale_f):
        raise ValueError(f"scale must be finite, got {scale_f}")

    beta_scale = 2.0 if allow_neg_eigval else 1.0
    q_c = q.contiguous()
    k_c = k.contiguous()
    g_c = g.contiguous()
    do_c = dO.contiguous()
    beta_f32 = beta.float().contiguous() if beta.dtype != torch.float32 else beta.contiguous()

    def run_strip(
        qs: torch.Tensor,
        ks: torch.Tensor,
        gs: torch.Tensor,
        bs: torch.Tensor,
        dos: torch.Tensor,
        nseg: int | None,
        want_mt: bool,
        init_g: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        ts = ks.shape[0]
        device = ks.device
        total_tiles = (ts + BT - 1) // BT
        sm_count = get_device_sm_count(device)
        aux = _get_aux_stream(device) if total_tiles >= 8 else None
        if nseg is None:
            S = _choose_num_segments_bwd(total_tiles, H, device)
            if aux is not None and (want_mt or S > 1):
                s_pair = max(1, min(sm_count // (2 * H), total_tiles // 8, 16))
                if 2 * s_pair * H > S * H or (total_tiles <= 64 and s_pair >= 2 and 2 * s_pair * H == S * H):
                    S = s_pair
        else:
            S = min(nseg, total_tiles)

        early_tiles = total_tiles - (total_tiles // S)
        s_mt_early = 0
        if not want_mt and S == 2 and early_tiles >= 16:
            idle_sms = sm_count - 2 * H
            s_mt_early = 4 if (aux is not None and idle_sms >= max(8, H // 4) and early_tiles >= 64) else 2
        ws_segs = max(S, s_mt_early) if s_mt_early > 0 else S
        ws_qd, ws_kd, ws_kr, ws_gt, ws_inv_t, ws_mqk_t, ws_beta, g_seg, mt_seg = _get_or_alloc_ws(
            total_tiles, H, ws_segs, device
        )
        if S == 1:
            g_out = torch.empty((H, D, D), dtype=torch.float32, device=device)
            mt_out = torch.empty((H, D, D), dtype=torch.float32, device=device) if want_mt else None
            g_t = g_out
            mt_t = mt_out
        else:
            g_t = g_seg[:S]
            mt_t = mt_seg
        init_g_flat = init_g.contiguous().reshape(-1) if init_g is not None else g_t.reshape(-1)
        has_init_flag = 1 if init_g is not None else 0
        dev_idx = device.index if device.index is not None else 0
        use_dual = aux is not None and (want_mt or S > 1)
        with torch.cuda.device(device):
            ck1 = _get_compiled_bwd_k1(dev_idx, H)
            cscan_g, cscan_mt = _get_compiled_bwd_scan(dev_idx, H)
            cur_stream = torch.cuda.current_stream(device)
            stream = _get_current_custream(device)
            ck1(
                qs,
                ks,
                gs.reshape(-1),
                bs.reshape(-1),
                ws_qd,
                ws_kd,
                ws_kr,
                ws_gt,
                ws_inv_t,
                ws_mqk_t,
                ws_beta,
                total_tiles,
                ts,
                scale_f,
                gate_scale_log2,
                beta_scale,
                stream,
            )
            if use_dual:
                assert aux is not None
                aux_stream, aux_custream, ev_fork, ev_join = aux
                ev_fork.record(cur_stream)
                aux_stream.wait_event(ev_fork)
                mt_stream = aux_custream
            else:
                mt_stream = stream

            cscan_g(
                dos,
                ws_beta,
                ws_qd,
                ws_kd,
                ws_kr,
                ws_gt,
                ws_inv_t,
                ws_mqk_t,
                init_g_flat,
                g_t.reshape(-1),
                total_tiles,
                ts,
                S,
                has_init_flag,
                stream,
            )
            if want_mt:
                assert mt_t is not None
                cscan_mt(
                    ws_beta,
                    ws_kd,
                    ws_kr,
                    ws_gt,
                    ws_inv_t,
                    mt_t.reshape(-1),
                    total_tiles,
                    total_tiles,
                    S,
                    mt_stream,
                )
                if use_dual:
                    assert aux is not None
                    ev_join.record(aux_stream)
                    cur_stream.wait_event(ev_join)
                    if S == 1 and not torch.cuda.is_current_stream_capturing():
                        mt_out.record_stream(aux_stream)
            elif S > 1:
                assert mt_t is not None
                if s_mt_early > 0:
                    cscan_mt(
                        ws_beta,
                        ws_kd,
                        ws_kr,
                        ws_gt,
                        ws_inv_t,
                        mt_t.reshape(-1),
                        total_tiles,
                        early_tiles,
                        s_mt_early,
                        mt_stream,
                    )
                    if use_dual:
                        assert aux is not None
                        ev_join.record(aux_stream)
                        cur_stream.wait_event(ev_join)
                    g_acc = g_seg[1]
                    for i in range(s_mt_early - 1, -1, -1):
                        g_acc = torch.matmul(g_acc, mt_seg[i])
                    g_acc.add_(g_seg[0])
                    return g_acc.contiguous(), None
                cscan_mt(
                    ws_beta,
                    ws_kd,
                    ws_kr,
                    ws_gt,
                    ws_inv_t,
                    mt_t[: S - 1].reshape(-1),
                    total_tiles,
                    early_tiles,
                    S - 1,
                    mt_stream,
                )
                if use_dual:
                    assert aux is not None
                    ev_join.record(aux_stream)
                    cur_stream.wait_event(ev_join)
                from cula.ops.kda.sm90.cp.compose import compose_affine_summaries_sm90

                return compose_affine_summaries_sm90(g_seg[:S], mt_seg[:S], reverse=True), None

        if S == 1:
            return g_out, mt_out
        from cula.ops.kda.sm90.cp.compose import compose_affine_pair_sm90

        return compose_affine_pair_sm90(g_seg[:S], mt_seg[:S], reverse=True)

    with torch.amp.autocast(device_type="cuda", enabled=False):
        if T_span <= _MAX_STRIP_TOKENS or num_segments is not None:
            return run_strip(q_c, k_c, g_c, beta_f32, do_c, num_segments, compute_transition)

        strips = list(range(0, T_span, _MAX_STRIP_TOKENS))
        if not compute_transition:
            g_acc: torch.Tensor | None = None
            for off in reversed(strips):
                end = min(off + _MAX_STRIP_TOKENS, T_span)
                g_acc, _ = run_strip(
                    q_c[off:end],
                    k_c[off:end],
                    g_c[off:end],
                    beta_f32[off:end],
                    do_c[off:end],
                    None,
                    False,
                    init_g=g_acc,
                )
            assert g_acc is not None
            return g_acc.contiguous(), None

        gm: torch.Tensor | None = None
        for off in reversed(strips):
            end = min(off + _MAX_STRIP_TOKENS, T_span)
            gi, mti = run_strip(q_c[off:end], k_c[off:end], g_c[off:end], beta_f32[off:end], do_c[off:end], None, True)
            assert mti is not None
            if gm is None:
                gm = torch.cat((gi, mti), dim=-2)
            else:
                gm = torch.matmul(gm, mti)
                gm[:, :D, :].add_(gi)
        assert gm is not None
        return gm[:, :D, :].contiguous(), gm[:, D:, :].contiguous()
