# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 native WGMMA (BT=64) Kimi-CP forward summary kernel.

Computes exact FP32 affine boundary summaries ``(H, M)`` in ``[H, V, K]`` and
``[H, K, K]`` layout over a single contiguous canonical boundary token span
``(k, v, g, beta)``, eliminating the 2x/4x full-forward state-probe path on
Hopper SM90.

Architecture (two-stage CuTeDSL, BT=64, K=V=128):
  1. ``summary_fwd_k1_bt64_kernel`` (256 threads, 100 KB SMEM -> 2 CTAs/SM):
     TMA-loads ``k`` and ``g``, computes log2 prefix sums, takes a single-pass
     fast path for standard decays (``-100 <= G_log2 <= 0``) that reuses
     ``ws_kd``/``ws_kr`` with zero per-element ``exp2`` in ``L`` and falls back
     automatically to an overflow-free midpoint/boundary-anchored path for
     extreme decays (e.g. ``g = -8.0``), then merges four exact FP32 16x16
     diagonal inverses via BF16 Tensor Core ``mma.sync`` + ``ldmatrix.x4.trans``
     Schur complement.
  2. ``summary_fwd_scan_h_bt64_kernel`` and ``summary_fwd_scan_m_bt64_kernel``
     (256 threads = DMA WG [32 regs] + Compute WG [240 regs], dedicated
     zero-spill ``grid=(S, H)`` scans with ``STAGES=2`` for ``H`` and
     triple-buffered ``STAGES=3`` for ``M``):
     Use zero-transpose ``K_SW128 <-> MN_SW128`` SMEM duality, split-N
     ``m64n64k16`` U-solve, full-width ``m64n128k16`` persistent FP32 state
     updates, and asynchronous overlap of ``Acc1`` decay and ``Acc0`` state
     mirror writes behind WGMMA execution.
  3. Long spans compose in strict IEEE FP32 (``allow_tf32 = False``) with
     bounded macro-strips. Compile cache keys solely on ``(device_index, H)``
     and workspace allocation is CUDA Graph capture safe.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.kda.sm90._common import _stream_key
from cula.ops.kda.sm90.k2 import D, _get_current_custream
from cula.utils import get_device_sm_count

BT: int = 64
BC: int = 16
_K1_THREADS = 256  # 8 warps, ~100 KB SMEM -> 2 CTAs/SM = 16 warps/SM
_SCAN_THREADS = 256  # WG0 (DMA, 32 regs) + WG1 (WGMMA compute, 240 regs)
_LN2 = math.log(2.0)
_LOG2E = 1.0 / _LN2
_MAX_STRIP_TOKENS = 32768

_K1_CACHE: dict[tuple[int, int], object] = {}
_SCAN_CACHE: dict[tuple[int, int], object] = {}
_KERNEL_CACHE_MAXSIZE = 64

_WS_ARENA_ALIGN = 256
_WS_ARENA: dict[tuple[str, int], list] = {}
_WS_ARENA_MAXSIZE = 8
_WS_VIEWS_MAXSIZE = 32

# Named barrier ID (0 is reserved by cute.arch.barrier()).
_BAR_COMPUTE = 1


def _make_smem_allocator():
    mem_mod = getattr(cutlass, "memory", None)
    if mem_mod is not None and hasattr(mem_mod, "SmemAllocator"):
        return mem_mod.SmemAllocator()
    return utils.SmemAllocator()


def _get_layout_enum():
    tu_mod = getattr(cutlass, "tensor_utils", None)
    if tu_mod is not None and hasattr(tu_mod, "LayoutEnum"):
        return tu_mod.LayoutEnum
    return utils.LayoutEnum


_LayoutEnum = _get_layout_enum()
_OperandMajorMode = getattr(cute.nvgpu, "OperandMajorMode", None)
if _OperandMajorMode is None:
    _OperandMajorMode = warpgroup.OperandMajorMode


def _make_sw128_k_layout(rows: int, cols: int, stages: int | None = None):
    atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(_LayoutEnum.ROW_MAJOR, cutlass.BFloat16, cols),
        cutlass.BFloat16,
    )
    if stages is None:
        return cute.tile_to_shape(atom, (rows, cols), order=(0, 1))
    return cute.tile_to_shape(atom, (rows, cols, stages), order=(0, 1, 2))


def _make_sw128_mn_layout(mn: int, k: int, stages: int | None = None):
    atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(_LayoutEnum.COL_MAJOR, cutlass.BFloat16, mn),
        cutlass.BFloat16,
    )
    if stages is None:
        return cute.tile_to_shape(atom, (mn, k), order=(1, 0))
    return cute.tile_to_shape(atom, (mn, k, stages), order=(1, 0, 2))


@cute.jit
def _inv_16x16_fp32_to_bf16(
    sL_bf16: cute.Tensor,
    sInv_bf16: cute.Tensor,
    blk_off: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Exact FP32 warp-shuffle inversion of diagonal 16x16 block ``(blk_off, blk_off)``."""
    row = lane & cutlass.Int32(15)
    half_base = lane & cutlass.Int32(16)
    inv = cute.make_rmem_tensor(cute.make_layout((BC,), stride=(1,)), cutlass.Float32)

    for p in cutlass.range_constexpr(BC):
        is_lower = cutlass.Float32(p < row)
        is_diag = cutlass.Float32(p == row)
        inv[p] = cutlass.Float32(sL_bf16[blk_off + row, blk_off + p]) * is_lower + is_diag

    for src_row in cutlass.range_constexpr(BC - 1):
        row_scale = -inv[src_row]
        target_lane = half_base + cutlass.Int32(src_row)
        for p in cutlass.range_constexpr(src_row):
            pivot = cute.arch.shuffle_sync_op(
                value=inv[p],
                offset=target_lane,
                mask=0xFFFFFFFF,
                mask_and_clamp=31,
            )
            inv[p] = cutlass.select_(row > cutlass.Int32(src_row), row_scale * pivot + inv[p], inv[p])
        inv[src_row] = cutlass.select_(row > cutlass.Int32(src_row), row_scale, inv[src_row])

    if lane < cutlass.Int32(BC):
        for col in cutlass.range_constexpr(BC):
            sInv_bf16[blk_off + row, blk_off + col] = cutlass.BFloat16(inv[col])
    cute.arch.sync_warp()


@cute.jit
def _mma_bf16_16x16(
    tiled_mma_l,
    smem_tiled_copy_A,
    smem_thr_copy_A,
    smem_tiled_copy_Bt,
    smem_thr_copy_Bt,
    tCrA,
    tCrA_cv,
    tCrB,
    tCrB_cv,
    tCrC,
    tCcC,
    sA_tiles: cute.Tensor,
    a_bi: cutlass.Int32,
    a_bj0: cutlass.Int32,
    sB_tiles: cute.Tensor,
    b_bi0: cutlass.Int32,
    b_bj: cutlass.Int32,
    sC: cute.Tensor,
    c_r0: cutlass.Int32,
    c_c0: cutlass.Int32,
    k_blocks: cutlass.Constexpr[int],
    negate: cutlass.Constexpr[bool],
):
    """Warp-level Tensor Core (16, 16) = (+/-) A(16, 16*k_blocks) @ B(16*k_blocks, 16)."""
    tCrC.fill(0.0)
    for kb in cutlass.range_constexpr(k_blocks):
        cute.copy(
            smem_tiled_copy_A,
            smem_thr_copy_A.partition_S(sA_tiles[(None, None, a_bi, a_bj0 + cutlass.Int32(kb))]),
            tCrA_cv,
        )
        cute.copy(
            smem_tiled_copy_Bt,
            smem_thr_copy_Bt.partition_S(sB_tiles[(None, None, b_bj, b_bi0 + cutlass.Int32(kb))]),
            tCrB_cv,
        )
        cute.gemm(tiled_mma_l, tCrC, tCrA, tCrB, tCrC)
    for ii in cutlass.range_constexpr(cute.size(tCrC)):
        m, n = tCcC[ii]
        val = -tCrC[ii] if cutlass.const_expr(negate) else tCrC[ii]
        sC[c_r0 + m, c_c0 + n] = cutlass.BFloat16(val)


@cute.kernel
def summary_fwd_k1_bt64_kernel(
    tma_atom_k: cute.CopyAtom,
    tma_tensor_k: cute.Tensor,
    tma_atom_g: cute.CopyAtom,
    tma_tensor_g: cute.Tensor,
    tma_atom_ws_kd: cute.CopyAtom,
    tma_tensor_ws_kd: cute.Tensor,
    tma_atom_ws_kr: cute.CopyAtom,
    tma_tensor_ws_kr: cute.Tensor,
    tma_atom_ws_inv: cute.CopyAtom,
    tma_tensor_ws_inv: cute.Tensor,
    beta_in: cute.Tensor,  # flat fp32 [T_span * H]
    ws_gt: cute.Tensor,  # flat fp32 [H * total_tiles * D]
    ws_beta: cute.Tensor,  # flat fp32 [H * total_tiles * BT]
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    T_span: cutlass.Int32,
    gate_scale_log2: cutlass.Float32,
    beta_scale: cutlass.Float32,
):
    tile_idx, head_idx, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx % 32

    smem = _make_smem_allocator()
    # 97 KB SMEM (2 CTAs/SM x 256 threads = 16 warps/SM, low REG) + TMA g_in + fast single-pass L!
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_64x64 = _make_sw128_k_layout(BT, BT)
    sw128_mn_64x64 = _make_sw128_mn_layout(BT, BT)
    g_smem_layout = cute.make_layout((BT, D), stride=(D, 1))

    @cute.struct
    class K1Storage:
        buf_g: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT * D], 128]
        buf_k: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_a: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_b: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_l: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT], 128]
        buf_inv: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT], 128]
        buf_ghalf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, D], 128]
        buf_beta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT], 128]
        buf_flag: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
        bar_kg: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 16]

    st = smem.allocate(K1Storage)
    sG = st.buf_g.get_tensor(g_smem_layout)
    sK = st.buf_k.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sBufA = st.buf_a.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sBufB = st.buf_b.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sL_bf16 = st.buf_l.get_tensor(sw128_64x64.outer, swizzle=sw128_64x64.inner)
    sL_T = st.buf_l.get_tensor(sw128_mn_64x64.outer, swizzle=sw128_mn_64x64.inner)
    sInv_pad = st.buf_inv.get_tensor(sw128_64x64.outer, swizzle=sw128_64x64.inner)
    sInv_T = st.buf_inv.get_tensor(sw128_mn_64x64.outer, swizzle=sw128_mn_64x64.inner)
    sGHalf = st.buf_ghalf.get_tensor(cute.make_layout((D,)))
    sBetaEff = st.buf_beta.get_tensor(cute.make_layout((BT,)))
    sFlag = st.buf_flag.get_tensor(cute.make_layout((4,)))
    sMbar_ptr = st.bar_kg.data_ptr()
    # Reuse buf_b (16 KB) as sTmp_pad (8 KB) after L is built, and dead buf_g (32 KB) as sK_inv (16 KB) in fast path!
    sTmp_pad = st.buf_b.get_tensor(sw128_64x64.outer, swizzle=sw128_64x64.inner)
    sK_inv = st.buf_g.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner, dtype=cutlass.BFloat16)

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

    gSrc_k = cute.local_tile(tma_tensor_k, (BT, D), (None, None, None))
    tKs, tKg = cpasync.tma_partition(
        tma_atom_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gSrc_k, 0, 2)
    )
    gSrc_g = cute.local_tile(tma_tensor_g, (BT, D), (None, None, None))
    tGs, tGg = cpasync.tma_partition(
        tma_atom_g, 0, cute.make_layout(1), cute.group_modes(sG, 0, 2), cute.group_modes(gSrc_g, 0, 2)
    )
    gDst_kd = cute.local_tile(tma_tensor_ws_kd, (BT, D), (None, None, None))
    tKDs, tKDg = cpasync.tma_partition(
        tma_atom_ws_kd, 0, cute.make_layout(1), cute.group_modes(sBufA, 0, 2), cute.group_modes(gDst_kd, 0, 2)
    )
    gDst_kr = cute.local_tile(tma_tensor_ws_kr, (BT, D), (None, None, None))
    tKRs, tKRg = cpasync.tma_partition(
        tma_atom_ws_kr, 0, cute.make_layout(1), cute.group_modes(sBufB, 0, 2), cute.group_modes(gDst_kr, 0, 2)
    )
    gDst_inv = cute.local_tile(tma_tensor_ws_inv, (BT, BT), (None, None, None))
    tINVs, tINVg = cpasync.tma_partition(
        tma_atom_ws_inv, 0, cute.make_layout(1), cute.group_modes(sInv_pad, 0, 2), cute.group_modes(gDst_inv, 0, 2)
    )

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(sMbar_ptr, cutlass.Int32(BT * D * 2 + BT * D * 4))
        cute.copy(tma_atom_k, tKg[(None, tile_idx, 0, head_idx)], tKs[(None,)], tma_bar_ptr=sMbar_ptr)
        cute.copy(tma_atom_g, tGg[(None, tile_idx, 0, head_idx)], tGs[(None,)], tma_bar_ptr=sMbar_ptr)

    if tidx < BT:
        bv = cutlass.Float32(0.0)
        if tidx < actual_len:
            bv = beta_in[(token_start + tidx) * cutlass.Int32(H) + head_idx] * beta_scale
        sBetaEff[tidx] = bv
        ws_beta[ws_slot * cutlass.Int32(BT) + tidx] = bv

    cute.arch.mbarrier_wait(sMbar_ptr, cutlass.Int32(0))

    # Parallel 2-half register-resident prefix sum of sG (eliminates 128 scalar sG LDS/STS per thread!).
    col_e = tidx & cutlass.Int32(127)
    half_e = tidx >> cutlass.Int32(7)
    row_base = half_e * cutlass.Int32(32)
    rG = cute.make_rmem_tensor(cute.make_layout((32,), stride=(1,)), cutlass.Float32)

    s_half = cutlass.Float32(0.0)
    pos_flag = cutlass.Int32(0)
    for rl in cutlass.range_constexpr(32):
        r = row_base + cutlass.Int32(rl)
        if r < actual_len:
            gv_in = sG[r, col_e] * gate_scale_log2
            if gv_in > cutlass.Float32(0.0):
                pos_flag = cutlass.Int32(1)
            s_half = s_half + gv_in
        else:
            sK[r, col_e] = cutlass.BFloat16(0.0)
        rG[rl] = s_half
    if half_e == cutlass.Int32(0):
        sGHalf[col_e] = s_half
    if pos_flag != cutlass.Int32(0):
        sFlag[0] = cutlass.Int32(1)
    cute.arch.barrier()

    if half_e == cutlass.Int32(1):
        g_off = sGHalf[col_e]
        for rl in cutlass.range_constexpr(32):
            rG[rl] = rG[rl] + g_off
        gt_tot = s_half + g_off
        sGHalf[col_e] = gt_tot
        ws_gt[ws_slot * cutlass.Int32(D) + col_e] = cute.exp(gt_tot * cutlass.Float32(_LN2), fastmath=False)
        if gt_tot < cutlass.Float32(-100.0):
            sFlag[0] = cutlass.Int32(1)
    cute.arch.barrier()

    gt_log2_c = sGHalf[col_e]
    use_safe = sFlag[0]

    # Shared warp-level BF16 MMA (16x16x16 per warp) on bank-conflict-free K_SW128 buffers!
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
    smem_tiled_copy_A = cute.make_tiled_copy_A(copy_atom_ld, tiled_mma_l)
    smem_tiled_copy_B = cute.make_tiled_copy_B(copy_atom_ld, tiled_mma_l)
    smem_tiled_copy_Bt = cute.make_tiled_copy_B(copy_atom_ldt, tiled_mma_l)
    smem_thr_copy_A = smem_tiled_copy_A.get_slice(lane)
    smem_thr_copy_B = smem_tiled_copy_B.get_slice(lane)
    smem_thr_copy_Bt = smem_tiled_copy_Bt.get_slice(lane)

    sA_sub_tiles = cute.flat_divide(sBufA, (BC, 16))
    sB_sub_tiles = cute.flat_divide(sBufB, (BC, 16))
    sKinv_sub_tiles = cute.flat_divide(sK_inv, (BC, 16))
    tCrA_l = thr_mma_l.make_fragment_A(thr_mma_l.partition_A(sA_sub_tiles[None, None, 0, 0]))
    tCrB_l = thr_mma_l.make_fragment_B(thr_mma_l.partition_B(sB_sub_tiles[None, None, 0, 0]))
    tCrC_l = thr_mma_l.make_fragment_C(tiled_mma_l.partition_shape_C((BC, BC)))
    tCrA_l_cv = smem_thr_copy_A.retile(tCrA_l)
    tCrB_l_cv = smem_thr_copy_B.retile(tCrB_l)
    tCrBt_l_cv = smem_thr_copy_Bt.retile(tCrB_l)
    tCcC_l = thr_mma_l.partition_C(cute.make_identity_tensor((BC, BC)))

    if use_safe == cutlass.Int32(0):
        # ═══ FAST PATH (99.9% of training tiles: -100 <= G_log2 <= 0) ═══
        # Compute ws_kd (sBufA), ws_kr (sBufB), and k*2^{-G} (sK_inv on dead buf_g) in ONE pass from rG!
        inv_gt_c = cute.math.exp2(-gt_log2_c, fastmath=True)
        for rl in cutlass.range_constexpr(32):
            r = row_base + cutlass.Int32(rl)
            kv = cutlass.Float32(sK[r, col_e])
            gv = rG[rl]
            e_fwd = cute.math.exp2(gv, fastmath=True)
            e_rev = cute.math.exp2(gt_log2_c - gv, fastmath=True)
            sBufA[r, col_e] = cutlass.BFloat16(kv * e_fwd)
            sBufB[r, col_e] = cutlass.BFloat16(kv * e_rev)
            sK_inv[r, col_e] = cutlass.BFloat16(kv * (e_rev * inv_gt_c))

        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        # Issue ASYNC TMA stores for ws_kd & ws_kr — overlapped with L + inv_16x16 Tensor Core work!
        if warp_idx == 0:
            cute.copy(tma_atom_ws_kd, tKDs[(None,)], tKDg[(None, 0, 0, ws_slot)])
            cute.copy(tma_atom_ws_kr, tKRs[(None,)], tKRg[(None, 0, 0, ws_slot)])
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()

        # ALL 8 WARPS 100% BUSY IN ONE SINGLE PARALLEL PASS (reading sBufA & sK_inv; sBufB untouched)!
        if warp_idx < 4:
            b_off_w = warp_idx * cutlass.Int32(BC)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sA_sub_tiles[None, None, warp_idx, k_blk]), tCrA_l_cv)
                cute.copy(
                    smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv
                )
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, n = tCcC_l[ii]
                sL_bf16[b_off_w + m, b_off_w + n] = cutlass.BFloat16(
                    cutlass.select_(m > n, tCrC_l[ii] * sBetaEff[b_off_w + m], cutlass.Float32(0.0))
                )
            cute.arch.sync_warp()
            _inv_16x16_fp32_to_bf16(sL_bf16, sInv_pad, b_off_w, lane)
        else:
            w4 = warp_idx - cutlass.Int32(4)  # 0..3
            bi_f = cutlass.Int32(1) if w4 == 0 else (cutlass.Int32(2) if w4 < 3 else cutlass.Int32(3))
            bj_f = cutlass.Int32(1) if w4 == 2 else cutlass.Int32(0)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sA_sub_tiles[None, None, bi_f, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, bj_f, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            r_off_f = bi_f * cutlass.Int32(BC)
            c_off_f = bj_f * cutlass.Int32(BC)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, n = tCcC_l[ii]
                sL_bf16[r_off_f + m, c_off_f + n] = cutlass.BFloat16(tCrC_l[ii] * sBetaEff[r_off_f + m])

            if w4 < 2:
                # Warps 4 & 5 also compute (3, 1) and (3, 2) while warps 0..3 finish inv_16x16!
                bj_f2 = w4 + cutlass.Int32(1)
                tCrC_l.fill(0.0)
                for k_blk in cutlass.range_constexpr(D // 16):
                    cute.copy(
                        smem_tiled_copy_A,
                        smem_thr_copy_A.partition_S(sA_sub_tiles[None, None, 3, k_blk]),
                        tCrA_l_cv,
                    )
                    cute.copy(
                        smem_tiled_copy_B,
                        smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, bj_f2, k_blk]),
                        tCrB_l_cv,
                    )
                    cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
                c_off_f2 = bj_f2 * cutlass.Int32(BC)
                for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                    m, n = tCcC_l[ii]
                    sL_bf16[cutlass.Int32(48) + m, c_off_f2 + n] = cutlass.BFloat16(
                        tCrC_l[ii] * sBetaEff[cutlass.Int32(48) + m]
                    )
            elif w4 == 2:
                r0 = lane >> cutlass.Int32(1)
                c0 = (lane & cutlass.Int32(1)) << cutlass.Int32(3)
                for j in cutlass.range_constexpr(8):
                    sInv_pad[r0, cutlass.Int32(16) + c0 + cutlass.Int32(j)] = cutlass.BFloat16(0.0)
            else:
                r0 = lane >> cutlass.Int32(1)
                c0 = (lane & cutlass.Int32(1)) << cutlass.Int32(3)
                for j in cutlass.range_constexpr(8):
                    sInv_pad[cutlass.Int32(32) + r0, cutlass.Int32(48) + c0 + cutlass.Int32(j)] = cutlass.BFloat16(0.0)
        # Wait for background ws_kd/ws_kr TMA reads before buf_b is reused as sTmp_pad in Schur!
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()
    else:
        # ═══ SAFE PATH (extreme decay G_log2 < -100 or positive g: overflow-free 4x4 anchored) ═══
        for rl in cutlass.range_constexpr(32):
            r = row_base + cutlass.Int32(rl)
            gv = rG[rl]
            sG[r, col_e] = gv
            kv = cutlass.Float32(sK[r, col_e])
            sBufA[r, col_e] = cutlass.BFloat16(kv * cute.math.exp2(gv, fastmath=True))
            sBufB[r, col_e] = cutlass.BFloat16(kv * cute.math.exp2(gt_log2_c - gv, fastmath=True))
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if warp_idx == 0:
            cute.copy(tma_atom_ws_kd, tKDs[(None,)], tKDg[(None, 0, 0, ws_slot)])
            cute.copy(tma_atom_ws_kr, tKRs[(None,)], tKRg[(None, 0, 0, ws_slot)])
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()
        clamp_hi = cutlass.Float32(115.0)
        clamp_lo = cutlass.Float32(-115.0)
        for b_loc in cutlass.range_constexpr(2):
            b_off = row_base + cutlass.Int32(b_loc * BC)
            g_mid_b = cutlass.Float32(0.5) * (sG[b_off, col_e] + sG[b_off + cutlass.Int32(BC - 1), col_e])
            for rl in cutlass.range_constexpr(BC):
                r = b_off + cutlass.Int32(rl)
                kv = cutlass.Float32(sK[r, col_e])
                dm = sG[r, col_e] - g_mid_b
                dm_c = cutlass.select_(dm > clamp_hi, clamp_hi, cutlass.select_(dm < clamp_lo, clamp_lo, dm))
                sBufA[r, col_e] = cutlass.BFloat16(kv * cute.math.exp2(dm_c, fastmath=True))
                sBufB[r, col_e] = cutlass.BFloat16(kv * cute.math.exp2(-dm_c, fastmath=True))
        cute.arch.barrier()

        if warp_idx < 4:
            b_off_w = warp_idx * cutlass.Int32(BC)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sA_sub_tiles[None, None, warp_idx, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sB_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, n = tCcC_l[ii]
                sL_bf16[b_off_w + m, b_off_w + n] = cutlass.BFloat16(
                    cutlass.select_(m > n, tCrC_l[ii] * sBetaEff[b_off_w + m], cutlass.Float32(0.0))
                )
            cute.arch.sync_warp()
            _inv_16x16_fp32_to_bf16(sL_bf16, sInv_pad, b_off_w, lane)
        cute.arch.barrier()

        g_a1 = sG[16, col_e]
        g_a2 = sG[32, col_e]
        g_a3 = sG[48, col_e]
        d_21 = cute.math.exp2(g_a2 - g_a1, fastmath=True)
        d_32 = cute.math.exp2(g_a3 - g_a2, fastmath=True)
        d_31 = d_21 * d_32

        if half_e == cutlass.Int32(0):
            for rl in cutlass.range_constexpr(BC):
                r0 = cutlass.Int32(rl)
                r1 = cutlass.Int32(16 + rl)
                sBufA[r1, col_e] = cutlass.BFloat16(
                    cutlass.Float32(sK[r1, col_e]) * cute.math.exp2(sG[r1, col_e] - g_a1, fastmath=True)
                )
                b10 = cutlass.Float32(sK[r0, col_e]) * cute.math.exp2(g_a1 - sG[r0, col_e], fastmath=True)
                sBufB[r0, col_e] = cutlass.BFloat16(b10)
                sBufB[r1, col_e] = cutlass.BFloat16(b10 * d_21)
                sBufB[cutlass.Int32(48) + r0, col_e] = cutlass.BFloat16(b10 * d_31)
        else:
            for rl in cutlass.range_constexpr(BC):
                r1 = cutlass.Int32(16 + rl)
                r2 = cutlass.Int32(32 + rl)
                r3 = cutlass.Int32(48 + rl)
                sBufA[r2, col_e] = cutlass.BFloat16(
                    cutlass.Float32(sK[r2, col_e]) * cute.math.exp2(sG[r2, col_e] - g_a2, fastmath=True)
                )
                sBufA[r3, col_e] = cutlass.BFloat16(
                    cutlass.Float32(sK[r3, col_e]) * cute.math.exp2(sG[r3, col_e] - g_a3, fastmath=True)
                )
                b21 = cutlass.Float32(sK[r1, col_e]) * cute.math.exp2(g_a2 - sG[r1, col_e], fastmath=True)
                sBufB[r2, col_e] = cutlass.BFloat16(b21)
        cute.arch.barrier()

        if warp_idx < 4:
            bi_pa = cutlass.Int32(1) if warp_idx == 0 else (cutlass.Int32(2) if warp_idx < 3 else cutlass.Int32(3))
            bj_pa = cutlass.Int32(1) if warp_idx == 2 else cutlass.Int32(0)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sA_sub_tiles[None, None, bi_pa, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sB_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            r_off_pa = bi_pa * cutlass.Int32(BC)
            c_off_pa = bj_pa * cutlass.Int32(BC)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, n = tCcC_l[ii]
                sL_bf16[r_off_pa + m, c_off_pa + n] = cutlass.BFloat16(tCrC_l[ii] * sBetaEff[r_off_pa + m])
        cute.arch.barrier()

        if half_e == cutlass.Int32(0):
            for rl in cutlass.range_constexpr(BC):
                sBufB[rl, col_e] = cutlass.BFloat16(cutlass.Float32(sBufB[32 + rl, col_e]) * d_32)
        else:
            for rl in cutlass.range_constexpr(BC):
                r2 = cutlass.Int32(32 + rl)
                sBufB[16 + rl, col_e] = cutlass.BFloat16(
                    cutlass.Float32(sK[r2, col_e]) * cute.math.exp2(g_a3 - sG[r2, col_e], fastmath=True)
                )
        cute.arch.barrier()

        if warp_idx < 2:
            bj_pb = warp_idx + cutlass.Int32(1)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sA_sub_tiles[None, None, 3, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sB_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            c_off_pb = bj_pb * cutlass.Int32(BC)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, n = tCcC_l[ii]
                sL_bf16[cutlass.Int32(48) + m, c_off_pb + n] = cutlass.BFloat16(tCrC_l[ii] * sBetaEff[cutlass.Int32(48) + m])
        if warp_idx == 2:
            r0 = lane >> cutlass.Int32(1)
            c0 = (lane & cutlass.Int32(1)) << cutlass.Int32(3)
            for j in cutlass.range_constexpr(8):
                sInv_pad[r0, cutlass.Int32(16) + c0 + cutlass.Int32(j)] = cutlass.BFloat16(0.0)
        if warp_idx == 3:
            r0 = lane >> cutlass.Int32(1)
            c0 = (lane & cutlass.Int32(1)) << cutlass.Int32(3)
            for j in cutlass.range_constexpr(8):
                sInv_pad[cutlass.Int32(32) + r0, cutlass.Int32(48) + c0 + cutlass.Int32(j)] = cutlass.BFloat16(0.0)
        cute.arch.barrier()

    # Step 4: Tensor Core BF16 Schur complement merge (~64 cycles total!).
    sL_T_tiles = cute.flat_divide(sL_T, (BC, BC))
    sInv_tiles = cute.flat_divide(sInv_pad, (BC, BC))
    sInv_T_tiles = cute.flat_divide(sInv_T, (BC, BC))
    sTmp_tiles = cute.flat_divide(sTmp_pad, (BC, BC))

    if warp_idx < 2:
        b2 = warp_idx * cutlass.Int32(2)
        _mma_bf16_16x16(
            tiled_mma_l,
            smem_tiled_copy_A,
            smem_thr_copy_A,
            smem_tiled_copy_Bt,
            smem_thr_copy_Bt,
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCcC_l,
            sInv_tiles,
            b2 + cutlass.Int32(1),
            b2 + cutlass.Int32(1),
            sL_T_tiles,
            b2 + cutlass.Int32(1),
            b2,
            sTmp_pad,
            warp_idx * cutlass.Int32(16),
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
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCcC_l,
            sTmp_tiles,
            warp_idx,
            cutlass.Int32(0),
            sInv_T_tiles,
            b2,
            b2,
            sInv_pad,
            (b2 + cutlass.Int32(1)) * cutlass.Int32(BC),
            b2 * cutlass.Int32(BC),
            1,
            False,
        )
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
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCcC_l,
            sInv_tiles,
            cutlass.Int32(2) + bi2,
            cutlass.Int32(2),
            sL_T_tiles,
            cutlass.Int32(2),
            bj2,
            sTmp_pad,
            bi2 * cutlass.Int32(BC),
            bj2 * cutlass.Int32(BC),
            2,
            True,
        )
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
            tCrA_l,
            tCrA_l_cv,
            tCrB_l,
            tCrBt_l_cv,
            tCrC_l,
            tCcC_l,
            sTmp_tiles,
            bi2,
            cutlass.Int32(0),
            sInv_T_tiles,
            cutlass.Int32(0),
            bj2,
            sInv_pad,
            cutlass.Int32(32) + bi2 * cutlass.Int32(BC),
            bj2 * cutlass.Int32(BC),
            2,
            False,
        )
    cute.arch.barrier()

    # Step 5: Zero strict upper-right 32x32 quadrant of sInv_pad in-place (256 threads -> 4 stores/thr) and TMA store!
    c_i = cutlass.Int32(32) + (tidx & cutlass.Int32(31))
    r_grp = tidx >> cutlass.Int32(5)  # 0..7
    for r_step in cutlass.range_constexpr(4):
        sInv_pad[r_grp * cutlass.Int32(4) + cutlass.Int32(r_step), c_i] = cutlass.BFloat16(0.0)
    cute.arch.fence_view_async_shared()
    cute.arch.barrier()

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.copy(tma_atom_ws_inv, tINVs[(None,)], tINVg[(None, 0, 0, ws_slot)])
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)


@cute.jit
def run_summary_fwd_k1_bt64(
    k: cute.Tensor,
    g_in: cute.Tensor,
    beta_in: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv: cute.Tensor,
    ws_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    T_span: cutlass.Int32,
    gate_scale_log2: cutlass.Float32,
    beta_scale: cutlass.Float32,
    stream: cuda_drv.CUstream,
):
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_64x64 = _make_sw128_k_layout(BT, BT)
    g_smem_layout = cute.make_layout((BT, D), stride=(D, 1))

    k_view = cute.make_tensor(k.iterator, cute.make_layout((T_span, D, H), stride=(H * D, 1, D)))
    tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), k_view, sw128_64x128, (BT, D))
    g_view = cute.make_tensor(g_in.iterator, cute.make_layout((T_span, D, H), stride=(H * D, 1, D)))
    tma_atom_g, tma_tensor_g = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), g_view, g_smem_layout, (BT, D))

    def make_ws_64x128_store(t):
        view = cute.make_tensor(t.iterator, cute.make_layout((BT, D, total_tiles * H), stride=(D, 1, BT * D)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), view, sw128_64x128, (BT, D))

    tma_atom_ws_kd, tma_tensor_ws_kd = make_ws_64x128_store(ws_kd)
    tma_atom_ws_kr, tma_tensor_ws_kr = make_ws_64x128_store(ws_kr)

    inv_view = cute.make_tensor(ws_inv.iterator, cute.make_layout((BT, BT, total_tiles * H), stride=(BT, 1, BT * BT)))
    tma_atom_ws_inv, tma_tensor_ws_inv = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), inv_view, sw128_64x64, (BT, BT)
    )

    smem_bytes = 100 * 1024  # 97 KB actual -> 2 CTAs/SM x 256 threads = 16 warps/SM!
    summary_fwd_k1_bt64_kernel(
        tma_atom_k,
        tma_tensor_k,
        tma_atom_g,
        tma_tensor_g,
        tma_atom_ws_kd,
        tma_tensor_ws_kd,
        tma_atom_ws_kr,
        tma_tensor_ws_kr,
        tma_atom_ws_inv,
        tma_tensor_ws_inv,
        beta_in,
        ws_gt,
        ws_beta,
        H,
        total_tiles,
        T_span,
        gate_scale_log2,
        beta_scale,
    ).launch(
        grid=(total_tiles, H, 1),
        block=[_K1_THREADS, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


@cute.kernel
def summary_fwd_scan_h_bt64_kernel(
    tma_atom_v: cute.CopyAtom,
    tma_tensor_v: cute.Tensor,
    tma_atom_kd: cute.CopyAtom,
    tma_tensor_kd: cute.Tensor,
    tma_atom_kr: cute.CopyAtom,
    tma_tensor_kr: cute.Tensor,
    tma_atom_inv: cute.CopyAtom,
    tma_tensor_inv: cute.Tensor,
    tma_atom_gt: cute.CopyAtom,
    tma_tensor_gt: cute.Tensor,
    tma_atom_beta: cute.CopyAtom,
    tma_tensor_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    T_span: cutlass.Int32,
    num_segs: cutlass.Int32,
    has_init: cutlass.Int32,
    init_h: cute.Tensor,
    h_out_g: cute.Tensor,
):
    """Dedicated zero-spill forward WGMMA scan for H: grid=(S, H, 1)."""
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
    class FwdScanHStorage:
        buf_state_top: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_state_bot: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_u: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_v: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_kd: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_kr: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_inv: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT * STAGES], 128]
        buf_gt: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, D * STAGES], 128]
        buf_beta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT * STAGES], 128]
        bar_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]
        bar_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]

    storage = smem.allocate(FwdScanHStorage)

    sStateTop = storage.buf_state_top.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sStateBot = storage.buf_state_bot.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sU_buf = storage.buf_u.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sV = storage.buf_v.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sKd = storage.buf_kd.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sKr = storage.buf_kr.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sINV = storage.buf_inv.get_tensor(sw128_64x64_s.outer, swizzle=sw128_64x64_s.inner)
    sGt = storage.buf_gt.get_tensor(cute.make_layout((D, 1, STAGES), stride=(1, D, D)))
    sBeta = storage.buf_beta.get_tensor(cute.make_layout((BT, 1, STAGES), stride=(1, BT, BT)))
    sMbar_ptr = storage.bar_full.data_ptr()
    sMbarE_ptr = storage.bar_empty.data_ptr()

    sStateTop_B = storage.buf_state_top.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sStateBot_B = storage.buf_state_bot.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sU_B = storage.buf_u.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sKr_T = storage.buf_kr.get_tensor(sw128_mn_128x64_s.outer, swizzle=sw128_mn_128x64_s.inner)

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

    TMA_BYTES_H: cutlass.Constexpr[int] = 3 * BT * D * 2 + BT * BT * 2 + D * 4 + BT * 4

    if is_dma_wg:
        cute.arch.setmaxregister_decrease(32)
        if warp_idx == 0:
            gSrc_v = cute.local_tile(tma_tensor_v, (BT, D), (None, None, None))
            tVs, tVg = cpasync.tma_partition(
                tma_atom_v, 0, cute.make_layout(1), cute.group_modes(sV, 0, 2), cute.group_modes(gSrc_v, 0, 2)
            )
            gSrc_kd = cute.local_tile(tma_tensor_kd, (BT, D), (None, None, None))
            tKDs, tKDg = cpasync.tma_partition(
                tma_atom_kd, 0, cute.make_layout(1), cute.group_modes(sKd, 0, 2), cute.group_modes(gSrc_kd, 0, 2)
            )
            gSrc_kr = cute.local_tile(tma_tensor_kr, (BT, D), (None, None, None))
            tKRs, tKRg = cpasync.tma_partition(
                tma_atom_kr, 0, cute.make_layout(1), cute.group_modes(sKr, 0, 2), cute.group_modes(gSrc_kr, 0, 2)
            )
            gSrc_inv = cute.local_tile(tma_tensor_inv, (BT, BT), (None, None, None))
            tIs, tIg = cpasync.tma_partition(
                tma_atom_inv, 0, cute.make_layout(1), cute.group_modes(sINV, 0, 2), cute.group_modes(gSrc_inv, 0, 2)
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
                tg_l = tile_base + t
                wt_l = head_idx * total_tiles + tg_l
                bar_l = sMbar_ptr + s_dyn_l
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_l, cutlass.Int32(TMA_BYTES_H))
                cute.copy(tma_atom_v, tVg[(None, tg_l, 0, head_idx)], tVs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_kd, tKDg[(None, 0, 0, wt_l)], tKDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_kr, tKRg[(None, 0, 0, wt_l)], tKRs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_inv, tIg[(None, 0, 0, wt_l)], tIs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_gt, tGTg[(None, 0, 0, wt_l)], tGTs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_beta, tBg[(None, 0, 0, wt_l)], tBs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                s_dyn_l = s_dyn_l + cutlass.Int32(1)
                if s_dyn_l == cutlass.Int32(STAGES):
                    s_dyn_l = cutlass.Int32(0)
                    phase_emp = phase_emp ^ cutlass.Int32(1)
    else:
        cute.arch.setmaxregister_increase(240)
        mma_tidx = tidx - cutlass.Int32(128)

        mma_u64 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.K,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, BT),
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

        sKd_halves = cute.flat_divide(sKd, (BT, BT, 1))
        sKr_T_halves = cute.flat_divide(sKr_T, (BT, BT, 1))
        sStateTop_B_halves = cute.flat_divide(sStateTop_B, (BT, BT))
        sStateBot_B_halves = cute.flat_divide(sStateBot_B, (BT, BT))
        sU_B_halves = cute.flat_divide(sU_B, (BT, BT))

        thr_u64_0 = mma_u64.get_slice(0)
        thr_mn128_0 = mma_mn128.get_slice(0)
        num_k64_blocks: cutlass.Constexpr[int] = 4

        acc_shape = mma_mn128.partition_shape_C((BT, D))
        u_shape = mma_u64.partition_shape_C((BT, BT))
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

        copy_atom_ldm = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            cutlass.BFloat16,
        )
        tiled_copy_ldm16 = cute.make_tiled_copy_C(copy_atom_ldm, mma_64x16)
        thr_ldm16 = tiled_copy_ldm16.get_slice(mma_tidx)

        tStm16_sU = thr_stm16.partition_D(sU_buf)
        r16_shape = cute.slice_(tStm16_sU.shape, (None, None, 0))
        r16_buf = cute.make_rmem_tensor(r16_shape, cutlass.BFloat16)
        NUM_N16: cutlass.Constexpr[int] = D // 16
        HALF_N16: cutlass.Constexpr[int] = BT // 16

        tStm16_top0 = thr_stm16.partition_D(sStateTop)
        tStm16_bot0 = thr_stm16.partition_D(sStateBot)
        seed_flag = cutlass.select_(
            has_init != cutlass.Int32(0),
            cutlass.select_(seg_idx == cutlass.Int32(0), cutlass.Int32(1), cutlass.Int32(0)),
            cutlass.Int32(0),
        )
        if seed_flag != cutlass.Int32(0):
            init_base = head_idx * cutlass.Int32(D * D)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    ii: cutlass.Constexpr[int] = base_j + lj
                    r0, c0 = tCc64[ii]
                    v0 = init_h[init_base + cutlass.Int32(c0 * D + r0)]
                    tCrAcc0[ii] = v0
                    r16_buf[lj] = cutlass.BFloat16(v0)
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_top0[(None, None, n16)])
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    ii: cutlass.Constexpr[int] = base_j + lj
                    r1, c1 = tCc64[ii]
                    v1 = init_h[init_base + cutlass.Int32(c1 * D + r1 + BT)]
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

            if t == (t_tiles - cutlass.Int32(1)):
                if rem_last < cutlass.Int32(BT):
                    sV_tail = sV[(None, None, s_dyn)]
                    for r in cutlass.range(BT, unroll=1):
                        if rem_last <= r:
                            sV_tail[r, mma_tidx] = cutlass.BFloat16(0.0)
                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            for v_half in cutlass.range_constexpr(2):
                tCrKd_top = mma_u64.make_fragment_A(thr_u64_0.partition_A(sKd_halves[(None, None, 0, 0, 0, s_dyn)]))
                tCrStTop_vh = mma_u64.make_fragment_B(thr_u64_0.partition_B(sStateTop_B_halves[(None, None, v_half, 0)]))
                mma_u64.set(warpgroup.Field.ACCUMULATE, False)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(num_k64_blocks):
                    cute.gemm(mma_u64, tCrU, tCrKd_top[(None, None, kb)], tCrStTop_vh[(None, None, kb)], tCrU)
                    mma_u64.set(warpgroup.Field.ACCUMULATE, True)
                tCrKd_bot = mma_u64.make_fragment_A(thr_u64_0.partition_A(sKd_halves[(None, None, 0, 0, 1, s_dyn)]))
                tCrStBot_vh = mma_u64.make_fragment_B(thr_u64_0.partition_B(sStateBot_B_halves[(None, None, v_half, 0)]))
                for kb in cutlass.range_constexpr(num_k64_blocks):
                    cute.gemm(mma_u64, tCrU, tCrKd_bot[(None, None, kb)], tCrStBot_vh[(None, None, kb)], tCrU)
                warpgroup.commit_group()
                warpgroup.wait_group(0)

                b0 = sBeta[row0, 0, s_dyn]
                b1 = sBeta[row1, 0, s_dyn]
                n16_off: cutlass.Constexpr[int] = v_half * HALF_N16
                tLdm16_sV = thr_ldm16.partition_S(sV[(None, None, s_dyn)])
                for n16 in cutlass.range_constexpr(HALF_N16):
                    cute.copy(tiled_copy_ldm16, tLdm16_sV[(None, None, n16_off + n16)], r16_buf)
                    base_j: cutlass.Constexpr[int] = n16 * 8
                    for lj in cutlass.range_constexpr(8):
                        bv = b0 if ((lj % 4) // 2 == 0) else b1
                        r16_buf[lj] = cutlass.BFloat16((cutlass.Float32(r16_buf[lj]) - tCrU[base_j + lj]) * bv)
                    cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16_off + n16)])

                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

                tCrINV_A = mma_u64.make_fragment_A(thr_u64_0.partition_A(sINV[(None, None, s_dyn)]))
                tCrU_B_vh = mma_u64.make_fragment_B(thr_u64_0.partition_B(sU_B_halves[(None, None, v_half, 0)]))
                mma_u64.set(warpgroup.Field.ACCUMULATE, False)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(num_k64_blocks):
                    cute.gemm(mma_u64, tCrU, tCrINV_A[(None, None, kb)], tCrU_B_vh[(None, None, kb)], tCrU)
                    mma_u64.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                warpgroup.wait_group(0)

                for n16 in cutlass.range_constexpr(HALF_N16):
                    base_j: cutlass.Constexpr[int] = n16 * 8
                    for lj in cutlass.range_constexpr(8):
                        r16_buf[lj] = cutlass.BFloat16(tCrU[base_j + lj])
                    cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16_off + n16)])

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            gt0 = sGt[row0, 0, s_dyn]
            gt1 = sGt[row1, 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc0[base_i] = tCrAcc0[base_i] * gt0
                tCrAcc0[base_i + 1] = tCrAcc0[base_i + 1] * gt0
                tCrAcc0[base_i + 2] = tCrAcc0[base_i + 2] * gt1
                tCrAcc0[base_i + 3] = tCrAcc0[base_i + 3] * gt1

            tCrU_B_mn0 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKrT_top = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKr_T_halves[(None, None, 0, 0, 0, s_dyn)]))
            mma_mn128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc0, tCrKrT_top[(None, None, kb)], tCrU_B_mn0[(None, None, kb)], tCrAcc0)
            warpgroup.commit_group()

            gt2 = sGt[row0 + cutlass.Int32(BT), 0, s_dyn]
            gt3 = sGt[row1 + cutlass.Int32(BT), 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc1) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc1[base_i] = tCrAcc1[base_i] * gt2
                tCrAcc1[base_i + 1] = tCrAcc1[base_i + 1] * gt2
                tCrAcc1[base_i + 2] = tCrAcc1[base_i + 2] * gt3
                tCrAcc1[base_i + 3] = tCrAcc1[base_i + 3] * gt3

            tCrU_B_mn1 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKrT_bot = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKr_T_halves[(None, None, 0, 1, 0, s_dyn)]))
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc1, tCrKrT_bot[(None, None, kb)], tCrU_B_mn1[(None, None, kb)], tCrAcc1)
            warpgroup.commit_group()

            warpgroup.wait_group(1)
            tStm16_top = thr_stm16.partition_D(sStateTop)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc0[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_top[(None, None, n16)])

            warpgroup.wait_group(0)
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)
            if warp_idx == 4:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(sMbarE_ptr + s_dyn)

            tStm16_bot = thr_stm16.partition_D(sStateBot)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc1[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_bot[(None, None, n16)])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            s_dyn = s_dyn + cutlass.Int32(1)
            if s_dyn == cutlass.Int32(STAGES):
                s_dyn = cutlass.Int32(0)
                phase_full = phase_full ^ cutlass.Int32(1)

        state_base = seg_idx * cutlass.Int32(H * D * D) + head_idx * cutlass.Int32(D * D)
        for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
            for j in cutlass.range_constexpr(4):
                ii: cutlass.Constexpr[int] = g_blk * 4 + j
                r, c = tCc64[ii]
                h_out_g[state_base + cutlass.Int32(c * D + r)] = tCrAcc0[ii]
                h_out_g[state_base + cutlass.Int32(c * D + r + BT)] = tCrAcc1[ii]


@cute.kernel
def summary_fwd_scan_m_bt64_kernel(
    tma_atom_kd: cute.CopyAtom,
    tma_tensor_kd: cute.Tensor,
    tma_atom_kr: cute.CopyAtom,
    tma_tensor_kr: cute.Tensor,
    tma_atom_inv: cute.CopyAtom,
    tma_tensor_inv: cute.Tensor,
    tma_atom_gt: cute.CopyAtom,
    tma_tensor_gt: cute.Tensor,
    tma_atom_beta: cute.CopyAtom,
    tma_tensor_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    tile_start: cutlass.Int32,
    tile_count: cutlass.Int32,
    num_segs: cutlass.Int32,
    m_out_g: cute.Tensor,
):
    """Dedicated zero-spill triple-buffered (STAGES=3) forward WGMMA scan for M: grid=(S, H, 1)."""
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
    class FwdScanMStorage:
        buf_state_top: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_state_bot: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_u: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_kd: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_kr: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D * STAGES], 128]
        buf_inv: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * BT * STAGES], 128]
        buf_gt: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, D * STAGES], 128]
        buf_beta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT * STAGES], 128]
        bar_full: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]
        bar_empty: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES], 16]

    storage = smem.allocate(FwdScanMStorage)

    sStateTop = storage.buf_state_top.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sStateBot = storage.buf_state_bot.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sU_buf = storage.buf_u.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sKd = storage.buf_kd.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sKr = storage.buf_kr.get_tensor(sw128_64x128_s.outer, swizzle=sw128_64x128_s.inner)
    sINV = storage.buf_inv.get_tensor(sw128_64x64_s.outer, swizzle=sw128_64x64_s.inner)
    sGt = storage.buf_gt.get_tensor(cute.make_layout((D, 1, STAGES), stride=(1, D, D)))
    sBeta = storage.buf_beta.get_tensor(cute.make_layout((BT, 1, STAGES), stride=(1, BT, BT)))
    sMbar_ptr = storage.bar_full.data_ptr()
    sMbarE_ptr = storage.bar_empty.data_ptr()

    sStateTop_B = storage.buf_state_top.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sStateBot_B = storage.buf_state_bot.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sU_B = storage.buf_u.get_tensor(sw128_mn_128x64.outer, swizzle=sw128_mn_128x64.inner)
    sKr_T = storage.buf_kr.get_tensor(sw128_mn_128x64_s.outer, swizzle=sw128_mn_128x64_s.inner)

    if warp_idx == 0:
        with cute.arch.elect_one():
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(sMbar_ptr + cutlass.Int32(s), cutlass.Int32(1))
                cute.arch.mbarrier_init(sMbarE_ptr + cutlass.Int32(s), cutlass.Int32(1))
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    q_tiles = tile_count // num_segs
    r_tiles = tile_count - q_tiles * num_segs
    seg_lt_r = seg_idx < r_tiles
    tile_base = tile_start + seg_idx * q_tiles + (seg_idx if seg_lt_r else r_tiles)
    t_tiles = q_tiles + (cutlass.Int32(1) if seg_lt_r else cutlass.Int32(0))

    TMA_BYTES_M: cutlass.Constexpr[int] = 2 * BT * D * 2 + BT * BT * 2 + D * 4 + BT * 4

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
            gSrc_inv = cute.local_tile(tma_tensor_inv, (BT, BT), (None, None, None))
            tIs, tIg = cpasync.tma_partition(
                tma_atom_inv, 0, cute.make_layout(1), cute.group_modes(sINV, 0, 2), cute.group_modes(gSrc_inv, 0, 2)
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
                tg_l = tile_base + t
                wt_l = head_idx * total_tiles + tg_l
                bar_l = sMbar_ptr + s_dyn_l
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_l, cutlass.Int32(TMA_BYTES_M))
                cute.copy(tma_atom_kd, tKDg[(None, 0, 0, wt_l)], tKDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_kr, tKRg[(None, 0, 0, wt_l)], tKRs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_inv, tIg[(None, 0, 0, wt_l)], tIs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_gt, tGTg[(None, 0, 0, wt_l)], tGTs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                cute.copy(tma_atom_beta, tBg[(None, 0, 0, wt_l)], tBs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
                s_dyn_l = s_dyn_l + cutlass.Int32(1)
                if s_dyn_l == cutlass.Int32(STAGES):
                    s_dyn_l = cutlass.Int32(0)
                    phase_emp = phase_emp ^ cutlass.Int32(1)
    else:
        cute.arch.setmaxregister_increase(240)
        mma_tidx = tidx - cutlass.Int32(128)

        mma_u64 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OperandMajorMode.K,
            _OperandMajorMode.MN,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(BT, BT),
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

        sKd_halves = cute.flat_divide(sKd, (BT, BT, 1))
        sKr_T_halves = cute.flat_divide(sKr_T, (BT, BT, 1))
        sStateTop_B_halves = cute.flat_divide(sStateTop_B, (BT, BT))
        sStateBot_B_halves = cute.flat_divide(sStateBot_B, (BT, BT))
        sU_B_halves = cute.flat_divide(sU_B, (BT, BT))

        thr_u64_0 = mma_u64.get_slice(0)
        thr_mn128_0 = mma_mn128.get_slice(0)
        num_k64_blocks: cutlass.Constexpr[int] = 4

        acc_shape = mma_mn128.partition_shape_C((BT, D))
        u_shape = mma_u64.partition_shape_C((BT, BT))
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
        HALF_N16: cutlass.Constexpr[int] = BT // 16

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

            for v_half in cutlass.range_constexpr(2):
                tCrKd_top = mma_u64.make_fragment_A(thr_u64_0.partition_A(sKd_halves[(None, None, 0, 0, 0, s_dyn)]))
                tCrStTop_vh = mma_u64.make_fragment_B(thr_u64_0.partition_B(sStateTop_B_halves[(None, None, v_half, 0)]))
                mma_u64.set(warpgroup.Field.ACCUMULATE, False)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(num_k64_blocks):
                    cute.gemm(mma_u64, tCrU, tCrKd_top[(None, None, kb)], tCrStTop_vh[(None, None, kb)], tCrU)
                    mma_u64.set(warpgroup.Field.ACCUMULATE, True)
                tCrKd_bot = mma_u64.make_fragment_A(thr_u64_0.partition_A(sKd_halves[(None, None, 0, 0, 1, s_dyn)]))
                tCrStBot_vh = mma_u64.make_fragment_B(thr_u64_0.partition_B(sStateBot_B_halves[(None, None, v_half, 0)]))
                for kb in cutlass.range_constexpr(num_k64_blocks):
                    cute.gemm(mma_u64, tCrU, tCrKd_bot[(None, None, kb)], tCrStBot_vh[(None, None, kb)], tCrU)
                warpgroup.commit_group()
                warpgroup.wait_group(0)

                b0 = sBeta[row0, 0, s_dyn]
                b1 = sBeta[row1, 0, s_dyn]
                n16_off: cutlass.Constexpr[int] = v_half * HALF_N16
                for n16 in cutlass.range_constexpr(HALF_N16):
                    base_j: cutlass.Constexpr[int] = n16 * 8
                    for lj in cutlass.range_constexpr(8):
                        bv = b0 if ((lj % 4) // 2 == 0) else b1
                        r16_buf[lj] = cutlass.BFloat16(-tCrU[base_j + lj] * bv)
                    cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16_off + n16)])

                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

                tCrINV_A = mma_u64.make_fragment_A(thr_u64_0.partition_A(sINV[(None, None, s_dyn)]))
                tCrU_B_vh = mma_u64.make_fragment_B(thr_u64_0.partition_B(sU_B_halves[(None, None, v_half, 0)]))
                mma_u64.set(warpgroup.Field.ACCUMULATE, False)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(num_k64_blocks):
                    cute.gemm(mma_u64, tCrU, tCrINV_A[(None, None, kb)], tCrU_B_vh[(None, None, kb)], tCrU)
                    mma_u64.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                warpgroup.wait_group(0)

                for n16 in cutlass.range_constexpr(HALF_N16):
                    base_j: cutlass.Constexpr[int] = n16 * 8
                    for lj in cutlass.range_constexpr(8):
                        r16_buf[lj] = cutlass.BFloat16(tCrU[base_j + lj])
                    cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16_off + n16)])

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            gt0 = sGt[row0, 0, s_dyn]
            gt1 = sGt[row1, 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc0[base_i] = tCrAcc0[base_i] * gt0
                tCrAcc0[base_i + 1] = tCrAcc0[base_i + 1] * gt0
                tCrAcc0[base_i + 2] = tCrAcc0[base_i + 2] * gt1
                tCrAcc0[base_i + 3] = tCrAcc0[base_i + 3] * gt1

            tCrU_B_mn0 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKrT_top = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKr_T_halves[(None, None, 0, 0, 0, s_dyn)]))
            mma_mn128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc0, tCrKrT_top[(None, None, kb)], tCrU_B_mn0[(None, None, kb)], tCrAcc0)
            warpgroup.commit_group()

            gt2 = sGt[row0 + cutlass.Int32(BT), 0, s_dyn]
            gt3 = sGt[row1 + cutlass.Int32(BT), 0, s_dyn]
            for g_blk in cutlass.range_constexpr(cute.size(tCrAcc1) // 4):
                base_i: cutlass.Constexpr[int] = g_blk * 4
                tCrAcc1[base_i] = tCrAcc1[base_i] * gt2
                tCrAcc1[base_i + 1] = tCrAcc1[base_i + 1] * gt2
                tCrAcc1[base_i + 2] = tCrAcc1[base_i + 2] * gt3
                tCrAcc1[base_i + 3] = tCrAcc1[base_i + 3] * gt3

            tCrU_B_mn1 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKrT_bot = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKr_T_halves[(None, None, 0, 1, 0, s_dyn)]))
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc1, tCrKrT_bot[(None, None, kb)], tCrU_B_mn1[(None, None, kb)], tCrAcc1)
            warpgroup.commit_group()

            warpgroup.wait_group(1)
            tStm16_top = thr_stm16.partition_D(sStateTop)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc0[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_top[(None, None, n16)])

            warpgroup.wait_group(0)
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)
            if warp_idx == 4:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(sMbarE_ptr + s_dyn)

            tStm16_bot = thr_stm16.partition_D(sStateBot)
            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrAcc1[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_bot[(None, None, n16)])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            s_dyn = s_dyn + cutlass.Int32(1)
            if s_dyn == cutlass.Int32(STAGES):
                s_dyn = cutlass.Int32(0)
                phase_full = phase_full ^ cutlass.Int32(1)

        state_base = seg_idx * cutlass.Int32(H * D * D) + head_idx * cutlass.Int32(D * D)
        for g_blk in cutlass.range_constexpr(cute.size(tCrAcc0) // 4):
            for j in cutlass.range_constexpr(4):
                ii: cutlass.Constexpr[int] = g_blk * 4 + j
                r, c = tCc64[ii]
                m_out_g[state_base + cutlass.Int32(c * D + r)] = tCrAcc0[ii]
                m_out_g[state_base + cutlass.Int32(c * D + r + BT)] = tCrAcc1[ii]


@cute.jit
def run_summary_fwd_scan_h_bt64(
    v: cute.Tensor,
    ws_beta: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv: cute.Tensor,
    init_h: cute.Tensor,
    h_out_g: cute.Tensor,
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

    v_view = cute.make_tensor(v.iterator, cute.make_layout((T_span, D, H), stride=(H * D, 1, D)))
    tma_atom_v, tma_tensor_v = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), v_view, sw128_64x128, (BT, D))

    def make_ws_64x128_load(t):
        view = cute.make_tensor(t.iterator, cute.make_layout((BT, D, total_tiles * H), stride=(D, 1, BT * D)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), view, sw128_64x128, (BT, D))

    tma_atom_kd, tma_tensor_kd = make_ws_64x128_load(ws_kd)
    tma_atom_kr, tma_tensor_kr = make_ws_64x128_load(ws_kr)

    inv_view = cute.make_tensor(ws_inv.iterator, cute.make_layout((BT, BT, total_tiles * H), stride=(BT, 1, BT * BT)))
    tma_atom_inv, tma_tensor_inv = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), inv_view, sw128_64x64, (BT, BT)
    )

    gt_view = cute.make_tensor(ws_gt.iterator, cute.make_layout((D, 1, total_tiles * H), stride=(1, D, D)))
    tma_atom_gt, tma_tensor_gt = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gt_view, gt_smem, (D, 1))

    beta_view = cute.make_tensor(ws_beta.iterator, cute.make_layout((BT, 1, total_tiles * H), stride=(1, BT, BT)))
    tma_atom_beta, tma_tensor_beta = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), beta_view, beta_smem, (BT, 1)
    )

    smem_bytes = 172 * 1024
    summary_fwd_scan_h_bt64_kernel(
        tma_atom_v,
        tma_tensor_v,
        tma_atom_kd,
        tma_tensor_kd,
        tma_atom_kr,
        tma_tensor_kr,
        tma_atom_inv,
        tma_tensor_inv,
        tma_atom_gt,
        tma_tensor_gt,
        tma_atom_beta,
        tma_tensor_beta,
        H,
        total_tiles,
        T_span,
        num_segs,
        has_init,
        init_h,
        h_out_g,
    ).launch(
        grid=(num_segs, H, 1),
        block=[_SCAN_THREADS, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


@cute.jit
def run_summary_fwd_scan_m_bt64(
    ws_beta: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv: cute.Tensor,
    m_out_g: cute.Tensor,
    H: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    tile_start: cutlass.Int32,
    tile_count: cutlass.Int32,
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

    inv_view = cute.make_tensor(ws_inv.iterator, cute.make_layout((BT, BT, total_tiles * H), stride=(BT, 1, BT * BT)))
    tma_atom_inv, tma_tensor_inv = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), inv_view, sw128_64x64, (BT, BT)
    )

    gt_view = cute.make_tensor(ws_gt.iterator, cute.make_layout((D, 1, total_tiles * H), stride=(1, D, D)))
    tma_atom_gt, tma_tensor_gt = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gt_view, gt_smem, (D, 1))

    beta_view = cute.make_tensor(ws_beta.iterator, cute.make_layout((BT, 1, total_tiles * H), stride=(1, BT, BT)))
    tma_atom_beta, tma_tensor_beta = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), beta_view, beta_smem, (BT, 1)
    )

    smem_bytes = 176 * 1024
    summary_fwd_scan_m_bt64_kernel(
        tma_atom_kd,
        tma_tensor_kd,
        tma_atom_kr,
        tma_tensor_kr,
        tma_atom_inv,
        tma_tensor_inv,
        tma_atom_gt,
        tma_tensor_gt,
        tma_atom_beta,
        tma_tensor_beta,
        H,
        total_tiles,
        tile_start,
        tile_count,
        num_segs,
        m_out_g,
    ).launch(
        grid=(num_segs, H, 1),
        block=[_SCAN_THREADS, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


def _compile_k1_bt64(H: int):
    sym_t = cute.sym_int()
    sym_g = cute.sym_int()
    sym_b = cute.sym_int()
    sym_qk = cute.sym_int()
    sym_gt = cute.sym_int()
    sym_cc = cute.sym_int()
    sym_wb = cute.sym_int()
    return cute.compile(
        run_summary_fwd_k1_bt64,
        make_fake_compact_tensor(cutlass.BFloat16, (sym_t, H, D), stride_order=(2, 1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_g,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_b,), assumed_align=4),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_gt,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_wb,), assumed_align=16),
        H,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        make_fake_stream(),
        options="--enable-tvm-ffi --opt-level=3",
    )


def _compile_scan_bt64(H: int):
    sym_t = cute.sym_int()
    sym_wb = cute.sym_int()
    sym_qk = cute.sym_int()
    sym_gt = cute.sym_int()
    sym_cc = cute.sym_int()
    sym_st = cute.sym_int()
    sym_init = cute.sym_int()
    scan_h = cute.compile(
        run_summary_fwd_scan_h_bt64,
        make_fake_compact_tensor(cutlass.BFloat16, (sym_t, H, D), stride_order=(2, 1, 0), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_wb,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_gt,), assumed_align=16),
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
    scan_m = cute.compile(
        run_summary_fwd_scan_m_bt64,
        make_fake_compact_tensor(cutlass.Float32, (sym_wb,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_gt,), assumed_align=16),
        make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (sym_st,), assumed_align=16),
        H,
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        make_fake_stream(),
        options="--enable-tvm-ffi --opt-level=3",
    )
    return scan_h, scan_m


def _get_compiled_k1(device_index: int, H: int):
    key = (device_index, H)
    cached = _K1_CACHE.get(key)
    if cached is None:
        if len(_K1_CACHE) >= _KERNEL_CACHE_MAXSIZE:
            _K1_CACHE.pop(next(iter(_K1_CACHE)))
        cached = _compile_k1_bt64(H)
        _K1_CACHE[key] = cached
    return cached


def _get_compiled_scan(device_index: int, H: int):
    key = (device_index, H)
    cached = _SCAN_CACHE.get(key)
    if cached is None:
        if len(_SCAN_CACHE) >= _KERNEL_CACHE_MAXSIZE:
            _SCAN_CACHE.pop(next(iter(_SCAN_CACHE)))
        cached = _compile_scan_bt64(H)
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
    nbytes_list = (n_qk * 2, n_qk * 2, n_gt * 4, n_cc * 2, n_beta * 4, n_seg_state * 4, n_seg_state * 4)
    offsets = []
    total = 0
    for nb in nbytes_list:
        offsets.append(total)
        total += -(-nb // _WS_ARENA_ALIGN) * _WS_ARENA_ALIGN

    if is_capturing:
        # Allocate from the CUDA Graph's private pool so multi-graph capture at
        # differing T_span never aliases or frees a previously captured arena.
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

    h_seg = carve(5, n_seg_state, torch.float32).view(num_segs, H, D, D) if num_segs > 1 else None
    m_seg = carve(6, n_seg_state, torch.float32).view(num_segs, H, D, D) if num_segs > 1 else None
    views = (
        carve(0, n_qk, torch.bfloat16),
        carve(1, n_qk, torch.bfloat16),
        carve(2, n_gt, torch.float32),
        carve(3, n_cc, torch.bfloat16),
        carve(4, n_beta, torch.float32),
        h_seg,
        m_seg,
    )
    if not is_capturing and entry is not None:
        if len(entry[1]) >= _WS_VIEWS_MAXSIZE:
            entry[1].pop(next(iter(entry[1])))
        entry[1][sizes_key] = views
    return views


def _choose_num_segments_fwd(total_tiles: int, H: int, device: torch.device) -> int:
    """Choose wave-aligned segment count S for dedicated grid=(S, H) forward scans."""
    if total_tiles < 16:
        return 1
    sm_count = get_device_sm_count(device)
    target = max(1, sm_count // H)
    max_by_len = max(1, total_tiles // 8)
    return max(1, min(target, max_by_len, 16))


def kda_summary_fwd_sm90(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    allow_neg_eigval: bool = False,
    gate_domain: str = "log",
    num_segments: int | None = None,
    compute_transition: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute canonical FP32 forward boundary summary ``(H, M)`` on Hopper SM90.

    Parameters
    ----------
    k, v:
        CUDA BF16 tensors of shape ``[T_span, H, 128]``. ``k`` must already be
        L2-normalized.
    g:
        CUDA FP32 tensor of shape ``[T_span, H, 128]`` in ``gate_domain``.
    beta:
        CUDA FP32 (or BF16) tensor of shape ``[T_span, H]``, post-sigmoid.
    allow_neg_eigval:
        If True, multiplies post-sigmoid ``beta`` by 2.0.
    gate_domain:
        ``"log"`` (natural log) or ``"log2"``.
    num_segments:
        Optional override for intra-span segment parallelism (testing/tuning).

    Returns
    -------
    (h_out, m_out):
        Contiguous CUDA FP32 tensors with shapes ``[H, 128, 128]`` and
        ``[H, 128, 128]`` satisfying ``S_T = S_0 @ m_out + h_out``.
    """
    if k.ndim != 3 or v.ndim != 3 or g.ndim != 3 or beta.ndim != 2:
        raise ValueError("kda_summary_fwd_sm90 expects k/v/g in [T, H, D] and beta in [T, H] layout")
    T_span, H, K_dim = k.shape
    if v.shape != (T_span, H, D) or K_dim != D or g.shape != (T_span, H, D) or beta.shape != (T_span, H):
        raise ValueError(
            f"kda_summary_fwd_sm90 requires matching shapes with K=V={D}; "
            f"got k={tuple(k.shape)}, v={tuple(v.shape)}, g={tuple(g.shape)}, beta={tuple(beta.shape)}"
        )
    if T_span <= 0 or H <= 0:
        raise ValueError(f"T_span and H must be positive; got T_span={T_span}, H={H}")
    if not (k.is_cuda and v.is_cuda and g.is_cuda and beta.is_cuda):
        raise TypeError("kda_summary_fwd_sm90 requires CUDA tensors")
    if not (k.device == v.device == g.device == beta.device):
        raise ValueError("kda_summary_fwd_sm90 requires all input tensors on the same CUDA device")
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise TypeError(f"k and v must be bfloat16; got k={k.dtype}, v={v.dtype}")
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

    beta_scale = 2.0 if allow_neg_eigval else 1.0
    k_c = k.contiguous()
    v_c = v.contiguous()
    g_c = g.contiguous()
    beta_f32 = beta.float().contiguous() if beta.dtype != torch.float32 else beta.contiguous()

    def run_strip(
        ks: torch.Tensor,
        vs: torch.Tensor,
        gs: torch.Tensor,
        bs: torch.Tensor,
        nseg: int | None,
        want_m: bool,
        init_h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        ts = ks.shape[0]
        device = ks.device
        total_tiles = (ts + BT - 1) // BT
        S = _choose_num_segments_fwd(total_tiles, H, device) if nseg is None else min(nseg, total_tiles)
        ws_kd, ws_kr, ws_gt, ws_inv, ws_beta, h_seg, m_seg = _get_or_alloc_ws(total_tiles, H, S, device)
        if S == 1:
            h_out = torch.empty((H, D, D), dtype=torch.float32, device=device)
            m_out = torch.empty((H, D, D), dtype=torch.float32, device=device) if want_m else None
            h_t, m_t = h_out, m_out
        else:
            h_t, m_t = h_seg, m_seg
        init_h_flat = init_h.contiguous().reshape(-1) if init_h is not None else h_t.reshape(-1)
        has_init_flag = 1 if init_h is not None else 0
        dev_idx = device.index if device.index is not None else 0
        with torch.cuda.device(device):
            ck1 = _get_compiled_k1(dev_idx, H)
            cscan_h, cscan_m = _get_compiled_scan(dev_idx, H)
            stream = _get_current_custream(device)
            ck1(
                ks,
                gs.reshape(-1),
                bs.reshape(-1),
                ws_kd,
                ws_kr,
                ws_gt,
                ws_inv,
                ws_beta,
                total_tiles,
                ts,
                gate_scale_log2,
                beta_scale,
                stream,
            )
            cscan_h(
                vs,
                ws_beta,
                ws_kd,
                ws_kr,
                ws_gt,
                ws_inv,
                init_h_flat,
                h_t.reshape(-1),
                total_tiles,
                ts,
                S,
                has_init_flag,
                stream,
            )
            if want_m:
                assert m_t is not None
                cscan_m(
                    ws_beta,
                    ws_kd,
                    ws_kr,
                    ws_gt,
                    ws_inv,
                    m_t.reshape(-1),
                    total_tiles,
                    0,
                    total_tiles,
                    S,
                    stream,
                )
            elif S > 1:
                # Leading segment 0 does not need M; trailing segments [1..S-1]
                # start at first_tiles = ceil(total_tiles / S).
                first_tiles = (total_tiles + S - 1) // S
                late_tiles = total_tiles - first_tiles
                assert m_t is not None
                if S == 2 and late_tiles >= 16:
                    cscan_m(
                        ws_beta,
                        ws_kd,
                        ws_kr,
                        ws_gt,
                        ws_inv,
                        m_t.reshape(-1),
                        total_tiles,
                        first_tiles,
                        late_tiles,
                        2,
                        stream,
                    )
                    h_acc = torch.matmul(torch.matmul(h_seg[0], m_seg[0]), m_seg[1])
                    h_acc.add_(h_seg[1])
                    return h_acc.contiguous(), None
                cscan_m(
                    ws_beta,
                    ws_kd,
                    ws_kr,
                    ws_gt,
                    ws_inv,
                    m_t.reshape(-1),
                    total_tiles,
                    first_tiles,
                    late_tiles,
                    S - 1,
                    stream,
                )
                h_acc = h_seg[0]
                for s in range(1, S):
                    h_acc = torch.matmul(h_acc, m_seg[s - 1]) + h_seg[s]
                return h_acc.contiguous(), None

        if S == 1:
            return h_out, m_out
        hm = torch.cat((h_seg[0], m_seg[0]), dim=-2)
        for s in range(1, S):
            hm = torch.matmul(hm, m_seg[s])
            hm[:, :D, :].add_(h_seg[s])
        return hm[:, :D, :].contiguous(), hm[:, D:, :].contiguous()

    if T_span <= _MAX_STRIP_TOKENS or num_segments is not None:
        return run_strip(k_c, v_c, g_c, beta_f32, num_segments, compute_transition)

    if not compute_transition:
        h_acc: torch.Tensor | None = None
        for off in range(0, T_span, _MAX_STRIP_TOKENS):
            end = min(off + _MAX_STRIP_TOKENS, T_span)
            h_acc, _ = run_strip(k_c[off:end], v_c[off:end], g_c[off:end], beta_f32[off:end], None, False, init_h=h_acc)
        assert h_acc is not None
        return h_acc.contiguous(), None

    hm: torch.Tensor | None = None
    for off in range(0, T_span, _MAX_STRIP_TOKENS):
        end = min(off + _MAX_STRIP_TOKENS, T_span)
        hi, mi = run_strip(k_c[off:end], v_c[off:end], g_c[off:end], beta_f32[off:end], None, True)
        assert mi is not None
        if hm is None:
            hm = torch.cat((hi, mi), dim=-2)
        else:
            hm = torch.matmul(hm, mi)
            hm[:, :D, :].add_(hi)
    assert hm is not None
    return hm[:, :D, :].contiguous(), hm[:, D:, :].contiguous()
