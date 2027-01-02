# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 native WGMMA (BT=64) Kimi-CP forward summary kernel.

Computes exact FP32 affine boundary summaries ``(H, M)`` in ``[H, V, K]`` and
``[H, K, K]`` layout over a single contiguous canonical boundary token span
``(k, v, g, beta)``, eliminating the 2x/4x full-forward state-probe path on
Hopper SM90.

Architecture (two-stage CuTeDSL, BT=64, K=V=128):
  1. ``summary_fwd_k1_bt64_kernel`` (256 threads, 68 KB SMEM -> 3 CTAs/SM):
     TMA-loads ``k`` and ``g``, computes 128-bit vectorized register-resident
     log2 prefix sums, takes a single-pass fast path for standard decays
     (``-100 <= G_log2 <= 0``) that overwrites ``sK -> ws_kd`` in-place and
     aliases ``sK_inv``/``sL``/``sInv`` onto dead ``buf_g`` with zero
     per-element ``exp2`` in ``L``, ``stmatrix`` Tensor Core writebacks, and
     overlapped async TMA stores (with automatic overflow-free fallback for
     extreme/positive decays), then merges four exact FP32 16x16 diagonal
     inverses via BF16 Tensor Core ``mma.sync`` + ``ldmatrix.x4.trans`` Schur
     complement.
  2. ``summary_fwd_scan_h_bt64_kernel`` and ``summary_fwd_scan_m_bt64_kernel``
     (256 threads = DMA WG [32 regs] + Compute WG [240 regs], dedicated
     zero-spill triple-buffered ``STAGES=3`` ``grid=(S, H)`` scans launched
     concurrently over a per-device cached auxiliary CUDA stream):
     Use zero-transpose ``K_SW128 <-> MN_SW128`` SMEM duality, full-width
     ``m64n128k16`` U-solve and persistent FP32 state updates, ``gt`` decay
     hidden behind ``INV @ sU`` WGMMA latency, and 3-barrier pipelined
     ``Acc0``/``Acc1`` state mirror writes.
  3. Multi-segment spans fuse ``(H, M)`` reduction into a single persistent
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
_AUX_STREAM_CACHE: dict[int, tuple[torch.cuda.Stream, cuda_drv.CUstream, torch.cuda.Event, torch.cuda.Event]] = {}


def _get_aux_stream(
    device: torch.device,
) -> tuple[torch.cuda.Stream, cuda_drv.CUstream, torch.cuda.Event, torch.cuda.Event] | None:
    """Return per-device cached auxiliary CUDA stream + fork/join events (CUDA Graph safe)."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _AUX_STREAM_CACHE.get(dev_idx)
    if entry is not None:
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.cuda.device(device):
        aux_stream = torch.cuda.Stream(device=device)
        aux_custream = cuda_drv.CUstream(aux_stream.cuda_stream)
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()
    entry = (aux_stream, aux_custream, ev_fork, ev_join)
    _AUX_STREAM_CACHE[dev_idx] = entry
    return entry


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
    sL_v8: cute.Tensor,
    sInv_v8: cute.Tensor,
    blk_idx: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Exact FP32 warp-shuffle inversion of diagonal 16x16 block ``(blk_idx, blk_idx)``."""
    row = lane & cutlass.Int32(15)
    half_base = lane & cutlass.Int32(16)
    blk_off = blk_idx * cutlass.Int32(BC)
    c8_0 = blk_idx * cutlass.Int32(2)
    c8_1 = c8_0 + cutlass.Int32(1)
    r_glob = blk_off + row

    inv = cute.make_rmem_tensor(cute.make_layout((BC,), stride=(1,)), cutlass.Float32)
    r8_0 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
    r8_1 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
    cute.autovec_copy(sL_v8[(0, None, r_glob, c8_0)], r8_0)
    cute.autovec_copy(sL_v8[(0, None, r_glob, c8_1)], r8_1)

    for p in cutlass.range_constexpr(8):
        is_lower0 = cutlass.Float32(p < row)
        is_diag0 = cutlass.Float32(p == row)
        inv[p] = cutlass.Float32(r8_0[p]) * is_lower0 + is_diag0
        p8: cutlass.Constexpr[int] = p + 8
        is_lower1 = cutlass.Float32(p8 < row)
        is_diag1 = cutlass.Float32(p8 == row)
        inv[p8] = cutlass.Float32(r8_1[p]) * is_lower1 + is_diag1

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
        for p in cutlass.range_constexpr(8):
            r8_0[p] = cutlass.BFloat16(inv[p])
            r8_1[p] = cutlass.BFloat16(inv[p + 8])
        cute.autovec_copy(r8_0, sInv_v8[(0, None, r_glob, c8_0)])
        cute.autovec_copy(r8_1, sInv_v8[(0, None, r_glob, c8_1)])
    cute.arch.sync_warp()


@cute.jit
def _mma_bf16_16x16(
    tiled_mma_l,
    smem_tiled_copy_A,
    smem_thr_copy_A,
    smem_tiled_copy_Bt,
    smem_thr_copy_Bt,
    tiled_copy_stm_l,
    thr_stm_l,
    tCrA,
    tCrA_cv,
    tCrB,
    tCrB_cv,
    tCrC,
    tCrC_bf16,
    tCrC_bf16_cv,
    sA_tiles: cute.Tensor,
    a_bi: cutlass.Int32,
    a_bj0: cutlass.Int32,
    sB_tiles: cute.Tensor,
    b_bi0: cutlass.Int32,
    b_bj: cutlass.Int32,
    sC_tiles: cute.Tensor,
    c_bi: cutlass.Int32,
    c_bj: cutlass.Int32,
    k_blocks: cutlass.Constexpr[int],
    negate: cutlass.Constexpr[bool],
):
    """Warp-level Tensor Core (16, 16) = (+/-) A(16, 16*k_blocks) @ B(16*k_blocks, 16) with STSM store."""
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
        val = -tCrC[ii] if cutlass.const_expr(negate) else tCrC[ii]
        tCrC_bf16[ii] = cutlass.BFloat16(val)
    cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sC_tiles[(None, None, c_bi, c_bj)]))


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
    # 66.5 KB SMEM (<= 75 KB -> 3 CTAs/SM x 256 threads = 24 warps/SM on Hopper when REG <= 85!):
    # - buf_g (32 KB): TMA sG -> after prefix sum 100% dead in BOTH fast & safe paths!
    #   Aliased as 3 disjoint 128B-aligned regions:
    #     [0..16 KB):  sK_inv (fast-path k*2^{-G} / safe-path sBufA)
    #     [16..24 KB): sL_bf16 / sL_T
    #     [24..32 KB): sInv_pad / sInv_T
    # - buf_k (16 KB): TMA sK -> fast path overwrites in-place with ws_kd; safe path preserves raw sK!
    # - buf_b (16 KB): ws_kr -> Schur sTmp_pad (8 KB)
    sw128_64x128 = _make_sw128_k_layout(BT, D)
    sw128_64x64_s4 = _make_sw128_k_layout(BT, BT, 4)
    sw128_mn_64x64_s4 = _make_sw128_mn_layout(BT, BT, 4)
    sw128_64x64 = _make_sw128_k_layout(BT, BT)
    g_smem_layout = cute.make_layout((BT, D), stride=(D, 1))

    @cute.struct
    class K1Storage:
        buf_g: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT * D], 128]
        buf_k: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_b: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, BT * D], 128]
        buf_ghalf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 2 * D], 128]
        buf_ganch: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 3 * D], 128]
        buf_beta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BT], 128]
        buf_flag: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
        bar_kg: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 16]

    st = smem.allocate(K1Storage)
    sG = st.buf_g.get_tensor(g_smem_layout)
    sK = st.buf_k.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sBufB = st.buf_b.get_tensor(sw128_64x128.outer, swizzle=sw128_64x128.inner)
    sStripSum = st.buf_b.get_tensor(cute.make_layout((16, D), stride=(D, 1)), dtype=cutlass.Float32)
    sG_k4 = st.buf_g.get_tensor(sw128_64x64_s4.outer, swizzle=sw128_64x64_s4.inner, dtype=cutlass.BFloat16)
    sG_mn4 = st.buf_g.get_tensor(sw128_mn_64x64_s4.outer, swizzle=sw128_mn_64x64_s4.inner, dtype=cutlass.BFloat16)
    sL_bf16 = sG_k4[(None, None, 2)]
    sL_T = sG_mn4[(None, None, 2)]
    sInv_pad = sG_k4[(None, None, 3)]
    sInv_T = sG_mn4[(None, None, 3)]
    sGHalf = st.buf_ghalf.get_tensor(cute.make_layout((2, D), stride=(D, 1)))
    sGAnch = st.buf_ganch.get_tensor(cute.make_layout((3, D), stride=(D, 1)))
    sBetaEff = st.buf_beta.get_tensor(cute.make_layout((BT,)))
    sFlag = st.buf_flag.get_tensor(cute.make_layout((4,)))
    sMbar_ptr = st.bar_kg.data_ptr()
    # Reuse buf_b (16 KB) as sStripSum (8 KB) during prefix sum, then ws_kr (16 KB), then sTmp_pad (8 KB) in Schur!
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
    tKDs_k, tKDg = cpasync.tma_partition(
        tma_atom_ws_kd, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gDst_kd, 0, 2)
    )
    tKDs_b, _ = cpasync.tma_partition(
        tma_atom_ws_kd, 0, cute.make_layout(1), cute.group_modes(sBufB, 0, 2), cute.group_modes(gDst_kd, 0, 2)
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

    # 16x16 vectorized (4 rows x 8 cols = 128-bit) prefix sum of sG!
    row_grp = tidx >> cutlass.Int32(4)  # 0..15 (rows r0..r0+3)
    col_grp = tidx & cutlass.Int32(15)  # 0..15 (cols c0..c0+7 = one 16B sw128 atom)
    r0_v = row_grp * cutlass.Int32(4)
    c0_v = col_grp * cutlass.Int32(8)

    sG_v4 = cute.flat_divide(sG, (1, 4))
    sStripSum_v4 = cute.flat_divide(sStripSum, (1, 4))
    sK_v8 = cute.flat_divide(sK, (1, 8))
    sBufB_v8 = cute.flat_divide(sBufB, (1, 8))
    sKinv_v8 = cute.flat_divide(sK_inv, (1, 8))
    sL_v8 = cute.flat_divide(sL_bf16, (1, 8))
    sInv_v8 = cute.flat_divide(sInv_pad, (1, 8))
    sTmp_v8 = cute.flat_divide(sTmp_pad, (1, 8))

    c4_0 = col_grp * cutlass.Int32(2)
    c4_1 = c4_0 + cutlass.Int32(1)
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

    # Add exclusive strip prefix into rG[0..3, 0..7] before buf_b (sStripSum) is reused as ws_kr!
    if row_grp > cutlass.Int32(0):
        for jj in cutlass.range_constexpr(8):
            g_prev = sStripSum[row_grp - cutlass.Int32(1), c0_v + cutlass.Int32(jj)]
            for rl in cutlass.range_constexpr(4):
                rG[rl, jj] = rG[rl, jj] + g_prev
    cute.arch.barrier()

    use_safe = sFlag[0]

    # Shared warp-level BF16 MMA (16x16x16 per warp) + STSM writeback on bank-conflict-free K_SW128 buffers!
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
    smem_tiled_copy_A = cute.make_tiled_copy_A(copy_atom_ld, tiled_mma_l)
    smem_tiled_copy_B = cute.make_tiled_copy_B(copy_atom_ld, tiled_mma_l)
    smem_tiled_copy_Bt = cute.make_tiled_copy_B(copy_atom_ldt, tiled_mma_l)
    tiled_copy_stm_l = cute.make_tiled_copy_C(copy_atom_stm_l, tiled_mma_l)
    smem_thr_copy_A = smem_tiled_copy_A.get_slice(lane)
    smem_thr_copy_B = smem_tiled_copy_B.get_slice(lane)
    smem_thr_copy_Bt = smem_tiled_copy_Bt.get_slice(lane)
    thr_stm_l = tiled_copy_stm_l.get_slice(lane)

    sK_sub_tiles = cute.flat_divide(sK, (BC, 16))
    sB_sub_tiles = cute.flat_divide(sBufB, (BC, 16))
    sKinv_sub_tiles = cute.flat_divide(sK_inv, (BC, 16))
    sL_tiles = cute.flat_divide(sL_bf16, (BC, BC))
    sL_T_tiles = cute.flat_divide(sL_T, (BC, BC))
    sInv_tiles = cute.flat_divide(sInv_pad, (BC, BC))
    sInv_T_tiles = cute.flat_divide(sInv_T, (BC, BC))
    sTmp_tiles = cute.flat_divide(sTmp_pad, (BC, BC))

    tCrA_l = thr_mma_l.make_fragment_A(thr_mma_l.partition_A(sK_sub_tiles[None, None, 0, 0]))
    tCrB_l = thr_mma_l.make_fragment_B(thr_mma_l.partition_B(sB_sub_tiles[None, None, 0, 0]))
    tCrC_l = thr_mma_l.make_fragment_C(tiled_mma_l.partition_shape_C((BC, BC)))
    tCrC_bf16 = cute.make_rmem_tensor(tCrC_l.layout, cutlass.BFloat16)
    tCrA_l_cv = smem_thr_copy_A.retile(tCrA_l)
    tCrB_l_cv = smem_thr_copy_B.retile(tCrB_l)
    tCrBt_l_cv = smem_thr_copy_Bt.retile(tCrB_l)
    tCrC_bf16_cv = thr_stm_l.retile(tCrC_bf16)
    tCcC_l = thr_mma_l.partition_C(cute.make_identity_tensor((BC, BC)))

    if use_safe == cutlass.Int32(0):
        # ═══ FAST PATH (99.9% of training tiles: -100 <= G_log2 <= 0, 100% 128-bit LDS.128/STS.128!) ═══
        rK8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rKd8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rKr8 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8)
            for jj in cutlass.range_constexpr(8):
                cc = c0_v + cutlass.Int32(jj)
                kv = cutlass.Float32(rK8[jj])
                gv = rG[rl, jj]
                e_fwd = cute.math.exp2(gv, fastmath=True)
                e_rev = cute.math.exp2(sGHalf[0, cc] - gv, fastmath=True)
                rKd8[jj] = cutlass.BFloat16(kv * e_fwd)
                rKr8[jj] = cutlass.BFloat16(kv * e_rev)
                rK8[jj] = cutlass.BFloat16(kv * (e_rev * sGHalf[1, cc]))
            cute.autovec_copy(rKd8, sK_v8[(0, None, rr, col_grp)])
            cute.autovec_copy(rKr8, sBufB_v8[(0, None, rr, col_grp)])
            cute.autovec_copy(rK8, sKinv_v8[(0, None, rr, col_grp)])

        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        # Issue ASYNC TMA stores for ws_kd & ws_kr — overlapped with L + inv_16x16 Tensor Core work!
        if warp_idx == 0:
            cute.copy(tma_atom_ws_kd, tKDs_k[(None,)], tKDg[(None, 0, 0, ws_slot)])
            cute.copy(tma_atom_ws_kr, tKRs[(None,)], tKRg[(None, 0, 0, ws_slot)])
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()

        # ALL 8 WARPS 100% BUSY IN ONE SINGLE PARALLEL PASS (STSM writeback, zero scalar STS.U16!)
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
            w4 = warp_idx - cutlass.Int32(4)  # 0..3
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
                # Warps 4 & 5 also compute (3, 1) and (3, 2) while warps 0..3 finish inv_16x16!
                bj_f2 = w4 + cutlass.Int32(1)
                tCrC_l.fill(0.0)
                for k_blk in cutlass.range_constexpr(D // 16):
                    cute.copy(
                        smem_tiled_copy_A,
                        smem_thr_copy_A.partition_S(sK_sub_tiles[None, None, 3, k_blk]),
                        tCrA_l_cv,
                    )
                    cute.copy(
                        smem_tiled_copy_B,
                        smem_thr_copy_B.partition_S(sKinv_sub_tiles[None, None, bj_f2, k_blk]),
                        tCrB_l_cv,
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
        # Wait for background ws_kd/ws_kr TMA reads before buf_b is reused as sTmp_pad in Schur!
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()
    else:
        # ═══ SAFE PATH (extreme decay G_log2 < -100 or positive g: overflow-free, exact pairwise diag, zero rG_safe!) ═══
        # Write inclusive prefix sum G_log2 into sG (for pairwise diag L) and anchor rows (16, 32, 48) into sGAnch.
        rK8_s = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        rOut8_s = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8_s)
            for jj in cutlass.range_constexpr(8):
                gv = rG[rl, jj]
                sG[rr, c0_v + cutlass.Int32(jj)] = gv
                kv = cutlass.Float32(rK8_s[jj])
                rOut8_s[jj] = cutlass.BFloat16(
                    kv * cute.math.exp2(gv, fastmath=True) if kv != cutlass.Float32(0.0) else cutlass.Float32(0.0)
                )
            cute.autovec_copy(rOut8_s, sBufB_v8[(0, None, rr, col_grp)])
        if row_grp == cutlass.Int32(4):
            for jj in cutlass.range_constexpr(8):
                sGAnch[0, c0_v + cutlass.Int32(jj)] = rG[0, jj]
        elif row_grp == cutlass.Int32(8):
            for jj in cutlass.range_constexpr(8):
                sGAnch[1, c0_v + cutlass.Int32(jj)] = rG[0, jj]
        elif row_grp == cutlass.Int32(12):
            for jj in cutlass.range_constexpr(8):
                sGAnch[2, c0_v + cutlass.Int32(jj)] = rG[0, jj]
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if warp_idx == 0:
            cute.copy(tma_atom_ws_kd, tKDs_b[(None,)], tKDg[(None, 0, 0, ws_slot)])
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()

        for rl in cutlass.range_constexpr(4):
            rr = r0_v + cutlass.Int32(rl)
            cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8_s)
            for jj in cutlass.range_constexpr(8):
                kv = cutlass.Float32(rK8_s[jj])
                rOut8_s[jj] = cutlass.BFloat16(
                    kv * cute.math.exp2(sGHalf[0, c0_v + cutlass.Int32(jj)] - rG[rl, jj], fastmath=True)
                    if kv != cutlass.Float32(0.0)
                    else cutlass.Float32(0.0)
                )
            cute.autovec_copy(rOut8_s, sBufB_v8[(0, None, rr, col_grp)])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if warp_idx == 0:
            cute.copy(tma_atom_ws_kr, tKRs[(None,)], tKRg[(None, 0, 0, ws_slot)])
            with cute.arch.elect_one():
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier()

        # Exact pairwise 4x(16x16) diagonal L into sTmp_pad (buf_b), preserving small decays after large resets
        # and skipping zero key products so 0 * inf cannot introduce NaN.
        b_diag = tidx >> cutlass.Int32(6)
        lid = tidx & cutlass.Int32(63)
        m_diag = lid >> cutlass.Int32(2)
        n_base = (lid & cutlass.Int32(3)) << cutlass.Int32(2)
        b_off_d = b_diag * cutlass.Int32(BC)
        rm_d = b_off_d + m_diag
        beta_m = sBetaEff[rm_d]
        for jj in cutlass.range_constexpr(4):
            n_diag = n_base + cutlass.Int32(jj)
            rn_d = b_off_d + n_diag
            if m_diag > n_diag:
                acc_d = cutlass.Float32(0.0)
                for dd in cutlass.range(D, unroll=1):
                    prod_d = cutlass.Float32(sK[rm_d, dd]) * cutlass.Float32(sK[rn_d, dd])
                    if prod_d != cutlass.Float32(0.0):
                        diff_d = sG[rm_d, dd] - sG[rn_d, dd]
                        acc_d = acc_d + prod_d * cute.math.exp2(diff_d, fastmath=True)
                sTmp_pad[rm_d, rn_d] = cutlass.BFloat16(acc_d * beta_m)
            else:
                sTmp_pad[rm_d, rn_d] = cutlass.BFloat16(0.0)
        cute.arch.barrier()

        if warp_idx < 4:
            _inv_16x16_fp32_to_bf16(sTmp_v8, sInv_v8, warp_idx, lane)
        cute.arch.barrier()

        # Pass A scaling directly from register-resident rG[4, 8] + sGAnch (sG is dead -> sK_inv/sL safe to write).
        blk_rg = row_grp >> cutlass.Int32(2)  # 0..3 matching 16-row block
        if blk_rg == cutlass.Int32(0):
            rB2_s = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
            rB3_s = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
            for rl in cutlass.range_constexpr(4):
                rr = r0_v + cutlass.Int32(rl)
                cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8_s)
                for jj in cutlass.range_constexpr(8):
                    cc = c0_v + cutlass.Int32(jj)
                    ga1 = sGAnch[0, cc]
                    ga2 = sGAnch[1, cc]
                    ga3 = sGAnch[2, cc]
                    d21 = cute.math.exp2(ga2 - ga1, fastmath=True)
                    d31 = d21 * cute.math.exp2(ga3 - ga2, fastmath=True)
                    k0 = cutlass.Float32(rK8_s[jj])
                    b10 = (
                        k0 * cute.math.exp2(ga1 - rG[rl, jj], fastmath=True)
                        if k0 != cutlass.Float32(0.0)
                        else cutlass.Float32(0.0)
                    )
                    rOut8_s[jj] = cutlass.BFloat16(b10)
                    rB2_s[jj] = cutlass.BFloat16(b10 * d21 if b10 != cutlass.Float32(0.0) else cutlass.Float32(0.0))
                    rB3_s[jj] = cutlass.BFloat16(b10 * d31 if b10 != cutlass.Float32(0.0) else cutlass.Float32(0.0))
                cute.autovec_copy(rOut8_s, sBufB_v8[(0, None, rr, col_grp)])
                cute.autovec_copy(rB2_s, sBufB_v8[(0, None, cutlass.Int32(16) + rr, col_grp)])
                cute.autovec_copy(rB3_s, sBufB_v8[(0, None, cutlass.Int32(48) + rr, col_grp)])
        elif blk_rg == cutlass.Int32(1):
            rB21_s = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
            for rl in cutlass.range_constexpr(4):
                rr = r0_v + cutlass.Int32(rl)
                cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8_s)
                for jj in cutlass.range_constexpr(8):
                    cc = c0_v + cutlass.Int32(jj)
                    ga1 = sGAnch[0, cc]
                    ga2 = sGAnch[1, cc]
                    k1 = cutlass.Float32(rK8_s[jj])
                    gv = rG[rl, jj]
                    rOut8_s[jj] = cutlass.BFloat16(
                        k1 * cute.math.exp2(gv - ga1, fastmath=True) if k1 != cutlass.Float32(0.0) else cutlass.Float32(0.0)
                    )
                    rB21_s[jj] = cutlass.BFloat16(
                        k1 * cute.math.exp2(ga2 - gv, fastmath=True) if k1 != cutlass.Float32(0.0) else cutlass.Float32(0.0)
                    )
                cute.autovec_copy(rOut8_s, sKinv_v8[(0, None, rr, col_grp)])
                cute.autovec_copy(rB21_s, sBufB_v8[(0, None, cutlass.Int32(16) + rr, col_grp)])
        else:
            anc_idx = blk_rg - cutlass.Int32(1)  # 1 for blk 2 (ga2), 2 for blk 3 (ga3)
            for rl in cutlass.range_constexpr(4):
                rr = r0_v + cutlass.Int32(rl)
                cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8_s)
                for jj in cutlass.range_constexpr(8):
                    cc = c0_v + cutlass.Int32(jj)
                    ga = sGAnch[anc_idx, cc]
                    kv = cutlass.Float32(rK8_s[jj])
                    rOut8_s[jj] = cutlass.BFloat16(
                        kv * cute.math.exp2(rG[rl, jj] - ga, fastmath=True)
                        if kv != cutlass.Float32(0.0)
                        else cutlass.Float32(0.0)
                    )
                cute.autovec_copy(rOut8_s, sKinv_v8[(0, None, rr, col_grp)])
        cute.arch.barrier()

        if warp_idx < 4:
            bi_pa = cutlass.Int32(1) if warp_idx == 0 else (cutlass.Int32(2) if warp_idx < 3 else cutlass.Int32(3))
            bj_pa = cutlass.Int32(1) if warp_idx == 2 else cutlass.Int32(0)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sKinv_sub_tiles[None, None, bi_pa, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sB_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            r_off_pa = bi_pa * cutlass.Int32(BC)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, _ = tCcC_l[ii]
                tCrC_bf16[ii] = cutlass.BFloat16(tCrC_l[ii] * sBetaEff[r_off_pa + m])
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sL_tiles[(None, None, bi_pa, bj_pa)]))
        cute.arch.barrier()

        if blk_rg == cutlass.Int32(1):
            for rl in cutlass.range_constexpr(4):
                r_loc = r0_v + cutlass.Int32(rl) - cutlass.Int32(16)
                cute.autovec_copy(sBufB_v8[(0, None, cutlass.Int32(32) + r_loc, col_grp)], rK8_s)
                for jj in cutlass.range_constexpr(8):
                    cc = c0_v + cutlass.Int32(jj)
                    d32 = cute.math.exp2(sGAnch[2, cc] - sGAnch[1, cc], fastmath=True)
                    b21 = cutlass.Float32(rK8_s[jj])
                    rOut8_s[jj] = cutlass.BFloat16(b21 * d32 if b21 != cutlass.Float32(0.0) else cutlass.Float32(0.0))
                cute.autovec_copy(rOut8_s, sBufB_v8[(0, None, r_loc, col_grp)])
        elif blk_rg == cutlass.Int32(2):
            for rl in cutlass.range_constexpr(4):
                rr = r0_v + cutlass.Int32(rl)
                cute.autovec_copy(sK_v8[(0, None, rr, col_grp)], rK8_s)
                for jj in cutlass.range_constexpr(8):
                    cc = c0_v + cutlass.Int32(jj)
                    k2 = cutlass.Float32(rK8_s[jj])
                    rOut8_s[jj] = cutlass.BFloat16(
                        k2 * cute.math.exp2(sGAnch[2, cc] - rG[rl, jj], fastmath=True)
                        if k2 != cutlass.Float32(0.0)
                        else cutlass.Float32(0.0)
                    )
                cute.autovec_copy(rOut8_s, sBufB_v8[(0, None, rr - cutlass.Int32(16), col_grp)])
        cute.arch.barrier()

        if warp_idx < 2:
            bj_pb = warp_idx + cutlass.Int32(1)
            tCrC_l.fill(0.0)
            for k_blk in cutlass.range_constexpr(D // 16):
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sKinv_sub_tiles[None, None, 3, k_blk]), tCrA_l_cv)
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sB_sub_tiles[None, None, warp_idx, k_blk]), tCrB_l_cv)
                cute.gemm(tiled_mma_l, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
                m, _ = tCcC_l[ii]
                tCrC_bf16[ii] = cutlass.BFloat16(tCrC_l[ii] * sBetaEff[cutlass.Int32(48) + m])
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sL_tiles[(None, None, 3, bj_pb)]))
        if warp_idx == 2:
            tCrC_bf16.fill(cutlass.BFloat16(0.0))
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_tiles[(None, None, 0, 1)]))
        if warp_idx == 3:
            tCrC_bf16.fill(cutlass.BFloat16(0.0))
            cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_tiles[(None, None, 2, 3)]))
        cute.arch.barrier()

    # Step 4: Tensor Core BF16 Schur complement merge (~64 cycles total, STSM writeback!).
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
            sTmp_tiles,
            bi2,
            cutlass.Int32(0),
            sInv_T_tiles,
            cutlass.Int32(0),
            bj2,
            sInv_tiles,
            cutlass.Int32(2) + bi2,
            bj2,
            2,
            False,
        )
    elif warp_idx >= 4:
        # Warps 4..7 zero the 4 upper-right 16x16 quadrants of sInv_pad IN PARALLEL with final Schur!
        w4z = warp_idx - cutlass.Int32(4)
        zi = w4z >> cutlass.Int32(1)
        zj = cutlass.Int32(2) + (w4z & cutlass.Int32(1))
        tCrC_bf16.fill(cutlass.BFloat16(0.0))
        cute.copy(tiled_copy_stm_l, tCrC_bf16_cv, thr_stm_l.partition_D(sInv_tiles[(None, None, zi, zj)]))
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

    smem_bytes = 68 * 1024  # 66.5 KB actual -> 3 CTAs/SM x 256 threads = 24 warps/SM!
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
    STAGES: cutlass.Constexpr[int] = 3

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

        sKd_halves = cute.flat_divide(sKd, (BT, BT, 1))
        sKr_T_halves = cute.flat_divide(sKr_T, (BT, BT, 1))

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

            # Full-width m64n128k16 U-solve (cuts U-solve GMMAs & wait_group stalls in half!).
            tCrKd_top = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKd_halves[(None, None, 0, 0, 0, s_dyn)]))
            tCrStTop = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateTop_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKd_top[(None, None, kb)], tCrStTop[(None, None, kb)], tCrU)
                mma_u128.set(warpgroup.Field.ACCUMULATE, True)
            tCrKd_bot = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKd_halves[(None, None, 0, 0, 1, s_dyn)]))
            tCrStBot = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateBot_B))
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKd_bot[(None, None, kb)], tCrStBot[(None, None, kb)], tCrU)
            warpgroup.commit_group()
            warpgroup.wait_group(0)

            b0 = sBeta[row0, 0, s_dyn]
            b1 = sBeta[row1, 0, s_dyn]
            tLdm16_sV = thr_ldm16.partition_S(sV[(None, None, s_dyn)])
            for n16 in cutlass.range_constexpr(NUM_N16):
                cute.copy(tiled_copy_ldm16, tLdm16_sV[(None, None, n16)], r16_buf)
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    bv = b0 if ((lj % 4) // 2 == 0) else b1
                    r16_buf[lj] = cutlass.BFloat16((cutlass.Float32(r16_buf[lj]) - tCrU[base_j + lj]) * bv)
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16)])

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrINV_A = mma_u128.make_fragment_A(thr_u128_0.partition_A(sINV[(None, None, s_dyn)]))
            tCrU_B = mma_u128.make_fragment_B(thr_u128_0.partition_B(sU_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrINV_A[(None, None, kb)], tCrU_B[(None, None, kb)], tCrU)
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

            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrU[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16)])

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrU_B_mn0 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKrT_top = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKr_T_halves[(None, None, 0, 0, 0, s_dyn)]))
            mma_mn128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc0, tCrKrT_top[(None, None, kb)], tCrU_B_mn0[(None, None, kb)], tCrAcc0)
            warpgroup.commit_group()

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

        sKd_halves = cute.flat_divide(sKd, (BT, BT, 1))
        sKr_T_halves = cute.flat_divide(sKr_T, (BT, BT, 1))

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

            # Full-width m64n128k16 U-solve (cuts U-solve GMMAs & wait_group stalls in half!).
            tCrKd_top = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKd_halves[(None, None, 0, 0, 0, s_dyn)]))
            tCrStTop = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateTop_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKd_top[(None, None, kb)], tCrStTop[(None, None, kb)], tCrU)
                mma_u128.set(warpgroup.Field.ACCUMULATE, True)
            tCrKd_bot = mma_u128.make_fragment_A(thr_u128_0.partition_A(sKd_halves[(None, None, 0, 0, 1, s_dyn)]))
            tCrStBot = mma_u128.make_fragment_B(thr_u128_0.partition_B(sStateBot_B))
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrKd_bot[(None, None, kb)], tCrStBot[(None, None, kb)], tCrU)
            warpgroup.commit_group()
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

            tCrINV_A = mma_u128.make_fragment_A(thr_u128_0.partition_A(sINV[(None, None, s_dyn)]))
            tCrU_B = mma_u128.make_fragment_B(thr_u128_0.partition_B(sU_B))
            mma_u128.set(warpgroup.Field.ACCUMULATE, False)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_u128, tCrU, tCrINV_A[(None, None, kb)], tCrU_B[(None, None, kb)], tCrU)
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

            for n16 in cutlass.range_constexpr(NUM_N16):
                base_j: cutlass.Constexpr[int] = n16 * 8
                for lj in cutlass.range_constexpr(8):
                    r16_buf[lj] = cutlass.BFloat16(tCrU[base_j + lj])
                cute.copy(tiled_copy_stm16, r16_buf, tStm16_sU[(None, None, n16)])

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=_BAR_COMPUTE, number_of_threads=128)

            tCrU_B_mn0 = mma_mn128.make_fragment_B(thr_mn128_0.partition_B(sU_B))
            tCrKrT_top = mma_mn128.make_fragment_A(thr_mn128_0.partition_A(sKr_T_halves[(None, None, 0, 0, 0, s_dyn)]))
            mma_mn128.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(num_k64_blocks):
                cute.gemm(mma_mn128, tCrAcc0, tCrKrT_top[(None, None, kb)], tCrU_B_mn0[(None, None, kb)], tCrAcc0)
            warpgroup.commit_group()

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

    smem_bytes = 224 * 1024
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
        sm_count = get_device_sm_count(device)
        aux = _get_aux_stream(device) if total_tiles >= 8 else None
        if nseg is None:
            S = _choose_num_segments_fwd(total_tiles, H, device)
            if aux is not None and (want_m or S > 1):
                s_pair = max(1, min(sm_count // (2 * H), total_tiles // 8, 16))
                if 2 * s_pair * H > S * H or (total_tiles <= 64 and s_pair >= 2 and 2 * s_pair * H == S * H):
                    S = s_pair
        else:
            S = min(nseg, total_tiles)

        first_tiles = (total_tiles + S - 1) // S
        late_tiles = total_tiles - first_tiles
        s_m_late = 0
        if not want_m and S == 2 and late_tiles >= 16:
            idle_sms = sm_count - 2 * H
            s_m_late = 4 if (aux is not None and idle_sms >= max(8, H // 4) and late_tiles >= 64) else 2
        ws_segs = max(S, s_m_late) if s_m_late > 0 else S
        ws_kd, ws_kr, ws_gt, ws_inv, ws_beta, h_seg, m_seg = _get_or_alloc_ws(total_tiles, H, ws_segs, device)
        if S == 1:
            h_out = torch.empty((H, D, D), dtype=torch.float32, device=device)
            m_out = torch.empty((H, D, D), dtype=torch.float32, device=device) if want_m else None
            h_t, m_t = h_out, m_out
        else:
            h_t, m_t = h_seg[:S], m_seg
        init_h_flat = init_h.contiguous().reshape(-1) if init_h is not None else h_t.reshape(-1)
        has_init_flag = 1 if init_h is not None else 0
        dev_idx = device.index if device.index is not None else 0
        use_dual = aux is not None and (want_m or S > 1)
        with torch.cuda.device(device):
            ck1 = _get_compiled_k1(dev_idx, H)
            cscan_h, cscan_m = _get_compiled_scan(dev_idx, H)
            cur_stream = torch.cuda.current_stream(device)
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
            if use_dual:
                assert aux is not None
                aux_stream, aux_custream, ev_fork, ev_join = aux
                ev_fork.record(cur_stream)
                aux_stream.wait_event(ev_fork)
                m_stream = aux_custream
            else:
                m_stream = stream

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
                    m_stream,
                )
                if use_dual:
                    assert aux is not None
                    ev_join.record(aux_stream)
                    cur_stream.wait_event(ev_join)
                    if S == 1 and not torch.cuda.is_current_stream_capturing():
                        m_out.record_stream(aux_stream)
            elif S > 1:
                assert m_t is not None
                if s_m_late > 0:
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
                        s_m_late,
                        m_stream,
                    )
                    if use_dual:
                        assert aux is not None
                        ev_join.record(aux_stream)
                        cur_stream.wait_event(ev_join)
                    h_acc = h_seg[0]
                    for i in range(s_m_late):
                        h_acc = torch.matmul(h_acc, m_seg[i])
                    h_acc.add_(h_seg[1])
                    return h_acc.contiguous(), None
                cscan_m(
                    ws_beta,
                    ws_kd,
                    ws_kr,
                    ws_gt,
                    ws_inv,
                    m_t[1:S].reshape(-1),
                    total_tiles,
                    first_tiles,
                    late_tiles,
                    S - 1,
                    m_stream,
                )
                if use_dual:
                    assert aux is not None
                    ev_join.record(aux_stream)
                    cur_stream.wait_event(ev_join)
                from cula.ops.kda.sm90.cp.compose import compose_affine_summaries_sm90

                return compose_affine_summaries_sm90(h_seg[:S], m_seg[:S], reverse=False), None

        if S == 1:
            return h_out, m_out
        from cula.ops.kda.sm90.cp.compose import compose_affine_pair_sm90

        return compose_affine_pair_sm90(h_seg[:S], m_seg[:S], reverse=False)

    with torch.amp.autocast(device_type="cuda", enabled=False):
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
