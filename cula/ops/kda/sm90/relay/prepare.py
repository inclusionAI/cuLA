# SPDX-License-Identifier: Apache-2.0

# Modified for dense Relay prefill on SM90. See NOTICE.md.
# Copyright 2025-2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright (c) 2026 MoonshotAI
# Licensed under the MIT License.
# Based on MoonshotAI/FlashKDA (https://github.com/MoonshotAI/FlashKDA)

"""
Prepare 16-token tiles for the segment scan and readout on SM90.

The Gram products share a local residual for the inverse-scaled key.
The bias and transition scans share two BF16 planes for the restored key.
K2 reads the high plane. No future value contributes to an earlier scale.
"""

from functools import lru_cache

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.warpgroup import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.kda.sm90.relay._common import current_stream, flat_tensor, matrix_atom, token_atom
from cula.ops.kda.sm90.relay.plan import (
    CHUNK,
    GATE_LOWER_BOUND,
    MAP_COUNT,
    MIN_LOG_DECAY,
    SCALE,
    TAIL_TILES,
    TOKENS,
    TOTAL_TILES,
    D,
    _TileBuffers,
    tiles_per_segment,
)

THREADS_PER_CTA: int = 256


@cute.jit
def _inv_fwd_subst_16(lower: cute.Tensor, inverse: cute.Tensor, tidx):
    """Solve (I + L) T = I in FP32, with one RHS per active lane.

    The 16-token dependency chain stays in registers. Only the final
    inverse is rounded for the next matrix multiply.
    """
    if tidx < CHUNK:
        column = cute.make_rmem_tensor(cute.make_layout((CHUNK,)), cutlass.Float32)
        for row in cutlass.range_constexpr(CHUNK):
            value = cutlass.Float32(tidx == row)
            for j in cutlass.range_constexpr(row):
                value = value - lower[row, j] * column[j]
            column[row] = value
        for row in cutlass.range_constexpr(CHUNK):
            inverse[row, tidx] = cutlass.BFloat16(column[row])


@cute.kernel
def _score_segment_ends(
    g: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    flags: cute.Tensor,
    H: cutlass.Constexpr[int],
):
    """Find the smallest cumulative negative log decay over both 64-token endpoints.

    Two lanes per channel cover alternating tokens at both ends. The score
    selects which tiles receive both residual products. K2 uses the high key only.
    """
    seg, h, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    d = tid % D
    lane = tid % 32
    smem = cutlass.utils.SmemAllocator()
    partial = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), 16)
    a = cute.exp(cutlass.Float32(a_log[h]), fastmath=True)
    offset = dt_bias[h, d]
    end = (seg + 1) * tiles_per_segment(H) * CHUNK
    strength = cutlass.Float32(0.0)
    early_strength = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(TAIL_TILES * CHUNK // 2):
        t = end - (2 * i + 1) - tid // D
        x = a * (cutlass.Float32(g[t, h, d]) + offset)
        strength = strength - cutlass.Float32(GATE_LOWER_BOUND) * cute.arch.rcp_approx(
            cutlass.Float32(1.0) + cute.exp(-x, fastmath=True)
        )
        u = end - tiles_per_segment(H) * CHUNK + 2 * i + tid // D
        z = a * (cutlass.Float32(g[u, h, d]) + offset)
        early_strength = early_strength - cutlass.Float32(GATE_LOWER_BOUND) * cute.arch.rcp_approx(
            cutlass.Float32(1.0) + cute.exp(-z, fastmath=True)
        )
    partial[tid] = strength
    partial[tid + 256] = early_strength
    cute.arch.barrier()
    if tid < D:
        strength = strength + partial[tid + D]
        early_strength = early_strength + partial[tid + D + 256]
        peak = cute.arch.warp_reduction_max(cute.arch.fmax(-strength, -early_strength))
        if lane == 0:
            partial[tid // 32] = peak
    cute.arch.barrier()
    if tid == 0:
        maximum = partial[0]
        for i in cutlass.range_constexpr(1, 4):
            maximum = cute.arch.fmax(maximum, partial[i])
        flags[TOTAL_TILES * H * D + seg * H + h] = -maximum


@cute.jit
def _rank_map(scores: cute.Tensor, base, slot, lane):
    """Give each map a unique rank by (short scan, original map index)."""
    short = scores[base + slot] > cutlass.Float32(MIN_LOG_DECAY)
    rank = cutlass.Int32(0)
    for group in cutlass.range_constexpr(MAP_COUNT // 32):
        other = group * 32 + lane
        other_short = scores[base + other] > cutlass.Float32(MIN_LOG_DECAY)
        earlier = (short & (~other_short)) | ((short == other_short) & (other < slot))
        rank = rank + cutlass.Int32(earlier)
    rank = cute.arch.warp_reduction(rank, lambda x, y: x + y, threads_in_group=32)
    if lane == 0:
        scores[base + MAP_COUNT + rank] = cutlass.Float32(slot)


@cute.kernel
def relay_prepare_kernel(
    tma_atom_q: cute.CopyAtom,
    tma_tensor_q: cute.Tensor,
    tma_atom_k: cute.CopyAtom,
    tma_tensor_k: cute.Tensor,
    tma_atom_g: cute.CopyAtom,
    tma_tensor_g: cute.Tensor,
    tma_atom_ws_inv: cute.CopyAtom,
    tma_tensor_ws_inv: cute.Tensor,
    tma_atom_ws_mqk: cute.CopyAtom,
    tma_tensor_ws_mqk: cute.Tensor,
    ws_qd: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
):
    # One CTA per (tile, head). Warps 0 and 1 form the local matrices.
    # After the barrier, warp 0 solves the triangle while warp 7 ranks maps.
    tile_idx, head_idx, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    segment_tiles: cutlass.Constexpr[int] = tiles_per_segment(H)

    smem = cutlass.utils.SmemAllocator()
    qk_layout = cute.make_layout((CHUNK, D), stride=(D, 1))
    kinter_atom_qk = make_smem_layout_atom(SmemLayoutAtomKind.K_INTER, cutlass.BFloat16)
    kinter_qk_layout = cute.tile_to_shape(kinter_atom_qk, (CHUNK, D), order=(0, 1))
    cc_layout = cute.make_layout((CHUNK, CHUNK), stride=(CHUNK, 1))

    sQ = smem.allocate_tensor(cutlass.BFloat16, qk_layout, 128)
    sK = smem.allocate_tensor(cutlass.BFloat16, qk_layout, 128)
    sG_raw = smem.allocate_tensor(cutlass.BFloat16, qk_layout, 128)
    sG_cumsum = smem.allocate_tensor(cutlass.Float32, qk_layout, 128)
    s_log_decay = smem.allocate_tensor(cutlass.Float32, cute.make_layout((D,)), 128)
    # Outputs (K_INTER swizzled, alias input bytes after barrier)
    s_k_inv = cute.make_tensor(cute.recast_ptr(sG_cumsum.iterator, dtype=cutlass.BFloat16), kinter_qk_layout)
    # The log-prefix buffer is dead after the register loads. Its second
    # BF16 plane holds the inverse-key residual until the Gram products finish.
    s_inv_lo = cute.make_tensor(s_k_inv.iterator + CHUNK * D, kinter_qk_layout)
    s_q_decayed = cute.make_tensor(sQ.iterator, kinter_qk_layout)
    s_k_decayed = cute.make_tensor(sK.iterator, kinter_qk_layout)
    s_k_restored = cute.make_tensor(cute.recast_ptr(sG_raw.iterator, dtype=cutlass.BFloat16), kinter_qk_layout)
    sMqk_bf16 = smem.allocate_tensor(cutlass.BFloat16, cc_layout, 128)
    sN = smem.allocate_tensor(cutlass.Float32, cute.make_layout((CHUNK, 2)), 128)
    sBetaSig = smem.allocate_tensor(cutlass.Float32, cute.make_layout((CHUNK,)), 128)
    # L is written by warp 0 while warp 1 still reads s_k_inv, so it cannot
    # alias sG_cumsum. The finished inverse reuses it after the barrier.
    sL_fp32 = smem.allocate_tensor(cutlass.Float32, cc_layout, 128)
    sG_cumsum_bf16_ptr = cute.recast_ptr(sG_cumsum.iterator, dtype=cutlass.BFloat16)
    sINV_bf16 = cute.make_tensor(sG_cumsum_bf16_ptr + (2 * CHUNK * CHUNK), cc_layout)
    sMbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), 8)
    sMbar_ptr = sMbar.iterator

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(sMbar_ptr, cutlass.Int32(1))
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    token_start = tile_idx * CHUNK

    gSrc_q = cute.local_tile(tma_tensor_q, (CHUNK, D), (None, None, None))
    gSrc_k = cute.local_tile(tma_tensor_k, (CHUNK, D), (None, None, None))
    gSrc_g = cute.local_tile(tma_tensor_g, (CHUNK, D), (None, None, None))
    tQs, tQg = cpasync.tma_partition(
        tma_atom_q,
        0,
        cute.make_layout(1),
        cute.group_modes(sQ, 0, 2),
        cute.group_modes(gSrc_q, 0, 2),
    )
    tKs, tKg = cpasync.tma_partition(
        tma_atom_k,
        0,
        cute.make_layout(1),
        cute.group_modes(sK, 0, 2),
        cute.group_modes(gSrc_k, 0, 2),
    )
    tGs, tGg = cpasync.tma_partition(
        tma_atom_g,
        0,
        cute.make_layout(1),
        cute.group_modes(sG_raw, 0, 2),
        cute.group_modes(gSrc_g, 0, 2),
    )

    gDst_inv = cute.local_tile(tma_tensor_ws_inv, (CHUNK, CHUNK), (None, None, None))
    tINVws_s, tINVws_g = cpasync.tma_partition(
        tma_atom_ws_inv,
        0,
        cute.make_layout(1),
        cute.group_modes(sINV_bf16, 0, 2),
        cute.group_modes(gDst_inv, 0, 2),
    )
    gDst_mqk = cute.local_tile(tma_tensor_ws_mqk, (CHUNK, CHUNK), (None, None, None))
    tMQKws_s, tMQKws_g = cpasync.tma_partition(
        tma_atom_ws_mqk,
        0,
        cute.make_layout(1),
        cute.group_modes(sMqk_bf16, 0, 2),
        cute.group_modes(gDst_mqk, 0, 2),
    )
    ws_slot = head_idx * TOTAL_TILES + tile_idx
    raw_copy_atom = cute.make_copy_atom(cpasync.CopyBulkS2GOp(), cutlass.BFloat16)
    raw_smem_layout = cute.make_layout((CHUNK * D,), stride=(1,))
    raw_gmem_layout = cute.make_layout(
        (CHUNK * D, TOTAL_TILES * H),
        stride=(1, CHUNK * D),
    )
    sQDws_raw = cute.make_tensor(s_q_decayed.iterator, raw_smem_layout)
    sKDws_raw = cute.make_tensor(s_k_decayed.iterator, raw_smem_layout)
    sKRws_raw = cute.make_tensor(s_k_restored.iterator, raw_smem_layout)
    gQDws_raw = cute.make_tensor(ws_qd.iterator, raw_gmem_layout)
    gKDws_raw = cute.make_tensor(ws_kd.iterator, raw_gmem_layout)
    kr_layout = cute.make_layout((CHUNK * D, TOTAL_TILES * H * 2), stride=(1, CHUNK * D))
    gKRws_raw = cute.make_tensor(ws_kr.iterator, kr_layout)
    s_low = smem.allocate_tensor(cutlass.BFloat16, kinter_qk_layout, 128)
    s_low_raw = cute.make_tensor(s_low.iterator, raw_smem_layout)
    s_low_zipped = cute.zipped_divide(s_low, (1, 2))

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(sMbar_ptr, cutlass.Int32(3 * CHUNK * D * 2))
        cute.copy(tma_atom_q, tQg[(None, tile_idx, 0, head_idx)], tQs[(None,)], tma_bar_ptr=sMbar_ptr)
        cute.copy(tma_atom_k, tKg[(None, tile_idx, 0, head_idx)], tKs[(None,)], tma_bar_ptr=sMbar_ptr)
        cute.copy(tma_atom_g, tGg[(None, tile_idx, 0, head_idx)], tGs[(None,)], tma_bar_ptr=sMbar_ptr)

    # Pre-compute per-row sigmoid(beta). beta is the original packed [T, H]
    # layout, so no host-side transpose is needed.
    if tidx < CHUNK:
        bv = cutlass.Float32(beta[(token_start + tidx) * H + head_idx])
        beta_value = cutlass.Float32(0.5) * (cute.tanh(bv * cutlass.Float32(0.5), fastmath=True) + cutlass.Float32(1.0))
        # Avoid cancellation in the negative tail of 1 + tanh(beta / 2).
        if bv < cutlass.Float32(-6.0):
            beta_value = cute.arch.rcp_approx(cutlass.Float32(1.0) + cute.exp(-bv, fastmath=True))
        sBetaSig[tidx] = beta_value
        ws_beta[(head_idx * TOTAL_TILES + tile_idx) * CHUNK + tidx] = beta_value

    a_log_exp = cute.exp(cutlass.Float32(a_log[head_idx]), fastmath=True)
    dt = cutlass.Float32(dt_bias[head_idx, tidx % 128])
    cute.arch.mbarrier_wait(sMbar_ptr, cutlass.Int32(0))

    if tidx < 128:
        col_c = tidx

        s = cutlass.Float32(0.0)
        for r in cutlass.range_constexpr(CHUNK):
            x = cutlass.Float32(sG_raw[r, col_c]) + dt
            x = a_log_exp * x
            # Match the local sigmoid in its central range. Avoid cancellation
            # in 1 + tanh(x/2) on the slow-decay negative tail.
            central = cutlass.Float32(0.5) * (cute.tanh(x * cutlass.Float32(0.5), fastmath=True) + cutlass.Float32(1.0))
            tail = cute.arch.rcp_approx(cutlass.Float32(1.0) + cute.exp(-x, fastmath=True))
            sig = central if x >= cutlass.Float32(-6.0) else tail
            s = s + cutlass.Float32(GATE_LOWER_BOUND) * sig
            sG_cumsum[r, col_c] = s
        factor = cute.exp(s, fastmath=True)
        s_log_decay[col_c] = s
        ws_gt[(head_idx * TOTAL_TILES + tile_idx) * D + col_c] = factor
    row = tidx // 16
    sQ_tile = cute.flat_divide(sQ, (1, 8))  # ((1,8), CHUNK, D//8)
    sK_tile = cute.flat_divide(sK, (1, 8))
    cb = tidx % 16
    sQ_my = sQ_tile[(None, None, row, cb)]
    sK_my = sK_tile[(None, None, row, cb)]
    r_q_bf = cute.make_rmem_tensor(cute.make_layout((1, 8)), cutlass.BFloat16)
    r_k_bf = cute.make_rmem_tensor(cute.make_layout((1, 8)), cutlass.BFloat16)
    cute.autovec_copy(sQ_my, r_q_bf)
    cute.autovec_copy(sK_my, r_k_bf)
    q_sq = cutlass.Float32(0.0)
    k_sq = cutlass.Float32(0.0)
    q_vals = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Float32)
    k_vals = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Float32)
    for j in cutlass.range_constexpr(8):
        qv = cutlass.Float32(r_q_bf[0, j])
        kv = cutlass.Float32(r_k_bf[0, j])
        q_vals[j] = qv
        k_vals[j] = kv
        q_sq = q_sq + qv * qv
        k_sq = k_sq + kv * kv
    q_sq = cute.arch.warp_reduction(q_sq, lambda a, b: a + b, threads_in_group=16)
    k_sq = cute.arch.warp_reduction(k_sq, lambda a, b: a + b, threads_in_group=16)
    q_inv = cute.rsqrt(q_sq + cutlass.Float32(1.0e-6), fastmath=True)
    k_inv = cute.rsqrt(k_sq + cutlass.Float32(1.0e-6), fastmath=True)
    if cb == 0:
        sN[row, 0] = q_inv
        sN[row, 1] = k_inv
    cute.arch.barrier()

    lane = tidx % 32
    warp_id = tidx // 32
    group = lane // 4
    t_in_group = lane % 4
    N_M: cutlass.Constexpr[int] = CHUNK // 8  # = 2
    N_N: cutlass.Constexpr[int] = D // 64  # = 2
    N_TILES: cutlass.Constexpr[int] = N_M * N_N  # = 4

    reg_g = cute.make_rmem_tensor(cute.make_layout((N_TILES, 2)), cutlass.Float32)
    reg_q = cute.make_rmem_tensor(cute.make_layout((N_TILES, 2)), cutlass.BFloat16)
    reg_k = cute.make_rmem_tensor(cute.make_layout((N_TILES, 2)), cutlass.BFloat16)
    reg_log_decay = cute.make_rmem_tensor(cute.make_layout((N_TILES, 2)), cutlass.Float32)
    sG_cumsum_zipped = cute.zipped_divide(sG_cumsum, (1, 2))
    sQ_zipped = cute.zipped_divide(sQ, (1, 2))
    sK_zipped = cute.zipped_divide(sK, (1, 2))
    s_log_decay_zipped = cute.zipped_divide(s_log_decay, (2,))
    for m_blk in cutlass.range_constexpr(0, CHUNK, 8):
        for n_blk in cutlass.range_constexpr(0, D, 64):
            tile_idx_d: cutlass.Constexpr[int] = (m_blk // 8) * N_N + (n_blk // 64)
            row = m_blk + ((warp_id + group) % 8)
            col = n_blk + group * 8 + t_in_group * 2
            cute.autovec_copy(sG_cumsum_zipped[None, (row, col // 2)], reg_g[tile_idx_d, None])
            cute.autovec_copy(sQ_zipped[None, (row, col // 2)], reg_q[tile_idx_d, None])
            cute.autovec_copy(sK_zipped[None, (row, col // 2)], reg_k[tile_idx_d, None])
            cute.autovec_copy(s_log_decay_zipped[None, col // 2], reg_log_decay[tile_idx_d, None])

    cute.arch.barrier()

    sQD16z = cute.zipped_divide(s_q_decayed, (1, 2))
    r_qd16 = cute.make_rmem_tensor(cute.make_layout((1, 2)), cutlass.BFloat16)
    sKD16z = cute.zipped_divide(s_k_decayed, (1, 2))
    r_kd16 = cute.make_rmem_tensor(cute.make_layout((1, 2)), cutlass.BFloat16)
    r_ki_pack = cute.make_rmem_tensor(cute.make_layout((1, 2)), cutlass.BFloat16)
    r_low = cute.make_rmem_tensor(cute.make_layout((1, 2)), cutlass.BFloat16)
    r_kr_pack = cute.make_rmem_tensor(cute.make_layout((1, 2)), cutlass.BFloat16)
    s_k_inv_zipped = cute.zipped_divide(s_k_inv, (1, 2))
    s_inv_lo_zipped = cute.zipped_divide(s_inv_lo, (1, 2))
    r_inv_lo = cute.make_rmem_tensor(cute.make_layout((1, 2)), cutlass.BFloat16)
    s_k_restored_zipped = cute.zipped_divide(s_k_restored, (1, 2))
    for m_blk in cutlass.range_constexpr(0, CHUNK, 8):
        for n_blk in cutlass.range_constexpr(0, D, 64):
            tile_idx_d: cutlass.Constexpr[int] = (m_blk // 8) * N_N + (n_blk // 64)
            row = m_blk + ((warp_id + group) % 8)
            col = n_blk + group * 8 + t_in_group * 2
            for v in cutlass.range_constexpr(2):
                vv: cutlass.Constexpr[int] = v
                gv = reg_g[tile_idx_d, vv]
                qv = cutlass.Float32(reg_q[tile_idx_d, vv]) * sN[row, 0]
                kv = cutlass.Float32(reg_k[tile_idx_d, vv]) * sN[row, 1]
                log_end = reg_log_decay[tile_idx_d, vv]
                exp_pos = cute.exp(gv, fastmath=True)
                # The safe gate and 16-token tile bound -gv by 80.
                inv_pos = cute.exp(-gv, fastmath=True)
                # The local products and the recurrence share one rounding
                # of the decayed Q and K, after normalization and scaling.
                r_qd16[0, vv] = cutlass.BFloat16(qv * exp_pos * cutlass.Float32(SCALE))
                r_kd16[0, vv] = cutlass.BFloat16(kv * exp_pos)
                r_ki_pack[0, vv] = cutlass.BFloat16(kv * inv_pos)
                r_inv_lo[0, vv] = cutlass.BFloat16(kv * inv_pos - cutlass.Float32(r_ki_pack[0, vv]))
                # The remaining log decay is nonpositive. Form it directly
                # to avoid multiplying a tiny key by a large reciprocal.
                restored = kv * cute.exp(log_end - gv, fastmath=True)
                r_kr_pack[0, vv] = cutlass.BFloat16(restored)
                r_low[0, vv] = cutlass.BFloat16(restored - cutlass.Float32(r_kr_pack[0, vv]))
            cute.autovec_copy(r_qd16, sQD16z[None, (row, col // 2)])
            cute.autovec_copy(r_kd16, sKD16z[None, (row, col // 2)])
            cute.autovec_copy(r_ki_pack, s_k_inv_zipped[None, (row, col // 2)])
            cute.autovec_copy(r_inv_lo, s_inv_lo_zipped[None, (row, col // 2)])
            cute.autovec_copy(r_low, s_low_zipped[None, (row, col // 2)])
            cute.autovec_copy(r_kr_pack, s_k_restored_zipped[None, (row, col // 2)])

    cute.arch.barrier()

    mma_atom_mask_mma = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    tiled_mma_mask_mma = cute.make_tiled_mma(
        mma_atom_mask_mma,
        atom_layout_mnk=(1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    warp_lane = tidx % 32
    thr_mma_mask_mma = tiled_mma_mask_mma.get_slice(warp_lane)

    copy_atom_AB_mask_mma = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        cutlass.BFloat16,
    )
    smem_tiled_copy_A_mask_mma = cute.make_tiled_copy_A(copy_atom_AB_mask_mma, tiled_mma_mask_mma)
    smem_tiled_copy_B_mask_mma = cute.make_tiled_copy_B(copy_atom_AB_mask_mma, tiled_mma_mask_mma)
    smem_thr_copy_A_mask_mma = smem_tiled_copy_A_mask_mma.get_slice(warp_lane)
    smem_thr_copy_B_mask_mma = smem_tiled_copy_B_mask_mma.get_slice(warp_lane)

    copy_atom_stsm_mask_mma = cute.make_copy_atom(
        warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2),
        cutlass.BFloat16,
    )
    smem_tiled_store_mask_mma = cute.make_tiled_copy_C_atom(copy_atom_stsm_mask_mma, tiled_mma_mask_mma)
    smem_thr_store_mask_mma = smem_tiled_store_mask_mma.get_slice(warp_lane)

    sB_tile = cute.flat_divide(s_k_inv, (CHUNK, 16))  # ((16,16), 1, D//16)
    inv_lo_tile = cute.flat_divide(s_inv_lo, (CHUNK, 16))
    sB_ref = sB_tile[None, None, 0, 0]

    if warp_idx == 0:
        sA_tile_l = cute.flat_divide(s_k_decayed, (CHUNK, 16))
        sA_ref_l = sA_tile_l[None, None, 0, 0]
        tCrA_l = thr_mma_mask_mma.make_fragment_A(thr_mma_mask_mma.partition_A(sA_ref_l))
        tCrB_l = thr_mma_mask_mma.make_fragment_B(thr_mma_mask_mma.partition_B(sB_ref))
        tCrC_l = thr_mma_mask_mma.make_fragment_C(tiled_mma_mask_mma.partition_shape_C((CHUNK, CHUNK)))
        tCrA_l_cv = smem_thr_copy_A_mask_mma.retile(tCrA_l)
        tCrB_l_cv = smem_thr_copy_B_mask_mma.retile(tCrB_l)

        tCrC_l.fill(0.0)
        for k_blk in cutlass.range_constexpr(D // 16):
            sA_k = sA_tile_l[None, None, 0, k_blk]
            sB_k = sB_tile[None, None, 0, k_blk]
            cute.copy(smem_tiled_copy_A_mask_mma, smem_thr_copy_A_mask_mma.partition_S(sA_k), tCrA_l_cv)
            cute.copy(smem_tiled_copy_B_mask_mma, smem_thr_copy_B_mask_mma.partition_S(sB_k), tCrB_l_cv)
            cute.gemm(tiled_mma_mask_mma, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            lo = inv_lo_tile[None, None, 0, k_blk]
            cute.copy(smem_tiled_copy_B_mask_mma, smem_thr_copy_B_mask_mma.partition_S(lo), tCrB_l_cv)
            cute.gemm(tiled_mma_mask_mma, tCrC_l, tCrA_l, tCrB_l, tCrC_l)

        # L mask fold: factor = float(m > n) * sigmoid(beta[m]).
        coord_Cl = cute.make_identity_tensor((CHUNK, CHUNK))
        tCcC_l = thr_mma_mask_mma.partition_C(coord_Cl)
        for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
            crd = tCcC_l[ii]
            m = crd[0]
            n = crd[1]
            keep = cutlass.Float32(1.0) if m > n else cutlass.Float32(0.0)
            tCrC_l[ii] = tCrC_l[ii] * keep * sBetaSig[m]

        for ii in cutlass.range_constexpr(cute.size(tCrC_l)):
            crd = tCcC_l[ii]
            sL_fp32[crd[0], crd[1]] = tCrC_l[ii]
    elif warp_idx == 1:
        sA_tile_m = cute.flat_divide(s_q_decayed, (CHUNK, 16))
        sA_ref_m = sA_tile_m[None, None, 0, 0]
        tCrA_m = thr_mma_mask_mma.make_fragment_A(thr_mma_mask_mma.partition_A(sA_ref_m))
        tCrB_m = thr_mma_mask_mma.make_fragment_B(thr_mma_mask_mma.partition_B(sB_ref))
        tCrC_m = thr_mma_mask_mma.make_fragment_C(tiled_mma_mask_mma.partition_shape_C((CHUNK, CHUNK)))
        tCrA_m_cv = smem_thr_copy_A_mask_mma.retile(tCrA_m)
        tCrB_m_cv = smem_thr_copy_B_mask_mma.retile(tCrB_m)

        tCrC_m.fill(0.0)
        for k_blk in cutlass.range_constexpr(D // 16):
            sA_k = sA_tile_m[None, None, 0, k_blk]
            sB_k = sB_tile[None, None, 0, k_blk]
            cute.copy(smem_tiled_copy_A_mask_mma, smem_thr_copy_A_mask_mma.partition_S(sA_k), tCrA_m_cv)
            cute.copy(smem_tiled_copy_B_mask_mma, smem_thr_copy_B_mask_mma.partition_S(sB_k), tCrB_m_cv)
            cute.gemm(tiled_mma_mask_mma, tCrC_m, tCrA_m, tCrB_m, tCrC_m)
            lo = inv_lo_tile[None, None, 0, k_blk]
            cute.copy(smem_tiled_copy_B_mask_mma, smem_thr_copy_B_mask_mma.partition_S(lo), tCrB_m_cv)
            cute.gemm(tiled_mma_mask_mma, tCrC_m, tCrA_m, tCrB_m, tCrC_m)

        # Mqk mask fold: factor = float(m >= n).
        coord_Cm = cute.make_identity_tensor((CHUNK, CHUNK))
        tCcC_m = thr_mma_mask_mma.partition_C(coord_Cm)
        for ii in cutlass.range_constexpr(cute.size(tCrC_m)):
            crd = tCcC_m[ii]
            m = crd[0]
            n = crd[1]
            keep = cutlass.Float32(1.0) if m >= n else cutlass.Float32(0.0)
            tCrC_m[ii] = tCrC_m[ii] * keep

        # Round the local readout like FlashKDA. Mqk never enters the state scan.
        tCrC_m_bf16 = cute.make_fragment_like(tCrC_m, cutlass.BFloat16)
        for ii in cutlass.range_constexpr(cute.size(tCrC_m)):
            tCrC_m_bf16[ii] = cutlass.BFloat16(tCrC_m[ii])
        cute.copy(
            smem_tiled_store_mask_mma,
            smem_thr_store_mask_mma.retile(tCrC_m_bf16),
            smem_thr_store_mask_mma.partition_D(sMqk_bf16),
        )
    cute.arch.barrier()

    if warp_idx == 0:
        _inv_fwd_subst_16(sL_fp32, sINV_bf16, tidx)
    elif warp_idx == 7:
        # K1 sees all the segment scores. The first tile of each map ranks
        # itself during the block solve, without any cross-CTA dependency.
        if tile_idx % segment_tiles == 0:
            _rank_map(ws_gt, TOTAL_TILES * H * D, (tile_idx // segment_tiles) * H + head_idx, tidx % 32)
    # Generic-proxy smem writes -> visible to the async proxy.
    cute.arch.fence_view_async_shared()
    cute.arch.barrier()

    # Store qd/kd/kr as K_INTER bytes. The inverse and local QK use TMA stores.
    # Raw workspace transport follows https://github.com/Itssshikhar/Flash-Flash-KDA
    if warp_idx == 0:
        # CuTeDSL 4.6.2+ elects the issuing lane inside cute.copy for bulk
        # atoms; wrapping these calls in another elect_one is invalid.
        cute.copy(raw_copy_atom, sQDws_raw, gQDws_raw[(None, ws_slot)])
        cute.copy(raw_copy_atom, sKDws_raw, gKDws_raw[(None, ws_slot)])
        strength = ws_gt[TOTAL_TILES * H * D + (tile_idx // segment_tiles) * H + head_idx]
        # Keep this predicate in sync with the load warp in scan.py.
        compact = strength > cutlass.Float32(MIN_LOG_DECAY)
        if (~compact) | ((tile_idx % segment_tiles) >= segment_tiles - TAIL_TILES):
            cute.copy(raw_copy_atom, s_low_raw, gKRws_raw[(None, ws_slot + TOTAL_TILES * H)])
        cute.copy(raw_copy_atom, sKRws_raw, gKRws_raw[(None, ws_slot)])
        with cute.arch.elect_one():
            cute.copy(tma_atom_ws_inv, tINVws_s[(None,)], tINVws_g[(None, 0, 0, ws_slot)])
            cute.copy(tma_atom_ws_mqk, tMQKws_s[(None,)], tMQKws_g[(None, 0, 0, ws_slot)])
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)


@cute.jit
def run_k1(
    q: cute.Tensor,
    k: cute.Tensor,
    g: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    ws_qd: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv: cute.Tensor,
    ws_mqk: cute.Tensor,
    ws_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    full_compensation: cutlass.Constexpr[bool],
    stream: cuda_drv.CUstream,
):

    qk = cute.make_layout((CHUNK, D), stride=(D, 1))
    load = cpasync.CopyBulkTensorTileG2SOp()
    store = cpasync.CopyBulkTensorTileS2GOp()
    tma_atom_q, tma_tensor_q = token_atom(q, load, H, qk)
    tma_atom_k, tma_tensor_k = token_atom(k, load, H, qk)
    tma_atom_g, tma_tensor_g = token_atom(g, load, H, qk)
    tma_atom_ws_inv, tma_tensor_ws_inv = matrix_atom(ws_inv, store, H, CHUNK)
    tma_atom_ws_mqk, tma_tensor_ws_mqk = matrix_atom(ws_mqk, store, H, CHUNK)

    smem_bytes = 28 * 1024  # Q/K storage is reused for the decayed pair.

    if cutlass.const_expr(not full_compensation):
        _score_segment_ends(g, a_log, dt_bias, ws_gt, H).launch(
            grid=(MAP_COUNT // H, H, 1), block=(256, 1, 1), smem=2048, stream=stream
        )
    relay_prepare_kernel(
        tma_atom_q,
        tma_tensor_q,
        tma_atom_k,
        tma_tensor_k,
        tma_atom_g,
        tma_tensor_g,
        tma_atom_ws_inv,
        tma_tensor_ws_inv,
        tma_atom_ws_mqk,
        tma_tensor_ws_mqk,
        ws_qd,
        ws_kd,
        ws_kr,
        a_log,
        dt_bias,
        beta,
        ws_gt,
        ws_beta,
        H,
    ).launch(
        grid=(TOTAL_TILES, H, 1),
        block=[THREADS_PER_CTA, 1, 1],
        smem=smem_bytes,
        stream=stream,
        min_blocks_per_mp=6,
    )


@lru_cache(maxsize=32)
def _compile_k1(device_index, heads, full_compensation):
    bf16, fp32 = cutlass.BFloat16, cutlass.Float32
    gate = make_fake_compact_tensor(bf16, (TOKENS, heads, D), stride_order=(2, 1, 0), assumed_align=16)
    dt_bias = make_fake_compact_tensor(fp32, (heads, D), stride_order=(1, 0), assumed_align=16)
    return cute.compile(
        run_k1,
        flat_tensor(bf16),  # q
        flat_tensor(bf16),  # k
        gate,
        flat_tensor(fp32),  # A_log
        dt_bias,
        flat_tensor(bf16),  # raw beta
        flat_tensor(bf16),  # decayed q
        flat_tensor(bf16),  # decayed k
        flat_tensor(bf16),  # restored k and residual
        flat_tensor(fp32),  # decay, scores and scan order
        flat_tensor(bf16),  # inverse
        flat_tensor(bf16),  # local qk
        flat_tensor(fp32),  # activated beta
        heads,
        full_compensation,
        make_fake_stream(),
        options="--enable-tvm-ffi --opt-level=3",
    )


def launch_k1(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: torch.Tensor,
    work: _TileBuffers,
    *,
    full_compensation: bool,
) -> None:
    """Fill the buffers shared by the segment scan and readout."""
    heads = q.size(2)
    compiled = _compile_k1(q.device.index, heads, full_compensation)
    compiled(
        q.view(-1),
        k.view(-1),
        g.view(TOKENS, heads, D),
        a_log,
        dt_bias,
        beta.view(-1),
        *work,
        current_stream(q.device),
    )
