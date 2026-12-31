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
Read each segment in parallel from its computed entry state.

The recurrence stays in FP32 registers between tiles. The public plan
uses the affine carry for its final state and only reads outputs here.
"""

from functools import lru_cache

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.warpgroup import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.kda.sm90.relay._common import (
    current_stream,
    flat_tensor,
    load_and_decay_state,
    matrix_atom,
    partition_raw_workspace,
    token_atom,
    transpose_bf16,
    transpose_residual,
    value_layout,
    vector_atom,
)
from cula.ops.kda.sm90.relay.plan import CHUNK, TOTAL_TILES, D, _TileBuffers, tiles_per_segment

THREADS_PER_CTA = 192  # 128 compute (4 MMA warps) + 32 load + 32 store
LOAD_WARP_IDX = 4
STORE_WARP_IDX = 5
STAGES = 4
OUT_STAGES = 2


@cute.kernel
def relay_readout_kernel(
    tma_atom_v: cute.CopyAtom,
    tma_tensor_v: cute.Tensor,
    tma_atom_kd: cute.CopyAtom,
    tma_tensor_kd: cute.Tensor,
    tma_atom_qd: cute.CopyAtom,
    tma_tensor_qd: cute.Tensor,
    tma_atom_kr: cute.CopyAtom,
    tma_tensor_kr: cute.Tensor,
    tma_atom_inv: cute.CopyAtom,
    tma_tensor_inv: cute.Tensor,
    tma_atom_mqk: cute.CopyAtom,
    tma_tensor_mqk: cute.Tensor,
    tma_atom_out: cute.CopyAtom,
    tma_tensor_out: cute.Tensor,
    tma_atom_gt: cute.CopyAtom,
    tma_tensor_gt: cute.Tensor,
    tma_atom_beta: cute.CopyAtom,
    tma_tensor_beta: cute.Tensor,
    H: cutlass.Constexpr[int],
    entries: cute.Tensor,  # [segment, head, value, key] in FP32
    live_tiles: cutlass.Int32,
):
    # One CTA per (segment, head). Warps 0-3 update the state in registers.
    # Warp 4 feeds the input stages. Warp 5 drains the output stages.
    seg_idx, head_idx, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()

    cc_stage_layout = cute.make_layout((CHUNK, CHUNK, STAGES), stride=(CHUNK, 1, CHUNK * CHUNK))
    out_kinter_atom = make_smem_layout_atom(SmemLayoutAtomKind.K_INTER, cutlass.BFloat16)
    out_stage_layout = cute.tile_to_shape(out_kinter_atom, (CHUNK, 128, OUT_STAGES), order=(0, 1, 2))
    v_kinter_atom = make_smem_layout_atom(SmemLayoutAtomKind.K_INTER, cutlass.BFloat16)
    v_stage_layout = cute.tile_to_shape(v_kinter_atom, (CHUNK, 128, STAGES), order=(0, 1, 2))
    kd_stage_layout = cute.tile_to_shape(v_kinter_atom, (CHUNK, D, STAGES), order=(0, 1, 2))
    qd_stage_layout = cute.tile_to_shape(v_kinter_atom, (CHUNK, D, STAGES), order=(0, 1, 2))
    kr_stage_layout = cute.tile_to_shape(v_kinter_atom, (CHUNK, D, STAGES), order=(0, 1, 2))
    # MN_INTER transposed view of sKr for state update (same bytes, transposed swizzle).
    kr_mninter_atom = make_smem_layout_atom(SmemLayoutAtomKind.MN_INTER, cutlass.BFloat16)
    kr_t_stage_layout = cute.tile_to_shape(kr_mninter_atom, (D, CHUNK, STAGES), order=(1, 0, 2))

    sV = smem.allocate_tensor(cutlass.BFloat16, v_stage_layout, 128)
    sKd = smem.allocate_tensor(cutlass.BFloat16, kd_stage_layout, 128)
    sQd = smem.allocate_tensor(cutlass.BFloat16, qd_stage_layout, 128)
    sKr = smem.allocate_tensor(cutlass.BFloat16, kr_stage_layout, 128)
    sINV = smem.allocate_tensor(cutlass.BFloat16, cc_stage_layout, 128)
    sMqk = smem.allocate_tensor(cutlass.BFloat16, cc_stage_layout, 128)
    sOut = smem.allocate_tensor(cutlass.BFloat16, out_stage_layout, 128)
    sGt = smem.allocate_tensor(cutlass.Float32, cute.make_layout((D, 1, STAGES), stride=(1, D, D)), 128)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((CHUNK, 1, STAGES), stride=(1, 64, 64)), 128)
    sMbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((STAGES,)), 16)
    sMbar_ptr = sMbar.iterator
    sMbarE = smem.allocate_tensor(cutlass.Int64, cute.make_layout((STAGES,)), 16)
    sMbarE_ptr = sMbarE.iterator
    sMbarSF = smem.allocate_tensor(cutlass.Int64, cute.make_layout((OUT_STAGES,)), 16)
    sMbarSF_ptr = sMbarSF.iterator
    sMbarSE = smem.allocate_tensor(cutlass.Int64, cute.make_layout((OUT_STAGES,)), 16)
    sMbarSE_ptr = sMbarSE.iterator

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    if warp_idx == 0:
        with cute.arch.elect_one():
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(sMbar_ptr + cutlass.Int32(s), cutlass.Int32(1))
                cute.arch.mbarrier_init(sMbarE_ptr + cutlass.Int32(s), cutlass.Int32(4))
            for s in cutlass.range_constexpr(OUT_STAGES):
                cute.arch.mbarrier_init(sMbarSF_ptr + cutlass.Int32(s), cutlass.Int32(4))
                cute.arch.mbarrier_init(sMbarSE_ptr + cutlass.Int32(s), cutlass.Int32(1))
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    gSrc_v = cute.local_tile(tma_tensor_v, (CHUNK, 128), (None, None, None))
    tVs, tVg = cpasync.tma_partition(
        tma_atom_v,
        0,
        cute.make_layout(1),
        cute.group_modes(sV, 0, 2),
        cute.group_modes(gSrc_v, 0, 2),
    )
    # K1 stores the physical K_INTER byte image directly. Load through a plain
    # TMA view so the transaction participates in the input mbarrier without
    # reinterpreting or permuting those bytes.
    raw_qk_stage_layout = cute.make_layout((CHUNK, D, STAGES), stride=(D, 1, CHUNK * D))
    sKD_raw = cute.make_tensor(sKd.iterator, raw_qk_stage_layout)
    sQD_raw = cute.make_tensor(sQd.iterator, raw_qk_stage_layout)
    sKR_raw = cute.make_tensor(sKr.iterator, raw_qk_stage_layout)

    tKDs, tKDg = partition_raw_workspace(tma_atom_kd, tma_tensor_kd, sKD_raw)
    tQDs, tQDg = partition_raw_workspace(tma_atom_qd, tma_tensor_qd, sQD_raw)
    tKRs, tKRg = partition_raw_workspace(tma_atom_kr, tma_tensor_kr, sKR_raw)
    gSrc_inv = cute.local_tile(tma_tensor_inv, (CHUNK, CHUNK), (None, None, None))
    tIs, tIg = cpasync.tma_partition(
        tma_atom_inv,
        0,
        cute.make_layout(1),
        cute.group_modes(sINV, 0, 2),
        cute.group_modes(gSrc_inv, 0, 2),
    )
    gSrc_mqk = cute.local_tile(tma_tensor_mqk, (CHUNK, CHUNK), (None, None, None))
    tMs, tMg = cpasync.tma_partition(
        tma_atom_mqk,
        0,
        cute.make_layout(1),
        cute.group_modes(sMqk, 0, 2),
        cute.group_modes(gSrc_mqk, 0, 2),
    )
    gDst_o = cute.local_tile(tma_tensor_out, (CHUNK, 128), (None, None, None))
    tOs, tOg = cpasync.tma_partition(
        tma_atom_out,
        0,
        cute.make_layout(1),
        cute.group_modes(sOut, 0, 2),
        cute.group_modes(gDst_o, 0, 2),
    )
    gSrc_gt = cute.local_tile(tma_tensor_gt, (D, 1), (None, None, None))
    tGTs, tGTg = cpasync.tma_partition(
        tma_atom_gt,
        0,
        cute.make_layout(1),
        cute.group_modes(sGt, 0, 2),
        cute.group_modes(gSrc_gt, 0, 2),
    )
    gSrc_beta = cute.local_tile(tma_tensor_beta, (CHUNK, 1), (None, None, None))
    tBs, tBg = cpasync.tma_partition(
        tma_atom_beta,
        0,
        cute.make_layout(1),
        cute.group_modes(sBeta, 0, 2),
        cute.group_modes(gSrc_beta, 0, 2),
    )
    cute.arch.barrier()
    mma_atom = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(
        mma_atom,
        atom_layout_mnk=(1, 4, 1),
        permutation_mnk=(16, 32, 16),
    )
    thr_mma = tiled_mma.get_slice(tidx)

    copy_atom_AB = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        cutlass.BFloat16,
    )
    smem_tiled_copy_A = cute.make_tiled_copy_A(copy_atom_AB, tiled_mma)
    smem_thr_copy_A = smem_tiled_copy_A.get_slice(tidx)
    copy_atom_B_T = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
        cutlass.BFloat16,
    )

    copy_atom_stsm = cute.make_copy_atom(
        warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2),
        cutlass.BFloat16,
    )
    smem_tiled_store_C = cute.make_tiled_copy_C_atom(copy_atom_stsm, tiled_mma)
    smem_thr_store_C = smem_tiled_store_C.get_slice(tidx)

    tiled_mma_state = cute.make_tiled_mma(
        mma_atom,
        atom_layout_mnk=(1, 4, 1),
        permutation_mnk=(16, 32, 16),
    )
    thr_mma_state = tiled_mma_state.get_slice(tidx)
    smem_tiled_copy_A_state = cute.make_tiled_copy_A(copy_atom_B_T, tiled_mma_state)
    smem_thr_copy_A_state = smem_tiled_copy_A_state.get_slice(tidx)

    sKd_s0 = sKd[(None, None, 0)]
    sQd_s0 = sQd[(None, None, 0)]
    sKd_tile0 = cute.flat_divide(sKd_s0, (CHUNK, 16))
    sQd_tile0 = cute.flat_divide(sQd_s0, (CHUNK, 16))

    sKd_ref = sKd_tile0[None, None, 0, 0]
    sQd_ref = sQd_tile0[None, None, 0, 0]

    tCrKd = thr_mma.make_fragment_A(thr_mma.partition_A(sKd_ref))
    tCrQd = thr_mma.make_fragment_A(thr_mma.partition_A(sQd_ref))
    tCrU = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, 128)))
    tCrOut = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, 128)))

    tCrKd_cv = smem_thr_copy_A.retile(tCrKd)
    tCrQd_cv = smem_thr_copy_A.retile(tCrQd)

    sMqk_s0 = sMqk[(None, None, 0)]
    sMqk_tile0 = cute.flat_divide(sMqk_s0, (CHUNK, CHUNK))
    sMqk_ref = sMqk_tile0[None, None, 0, 0]
    tCrMqk = thr_mma.make_fragment_A(thr_mma.partition_A(sMqk_ref))
    tCrMqk_cv = smem_thr_copy_A.retile(tCrMqk)

    # State update: MN_INTER transposed view of sKr.
    sKr_T_view = cute.make_tensor(sKr.iterator, kr_t_stage_layout)
    sKr_T_view_s0 = sKr_T_view[(None, None, 0)]
    sKr_T_ref = cute.flat_divide(sKr_T_view_s0, (128, CHUNK))[None, None, 0, 0]

    tAcc = thr_mma_state.make_fragment_C(tiled_mma_state.partition_shape_C((D, 128)))
    tLoc = thr_mma_state.partition_C(cute.make_identity_tensor((D, 128)))
    tKrA = thr_mma_state.make_fragment_A(thr_mma_state.partition_A(sKr_T_view_s0))
    tKrA_cv = smem_thr_copy_A_state.retile(tKrA)
    # Entries are stored in VK order. The accumulator fragment is indexed by (key, value).
    if tidx < 128:
        base = (seg_idx * H + head_idx) * (D * D)
        for i in cutlass.range_constexpr(cute.size(tAcc)):
            ii: cutlass.Constexpr[int] = i
            row, col = tLoc[ii]
            tAcc[ii] = entries[base + col * D + row]
    cute.arch.barrier()

    tCrU_T = thr_mma.make_fragment_B(thr_mma.partition_B(sKr_T_ref))
    tCrState = cute.make_fragment_like(tCrU_T)

    sINV_s0 = sINV[(None, None, 0)]
    sINV_tile0 = cute.flat_divide(sINV_s0, (CHUNK, CHUNK))
    sINV_ref = sINV_tile0[None, None, 0, 0]
    tCrInv = thr_mma.make_fragment_A(thr_mma.partition_A(sINV_ref))
    tCrInv_cv = smem_thr_copy_A.retile(tCrInv)
    tCrU_post = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, 128)))
    tCrU_T_post = cute.make_fragment_like(tCrU_T)
    tCrU_post_bf16 = cute.make_fragment_like(tCrU_post, cutlass.BFloat16)
    tCrU_pre_bf16 = cute.make_fragment_like(tCrU, cutlass.BFloat16)

    t_tiles = cutlass.Int32(tiles_per_segment(H))
    tile_base = seg_idx * t_tiles
    remaining = live_tiles - tile_base
    t_tiles = remaining if remaining < t_tiles else t_tiles
    TMA_BYTES: cutlass.Constexpr[int] = 4 * CHUNK * D * 2 + 2 * CHUNK * CHUNK * 2 + D * 4 + CHUNK * 4

    if warp_idx == LOAD_WARP_IDX:
        s_dyn_l = cutlass.Int32(0)
        phase_emp = cutlass.Int32(1)
        for t in cutlass.range(t_tiles, unroll=1):
            cute.arch.mbarrier_wait(sMbarE_ptr + s_dyn_l, phase_emp)
            tg_l = tile_base + t
            wt_l = head_idx * TOTAL_TILES + tg_l
            bar_l = sMbar_ptr + s_dyn_l
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_l, cutlass.Int32(TMA_BYTES))
            cute.copy(tma_atom_v, tVg[(None, tg_l, 0, head_idx)], tVs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_kd, tKDg[(None, 0, 0, wt_l)], tKDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_qd, tQDg[(None, 0, 0, wt_l)], tQDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_kr, tKRg[(None, 0, 0, wt_l)], tKRs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_inv, tIg[(None, 0, 0, wt_l)], tIs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_mqk, tMg[(None, 0, 0, wt_l)], tMs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_gt, tGTg[(None, 0, 0, wt_l)], tGTs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_beta, tBg[(None, 0, 0, wt_l)], tBs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            s_dyn_l = s_dyn_l + cutlass.Int32(1)
            if s_dyn_l == cutlass.Int32(STAGES):
                s_dyn_l = cutlass.Int32(0)
                phase_emp = phase_emp ^ cutlass.Int32(1)
    elif warp_idx == STORE_WARP_IDX:
        s_out_s = cutlass.Int32(0)
        phase_sf = cutlass.Int32(0)
        for t in cutlass.range(t_tiles, unroll=1):
            cute.arch.mbarrier_wait(sMbarSF_ptr + s_out_s, phase_sf)
            t_g_s = tile_base + t
            cute.copy(tma_atom_out, tOs[(None, s_out_s)], tOg[(None, t_g_s, 0, head_idx)])
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(sMbarSE_ptr + s_out_s)
            s_out_s = s_out_s + cutlass.Int32(1)
            if s_out_s == cutlass.Int32(OUT_STAGES):
                s_out_s = cutlass.Int32(0)
                phase_sf = phase_sf ^ cutlass.Int32(1)
    else:
        phase_full = cutlass.Int32(0)
        s_dyn = cutlass.Int32(0)
        s_out = cutlass.Int32(0)
        phase_se = cutlass.Int32(1)

        for t in cutlass.range(t_tiles, unroll=1):
            sV_s = sV[(None, None, s_dyn)]
            sKd_tile = cute.flat_divide(sKd[(None, None, s_dyn)], (CHUNK, 16))
            sQd_tile = cute.flat_divide(sQd[(None, None, s_dyn)], (CHUNK, 16))
            sINV_ref_s = cute.flat_divide(sINV[(None, None, s_dyn)], (CHUNK, CHUNK))[None, None, 0, 0]
            sMqk_ref_s = cute.flat_divide(sMqk[(None, None, s_dyn)], (CHUNK, CHUNK))[None, None, 0, 0]
            sGt_s = sGt[(None, 0, s_dyn)]
            sBeta_s = sBeta[(None, 0, s_dyn)]

            cute.arch.mbarrier_wait(sMbar_ptr + s_dyn, phase_full)
            sKr_T_s = sKr_T_view[(None, None, s_dyn)]

            # kd @ state and qd @ state share the same state tile load.
            tCrU.fill(0.0)
            tCrOut.fill(0.0)
            for k in cutlass.range_constexpr(D // 16):
                sKd_k = sKd_tile[None, None, 0, k]
                sQd_k = sQd_tile[None, None, 0, k]
                load_and_decay_state(tAcc, tLoc, sGt_s, tCrState, k)
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sKd_k), tCrKd_cv)
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sQd_k), tCrQd_cv)
                cute.gemm(tiled_mma, tCrU, tCrKd, tCrState, tCrU)
                cute.gemm(tiled_mma, tCrOut, tCrQd, tCrState, tCrOut)

            # sigmoid(beta) * (v - u_pre)
            lane_in_warp = tidx % 32
            beta_row = lane_in_warp // 4
            beta_row_next = beta_row + 8
            sig0 = cutlass.Float32(sBeta_s[beta_row])
            sig1 = cutlass.Float32(sBeta_s[beta_row_next])
            tCsV = thr_mma.partition_C(sV_s)
            for i in cutlass.range_constexpr(cute.size(tCrU)):
                ii: cutlass.Constexpr[int] = i
                sub_i: cutlass.Constexpr[int] = (ii % 4) // 2
                sig = sig0 if sub_i == 0 else sig1
                diff = cutlass.Float32(tCsV[ii]) - tCrU[ii]
                tCrU_pre_bf16[ii] = cutlass.BFloat16(diff * sig)
                # Keep the contribution through the unit diagonal in FP32.
                tCrU_post[ii] = diff * sig - cutlass.Float32(tCrU_pre_bf16[ii])
            transpose_bf16(tCrU_pre_bf16, tCrU_T)

            # U_post = INV @ U_pre
            cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sINV_ref_s), tCrInv_cv)
            cute.gemm(tiled_mma, tCrU_post, tCrInv, tCrU_T, tCrU_post)
            for i in cutlass.range_constexpr(cute.size(tCrU_post)):
                ii: cutlass.Constexpr[int] = i
                tCrU_post_bf16[ii] = cutlass.BFloat16(tCrU_post[ii])
            transpose_bf16(tCrU_post_bf16, tCrU_T_post)

            # out += Mqk @ U_post
            cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sMqk_ref_s), tCrMqk_cv)
            cute.gemm(tiled_mma, tCrOut, tCrMqk, tCrU_T_post, tCrOut)
            # Strong corrections nearly cancel the state read. Recover the
            # rounded part of U for this product only. Keep the carry unchanged.
            low = transpose_residual(tCrU_post, tCrU_post_bf16, tCrU_T_post)
            cute.gemm(tiled_mma, tCrOut, tCrMqk, low, tCrOut)

            cute.arch.mbarrier_wait(sMbarSE_ptr + s_out, phase_se)
            sOut_s = sOut[(None, None, s_out)]
            tCrOut_bf16 = cute.make_fragment_like(tCrOut, cutlass.BFloat16)
            for i in cutlass.range_constexpr(cute.size(tCrOut)):
                tCrOut_bf16[i] = cutlass.BFloat16(tCrOut[i])
            cute.copy(
                smem_tiled_store_C,
                smem_thr_store_C.retile(tCrOut_bf16),
                smem_thr_store_C.partition_D(sOut_s),
            )

            # FP32 update using exactly one MMA contribution for each 16-token tile.
            cute.copy(smem_tiled_copy_A_state, smem_thr_copy_A_state.partition_S(sKr_T_s), tKrA_cv)
            cute.gemm(tiled_mma_state, tAcc, tKrA, tCrU_T_post, tAcc)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(sMbarSF_ptr + s_out)
                cute.arch.mbarrier_arrive(sMbarE_ptr + s_dyn)
            s_dyn = s_dyn + cutlass.Int32(1)
            if s_dyn == cutlass.Int32(STAGES):
                s_dyn = cutlass.Int32(0)
                phase_full = phase_full ^ cutlass.Int32(1)
            s_out = s_out + cutlass.Int32(1)
            if s_out == cutlass.Int32(OUT_STAGES):
                s_out = cutlass.Int32(0)
                phase_se = phase_se ^ cutlass.Int32(1)
    cute.arch.barrier()


@cute.jit
def run_k2(
    v: cute.Tensor,
    beta: cute.Tensor,
    ws_qd: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv: cute.Tensor,
    ws_mqk: cute.Tensor,
    out: cute.Tensor,
    entries: cute.Tensor,
    H: cutlass.Constexpr[int],
    stream: cuda_drv.CUstream,
):
    load = cpasync.CopyBulkTensorTileG2SOp()
    layout = value_layout()
    tma_atom_v, tma_tensor_v = token_atom(v, load, H, layout)
    tma_atom_out, tma_tensor_out = token_atom(out, cpasync.CopyBulkTensorTileS2GOp(), H, layout)
    tma_atom_kd, tma_tensor_kd = matrix_atom(ws_kd, load, H, D)
    tma_atom_qd, tma_tensor_qd = matrix_atom(ws_qd, load, H, D)
    # The second restored-key plane is consumed only by the scan.
    tma_atom_kr, tma_tensor_kr = matrix_atom(ws_kr, load, H, D)
    tma_atom_inv, tma_tensor_inv = matrix_atom(ws_inv, load, H, CHUNK)
    tma_atom_mqk, tma_tensor_mqk = matrix_atom(ws_mqk, load, H, CHUNK)
    tma_atom_gt, tma_tensor_gt = vector_atom(ws_gt, H, D, D)
    tma_atom_beta, tma_tensor_beta = vector_atom(beta, H, CHUNK, 64)

    smem_bytes = (
        STAGES * (4 * CHUNK * D * 2)
        + STAGES * 2 * (CHUNK * CHUNK * 2)
        + OUT_STAGES * (CHUNK * D * 2)
        + STAGES * (D * 4)
        + STAGES * (64 * 4)
        + (STAGES + OUT_STAGES) * 2 * 8
        + 2048
    )

    tiles = cute.ceil_div(out.shape[0], CHUNK)
    relay_readout_kernel(
        tma_atom_v,
        tma_tensor_v,
        tma_atom_kd,
        tma_tensor_kd,
        tma_atom_qd,
        tma_tensor_qd,
        tma_atom_kr,
        tma_tensor_kr,
        tma_atom_inv,
        tma_tensor_inv,
        tma_atom_mqk,
        tma_tensor_mqk,
        tma_atom_out,
        tma_tensor_out,
        tma_atom_gt,
        tma_tensor_gt,
        tma_atom_beta,
        tma_tensor_beta,
        H,
        entries,
        tiles,
    ).launch(
        grid=(cute.ceil_div(tiles, tiles_per_segment(H)), H, 1),
        block=[THREADS_PER_CTA, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


@lru_cache(maxsize=32)
def _compile_k2(device_index, heads):
    bf16, fp32 = cutlass.BFloat16, cutlass.Float32
    out = make_fake_compact_tensor(bf16, (cute.sym_int(), heads, D), stride_order=(2, 1, 0), assumed_align=16)
    return cute.compile(
        run_k2,
        flat_tensor(bf16),  # v
        flat_tensor(fp32),  # beta
        flat_tensor(bf16),  # decayed q
        flat_tensor(bf16),  # decayed k
        flat_tensor(bf16),  # restored k
        flat_tensor(fp32),  # decay
        flat_tensor(bf16),  # inverse
        flat_tensor(bf16),  # local qk
        out,
        flat_tensor(fp32),  # entries
        heads,
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def launch_k2(v: torch.Tensor, work: _TileBuffers, entries: torch.Tensor, out: torch.Tensor) -> None:
    """Read each segment independently from its FP32 entry state."""
    heads = v.size(2)
    compiled = _compile_k2(v.device.index, heads)
    compiled(
        v.view(-1),
        work.beta,
        work.q_decayed,
        work.k_decayed,
        work.k_restored,
        work.decay,
        work.inverse,
        work.local_qk,
        out.view(-1, heads, D),
        entries.view(-1),
        current_stream(v.device),
    )
