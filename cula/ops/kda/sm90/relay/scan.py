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


"""Build per-segment affine maps for the VK recurrence on SM90.

Each (segment, head) uses two independent CTAs. The first starts at zero
and reads V to compute B. The second starts at identity and omits V to
compute M. The carry applies S @ M + B in VK order. Each CTA has four
compute warps and one load warp.
"""

from functools import lru_cache

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.warpgroup import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.cute.runtime import make_fake_stream

from cula.ops.kda.sm90.relay._common import (
    current_stream,
    flat_tensor,
    load_and_decay_state,
    matrix_atom,
    partition_raw_workspace,
    token_atom,
    transpose_bf16,
    value_layout,
    vector_atom,
)
from cula.ops.kda.sm90.relay.plan import (
    CHUNK,
    MAP_COUNT,
    MIN_LOG_DECAY,
    TAIL_TILES,
    TOTAL_TILES,
    D,
    _TileBuffers,
    tiles_per_segment,
)

THREADS_PER_CTA = 160  # 4 MMA warps + 1 LOAD warp
LOAD_WARP_IDX = 4
STAGES = 4


@cute.jit
def _transpose_residual(update, high, transposed):
    """Recover the low BF16 part in the same MMA layout as the high part."""
    low = cute.make_fragment_like(high)
    for i in cutlass.range_constexpr(cute.size(low)):
        low[i] = cutlass.BFloat16(update[i] - cutlass.Float32(high[i]))
    result = cute.make_fragment_like(transposed)
    transpose_bf16(low, result)
    return result


@cute.kernel
def relay_prescan_kernel(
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
    decay: cute.Tensor,
    H: cutlass.Constexpr[int],
    t_tiles: cutlass.Int32,
    live_tiles: cutlass.Int32,
    b_state_g: cute.Tensor,  # flat fp32 [S*H*D*D] gmem, bhvk
    m_state_g: cute.Tensor,  # FP32 transition
):
    # Adjacent CTAs compute B and M for one (segment, head), longest scans first.
    # Warp 4 feeds four MMA warps. Only the B block loads V.
    # The physical order has no effect on the index written to global memory.
    block, _, _ = cute.arch.block_idx()
    kind = block % 2
    slot = cutlass.Int32(decay[TOTAL_TILES * H * D + MAP_COUNT + block // 2])
    seg_idx = slot // H
    head_idx = slot % H
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()

    cc_stage_layout = cute.make_layout((CHUNK, CHUNK, STAGES), stride=(CHUNK, 1, CHUNK * CHUNK))
    v_kinter_atom = make_smem_layout_atom(SmemLayoutAtomKind.K_INTER, cutlass.BFloat16)
    v_stage_layout = cute.tile_to_shape(v_kinter_atom, (CHUNK, D, STAGES), order=(0, 1, 2))
    kd_stage_layout = cute.tile_to_shape(v_kinter_atom, (CHUNK, D, STAGES), order=(0, 1, 2))
    kr_stage_layout = cute.tile_to_shape(v_kinter_atom, (CHUNK, D, STAGES), order=(0, 1, 2))
    kr_mninter_atom = make_smem_layout_atom(SmemLayoutAtomKind.MN_INTER, cutlass.BFloat16)
    kr_t_stage_layout = cute.tile_to_shape(kr_mninter_atom, (D, CHUNK, STAGES), order=(1, 0, 2))

    sV = smem.allocate_tensor(cutlass.BFloat16, v_stage_layout, 128)
    sKd = smem.allocate_tensor(cutlass.BFloat16, kd_stage_layout, 128)
    sLow = smem.allocate_tensor(cutlass.BFloat16, kr_stage_layout, 128)
    sKr = smem.allocate_tensor(cutlass.BFloat16, kr_stage_layout, 128)
    sINV = smem.allocate_tensor(cutlass.BFloat16, cc_stage_layout, 128)

    # B and M accumulate in FP32 registers. Only the MMA operands narrow to BF16.
    sGt = smem.allocate_tensor(cutlass.Float32, cute.make_layout((D, 1, STAGES), stride=(1, D, D)), 128)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((CHUNK, 1, STAGES), stride=(1, 64, 64)), 128)
    sMbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((STAGES,)), 16)
    sMbar_ptr = sMbar.iterator
    sMbarE = smem.allocate_tensor(cutlass.Int64, cute.make_layout((STAGES,)), 16)
    sMbarE_ptr = sMbarE.iterator

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    if warp_idx == 0:
        with cute.arch.elect_one():
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(sMbar_ptr + cutlass.Int32(s), cutlass.Int32(1))
                cute.arch.mbarrier_init(sMbarE_ptr + cutlass.Int32(s), cutlass.Int32(4))
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    gSrc_v = cute.local_tile(tma_tensor_v, (CHUNK, D), (None, None, None))
    tVs, tVg = cpasync.tma_partition(
        tma_atom_v,
        0,
        cute.make_layout(1),
        cute.group_modes(sV, 0, 2),
        cute.group_modes(gSrc_v, 0, 2),
    )
    # K1 stores the physical K_INTER byte image directly. Plain-layout TMA
    # restores those bytes while participating in the input transaction
    # barrier; raw cp.async.bulk copies can otherwise leave the wait pending.
    raw_qk_stage_layout = cute.make_layout((CHUNK, D, STAGES), stride=(D, 1, CHUNK * D))
    sKD_raw = cute.make_tensor(sKd.iterator, raw_qk_stage_layout)
    sLow_raw = cute.make_tensor(sLow.iterator, raw_qk_stage_layout)
    sKR_raw = cute.make_tensor(sKr.iterator, raw_qk_stage_layout)

    tKDs, tKDg = partition_raw_workspace(tma_atom_kd, tma_tensor_kd, sKD_raw)
    tLowS, tLowG = partition_raw_workspace(tma_atom_kr, tma_tensor_kr, sLow_raw)
    tKRs, tKRg = partition_raw_workspace(tma_atom_kr, tma_tensor_kr, sKR_raw)
    gSrc_inv = cute.local_tile(tma_tensor_inv, (CHUNK, CHUNK), (None, None, None))
    tIs, tIg = cpasync.tma_partition(
        tma_atom_inv,
        0,
        cute.make_layout(1),
        cute.group_modes(sINV, 0, 2),
        cute.group_modes(gSrc_inv, 0, 2),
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

    tiled_mma_state = cute.make_tiled_mma(
        mma_atom,
        atom_layout_mnk=(1, 4, 1),
        permutation_mnk=(16, 32, 16),
    )
    thr_mma_state = tiled_mma_state.get_slice(tidx)
    smem_tiled_copy_A_state = cute.make_tiled_copy_A(copy_atom_B_T, tiled_mma_state)
    smem_thr_copy_A_state = smem_tiled_copy_A_state.get_slice(tidx)

    sKd_s0 = sKd[(None, None, 0)]
    sKd_tile0 = cute.flat_divide(sKd_s0, (CHUNK, 16))

    sKd_ref = sKd_tile0[None, None, 0, 0]

    tCrKd = thr_mma.make_fragment_A(thr_mma.partition_A(sKd_ref))
    tCrU = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, D)))

    tCrKd_cv = smem_thr_copy_A.retile(tCrKd)

    # sKr transposed view (MN_INTER swizzle, aliased storage)
    sLow_T = cute.make_tensor(sLow.iterator, kr_t_stage_layout)
    sKr_T_view = cute.make_tensor(sKr.iterator, kr_t_stage_layout)
    sKr_T_view_s0 = sKr_T_view[(None, None, 0)]
    sKr_T_ref = cute.flat_divide(sKr_T_view_s0, (D, CHUNK))[None, None, 0, 0]

    # Use low-key × high-update, high-key × low-update, then high × high.
    # INV has unit diagonal, so add the input rounding residual to its product.
    # Each CTA keeps its own matrix (B or M) in registers for the full segment.
    tCrKrA_m = thr_mma_state.make_fragment_A(thr_mma_state.partition_A(sKr_T_view_s0))
    low_frag = cute.make_fragment_like(tCrKrA_m)
    low_cv = smem_thr_copy_A_state.retile(low_frag)
    tCrKrA_m_cv = smem_thr_copy_A_state.retile(tCrKrA_m)
    tCrMAcc = thr_mma_state.make_fragment_C(tiled_mma_state.partition_shape_C((D, D)))
    tCcM = thr_mma_state.partition_C(cute.make_identity_tensor((D, D)))
    if warp_idx < LOAD_WARP_IDX:
        for i in cutlass.range_constexpr(cute.size(tCrMAcc)):
            ii: cutlass.Constexpr[int] = i
            row, col = tCcM[ii]
            value = cutlass.Float32(1.0) if (row == col) & (kind == 1) else cutlass.Float32(0.0)
            tCrMAcc[ii] = value
    cute.arch.barrier()

    tCrU_T = thr_mma.make_fragment_B(thr_mma.partition_B(sKr_T_ref))
    tCrState = cute.make_fragment_like(tCrU_T)

    sINV_s0 = sINV[(None, None, 0)]
    sINV_tile0 = cute.flat_divide(sINV_s0, (CHUNK, CHUNK))
    sINV_ref = sINV_tile0[None, None, 0, 0]
    tCrInv = thr_mma.make_fragment_A(thr_mma.partition_A(sINV_ref))
    tCrInv_cv = smem_thr_copy_A.retile(tCrInv)
    tCrU_post = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, D)))
    tCrU_T_post = cute.make_fragment_like(tCrU_T)
    tCrU_post_bf16 = cute.make_fragment_like(tCrU_post, cutlass.BFloat16)
    tCrU_pre_bf16 = cute.make_fragment_like(tCrU, cutlass.BFloat16)

    tile_base = seg_idx * t_tiles
    remaining = live_tiles - tile_base
    t_tiles = remaining if remaining < t_tiles else t_tiles
    TMA_BYTES: cutlass.Constexpr[int] = 4 * CHUNK * D * 2 + CHUNK * CHUNK * 2 + D * 4 + CHUNK * 4

    strength = decay[TOTAL_TILES * H * D + slot]
    # Both CTAs use the same split. The load warp transfers the low key
    # plane only when the MMA warps will consume it.
    first_compensated = t_tiles - cutlass.Int32(TAIL_TILES) if strength > cutlass.Float32(MIN_LOG_DECAY) else cutlass.Int32(0)
    if warp_idx == LOAD_WARP_IDX:
        s_dyn_l = cutlass.Int32(0)
        phase_emp = cutlass.Int32(1)
        for t in cutlass.range(t_tiles, unroll=1):
            cute.arch.mbarrier_wait(sMbarE_ptr + s_dyn_l, phase_emp)
            tg_l = tile_base + t
            wt_l = head_idx * TOTAL_TILES + tg_l
            bar_l = sMbar_ptr + s_dyn_l
            skipped = cutlass.Int32(0) if t >= first_compensated else cutlass.Int32(1)
            expected = cutlass.Int32(TMA_BYTES) - (kind + skipped) * cutlass.Int32(CHUNK * D * 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_l, expected)
            if kind == 0:
                cute.copy(tma_atom_v, tVg[(None, tg_l, 0, head_idx)], tVs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_kd, tKDg[(None, 0, 0, wt_l)], tKDs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            if t >= first_compensated:
                cute.copy(tma_atom_kr, tLowG[(None, 0, 0, wt_l + TOTAL_TILES * H)], tLowS[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_kr, tKRg[(None, 0, 0, wt_l)], tKRs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_inv, tIg[(None, 0, 0, wt_l)], tIs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_gt, tGTg[(None, 0, 0, wt_l)], tGTs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            cute.copy(tma_atom_beta, tBg[(None, 0, 0, wt_l)], tBs[(None, s_dyn_l)], tma_bar_ptr=bar_l)
            s_dyn_l = s_dyn_l + cutlass.Int32(1)
            if s_dyn_l == cutlass.Int32(STAGES):
                s_dyn_l = cutlass.Int32(0)
                phase_emp = phase_emp ^ cutlass.Int32(1)
    else:
        phase_full = cutlass.Int32(0)
        s_dyn = cutlass.Int32(0)

        # Both maps use the same recurrence. The initial state supplies
        # either zero (B) or identity (M); only B reads values.
        for phase in cutlass.range_constexpr(2):
            start = cutlass.Int32(0)
            stop = first_compensated
            if cutlass.const_expr(phase == 1):
                start = first_compensated
                stop = t_tiles
            for t in cutlass.range(start, stop, unroll=1):
                sV_s = sV[(None, None, s_dyn)]
                sKd_tile = cute.flat_divide(sKd[(None, None, s_dyn)], (CHUNK, 16))
                sINV_ref_s = cute.flat_divide(sINV[(None, None, s_dyn)], (CHUNK, CHUNK))[None, None, 0, 0]
                sGt_s = sGt[(None, 0, s_dyn)]
                sBeta_s = sBeta[(None, 0, s_dyn)]

                cute.arch.mbarrier_wait(sMbar_ptr + s_dyn, phase_full)

                sKr_T_s = sKr_T_view[(None, None, s_dyn)]

                # sigmoid(beta) * (v - u_pre)
                lane_in_warp = tidx % 32
                beta_row = lane_in_warp // 4
                beta_row_next = beta_row + 8
                sig0 = cutlass.Float32(sBeta_s[beta_row])
                sig1 = cutlass.Float32(sBeta_s[beta_row_next])
                tCrU.fill(0.0)
                for k in cutlass.range_constexpr(D // 16):
                    sKd_k = sKd_tile[None, None, 0, k]
                    load_and_decay_state(tCrMAcc, tCcM, sGt_s, tCrState, k)
                    cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sKd_k), tCrKd_cv)
                    cute.gemm(tiled_mma, tCrU, tCrKd, tCrState, tCrU)
                tCsV = thr_mma.partition_C(sV_s)
                for i in cutlass.range_constexpr(cute.size(tCrU)):
                    ii: cutlass.Constexpr[int] = i
                    sub_i: cutlass.Constexpr[int] = (ii % 4) // 2
                    sig = sig0 if sub_i == 0 else sig1
                    rhs = cutlass.Float32(0.0)
                    if kind == 0:
                        rhs = cutlass.Float32(tCsV[ii])
                    diff = rhs - tCrU[ii]
                    tCrU_pre_bf16[ii] = cutlass.BFloat16(diff * sig)
                    tCrU_post[ii] = diff * sig - cutlass.Float32(tCrU_pre_bf16[ii])
                transpose_bf16(tCrU_pre_bf16, tCrU_T)

                # U_post = INV @ U_pre
                cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sINV_ref_s), tCrInv_cv)
                cute.gemm(tiled_mma, tCrU_post, tCrInv, tCrU_T, tCrU_post)
                for i in cutlass.range_constexpr(cute.size(tCrU_post)):
                    ii: cutlass.Constexpr[int] = i
                    tCrU_post_bf16[ii] = cutlass.BFloat16(tCrU_post[ii])
                transpose_bf16(tCrU_post_bf16, tCrU_T_post)

                if cutlass.const_expr(phase == 1):
                    cute.copy(smem_tiled_copy_A_state, smem_thr_copy_A_state.partition_S(sLow_T[(None, None, s_dyn)]), low_cv)
                    cute.gemm(tiled_mma_state, tCrMAcc, low_frag, tCrU_T_post, tCrMAcc)
                cute.copy(
                    smem_tiled_copy_A_state,
                    smem_thr_copy_A_state.partition_S(sKr_T_s),
                    tCrKrA_m_cv,
                )
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(sMbarE_ptr + s_dyn)
                if cutlass.const_expr(phase == 1):
                    low_update = _transpose_residual(tCrU_post, tCrU_post_bf16, tCrU_T_post)
                    cute.gemm(tiled_mma_state, tCrMAcc, tCrKrA_m, low_update, tCrMAcc)
                cute.gemm(tiled_mma_state, tCrMAcc, tCrKrA_m, tCrU_T_post, tCrMAcc)

                s_dyn = s_dyn + cutlass.Int32(1)
                if s_dyn == cutlass.Int32(STAGES):
                    s_dyn = cutlass.Int32(0)
                    phase_full = phase_full ^ cutlass.Int32(1)
    cute.arch.barrier()
    # B is VK. Store the full FP32 transition in its native, transposed
    # order for contiguous writes. Only the carry splits it into BF16 pairs.
    state_base_f = cutlass.Int32(seg_idx) * cutlass.Int32(H * D * D) + cutlass.Int32(head_idx) * cutlass.Int32(D * D)
    if warp_idx < LOAD_WARP_IDX:
        if kind == 0:
            for i in cutlass.range_constexpr(cute.size(tCrMAcc)):
                ii: cutlass.Constexpr[int] = i
                row, col = tCcM[ii]
                b_state_g[state_base_f + cutlass.Int32(col * D + row)] = tCrMAcc[ii]
        else:
            for i in cutlass.range_constexpr(cute.size(tCrMAcc)):
                ii: cutlass.Constexpr[int] = i
                row, col = tCcM[ii]
                m_state_g[state_base_f + cutlass.Int32(row * D + col)] = tCrMAcc[ii]


@cute.jit
def run_pre_scan(
    v: cute.Tensor,
    beta: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv: cute.Tensor,
    b_state_g: cute.Tensor,  # flat fp32 [S*H*D*D]
    m_state_g: cute.Tensor,  # FP32 transition
    H: cutlass.Constexpr[int],
    t_tiles: cutlass.Int32,  # Uniform loop bound supplied at launch.
    stream: cuda_drv.CUstream,
):
    load = cpasync.CopyBulkTensorTileG2SOp()
    tma_atom_v, tma_tensor_v = token_atom(v, load, H, value_layout())
    tma_atom_kd, tma_tensor_kd = matrix_atom(ws_kd, load, H, D)
    tma_atom_kr, tma_tensor_kr = matrix_atom(ws_kr, load, H, D, planes=2)
    tma_atom_inv, tma_tensor_inv = matrix_atom(ws_inv, load, H, CHUNK)
    tma_atom_gt, tma_tensor_gt = vector_atom(ws_gt, H, D, D)
    tma_atom_beta, tma_tensor_beta = vector_atom(beta, H, CHUNK, 64)

    smem_bytes = (
        STAGES * 4 * (CHUNK * D * 2)  # V, decayed key and both restored key planes.
        + STAGES * (CHUNK * CHUNK * 2)
        + STAGES * (D * 4)
        + STAGES * (64 * 4)
        + STAGES * 2 * 8  # Full and empty mbarriers.
        + 2048
    )

    tiles = cute.ceil_div(cute.size(v) // (H * D), CHUNK)
    relay_prescan_kernel(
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
        ws_gt,
        H,
        t_tiles,
        tiles,
        b_state_g,
        m_state_g,
    ).launch(
        grid=(2 * H * cute.ceil_div(tiles, tiles_per_segment(H)), 1, 1),
        block=[THREADS_PER_CTA, 1, 1],
        smem=smem_bytes,
        min_blocks_per_mp=2,
        stream=stream,
    )


@lru_cache(maxsize=32)
def _compile_pre_scan(device_index, heads):
    bf16, fp32 = cutlass.BFloat16, cutlass.Float32
    return cute.compile(
        run_pre_scan,
        flat_tensor(bf16),  # v
        flat_tensor(fp32),  # beta
        flat_tensor(bf16),  # decayed k
        flat_tensor(bf16),  # restored k and residual
        flat_tensor(fp32),  # decay, scores and scan order
        flat_tensor(bf16),  # inverse
        flat_tensor(fp32),  # bias
        flat_tensor(fp32),  # transposed transition
        heads,
        cutlass.Int32(1),  # Runtime t_tiles placeholder for the FFI signature.
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def launch_pre_scan(v: torch.Tensor, work: _TileBuffers, bias: torch.Tensor, transition: torch.Tensor) -> None:
    """Compute both FP32 maps using the launch order stored by K1."""
    # Pass one uniform loop bound. K1 already placed the launch order beside the decay scores.
    heads = v.size(2)
    compiled = _compile_pre_scan(v.device.index, heads)
    compiled(
        v.view(-1),
        work.beta,
        work.k_decayed,
        work.k_restored,
        work.decay,
        work.inverse,
        bias.view(-1),
        transition.view(-1),
        tiles_per_segment(heads),
        current_stream(v.device),
    )
