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
SM80 (Ampere) CuteDSL port of FlashKDA K2 (Recurrence).

Produces workspace tensors consumed by subsequent stages.

Port of cula/ops/kda/sm90/k2.py: TMA staging and the 3-way warp-specialised
pipeline are replaced by one 128-thread CTA that walks a sequence's tiles with
cp.async loads into single-stage smem and plain barrier sync.  Workspace bytes
are loaded/stored with the same raw K_INTER image convention as K1/K2 sm90.
"""

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.warpgroup import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.kda.sm90._common import _stream_key, movm_t_b16

CHUNK: int = 16
D: int = 128
THREADS_PER_CTA: int = 128
# V-dimension tiling across CTAs: each CTA owns V_TILE output columns and the
# matching columns of the [K, V] state.  Tiled-MMA tile N is 32, so V_TILE
# must be a multiple of 32.
V_TILES: int = 4
V_TILE: int = D // V_TILES


def _make_state_smem_layout():
    if V_TILE % 64 == 0:
        atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
    else:
        assert V_TILE == 32
        atom = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 3),
            0,
            cute.make_layout((8, 32), stride=(32, 1)),
        )
    return cute.tile_to_shape(atom, (D, V_TILE), (0, 1))


def _make_kinter_qk_layout():
    atom = make_smem_layout_atom(SmemLayoutAtomKind.K_INTER, cutlass.BFloat16)
    return cute.tile_to_shape(atom, (CHUNK, D), order=(0, 1))


@cute.kernel
def k2_kernel(
    v: cute.Tensor,
    beta: cute.Tensor,
    ws_qd: cute.Tensor,
    ws_kd: cute.Tensor,
    ws_kr: cute.Tensor,
    ws_gt: cute.Tensor,
    ws_inv: cute.Tensor,
    ws_mqk: cute.Tensor,
    out: cute.Tensor,
    HV: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    cu_seqlens_tiles: cute.Tensor,
    seq_order: cute.Tensor,  # int32 [N]: launch-slot -> sequence/segment index
    v_tile_starts: cute.Tensor,
    v_tile_actual_lens: cute.Tensor,
    initial_state_g: cute.Tensor,  # flat fp32 [N*HV*D*D] gmem (layout per state_transposed)
    final_state_g: cute.Tensor,  # flat fp32 [N*HV*D*D] gmem (layout per state_transposed)
    has_initial_state: cutlass.Constexpr[bool],
    has_final_state: cutlass.Constexpr[bool],
    state_transposed: cutlass.Constexpr[bool],
    v_is_varlen: cutlass.Constexpr[bool],
):
    # Longest-first launch order: pure reordering — no math changes.
    seq_slot, head_idx, v_blk = cute.arch.block_idx()
    seq_idx = cutlass.Int32(seq_order[seq_slot])
    v0 = cutlass.Int32(v_blk * V_TILE)
    tidx, _, _ = cute.arch.thread_idx()

    smem = cutlass.utils.SmemAllocator()

    state_layout = _make_state_smem_layout()
    kinter_qk_layout = _make_kinter_qk_layout()
    v_layout = cute.make_layout((CHUNK, V_TILE), stride=(V_TILE, 1))
    cc_layout = cute.make_layout((CHUNK, CHUNK), stride=(CHUNK, 1))
    kr_mninter_atom = make_smem_layout_atom(SmemLayoutAtomKind.MN_INTER, cutlass.BFloat16)
    kr_t_layout = cute.tile_to_shape(kr_mninter_atom, (D, CHUNK), order=(1, 0))

    sV = smem.allocate_tensor(cutlass.BFloat16, v_layout, 128)
    sKd = smem.allocate_tensor(cutlass.BFloat16, kinter_qk_layout, 128)
    sQd = smem.allocate_tensor(cutlass.BFloat16, kinter_qk_layout, 128)
    sKr = smem.allocate_tensor(cutlass.BFloat16, kinter_qk_layout, 128)
    sINV = smem.allocate_tensor(cutlass.BFloat16, cc_layout, 128)
    sMqk = smem.allocate_tensor(cutlass.BFloat16, cc_layout, 128)
    sState = smem.allocate_tensor(cutlass.BFloat16, state_layout, 128)
    # FP32 recurrent accumulator; BF16 sState is only a per-tile MMA operand.
    state_acc_layout = cute.make_layout((D, V_TILE), stride=(V_TILE, 1))
    sState_acc = smem.allocate_tensor(cutlass.Float32, state_acc_layout, 128)
    sGt = smem.allocate_tensor(cutlass.Float32, cute.make_layout((D,), stride=(1,)), 128)
    sBeta = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((CHUNK,), stride=(1,)), 128)

    # Load initial_state -> sState_acc[K_in, V_local]
    if has_initial_state:
        # Promote before multiplying: N*HV*D*D exceeds signed 32-bit around
        # 2,049 one-token sequences at HV=64, D=128 (~8 GiB FP32 state).
        state_base = cutlass.Int64(seq_idx) * cutlass.Int64(HV * D * D) + cutlass.Int64(head_idx) * cutlass.Int64(D * D)
        v0_i64 = cutlass.Int64(v0)
        if state_transposed:
            if tidx < V_TILE:
                for k_in in cutlass.range_constexpr(D):
                    sState_acc[k_in, tidx] = cutlass.Float32(
                        initial_state_g[state_base + cutlass.Int64(k_in * D) + v0_i64 + cutlass.Int64(tidx)]
                    )
        else:
            if tidx < D:
                for v_l in cutlass.range_constexpr(V_TILE):
                    sState_acc[tidx, v_l] = cutlass.Float32(
                        initial_state_g[state_base + (v0_i64 + cutlass.Int64(v_l)) * cutlass.Int64(D) + cutlass.Int64(tidx)]
                    )
    else:
        if tidx < D:
            for v_l in cutlass.range_constexpr(V_TILE):
                sState_acc[tidx, v_l] = cutlass.Float32(0.0)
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
    smem_tiled_copy_B_T = cute.make_tiled_copy_B(copy_atom_B_T, tiled_mma)
    smem_thr_copy_B_T = smem_tiled_copy_B_T.get_slice(tidx)

    tiled_mma_state = cute.make_tiled_mma(
        mma_atom,
        atom_layout_mnk=(1, 4, 1),
        permutation_mnk=(16, 32, 16),
    )
    thr_mma_state = tiled_mma_state.get_slice(tidx)
    smem_tiled_copy_A_state = cute.make_tiled_copy_A(copy_atom_B_T, tiled_mma_state)
    smem_thr_copy_A_state = smem_tiled_copy_A_state.get_slice(tidx)

    sKd_tile = cute.flat_divide(sKd, (CHUNK, 16))
    sQd_tile = cute.flat_divide(sQd, (CHUNK, 16))
    # sState[K_in, D_out] transposed view for B-operand in Phase 1/4.
    sState_B_view = cute.make_tensor(sState.iterator, layout=cute.select(sState.layout, mode=[1, 0]))
    sState_tile = cute.flat_divide(sState_B_view, (V_TILE, 16))

    sKd_ref = sKd_tile[None, None, 0, 0]
    sQd_ref = sQd_tile[None, None, 0, 0]
    sState_ref = sState_tile[None, None, 0, 0]

    tCrKd = thr_mma.make_fragment_A(thr_mma.partition_A(sKd_ref))
    tCrQd = thr_mma.make_fragment_A(thr_mma.partition_A(sQd_ref))
    tCrState = thr_mma.make_fragment_B(thr_mma.partition_B(sState_ref))
    tCrU = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, V_TILE)))
    tCrOut = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, V_TILE)))
    tCcOut = thr_mma.partition_C(cute.make_identity_tensor((CHUNK, V_TILE)))

    tCrKd_cv = smem_thr_copy_A.retile(tCrKd)
    tCrQd_cv = smem_thr_copy_A.retile(tCrQd)
    tCrState_cv = smem_thr_copy_B_T.retile(tCrState)

    sMqk_tile = cute.flat_divide(sMqk, (CHUNK, CHUNK))
    sMqk_ref = sMqk_tile[None, None, 0, 0]
    tCrMqk = thr_mma.make_fragment_A(thr_mma.partition_A(sMqk_ref))
    tCrMqk_cv = smem_thr_copy_A.retile(tCrMqk)

    # State update: MN_INTER transposed view of sKr.
    sKr_T_view = cute.make_tensor(sKr.iterator, kr_t_layout)
    sKr_T_ref = cute.flat_divide(sKr_T_view, (V_TILE, CHUNK))[None, None, 0, 0]

    sKr_T_blk_for_frag = cute.flat_divide(sKr_T_view, (CHUNK, CHUNK))[None, None, 0, 0]
    tCrKrA_state_blk = thr_mma_state.make_fragment_A(thr_mma_state.partition_A(sKr_T_blk_for_frag))
    tCrKrA_state_blk_cv = smem_thr_copy_A_state.retile(tCrKrA_state_blk)
    tCrUpd_blk = thr_mma_state.make_fragment_C(tiled_mma_state.partition_shape_C((CHUNK, V_TILE)))
    sState_blk_tile = cute.flat_divide(sState_acc, (CHUNK, V_TILE))
    coord_state_blk = cute.make_identity_tensor((CHUNK, V_TILE))
    tCcState_blk = thr_mma_state.partition_C(coord_state_blk)

    tCrU_T = thr_mma.make_fragment_B(thr_mma.partition_B(sKr_T_ref))

    sINV_tile = cute.flat_divide(sINV, (CHUNK, CHUNK))
    sINV_ref = sINV_tile[None, None, 0, 0]
    tCrInv = thr_mma.make_fragment_A(thr_mma.partition_A(sINV_ref))
    tCrInv_cv = smem_thr_copy_A.retile(tCrInv)
    tCrU_post = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, V_TILE)))
    tCrU_T_post = cute.make_fragment_like(tCrU_T)
    tCrU_post_bf16 = cute.make_fragment_like(tCrU_post, cutlass.BFloat16)
    tCrU_pre_bf16 = cute.make_fragment_like(tCrU, cutlass.BFloat16)

    # cp.async: 128 threads, two 16-byte chunks (8 bf16) each per 16x128 tile.
    cp_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    vec8_layout = cute.make_layout((8,), stride=(1,))

    tile_base = cu_seqlens_tiles[seq_idx]
    t_tiles = cu_seqlens_tiles[seq_idx + 1] - tile_base  # dynamic tile count for this sequence

    for t in cutlass.range(t_tiles, unroll=1):
        tg = tile_base + t
        wt = head_idx * total_tiles + tg
        ts = cutlass.Int32(tg * CHUNK)
        actual_len = cutlass.Int32(CHUNK)
        if cutlass.const_expr(v_is_varlen):
            ts = v_tile_starts[tg]
            actual_len = v_tile_actual_lens[tg]

        # --- load tile into smem ---
        if actual_len == cutlass.Int32(CHUNK):
            THR_PER_ROW: cutlass.Constexpr[int] = V_TILE // 8
            if tidx < CHUNK * THR_PER_ROW:
                row_v = tidx // THR_PER_ROW
                c_off = v0 + (tidx % THR_PER_ROW) * 8
                v_src = cute.make_tensor(
                    (v.iterator + (ts + row_v) * cutlass.Int32(HV * D) + head_idx * cutlass.Int32(D) + c_off).align(16),
                    vec8_layout,
                )
                v_dst = cute.make_tensor(
                    (sV.iterator + row_v * cutlass.Int32(V_TILE) + (c_off - v0)).align(16),
                    vec8_layout,
                )
                cute.copy(cp_atom, v_src, v_dst)
        else:
            # Tail tile: bounds-checked scalar loads, zero past the sequence end.
            if tidx < V_TILE:
                for r in cutlass.range_constexpr(CHUNK):
                    if actual_len > cutlass.Int32(r):
                        sV[r, tidx] = v[ts + r, head_idx, v0 + tidx]
                    else:
                        sV[r, tidx] = cutlass.BFloat16(0.0)

        # Raw physical byte image of the K_INTER buffers (same bytes K1 wrote).
        qk_off = wt * cutlass.Int32(CHUNK * D)
        for p in cutlass.range_constexpr(2):
            lin = (tidx + cutlass.Int32(p * 128)) * cutlass.Int32(8)
            kd_src = cute.make_tensor((ws_kd.iterator + qk_off + lin).align(16), vec8_layout)
            qd_src = cute.make_tensor((ws_qd.iterator + qk_off + lin).align(16), vec8_layout)
            kr_src = cute.make_tensor((ws_kr.iterator + qk_off + lin).align(16), vec8_layout)
            kd_dst = cute.make_tensor((sKd.iterator + lin).align(16), vec8_layout)
            qd_dst = cute.make_tensor((sQd.iterator + lin).align(16), vec8_layout)
            kr_dst = cute.make_tensor((sKr.iterator + lin).align(16), vec8_layout)
            cute.copy(cp_atom, kd_src, kd_dst)
            cute.copy(cp_atom, qd_src, qd_dst)
            cute.copy(cp_atom, kr_src, kr_dst)
        cute.arch.cp_async_commit_group()

        cc_off = wt * cutlass.Int32(CHUNK * CHUNK)
        idx0 = tidx * 2
        for j in cutlass.range_constexpr(2):
            idx = idx0 + j
            sINV[idx // CHUNK, idx % CHUNK] = ws_inv[cc_off + idx]
            sMqk[idx // CHUNK, idx % CHUNK] = ws_mqk[cc_off + idx]
        if tidx < D:
            sGt[tidx] = ws_gt[wt * cutlass.Int32(D) + tidx]
        if tidx < CHUNK:
            sBeta[tidx] = beta[wt * cutlass.Int32(CHUNK) + tidx]

        # Materialize the BF16 MMA operand from the FP32 accumulator.
        if tidx < D:
            for v_l in cutlass.range_constexpr(V_TILE):
                sState[tidx, v_l] = cutlass.BFloat16(sState_acc[tidx, v_l])

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # --- compute one tile ---
        # kd @ state and qd @ state share the same state tile load.
        tCrU.fill(0.0)
        tCrOut.fill(0.0)
        for k in cutlass.range_constexpr(D // 16):
            sKd_k = sKd_tile[None, None, 0, k]
            sQd_k = sQd_tile[None, None, 0, k]
            sState_k = sState_tile[None, None, 0, k]
            cute.copy(smem_tiled_copy_B_T, smem_thr_copy_B_T.partition_S(sState_k), tCrState_cv)
            cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sKd_k), tCrKd_cv)
            cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sQd_k), tCrQd_cv)
            cute.gemm(tiled_mma, tCrU, tCrKd, tCrState, tCrU)
            cute.gemm(tiled_mma, tCrOut, tCrQd, tCrState, tCrOut)

        # sigmoid(beta) * (v - u_pre)
        lane_in_warp = tidx % 32
        Rrow0 = lane_in_warp // 4
        Rrow1 = Rrow0 + 8
        b0 = cutlass.Float32(sBeta[Rrow0])
        b1 = cutlass.Float32(sBeta[Rrow1])
        sig0 = cutlass.Float32(0.5) * (cute.tanh(b0 * cutlass.Float32(0.5), fastmath=True) + cutlass.Float32(1.0))
        sig1 = cutlass.Float32(0.5) * (cute.tanh(b1 * cutlass.Float32(0.5), fastmath=True) + cutlass.Float32(1.0))
        tCsV = thr_mma.partition_C(sV)
        for i in cutlass.range_constexpr(cute.size(tCrU)):
            ii: cutlass.Constexpr[int] = i
            sub_i: cutlass.Constexpr[int] = (ii % 4) // 2
            sig = sig0 if sub_i == 0 else sig1
            diff = cutlass.Float32(tCsV[ii]) - tCrU[ii]
            tCrU_pre_bf16[ii] = cutlass.BFloat16(diff * sig)
        tCrU_pre_u32 = cute.recast_tensor(tCrU_pre_bf16, dtype=cutlass.Int32)
        tCrU_T_u32 = cute.recast_tensor(tCrU_T, dtype=cutlass.Int32)
        for i in cutlass.range_constexpr(cute.size(tCrU_pre_u32)):
            ii: cutlass.Constexpr[int] = i
            tCrU_T_u32[ii] = movm_t_b16(cutlass.Int32(tCrU_pre_u32[ii]))

        # U_post = INV @ U_pre
        cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sINV_ref), tCrInv_cv)
        tCrU_post.fill(0.0)
        cute.gemm(tiled_mma, tCrU_post, tCrInv, tCrU_T, tCrU_post)
        for i in cutlass.range_constexpr(cute.size(tCrU_post)):
            ii: cutlass.Constexpr[int] = i
            tCrU_post_bf16[ii] = cutlass.BFloat16(tCrU_post[ii])
        tCrU_post_u32 = cute.recast_tensor(tCrU_post_bf16, dtype=cutlass.Int32)
        tCrU_T_post_u32 = cute.recast_tensor(tCrU_T_post, dtype=cutlass.Int32)
        for i in cutlass.range_constexpr(cute.size(tCrU_post_u32)):
            ii: cutlass.Constexpr[int] = i
            tCrU_T_post_u32[ii] = movm_t_b16(cutlass.Int32(tCrU_post_u32[ii]))

        # out += Mqk @ U_post
        cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sMqk_ref), tCrMqk_cv)
        cute.gemm(tiled_mma, tCrOut, tCrMqk, tCrU_T_post, tCrOut)

        # Direct fragment -> gmem store (clipped to actual_len in varlen).
        for i in cutlass.range_constexpr(cute.size(tCrOut)):
            ii: cutlass.Constexpr[int] = i
            crd = tCcOut[ii]
            m = crd[0]
            n = crd[1]
            if cutlass.const_expr(not v_is_varlen):
                out[ts + m, head_idx, v0 + n] = cutlass.BFloat16(tCrOut[ii])
            else:
                if m < actual_len:
                    out[ts + m, head_idx, v0 + n] = cutlass.BFloat16(tCrOut[ii])

        # State update: state = state*gt + kr^T @ U (blocked M-loop)
        sKr_T_blk_tile = cute.flat_divide(sKr_T_view, (CHUNK, CHUNK))
        M_BLOCKS: cutlass.Constexpr[int] = D // CHUNK
        for mi in cutlass.range_constexpr(M_BLOCKS):
            sKr_T_blk_s = sKr_T_blk_tile[None, None, mi, 0]
            cute.copy(
                smem_tiled_copy_A_state,
                smem_thr_copy_A_state.partition_S(sKr_T_blk_s),
                tCrKrA_state_blk_cv,
            )
            tCrUpd_blk.fill(0.0)
            cute.gemm(tiled_mma_state, tCrUpd_blk, tCrKrA_state_blk, tCrU_T_post, tCrUpd_blk)

            sState_blk = sState_blk_tile[None, None, mi, 0]
            tCsState_blk = thr_mma_state.partition_C(sState_blk)
            state_frag_blk = cute.make_fragment_like(tCsState_blk, cutlass.Float32)
            gt_frag_blk = cute.make_fragment_like(tCsState_blk, cutlass.Float32)
            m_off: cutlass.Constexpr[int] = mi * CHUNK
            for i in cutlass.range_constexpr(cute.size(state_frag_blk)):
                ii: cutlass.Constexpr[int] = i
                state_frag_blk[ii] = cutlass.Float32(tCsState_blk[ii])
                gt_frag_blk[ii] = sGt[m_off + tCcState_blk[ii][0]]
            for i in cutlass.range_constexpr(cute.size(tCrUpd_blk)):
                ii: cutlass.Constexpr[int] = i
                tCsState_blk[ii] = state_frag_blk[ii] * gt_frag_blk[ii] + cutlass.Float32(tCrUpd_blk[ii])
        cute.arch.barrier()

    if has_final_state:
        state_base_f = cutlass.Int64(seq_idx) * cutlass.Int64(HV * D * D) + cutlass.Int64(head_idx) * cutlass.Int64(D * D)
        v0_i64_f = cutlass.Int64(v0)
        if state_transposed:
            if tidx < V_TILE:
                for k_in in cutlass.range_constexpr(D):
                    final_state_g[state_base_f + cutlass.Int64(k_in * D) + v0_i64_f + cutlass.Int64(tidx)] = cutlass.Float32(
                        sState_acc[k_in, tidx]
                    )
        else:
            if tidx < D:
                for v_l in cutlass.range_constexpr(V_TILE):
                    final_state_g[state_base_f + (v0_i64_f + cutlass.Int64(v_l)) * cutlass.Int64(D) + cutlass.Int64(tidx)] = (
                        cutlass.Float32(sState_acc[tidx, v_l])
                    )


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
    cu_seqlens_tiles: cute.Tensor,
    seq_order: cute.Tensor,
    initial_state_g: cute.Tensor,  # flat fp32 [N*HV*D*D] or dummy [1]
    final_state_g: cute.Tensor,  # flat fp32 [N*HV*D*D] or dummy [1]
    v_tile_starts: cute.Tensor,
    v_tile_actual_lens: cute.Tensor,
    HV: cutlass.Constexpr[int],
    total_tiles: cutlass.Int32,
    O_T_total: cutlass.Int32,
    V_T_total: cutlass.Int32,
    N: cutlass.Int32,
    has_initial_state: cutlass.Constexpr[bool],
    has_final_state: cutlass.Constexpr[bool],
    state_transposed: cutlass.Constexpr[bool],
    v_is_varlen: cutlass.Constexpr[bool],
    stream: cuda_drv.CUstream,
):
    smem_bytes = (
        D * V_TILE * 2
        + D * V_TILE * 4
        + CHUNK * V_TILE * 2
        + 3 * (CHUNK * D * 2)
        + 2 * (CHUNK * CHUNK * 2)
        + D * 4
        + CHUNK * 2
        + 2048
    )

    k2_kernel(
        v,
        beta,
        ws_qd,
        ws_kd,
        ws_kr,
        ws_gt,
        ws_inv,
        ws_mqk,
        out,
        HV,
        total_tiles,
        cu_seqlens_tiles,
        seq_order,
        v_tile_starts,
        v_tile_actual_lens,
        initial_state_g,
        final_state_g,
        has_initial_state,
        has_final_state,
        state_transposed,
        v_is_varlen,
    ).launch(
        grid=(N, HV, V_TILES),
        block=[THREADS_PER_CTA, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


# Compile cache keyed on CONFIG ONLY — the per-batch shape dims
# (total_tiles, O_T_total, V_T_total, N) are dynamic cutlass.Int32, so one
# compiled kernel serves every batch shape.
_k2_kernel_cache: dict = {}
_DUMMY_FP32_CACHE: dict[tuple, torch.Tensor] = {}
_DUMMY_INT32_CACHE: dict[tuple, torch.Tensor] = {}
_CU_STREAM_CACHE: dict[int, object] = {}
_CU_STREAM_CACHE_MAXSIZE = 64
_DUMMY_CACHE_MAXSIZE = 64
_FIXED_CU_TILES_CACHE: dict[tuple, torch.Tensor] = {}
_FIXED_CU_TILES_CACHE_MAXSIZE = 64
_IDENTITY_ORDER_CACHE: dict[tuple, torch.Tensor] = {}
_IDENTITY_ORDER_CACHE_MAXSIZE = 64


def _compile_k2(HV, has_initial_state, has_final_state, state_transposed, v_is_varlen):
    # One sym_int per dynamic tensor extent; shape scalars are runtime Int32.
    sym_vt = cute.sym_int()  # V_T_total (v token extent)
    sym_ot = cute.sym_int()  # O_T_total (out token extent; differs from V in varlen)
    sym_qk = cute.sym_int()  # ws_qd/kd/kr  (total_tiles*HV*CHUNK*D)
    sym_cc = cute.sym_int()  # ws_inv/mqk   (total_tiles*HV*CHUNK*CHUNK)
    sym_gt = cute.sym_int()  # ws_gt        (total_tiles*HV*D)
    sym_bt = cute.sym_int()  # beta/ws_beta (total_tiles*CHUNK*HV)
    sym_cu = cute.sym_int()  # cu_seqlens_tiles (N+1)
    sym_so = cute.sym_int()  # seq_order (N) — own sym: length differs from cu_seqlens_tiles
    # init/final need separate syms: their runtime sizes differ when one is
    # the 1-element dummy, and tvm-ffi binds each sym to one value.
    sym_sti = cute.sym_int64()  # initial state flat (N*HV*D*D or 1)
    sym_stf = cute.sym_int64()  # final state flat (N*HV*D*D or 1)
    sym_vs = cute.sym_int()  # v_tile_starts (total_tiles or 1)
    sym_va = cute.sym_int()  # v_tile_actual_lens (total_tiles or 1)

    v_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_vt, HV, D), stride_order=(2, 1, 0), assumed_align=16)
    beta_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_bt,), assumed_align=16)
    ws_qd_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16)
    ws_kd_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16)
    ws_kr_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_qk,), assumed_align=16)
    ws_gt_fake = make_fake_compact_tensor(cutlass.Float32, (sym_gt,), assumed_align=16)
    ws_inv_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16)
    ws_mqk_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_cc,), assumed_align=16)
    out_fake = make_fake_compact_tensor(cutlass.BFloat16, (sym_ot, HV, D), stride_order=(2, 1, 0), assumed_align=16)
    cu_fake = make_fake_compact_tensor(cutlass.Int32, (sym_cu,), assumed_align=4)
    so_fake = make_fake_compact_tensor(cutlass.Int32, (sym_so,), assumed_align=4)
    init_fake = make_fake_compact_tensor(cutlass.Float32, (sym_sti,), assumed_align=16)
    final_fake = make_fake_compact_tensor(cutlass.Float32, (sym_stf,), assumed_align=16)
    vts_fake = make_fake_compact_tensor(cutlass.Int32, (sym_vs,), assumed_align=4)
    vtal_fake = make_fake_compact_tensor(cutlass.Int32, (sym_va,), assumed_align=4)
    stream_fake = make_fake_stream()

    return cute.compile(
        run_k2,
        v_fake,
        beta_fake,
        ws_qd_fake,
        ws_kd_fake,
        ws_kr_fake,
        ws_gt_fake,
        ws_inv_fake,
        ws_mqk_fake,
        out_fake,
        cu_fake,
        so_fake,
        init_fake,
        final_fake,
        vts_fake,
        vtal_fake,
        HV,  # Constexpr -> baked
        cutlass.Int32(1),  # total_tiles -> runtime (placeholder)
        cutlass.Int32(1),  # O_T_total
        cutlass.Int32(1),  # V_T_total
        cutlass.Int32(1),  # N
        has_initial_state,  # Constexpr
        has_final_state,  # Constexpr
        state_transposed,  # Constexpr
        v_is_varlen,  # Constexpr
        stream_fake,
        options="--enable-tvm-ffi --opt-level=3",
    )


def _get_compiled_k2(HV, has_initial_state, has_final_state, state_transposed, v_is_varlen, device):
    arch = torch.cuda.get_device_capability(device)
    key = (HV, has_initial_state, has_final_state, state_transposed, v_is_varlen, arch)
    cached = _k2_kernel_cache.get(key)
    if cached is None:
        with torch.cuda.device(device):
            cached = _compile_k2(HV, has_initial_state, has_final_state, state_transposed, v_is_varlen)
        _k2_kernel_cache[key] = cached
    return cached


def _get_current_custream():
    stream_ptr = int(torch.cuda.current_stream().cuda_stream)
    cached = _CU_STREAM_CACHE.get(stream_ptr)
    if cached is not None:
        return cached
    if len(_CU_STREAM_CACHE) >= _CU_STREAM_CACHE_MAXSIZE:
        _CU_STREAM_CACHE.pop(next(iter(_CU_STREAM_CACHE)))
    cached = cuda_drv.CUstream(stream_ptr)
    _CU_STREAM_CACHE[stream_ptr] = cached
    return cached


def _get_dummy_fp32(device: torch.device) -> torch.Tensor:
    key = _stream_key(device)
    cached = _DUMMY_FP32_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_DUMMY_FP32_CACHE) >= _DUMMY_CACHE_MAXSIZE:
        _DUMMY_FP32_CACHE.pop(next(iter(_DUMMY_FP32_CACHE)))
    cached = torch.zeros(1, dtype=torch.float32, device=device)
    _DUMMY_FP32_CACHE[key] = cached
    return cached


def _get_dummy_int32(device: torch.device) -> torch.Tensor:
    key = _stream_key(device)
    cached = _DUMMY_INT32_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_DUMMY_INT32_CACHE) >= _DUMMY_CACHE_MAXSIZE:
        _DUMMY_INT32_CACHE.pop(next(iter(_DUMMY_INT32_CACHE)))
    cached = torch.zeros(1, dtype=torch.int32, device=device)
    _DUMMY_INT32_CACHE[key] = cached
    return cached


def _get_identity_order(n: int, device: torch.device) -> torch.Tensor:
    """Cached identity launch order [0..n) for serial/uniform batches."""
    key = (n, _stream_key(device))
    cached = _IDENTITY_ORDER_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_IDENTITY_ORDER_CACHE) >= _IDENTITY_ORDER_CACHE_MAXSIZE:
        _IDENTITY_ORDER_CACHE.pop(next(iter(_IDENTITY_ORDER_CACHE)))
    cached = torch.arange(n, dtype=torch.int32, device=device)
    _IDENTITY_ORDER_CACHE[key] = cached
    return cached


def _get_fixed_cu_seqlens_tiles(B: int, t_tiles_per_seq: int, device: torch.device) -> torch.Tensor:
    """Cached [0, t, 2t, ..., B*t] tile offsets for the fixed-length path."""
    key = (B, t_tiles_per_seq, _stream_key(device))
    cached = _FIXED_CU_TILES_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_FIXED_CU_TILES_CACHE) >= _FIXED_CU_TILES_CACHE_MAXSIZE:
        _FIXED_CU_TILES_CACHE.pop(next(iter(_FIXED_CU_TILES_CACHE)))
    cached = torch.arange(
        0,
        (B + 1) * t_tiles_per_seq,
        t_tiles_per_seq,
        dtype=torch.int32,
        device=device,
    )
    _FIXED_CU_TILES_CACHE[key] = cached
    return cached


def launch_k2(
    v: torch.Tensor,
    beta: torch.Tensor,
    ws_qd: torch.Tensor,
    ws_kd: torch.Tensor,
    ws_kr: torch.Tensor,
    ws_gt: torch.Tensor,
    ws_inv: torch.Tensor,
    ws_mqk: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_tiles: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,  # [N, HV, V, K] fp32 bhvk
    final_state: torch.Tensor | None = None,  # [N, HV, V, K] fp32 bhvk (written in-place)
    state_transposed: bool = False,
    v_tile_starts: torch.Tensor | None = None,
    v_tile_actual_lens: torch.Tensor | None = None,
    seq_order: torch.Tensor | None = None,
) -> None:
    """Run K2 recurrence. Supports fixed-len and varlen inputs.

    state_transposed: False=[N,HV,V,K] (default), True=[N,HV,K,V].
    seq_order: optional int32 [N] launch-slot -> sequence index permutation
        (longest-first for ragged CP batches); None = identity.
    """
    B, T, HV, _ = v.shape
    V_T_total = B * T
    O_T_total = out.shape[0] * out.shape[1]
    v_is_varlen = v_tile_starts is not None
    if v_is_varlen:
        total_tiles = v_tile_starts.numel()
    else:
        O_T_total = V_T_total
        total_tiles = V_T_total // CHUNK
        dummy = _get_dummy_int32(v.device)
        v_tile_starts = dummy
        v_tile_actual_lens = dummy

    if cu_seqlens_tiles is None:
        cu_seqlens_tiles = _get_fixed_cu_seqlens_tiles(B, T // CHUNK, v.device)
        N_seqs = B
    else:
        N_seqs = cu_seqlens_tiles.numel() - 1

    has_initial_state_flag = initial_state is not None
    has_final_state_flag = final_state is not None

    _dummy = _get_dummy_fp32(v.device)
    if has_initial_state_flag:
        initial_state_fp32 = initial_state.reshape(-1)
    else:
        initial_state_fp32 = _dummy
    if has_final_state_flag:
        final_state_fp32 = final_state.reshape(-1)
    else:
        final_state_fp32 = _dummy

    if seq_order is None:
        seq_order = _get_identity_order(N_seqs, v.device)

    compiled_fn = _get_compiled_k2(
        HV,
        has_initial_state_flag,
        has_final_state_flag,
        state_transposed,
        v_is_varlen,
        v.device,
    )
    stream = _get_current_custream()
    compiled_fn(
        v.view(V_T_total, HV, D),
        beta,
        ws_qd,
        ws_kd,
        ws_kr,
        ws_gt,
        ws_inv,
        ws_mqk,
        out.view(O_T_total, HV, D),
        cu_seqlens_tiles,
        seq_order,
        initial_state_fp32,
        final_state_fp32,
        v_tile_starts,
        v_tile_actual_lens,
        total_tiles,
        O_T_total,
        V_T_total,
        N_seqs,
        stream,
    )
