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

"""Local 16-token Gram products shared by the two SM90 K1 kernels."""

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warp

CHUNK = 16
D = 128


@cute.jit
def k1_gram_16x128(
    tidx,
    warp_idx,
    s_k_decayed: cute.Tensor,
    s_q_decayed: cute.Tensor,
    s_k_inv: cute.Tensor,
    sBetaSig: cute.Tensor,
    sL_fp32: cute.Tensor,
    sMqk_bf16: cute.Tensor,
    s_inv_lo=None,
):
    """Warp 0 forms the strictly lower solve input, warp 1 the causal readout.

    K1 may supply the inverse-scaled key residual. Accumulate it immediately
    after each high fragment so the reduction order stays fixed. The regular
    kernel compiles out that second MMA. Both callers own the CTA barriers.
    """
    mma_atom = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(
        mma_atom,
        atom_layout_mnk=(1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    warp_lane = tidx % 32
    thr_mma = tiled_mma.get_slice(warp_lane)

    copy_atom_AB = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        cutlass.BFloat16,
    )
    smem_tiled_copy_A = cute.make_tiled_copy_A(copy_atom_AB, tiled_mma)
    smem_tiled_copy_B = cute.make_tiled_copy_B(copy_atom_AB, tiled_mma)
    smem_thr_copy_A = smem_tiled_copy_A.get_slice(warp_lane)
    smem_thr_copy_B = smem_tiled_copy_B.get_slice(warp_lane)

    copy_atom_stsm = cute.make_copy_atom(
        warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2),
        cutlass.BFloat16,
    )
    smem_tiled_store = cute.make_tiled_copy_C_atom(copy_atom_stsm, tiled_mma)
    smem_thr_store = smem_tiled_store.get_slice(warp_lane)

    sB_tile = cute.flat_divide(s_k_inv, (CHUNK, 16))  # ((16,16), 1, D//16)
    sB_ref = sB_tile[None, None, 0, 0]

    if warp_idx == 0:
        sA_tile_l = cute.flat_divide(s_k_decayed, (CHUNK, 16))
        sA_ref_l = sA_tile_l[None, None, 0, 0]
        tCrA_l = thr_mma.make_fragment_A(thr_mma.partition_A(sA_ref_l))
        tCrB_l = thr_mma.make_fragment_B(thr_mma.partition_B(sB_ref))
        tCrC_l = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, CHUNK)))
        tCrA_l_cv = smem_thr_copy_A.retile(tCrA_l)
        tCrB_l_cv = smem_thr_copy_B.retile(tCrB_l)

        tCrC_l.fill(0.0)
        for k_blk in cutlass.range_constexpr(D // 16):
            sA_k = sA_tile_l[None, None, 0, k_blk]
            sB_k = sB_tile[None, None, 0, k_blk]
            cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sA_k), tCrA_l_cv)
            cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sB_k), tCrB_l_cv)
            cute.gemm(tiled_mma, tCrC_l, tCrA_l, tCrB_l, tCrC_l)
            if cutlass.const_expr(s_inv_lo is not None):
                lo = cute.flat_divide(s_inv_lo, (CHUNK, 16))[None, None, 0, k_blk]
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(lo), tCrB_l_cv)
                cute.gemm(tiled_mma, tCrC_l, tCrA_l, tCrB_l, tCrC_l)

        # L mask fold: factor = float(m > n) * sigmoid(beta[m]).
        coord_Cl = cute.make_identity_tensor((CHUNK, CHUNK))
        tCcC_l = thr_mma.partition_C(coord_Cl)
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
        tCrA_m = thr_mma.make_fragment_A(thr_mma.partition_A(sA_ref_m))
        tCrB_m = thr_mma.make_fragment_B(thr_mma.partition_B(sB_ref))
        tCrC_m = thr_mma.make_fragment_C(tiled_mma.partition_shape_C((CHUNK, CHUNK)))
        tCrA_m_cv = smem_thr_copy_A.retile(tCrA_m)
        tCrB_m_cv = smem_thr_copy_B.retile(tCrB_m)

        tCrC_m.fill(0.0)
        for k_blk in cutlass.range_constexpr(D // 16):
            sA_k = sA_tile_m[None, None, 0, k_blk]
            sB_k = sB_tile[None, None, 0, k_blk]
            cute.copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(sA_k), tCrA_m_cv)
            cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(sB_k), tCrB_m_cv)
            cute.gemm(tiled_mma, tCrC_m, tCrA_m, tCrB_m, tCrC_m)
            if cutlass.const_expr(s_inv_lo is not None):
                lo = cute.flat_divide(s_inv_lo, (CHUNK, 16))[None, None, 0, k_blk]
                cute.copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(lo), tCrB_m_cv)
                cute.gemm(tiled_mma, tCrC_m, tCrA_m, tCrB_m, tCrC_m)

        # Mqk mask fold: factor = float(m >= n).
        coord_Cm = cute.make_identity_tensor((CHUNK, CHUNK))
        tCcC_m = thr_mma.partition_C(coord_Cm)
        for ii in cutlass.range_constexpr(cute.size(tCrC_m)):
            crd = tCcC_m[ii]
            m = crd[0]
            n = crd[1]
            keep = cutlass.Float32(1.0) if m >= n else cutlass.Float32(0.0)
            tCrC_m[ii] = tCrC_m[ii] * keep

        tCrC_m_bf16 = cute.make_fragment_like(tCrC_m, cutlass.BFloat16)
        for ii in cutlass.range_constexpr(cute.size(tCrC_m)):
            tCrC_m_bf16[ii] = cutlass.BFloat16(tCrC_m[ii])
        cute.copy(
            smem_tiled_store,
            smem_thr_store.retile(tCrC_m_bf16),
            smem_thr_store.partition_D(sMqk_bf16),
        )
