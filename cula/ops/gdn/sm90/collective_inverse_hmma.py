# Copyright 2025-2026 FlashInfer team.
# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warp


@cute.jit
def select_tensor_10(t: cute.Tensor) -> cute.Tensor:
    """Swap the first two modes of a tensor without changing its storage."""

    return cute.make_tensor(
        t.iterator.align(t.iterator.max_alignment),
        cute.make_layout(
            (t.layout.shape[1], t.layout.shape[0]) + t.layout.shape[2:],
            stride=(t.layout.stride[1], t.layout.stride[0]) + t.layout.stride[2:],
        ),
    )


class SM80:
    """Fragment-layout helpers for the HMMA inverse collective."""

    @staticmethod
    @cute.jit
    def convert_c_layout_to_a_layout(c_layout, tiled_mma):
        c_frag_atom_size = cute.size(c_layout, mode=[0])
        a_frag_atom_size = cute.size(tiled_mma.tv_layout_A, mode=[1])
        ratio = a_frag_atom_size // c_frag_atom_size
        if cutlass.const_expr(ratio == 1):
            return c_layout

        divided = cute.logical_divide(c_layout, (None, None, ratio))
        frag_layout = cute.flatten(
            cute.make_layout(
                (divided.shape[0], divided.shape[2][0]),
                stride=(divided.stride[0], divided.stride[2][0]),
            ),
        )
        return cute.make_layout(
            (frag_layout.shape, divided.shape[1], divided.shape[2][1]),
            stride=(
                frag_layout.stride,
                divided.stride[1],
                divided.stride[2][1],
            ),
        )

    @staticmethod
    @cute.jit
    def make_acc_into_op(acc: cute.Tensor, tiled_mma, dtype) -> cute.Tensor:
        operand = cute.make_fragment_like(
            SM80.convert_c_layout_to_a_layout(acc.layout, tiled_mma),
            dtype,
        )
        operand_as_acc = cute.make_tensor(operand.iterator, acc.layout)
        operand_as_acc.store(acc.load().to(dtype))
        return operand


# ─── CollectiveInverse ───────────────────────────────────────────────────────
# Inverts a 64×64 lower-triangular smem matrix in-place (I + lower_tril(K)).
# Warp group: 128 threads (4 warps). Layout of sT: (64,64) row-major.


class CollectiveInverse:
    def __init__(
        self,
        garbage_filled_diagonal: bool = True,
        garbage_filled_upper_triangular: bool = False,
    ):
        self.garbage_filled_diagonal = garbage_filled_diagonal
        self.garbage_filled_upper_triangular = garbage_filled_upper_triangular

    # ── Level 1: NxN Gauss elimination on diagonal blocks ───────────────────────

    @cute.jit
    def compute_diagonal_block_inverse(
        self,
        diagonal: cute.Tensor,
        mat: cute.Tensor,
        tid_in_group: cutlass.Int32,
        block_size: cutlass.Constexpr,
    ):
        """Read the FP32 seed and publish its inverse to the BF16 matrix.

        One row is assigned to each participating thread.
        """
        shuffle_mask = (block_size - 1) | ((32 - block_size) << 8)

        # Each 8-lane subgroup reads one 16-byte row per lane in each
        # parity plane. Rebuild the logical column order in registers.
        assert block_size == 8
        load4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128)
        frag = cute.make_rmem_tensor(block_size, cutlass.Float32)
        for parity in cutlass.range_constexpr(2):
            src = diagonal[tid_in_group, None, parity]
            vec = cute.make_rmem_tensor(4, cutlass.Float32)
            cute.copy(load4, cute.make_tensor(src.iterator.align(16), src.layout), vec)
            for pair in cutlass.range_constexpr(4):
                frag[2 * pair + parity] = vec[pair]
        for j in cutlass.range_constexpr(block_size):
            if cutlass.const_expr(self.garbage_filled_diagonal or self.garbage_filled_upper_triangular):
                if tid_in_group == cutlass.Int32(j):
                    frag[j] = cutlass.Float32(1.0)
                elif tid_in_group < cutlass.Int32(j):
                    frag[j] = cutlass.Float32(0.0)

        # Gaussian elimination: row-reduce to produce inv(I + lower_tril(K))
        for src_row in cutlass.range_constexpr(block_size - 1):
            row_scale = -frag[src_row]
            for i in cutlass.range_constexpr(src_row):
                src_val = cute.arch.shuffle_sync(frag[i], cutlass.Int32(src_row), mask=0x0000FFFF, mask_and_clamp=shuffle_mask)
                if tid_in_group > cutlass.Int32(src_row):
                    frag[i] = frag[i] + row_scale * src_val
            if tid_in_group > cutlass.Int32(src_row):
                frag[src_row] = row_scale

        row_out = cute.make_rmem_tensor(block_size, cutlass.BFloat16)
        row_out.store(frag.load().to(cutlass.BFloat16))
        cute.autovec_copy(row_out, mat[tid_in_group, None])

    # ── Level 2: 8×8 blocks → 16×16 blockwise inverse ───────────────────────────
    # 8×8-to-16×16 blockwise merge (row-major path).
    # Called by all 32 threads of one warp.
    # mat: (16, 16) smem slice (one 16×16 diagonal block).

    @cute.jit
    def blockwise_8x8_to_16x16(self, mat: cute.Tensor):
        lane_id = cute.arch.lane_idx()

        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 8)),
            (1, 1, 1),
            permutation_mnk=(16, 8, 8),
        )

        mat_2x2 = cute.flat_divide(mat, (8, 8))
        sDinv = mat_2x2[None, None, 1, 1]
        sC = select_tensor_10(mat_2x2[None, None, 1, 0])
        sAinv = select_tensor_10(mat_2x2[None, None, 0, 0])
        sO = mat_2x2[None, None, 1, 0]

        # Broadcast sDinv (8,8) → (16,8) by stride-0 on the extra M dimension
        sDinv_bcast = cute.make_tensor(
            sDinv.iterator,
            cute.make_layout(
                ((cute.size(sDinv, mode=[0]), 2), cute.size(sDinv, mode=[1])),
                stride=((sDinv.layout.stride[0], 0), sDinv.layout.stride[1]),
            ),
        )
        sO_bcast = cute.make_tensor(
            sO.iterator,
            cute.make_layout(
                ((cute.size(sO, mode=[0]), 2), cute.size(sO, mode=[1])),
                stride=((sO.layout.stride[0], 0), sO.layout.stride[1]),
            ),
        )

        thr_mma = tiled_mma.get_slice(lane_id)
        tOrDinv = thr_mma.make_fragment_A(thr_mma.partition_A(sDinv_bcast))
        tOrC = thr_mma.make_fragment_B(thr_mma.partition_B(sC))
        tOrAinv = thr_mma.make_fragment_B(thr_mma.partition_B(sAinv))
        tDCrDC = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 8)), cutlass.Float32)
        tOrO = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 8)), cutlass.Float32)

        # Row-major copy atoms: A→LdMatrix_N, B→LdMatrix_T, C→StMatrix_N
        dinv_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=1), cutlass.BFloat16)
        b_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=1), cutlass.BFloat16)
        o_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(transpose=False, num_matrices=1), cutlass.BFloat16)

        D_tiled_copy = cute.make_tiled_copy_A(dinv_atom, tiled_mma)
        C_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        A_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        O_tiled_copy = cute.make_tiled_copy_C(o_atom, tiled_mma)

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_copy = O_tiled_copy.get_slice(lane_id)

        tOsDinv = D_thr_copy.partition_S(sDinv_bcast)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv)
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv)
        tOsO = O_thr_copy.partition_D(sO_bcast)
        tOrO_bf16 = cute.make_fragment_like(tOrO, cutlass.BFloat16)
        tOrO_cv = O_thr_copy.retile(tOrO_bf16)

        # ── Step 1: tDCrDC = -inv(D) @ C ─────────────────────────────────────────
        # Load only the first MMA_M slice of D_inv (rows 0-7 of the 16-row broadcast).
        # Hoist inv(A) load before Step 1 HMMA to hide LdMatrix latency.
        cute.copy(D_tiled_copy, tOsDinv[None, None, 0], tOrDinv_cv[None, None, 0])
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
        tDCrDC.fill(0.0)
        cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)
        for i in cutlass.range_constexpr(cute.size(tDCrDC)):
            tDCrDC[i] = -tDCrDC[i]

        # ── Step 2: tOrO = tDCrDC @ inv(A) ───────────────────────────────────────
        tOrDC = SM80.make_acc_into_op(tDCrDC, tiled_mma, cutlass.BFloat16)

        tOrO.fill(0.0)
        cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

        # ── Write output (first MMA_M slice → sO rows 0-7) ───────────────────────
        tOrO_bf16.store(tOrO.load().to(cutlass.BFloat16))
        cute.copy(O_tiled_copy, tOrO_cv[None, None, 0], tOsO[None, None, 0])

    # ── Level 3: 16×16 blocks → 32×32 blockwise inverse ─────────────────────────
    # One warp per diagonal block, selected by run_cross_warp.
    # mat: (32, 32) smem slice.

    @cute.jit
    def blockwise_16x16_to_32x32(self, mat: cute.Tensor):
        lane_id = cute.arch.lane_idx()

        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 16, 16),
        )

        mat_2x2 = cute.flat_divide(mat, (16, 16))
        sDinv = mat_2x2[None, None, 1, 1]
        sC = select_tensor_10(mat_2x2[None, None, 1, 0])
        sAinv = select_tensor_10(mat_2x2[None, None, 0, 0])
        sO = mat_2x2[None, None, 1, 0]

        thr_mma = tiled_mma.get_slice(lane_id)
        tOrDinv = thr_mma.make_fragment_A(thr_mma.partition_A(sDinv))
        tOrC = thr_mma.make_fragment_B(thr_mma.partition_B(sC))
        tOrAinv = thr_mma.make_fragment_B(thr_mma.partition_B(sAinv))
        tDCrDC = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 16)), cutlass.Float32)
        tOrO = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 16)), cutlass.Float32)

        dinv_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), cutlass.BFloat16)
        b_atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), cutlass.BFloat16)
        o_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2), cutlass.BFloat16)

        D_tiled_copy = cute.make_tiled_copy_A(dinv_atom, tiled_mma)
        C_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        A_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        O_tiled_copy = cute.make_tiled_copy_C(o_atom, tiled_mma)

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_copy = O_tiled_copy.get_slice(lane_id)

        tOsDinv = D_thr_copy.partition_S(sDinv)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv)
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv)
        tOsO = O_thr_copy.partition_D(sO)
        tOrO_bf16 = cute.make_fragment_like(tOrO, cutlass.BFloat16)
        tOrO_cv = O_thr_copy.retile(tOrO_bf16)

        # ── Step 1: tDCrDC = -inv(D) @ C ─────────────────────────────────────────
        # Hoist inv(A) load before Step 1 HMMA to hide LdMatrix latency.
        cute.copy(D_tiled_copy, tOsDinv, tOrDinv_cv)
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
        tDCrDC.fill(0.0)
        cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)
        for i in cutlass.range_constexpr(cute.size(tDCrDC)):
            tDCrDC[i] = -tDCrDC[i]

        # ── Step 2: tOrO = tDCrDC @ inv(A) ───────────────────────────────────────
        tOrDC = SM80.make_acc_into_op(tDCrDC, tiled_mma, cutlass.BFloat16)

        tOrO.fill(0.0)
        cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

        tOrO_bf16.store(tOrO.load().to(cutlass.BFloat16))
        cute.copy(O_tiled_copy, tOrO_cv, tOsO)

    # ── Level 4: 32×32 blocks → 64×64 blockwise inverse ─────────────────────────
    # Called by all 4 warps (128 threads).
    # sT: (64, 64) smem tensor (the full matrix).

    @cute.jit
    def _load_a16(self, tile: cute.Tensor, tiled_mma) -> cute.Tensor:
        lane = cute.arch.lane_idx()
        thr = tiled_mma.get_slice(lane)
        frag = thr.make_fragment_A(thr.partition_A(tile))
        atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
        copy = cute.make_tiled_copy_A(atom, tiled_mma)
        part = copy.get_slice(lane)
        cute.copy(copy, part.partition_S(tile), part.retile(frag))
        return frag

    @cute.jit
    def _load_b16(self, tile: cute.Tensor, tiled_mma) -> cute.Tensor:
        lane = cute.arch.lane_idx()
        view = select_tensor_10(tile)
        thr = tiled_mma.get_slice(lane)
        frag = thr.make_fragment_B(thr.partition_B(view))
        atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), cutlass.BFloat16)
        copy = cute.make_tiled_copy_B(atom, tiled_mma)
        part = copy.get_slice(lane)
        cute.copy(copy, part.partition_S(view), part.retile(frag))
        return frag

    @cute.jit
    def blockwise_32x32_to_64x64(self, sT: cute.Tensor, partial: cute.Tensor, barrier_id: cutlass.Int32):
        lane = cute.arch.lane_idx()
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx() % 4)
        x = warp_id // 2
        y = warp_id % 2
        tiles = cute.flat_divide(sT, (16, 16))
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 16, 16),
        )
        shape = mma.get_slice(lane).partition_shape_C((16, 16))
        dc = cute.make_rmem_tensor(shape, cutlass.Float32)
        dc.fill(0.0)

        # DC[y,x] = -sum_k Dinv[y,k] @ C[k,x]. Dinv[0,1] is zero.
        d0 = self._load_a16(tiles[None, None, 2 + y, 2], mma)
        c0 = self._load_b16(tiles[None, None, 2, x], mma)
        cute.gemm(mma, dc, d0, c0, dc)
        if y == 1:
            d1 = self._load_a16(tiles[None, None, 3, 3], mma)
            c1 = self._load_b16(tiles[None, None, 3, x], mma)
            cute.gemm(mma, dc, d1, c1, dc)
        # Hoist A_inv[x, 0] load before dc negation and FP32->BF16 conversion.
        a0 = self._load_b16(tiles[None, None, x, 0], mma)
        for i in cutlass.range_constexpr(cute.size(dc)):
            dc[i] = -dc[i]
        dc_bf16 = SM80.make_acc_into_op(dc, mma, cutlass.BFloat16)

        # Both x warps contribute to column block 0. Only x=1 contributes
        # to block 1, so transfer just eight FP32 values per lane and y via STS.128/LDS.128.
        left = cute.make_rmem_tensor(shape, cutlass.Float32)
        left.fill(0.0)
        cute.gemm(mma, left, dc_bf16, a0, left)
        assert cute.size(left) == 8
        copy4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128)
        left_vec = cute.make_tensor(left.iterator, cute.make_layout((4, 2), stride=(1, 4)))
        if x == 0:
            for half in cutlass.range_constexpr(2):
                p_vec = cute.make_rmem_tensor((4,), cutlass.Float32)
                p_vec.store(left_vec[None, half].load())
                dst = partial[lane, (None, half), y]
                cute.copy(copy4, p_vec, cute.make_tensor(dst.iterator.align(16), cute.make_layout(4)))

        # Retire all C reads before overwriting the lower-left quadrant.
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)
        if x == 1:
            # Start A_inv[1, 1] load, then retire left + partial -> StMatrix before
            # allocating right so left's 8 registers are freed first (-8 peak regs).
            a1 = self._load_b16(tiles[None, None, 1, 1], mma)

            atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
            store = cute.make_tiled_copy_C(atom, mma)
            part = store.get_slice(lane)
            for half in cutlass.range_constexpr(2):
                p_vec = cute.make_rmem_tensor((4,), cutlass.Float32)
                src = partial[lane, (None, half), y]
                cute.copy(copy4, cute.make_tensor(src.iterator.align(16), cute.make_layout(4)), p_vec)
                left_vec[None, half].store(left_vec[None, half].load() + p_vec.load())
            out = cute.make_fragment_like(left, cutlass.BFloat16)
            out.store(left.load().to(cutlass.BFloat16))
            cute.copy(store, part.retile(out), part.partition_D(tiles[None, None, 2 + y, 0]))

            right = cute.make_rmem_tensor(shape, cutlass.Float32)
            right.fill(0.0)
            cute.gemm(mma, right, dc_bf16, a1, right)
            out.store(right.load().to(cutlass.BFloat16))
            cute.copy(store, part.retile(out), part.partition_D(tiles[None, None, 2 + y, 1]))

    @cute.jit
    def run_local(self, sT: cute.Tensor, diagonal: cute.Tensor):
        """Levels 1 and 2 access only the calling warp's 16 diagonal rows."""
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % 128

        # Each warp inverts its own two 8×8 blocks in lanes 0..15.
        lane = thread_idx % 32
        blk2 = thread_idx // 32
        t8x8 = cute.flat_divide(sT, (8, 8))
        if lane < 16:
            blk = 2 * blk2 + lane // 8
            self.compute_diagonal_block_inverse(diagonal[None, None, None, blk], t8x8[None, None, blk, blk], lane % 8, 8)

        cute.arch.sync_warp()

        # ── Level 2: 16×16 blockwise inverse (all 4 warps → 4 diagonal blocks) ──
        t16x16 = cute.flat_divide(sT, (16, 16))
        self.blockwise_8x8_to_16x16(t16x16[None, None, blk2, blk2])

    @cute.jit
    def run_cross_warp(
        self,
        sT: cute.Tensor,
        partial: cute.Tensor,
        barrier_id: cutlass.Int32,
        valid_tokens: cutlass.Int32 | None = None,
    ):
        """Run after a CTA barrier publishing all four 16x16 inverses."""
        # Warps 0 and 1 invert the two 32x32 diagonal blocks during AQK and gate copies.
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx() % 4)
        t32x32 = cute.flat_divide(sT, (32, 32))
        if cutlass.const_expr(valid_tokens is not None):
            if valid_tokens > cutlass.Int32(16):
                if warp_id < cutlass.Int32(2):
                    blk3 = warp_id
                    self.blockwise_16x16_to_32x32(t32x32[None, None, blk3, blk3])
                cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)
                if valid_tokens > cutlass.Int32(32):
                    self.blockwise_32x32_to_64x64(sT, partial, barrier_id)
        else:
            if warp_id < cutlass.Int32(2):
                blk3 = warp_id
                self.blockwise_16x16_to_32x32(t32x32[None, None, blk3, blk3])

            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)

            # ── Level 4: 64×64 blockwise inverse (all 4 warps) ───────────────────────
            self.blockwise_32x32_to_64x64(sT, partial, barrier_id)
