# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 Hopper SM90a GDN2 chunk-parallel factorization and triangular inverse kernel.

Supports both:
- ``single_sequence=True`` (``N == 1``): computes ``chunk_start`` and ``valid_tokens``
  directly from ``chunk_idx`` and ``total_tokens`` without Stage 0 metadata.
- ``single_sequence=False`` (packed variable-length ``N > 1``): reads GPU-populated
  ``chunk_starts`` and ``chunk_valid_lens`` from ``GDN2ChunkMetaKernel``; trailing
  padding CTAs (``valid_tokens <= 0``) exit immediately.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.nvgpu import warp as _nvgpu_warp

from . import CHUNK_SIZE, HEAD_SIZE
from ._common import (
    _FACTOR_BLOCK,
    _FACTOR_SUB_BLOCKS,
    _FACTOR_UPPER_PAIRS,
    _INV_LN2,
    _WARP_GROUP_SIZE,
    _WGMMA_K,
    _store_factor_erase_block,
    _store_factor_qk_block,
)
from .collective_inverse_hmma import CollectiveInverse

_LAYOUT_ENUM = getattr(cutlass, "tensor_utils", cutlass.utils).LayoutEnum
_SMEM_ALLOCATOR = getattr(cutlass, "memory", cutlass.utils).SmemAllocator

_K1_BARRIER = 1
_RAW_KEY_TILES = HEAD_SIZE // _WGMMA_K
_K1_RAW_STAGES = 2
_K1_KT_STAGES = 2
_K1_TX_BYTES = 3 * CHUNK_SIZE * _WGMMA_K * 2 + CHUNK_SIZE * _WGMMA_K * 4

# Balanced warp-specialized assignment:
# Warp 0: (0,0), (1,1) -> 2 diag (weight 3.2, diag-only I-cache)
# Warp 1: (2,2), (3,3) -> 2 diag (weight 3.2, diag-only I-cache)
# Warp 2: (2,0), (3,0), (1,0) -> 3 off-diag (weight 3.4)
# Warp 3: (3,1), (2,1), (3,2) -> 3 off-diag (weight 3.2)
_K1_WARP_PAIRS = (
    ((0, 0), (1, 1)),
    ((2, 2), (3, 3)),
    ((2, 0), (3, 0), (1, 0)),
    ((3, 1), (2, 1), (3, 2)),
)


def _k1_pair_scale_2row(
    gs_delta_23: cute.Tensor,
    channel: cutlass.Int32,
    query_block: int,
    key_block: int,
) -> cutlass.Float32:
    scale_value = cutlass.Float32(1.0)
    for step in range(query_block - key_block - 1):
        scale_value = scale_value * cutlass.Float32(gs_delta_23[channel, key_block + step])
    return scale_value


@cute.jit
def _pack_split(u: cutlass.Float32) -> cutlass.Uint16:
    """Pack a power-of-two left scale and a BF16 right scale in 16 bits."""
    # u >= 0 for non-positive log decays. Bound both factors for reset gates.
    if u < cutlass.Float32(0.0):
        u = cutlass.Float32(0.0)
    if u > cutlass.Float32(252.0):
        u = cutlass.Float32(252.0)
    # Conversion truncates toward zero, i.e. floor for nonnegative u.
    n = cutlass.Int32(u * cutlass.Float32(0.5))
    # Subtracting n applies the exact reciprocal 2**(-n) in log space.
    right_exp = u - cutlass.Float32(n)
    if right_exp > cutlass.Float32(126.0):
        right_exp = cutlass.Float32(126.0)
    right = cute.make_rmem_tensor(1, cutlass.BFloat16)
    right[0] = cutlass.BFloat16(cute.math.exp2(right_exp, fastmath=True))
    # right / 2**n is in [1, 4] after rounding. Its BF16 bit offset
    # from 2**n is 0..256 (nine bits), leaving seven bits for n.
    bits = cute.recast_tensor(right, dtype=cutlass.Uint16)
    offset = cutlass.Int32(bits[0]) - ((n + 127) << 7)
    return cutlass.Uint16((n << 9) | offset)


@cute.jit
def _unpack_split(word: cutlass.Uint16):
    code = cutlass.Int32(word) & 65535
    left = ((code >> 9) + 127) << 7
    bits = cute.make_rmem_tensor(2, cutlass.Uint16)
    bits[0] = cutlass.Uint16(left)
    bits[1] = cutlass.Uint16(left + (code & 511))
    scales = cute.recast_tensor(bits, dtype=cutlass.BFloat16)
    return cutlass.Float32(scales[0]), cutlass.Float32(scales[1])


@cute.jit
def _k1_factor_block_pair(
    thread_mma,
    a_tiled_copy,
    b_tiled_copy,
    a_thread_copy,
    b_thread_copy,
    key_coordinates: cute.Tensor,
    q_blocks: cute.Tensor,
    erase_blocks: cute.Tensor,
    k_blocks: cute.Tensor,
    gs_delta: cute.Tensor,
    gs_split: cute.Tensor,
    qk_accumulator: cute.Tensor,
    erase_accumulator: cute.Tensor,
    query_block: cutlass.Constexpr,
    key_block: cutlass.Constexpr,
) -> None:
    q_tiles = cute.flat_divide(q_blocks[None, None, query_block, 0], (_FACTOR_BLOCK, _WGMMA_K))
    erase_tiles = cute.flat_divide(erase_blocks[None, None, query_block, 0], (_FACTOR_BLOCK, _WGMMA_K))
    key_tiles = cute.flat_divide(k_blocks[None, None, key_block, 0], (_FACTOR_BLOCK, _WGMMA_K))

    # unroll=2 shrinks code size ~4x vs range_constexpr(8), eliminating K1 L1 I-cache stalls!
    # Verified m16n8k16 channel layout:
    #   B (kc): ((2,2),2,1):((1@1,8@1),8@0,0) -> (0,4)=c0, (1,5)=c1, (2,6)=c2, (3,7)=c3 (2x dedup)
    #   A (lc): ((2,2,2),1,1):((1@1,8@0,8@1),0,0) -> (0,2)=c0, (1,3)=c1, (4,6)=c2, (5,7)=c3 (4x dedup shared with B!)
    for key_tile in cutlass.range(HEAD_SIZE // _WGMMA_K, unroll=2):
        key_slice = key_tiles[None, None, 0, key_tile]
        key_fragment = thread_mma.make_fragment_B(thread_mma.partition_B(key_slice))
        cute.copy(b_tiled_copy, b_thread_copy.partition_S(key_slice), b_thread_copy.retile(key_fragment))
        base_ch = key_tile * cutlass.Int32(_WGMMA_K)
        if cutlass.const_expr(query_block > key_block + 1):
            _, tc0 = key_coordinates[0]
            _, tc1 = key_coordinates[1]
            _, tc2 = key_coordinates[2]
            _, tc3 = key_coordinates[3]
            ps0 = _k1_pair_scale_2row(gs_delta, base_ch + tc0, query_block, key_block)
            ps1 = _k1_pair_scale_2row(gs_delta, base_ch + tc1, query_block, key_block)
            ps2 = _k1_pair_scale_2row(gs_delta, base_ch + tc2, query_block, key_block)
            ps3 = _k1_pair_scale_2row(gs_delta, base_ch + tc3, query_block, key_block)
            key_fragment[0] = cutlass.BFloat16(cutlass.Float32(key_fragment[0]) * ps0)
            key_fragment[4] = cutlass.BFloat16(cutlass.Float32(key_fragment[4]) * ps0)
            key_fragment[1] = cutlass.BFloat16(cutlass.Float32(key_fragment[1]) * ps1)
            key_fragment[5] = cutlass.BFloat16(cutlass.Float32(key_fragment[5]) * ps1)
            key_fragment[2] = cutlass.BFloat16(cutlass.Float32(key_fragment[2]) * ps2)
            key_fragment[6] = cutlass.BFloat16(cutlass.Float32(key_fragment[6]) * ps2)
            key_fragment[3] = cutlass.BFloat16(cutlass.Float32(key_fragment[3]) * ps3)
            key_fragment[7] = cutlass.BFloat16(cutlass.Float32(key_fragment[7]) * ps3)

        query_slice = q_tiles[None, None, 0, key_tile]
        query_fragment = thread_mma.make_fragment_A(thread_mma.partition_A(query_slice))
        cute.copy(a_tiled_copy, a_thread_copy.partition_S(query_slice), a_thread_copy.retile(query_fragment))
        erase_slice = erase_tiles[None, None, 0, key_tile]
        erase_fragment = thread_mma.make_fragment_A(thread_mma.partition_A(erase_slice))
        cute.copy(a_tiled_copy, a_thread_copy.partition_S(erase_slice), a_thread_copy.retile(erase_fragment))
        if cutlass.const_expr(query_block == key_block):
            qb_i = cutlass.Int32(query_block)
            _, tc0 = key_coordinates[0]
            _, tc1 = key_coordinates[1]
            _, tc2 = key_coordinates[2]
            _, tc3 = key_coordinates[3]
            h0, r0 = _unpack_split(gs_split[base_ch + tc0, qb_i])
            h1, r1 = _unpack_split(gs_split[base_ch + tc1, qb_i])
            h2, r2 = _unpack_split(gs_split[base_ch + tc2, qb_i])
            h3, r3 = _unpack_split(gs_split[base_ch + tc3, qb_i])
            key_fragment[0] = cutlass.BFloat16(cutlass.Float32(key_fragment[0]) * r0)
            key_fragment[4] = cutlass.BFloat16(cutlass.Float32(key_fragment[4]) * r0)
            key_fragment[1] = cutlass.BFloat16(cutlass.Float32(key_fragment[1]) * r1)
            key_fragment[5] = cutlass.BFloat16(cutlass.Float32(key_fragment[5]) * r1)
            key_fragment[2] = cutlass.BFloat16(cutlass.Float32(key_fragment[2]) * r2)
            key_fragment[6] = cutlass.BFloat16(cutlass.Float32(key_fragment[6]) * r2)
            key_fragment[3] = cutlass.BFloat16(cutlass.Float32(key_fragment[3]) * r3)
            key_fragment[7] = cutlass.BFloat16(cutlass.Float32(key_fragment[7]) * r3)
            query_fragment[0] = cutlass.BFloat16(cutlass.Float32(query_fragment[0]) * h0)
            query_fragment[2] = cutlass.BFloat16(cutlass.Float32(query_fragment[2]) * h0)
            query_fragment[1] = cutlass.BFloat16(cutlass.Float32(query_fragment[1]) * h1)
            query_fragment[3] = cutlass.BFloat16(cutlass.Float32(query_fragment[3]) * h1)
            query_fragment[4] = cutlass.BFloat16(cutlass.Float32(query_fragment[4]) * h2)
            query_fragment[6] = cutlass.BFloat16(cutlass.Float32(query_fragment[6]) * h2)
            query_fragment[5] = cutlass.BFloat16(cutlass.Float32(query_fragment[5]) * h3)
            query_fragment[7] = cutlass.BFloat16(cutlass.Float32(query_fragment[7]) * h3)
            erase_fragment[0] = cutlass.BFloat16(cutlass.Float32(erase_fragment[0]) * h0)
            erase_fragment[2] = cutlass.BFloat16(cutlass.Float32(erase_fragment[2]) * h0)
            erase_fragment[1] = cutlass.BFloat16(cutlass.Float32(erase_fragment[1]) * h1)
            erase_fragment[3] = cutlass.BFloat16(cutlass.Float32(erase_fragment[3]) * h1)
            erase_fragment[4] = cutlass.BFloat16(cutlass.Float32(erase_fragment[4]) * h2)
            erase_fragment[6] = cutlass.BFloat16(cutlass.Float32(erase_fragment[6]) * h2)
            erase_fragment[5] = cutlass.BFloat16(cutlass.Float32(erase_fragment[5]) * h3)
            erase_fragment[7] = cutlass.BFloat16(cutlass.Float32(erase_fragment[7]) * h3)

        cute.gemm(thread_mma, qk_accumulator, query_fragment, key_fragment, qk_accumulator)
        cute.gemm(thread_mma, erase_accumulator, erase_fragment, key_fragment, erase_accumulator)


@cute.jit
def _k1_publish_factor_blocks(
    tid: cutlass.Int32,
    s_q_bar: cute.Tensor,
    s_erase_bar: cute.Tensor,
    s_k_prime: cute.Tensor,
    s_gs_delta: cute.Tensor,
    s_gs_split: cute.Tensor,
    s_aqk: cute.Tensor,
    s_inverse: cute.Tensor,
    s_diagonal: cute.Tensor,
    valid_tokens: cutlass.Int32,
    scale: cutlass.Float32,
) -> None:
    warp_index = cute.arch.make_warp_uniform(tid // 32)
    lane = tid % cutlass.Int32(32)
    factor_mma = cute.make_tiled_mma(
        _nvgpu_warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
        (1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    thread_mma = factor_mma.get_slice(lane)
    a_atom = cute.make_copy_atom(_nvgpu_warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
    b_atom = cute.make_copy_atom(_nvgpu_warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), cutlass.BFloat16)
    a_tiled = cute.make_tiled_copy_A(a_atom, factor_mma)
    b_tiled = cute.make_tiled_copy_B(b_atom, factor_mma)
    a_thr = a_tiled.get_slice(lane)
    b_thr = b_tiled.get_slice(lane)
    store_atom = cute.make_copy_atom(_nvgpu_warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
    store_tiled = cute.make_tiled_copy_C(store_atom, factor_mma)
    store_thr = store_tiled.get_slice(lane)

    key_coords = thread_mma.partition_B(cute.make_identity_tensor((_FACTOR_BLOCK, _WGMMA_K)))
    block_coords = thread_mma.partition_C(cute.make_identity_tensor((_FACTOR_BLOCK, _FACTOR_BLOCK)))

    q_blocks = cute.flat_divide(s_q_bar, (_FACTOR_BLOCK, HEAD_SIZE))
    erase_blocks = cute.flat_divide(s_erase_bar, (_FACTOR_BLOCK, HEAD_SIZE))
    k_blocks = cute.flat_divide(s_k_prime, (_FACTOR_BLOCK, HEAD_SIZE))
    aqk_blocks = cute.flat_divide(s_aqk, (_FACTOR_BLOCK, _FACTOR_BLOCK))
    inv_blocks = cute.flat_divide(s_inverse, (_FACTOR_BLOCK, _FACTOR_BLOCK))

    for w_id in cutlass.range_constexpr(4):
        if warp_index == cutlass.Int32(w_id):
            for qb, kb in _K1_WARP_PAIRS[w_id]:
                qk_acc = cute.make_rmem_tensor(thread_mma.partition_shape_C((_FACTOR_BLOCK, _FACTOR_BLOCK)), cutlass.Float32)
                er_acc = cute.make_rmem_tensor(thread_mma.partition_shape_C((_FACTOR_BLOCK, _FACTOR_BLOCK)), cutlass.Float32)
                qk_acc.fill(0.0)
                er_acc.fill(0.0)
                _k1_factor_block_pair(
                    thread_mma,
                    a_tiled,
                    b_tiled,
                    a_thr,
                    b_thr,
                    key_coords,
                    q_blocks,
                    erase_blocks,
                    k_blocks,
                    s_gs_delta,
                    s_gs_split,
                    qk_acc,
                    er_acc,
                    qb,
                    kb,
                )
                _store_factor_qk_block(store_tiled, store_thr, block_coords, aqk_blocks, qk_acc, valid_tokens, scale, qb, kb)
                _store_factor_erase_block(
                    store_tiled, store_thr, block_coords, inv_blocks, s_diagonal, er_acc, valid_tokens, qb, kb
                )

    # Zero strictly-upper blocks of s_aqk & s_inverse across all 4 warps
    zero_bf16 = cute.make_rmem_tensor(thread_mma.partition_shape_C((_FACTOR_BLOCK, _FACTOR_BLOCK)), cutlass.BFloat16)
    zero_bf16.fill(0.0)
    for pair_idx in cutlass.range_constexpr(len(_FACTOR_UPPER_PAIRS)):
        if warp_index == cutlass.Int32(pair_idx % 4):
            qb, kb = _FACTOR_UPPER_PAIRS[pair_idx]
            cute.copy(store_tiled, store_thr.retile(zero_bf16), store_thr.partition_D(aqk_blocks[None, None, qb, kb]))
            cute.copy(store_tiled, store_thr.retile(zero_bf16), store_thr.partition_D(inv_blocks[None, None, qb, kb]))


class GDN2K1Kernel:
    """Chunk-parallel Hq-only intra-chunk factor + inverse kernel."""

    def __init__(
        self,
        *,
        single_sequence: bool = False,
        strided_inputs: bool = False,
    ) -> None:
        self.single_sequence = single_sequence
        self.strided_inputs = strided_inputs

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        b: cute.Tensor,
        g: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        ws_q_bar: cute.Tensor,
        ws_erase_bar: cute.Tensor,
        ws_key_tail: cute.Tensor,
        ws_aqk: cute.Tensor,
        ws_akk: cute.Tensor,
        ws_gs_delta: cute.Tensor,
        ws_gamma_end: cute.Tensor,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        raw_layout = sm90_utils.make_smem_layout_a(
            _LAYOUT_ENUM.ROW_MAJOR,
            (CHUNK_SIZE, CHUNK_SIZE, _WGMMA_K),
            cutlass.BFloat16,
            _K1_RAW_STAGES,
        )
        raw_g_layout = cute.make_layout(
            (CHUNK_SIZE, _WGMMA_K, _K1_RAW_STAGES),
            stride=(_WGMMA_K, 1, CHUNK_SIZE * _WGMMA_K),
        )
        op_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            cutlass.BFloat16,
        )
        key_op_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE), (0, 1))
        kt_sw_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        kt_tile_layout = cute.tile_to_shape(kt_sw_atom, (_WGMMA_K, CHUNK_SIZE, _K1_KT_STAGES), (0, 1, 2))
        tok_op_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, CHUNK_SIZE), (0, 1))
        inv_layout = cute.make_layout((CHUNK_SIZE, CHUNK_SIZE), stride=(CHUNK_SIZE + 8, 1))
        gs_delta_layout = cute.make_layout((HEAD_SIZE, 2), stride=(1, HEAD_SIZE))
        gs_split_layout = cute.make_layout((HEAD_SIZE, _FACTOR_SUB_BLOCKS), stride=(1, HEAD_SIZE))
        tail_block_layout = cute.make_layout((_WGMMA_K, _FACTOR_SUB_BLOCKS), stride=(1, _WGMMA_K))

        q_heads = cute.size(q, mode=[1])
        token_extent = cute.size(q, mode=[0])
        if cutlass.const_expr(self.strided_inputs):

            def _th(t):
                return cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(t.stride[0], 1, t.stride[1]))

            q_g = cute.make_tensor(q.iterator, _th(q))
            k_g = cute.make_tensor(k.iterator, _th(k))
            b_g = cute.make_tensor(b.iterator, _th(b))
            g_g = cute.make_tensor(g.iterator, _th(g))
        else:
            raw_q_gl = cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE))
            q_g = cute.make_tensor(q.iterator, raw_q_gl)
            k_g = cute.make_tensor(k.iterator, raw_q_gl)
            b_g = cute.make_tensor(b.iterator, raw_q_gl)
            g_g = cute.make_tensor(g.iterator, raw_q_gl)

        q_atom, q_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_g, cute.slice_(raw_layout, (None, None, 0)), (CHUNK_SIZE, _WGMMA_K)
        )
        k_atom, k_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_g, cute.slice_(raw_layout, (None, None, 0)), (CHUNK_SIZE, _WGMMA_K)
        )
        b_atom, b_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), b_g, cute.slice_(raw_layout, (None, None, 0)), (CHUNK_SIZE, _WGMMA_K)
        )
        g_atom, g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), g_g, cute.slice_(raw_g_layout, (None, None, 0)), (CHUNK_SIZE, _WGMMA_K)
        )

        qh_chunks = total_chunks * num_q_heads
        ws_key_gl = cute.make_layout((CHUNK_SIZE, HEAD_SIZE, qh_chunks), stride=(HEAD_SIZE, 1, CHUNK_SIZE * HEAD_SIZE))
        ws_kt_gl = cute.make_layout((HEAD_SIZE, CHUNK_SIZE, qh_chunks), stride=(CHUNK_SIZE, 1, HEAD_SIZE * CHUNK_SIZE))
        ws_tok_gl = cute.make_layout((CHUNK_SIZE, CHUNK_SIZE, qh_chunks), stride=(CHUNK_SIZE, 1, CHUNK_SIZE * CHUNK_SIZE))

        qb_s2g_atom, qb_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_q_bar.iterator, ws_key_gl),
            key_op_layout,
            (CHUNK_SIZE, HEAD_SIZE),
        )
        eb_s2g_atom, eb_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_erase_bar.iterator, ws_key_gl),
            key_op_layout,
            (CHUNK_SIZE, HEAD_SIZE),
        )
        kt_s2g_atom, kt_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_key_tail.iterator, ws_kt_gl),
            cute.slice_(kt_tile_layout, (None, None, 0)),
            (_WGMMA_K, CHUNK_SIZE),
        )
        aqk_s2g_atom, aqk_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_aqk.iterator, ws_tok_gl),
            tok_op_layout,
            (CHUNK_SIZE, CHUNK_SIZE),
        )
        akk_s2g_atom, akk_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_akk.iterator, ws_tok_gl),
            tok_op_layout,
            (CHUNK_SIZE, CHUNK_SIZE),
        )

        @cute.struct
        class SharedStorage:
            raw_barriers: cute.struct.MemRange[cutlass.Int64, 2 * _K1_RAW_STAGES]
            raw_q: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(raw_layout)], 128]
            raw_k: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(raw_layout)], 128]
            raw_b: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(raw_layout)], 128]
            raw_g: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(raw_g_layout)], 128]
            q_bar: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(key_op_layout)], 128]
            erase_bar: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(key_op_layout)], 128]
            k_prime: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(key_op_layout)], 128]
            key_tail_tile: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(kt_tile_layout)], 128]
            gs_delta: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(gs_delta_layout)], 128]
            gs_split: cute.struct.Align[cute.struct.MemRange[cutlass.Uint16, cute.cosize(gs_split_layout)], 128]
            tail_block: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(tail_block_layout)], 128]
            sub_g0: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(tail_block_layout)], 128]

        # These aliases depend on the exact sizes of the two-stage raw buffers.
        assert cute.cosize(raw_layout) == 2048
        assert cute.cosize(raw_g_layout) == 2048
        assert cute.cosize(key_op_layout) == 8192
        assert cute.cosize(kt_tile_layout) == 2048
        assert cute.cosize(tok_op_layout) == 4096
        assert cute.cosize(inv_layout) == 4600
        assert cute.cosize(gs_delta_layout) == 256
        assert cute.cosize(gs_split_layout) == 512
        assert cute.cosize(tail_block_layout) == 64
        assert SharedStorage.size_in_bytes() == 76416
        self.shared_storage = SharedStorage
        self.kernel(
            q_atom,
            q_tma,
            k_atom,
            k_tma,
            b_atom,
            b_tma,
            g_atom,
            g_tma,
            qb_s2g_atom,
            qb_s2g_tma,
            eb_s2g_atom,
            eb_s2g_tma,
            kt_s2g_atom,
            kt_s2g_tma,
            aqk_s2g_atom,
            aqk_s2g_tma,
            akk_s2g_atom,
            akk_s2g_tma,
            chunk_starts,
            chunk_valid_lens,
            ws_gs_delta,
            ws_gamma_end,
            total_tokens,
            num_q_heads,
            scale,
            raw_layout,
            raw_g_layout,
            key_op_layout,
            kt_tile_layout,
            tok_op_layout,
            inv_layout,
            gs_delta_layout,
            gs_split_layout,
            tail_block_layout,
        ).launch(
            grid=(total_chunks, num_q_heads, 1),
            block=(_WARP_GROUP_SIZE, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        b_atom: cute.CopyAtom,
        b_tma: cute.Tensor,
        g_atom: cute.CopyAtom,
        g_tma: cute.Tensor,
        qb_s2g_atom: cute.CopyAtom,
        qb_s2g_tma: cute.Tensor,
        eb_s2g_atom: cute.CopyAtom,
        eb_s2g_tma: cute.Tensor,
        kt_s2g_atom: cute.CopyAtom,
        kt_s2g_tma: cute.Tensor,
        aqk_s2g_atom: cute.CopyAtom,
        aqk_s2g_tma: cute.Tensor,
        akk_s2g_atom: cute.CopyAtom,
        akk_s2g_tma: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        ws_gs_delta: cute.Tensor,
        ws_gamma_end: cute.Tensor,
        total_tokens: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        scale: cutlass.Float32,
        raw_layout: cute.ComposedLayout,
        raw_g_layout: cute.Layout,
        key_op_layout: cute.ComposedLayout,
        kt_tile_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        inv_layout: cute.Layout,
        gs_delta_layout: cute.Layout,
        gs_split_layout: cute.Layout,
        tail_block_layout: cute.Layout,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        chunk_idx, q_head, _ = cute.arch.block_idx()

        chunk_start = cutlass.Int32(0)
        valid_tokens = cutlass.Int32(0)
        if cutlass.const_expr(self.single_sequence):
            chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
            rem = total_tokens - chunk_start
            valid_tokens = cutlass.Int32(CHUNK_SIZE)
            if rem < valid_tokens:
                valid_tokens = rem
        else:
            valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])
            if valid_tokens > cutlass.Int32(0):
                chunk_start = cutlass.Int32(chunk_starts[chunk_idx])

        if valid_tokens > cutlass.Int32(0):
            warp_idx = cute.arch.make_warp_uniform(tid // 32)
            qh_idx = chunk_idx * num_q_heads + q_head

            allocator = _SMEM_ALLOCATOR()
            storage = allocator.allocate(self.shared_storage)
            s_raw_q = storage.raw_q.get_tensor(raw_layout.outer, swizzle=raw_layout.inner)
            s_raw_k = storage.raw_k.get_tensor(raw_layout.outer, swizzle=raw_layout.inner)
            s_raw_b = storage.raw_b.get_tensor(raw_layout.outer, swizzle=raw_layout.inner)
            s_raw_g = storage.raw_g.get_tensor(raw_g_layout)
            s_q_bar = storage.q_bar.get_tensor(key_op_layout.outer, swizzle=key_op_layout.inner)
            s_erase_bar = storage.erase_bar.get_tensor(key_op_layout.outer, swizzle=key_op_layout.inner)
            s_k_prime = storage.k_prime.get_tensor(key_op_layout.outer, swizzle=key_op_layout.inner)
            s_kt_tile = storage.key_tail_tile.get_tensor(kt_tile_layout.outer, swizzle=kt_tile_layout.inner)
            s_gs_delta = storage.gs_delta.get_tensor(gs_delta_layout)
            s_gs_split = storage.gs_split.get_tensor(gs_split_layout)
            s_tail_block = storage.tail_block.get_tensor(tail_block_layout)
            s_sub_g0 = storage.sub_g0.get_tensor(tail_block_layout)

            s_aqk = cute.make_tensor(
                cute.recast_ptr(storage.raw_q.data_ptr(), swizzle_=tok_op_layout.inner, dtype=cutlass.BFloat16),
                tok_op_layout.outer,
            )
            s_inverse = cute.make_tensor(
                cute.recast_ptr(storage.raw_b.data_ptr(), dtype=cutlass.BFloat16),
                inv_layout,
            )
            # After raw_pipe drains, raw_b + raw_g span 12,288 bytes.
            # Inverse occupies [0, 9200), FP32 seeds [10240, 12288).
            diag_layout = cute.make_layout((8, 8, 8), stride=(8, 1, 64))
            assert cute.cosize(diag_layout) == 512
            diag_offset = cute.cosize(raw_g_layout) - cute.cosize(diag_layout)
            s_diagonal = cute.make_tensor(
                cute.recast_ptr(storage.raw_g.data_ptr(), dtype=cutlass.Float32) + diag_offset, diag_layout
            )
            # k_prime is dead after factor publication. The inverse uses
            # its first 4096 bytes until the barrier before the Akk repack.
            partial_layout = cute.make_layout((32, 16, 2), stride=(1, 32, 512))
            assert cute.cosize(partial_layout) == 1024
            s_partial = cute.make_tensor(cute.recast_ptr(storage.k_prime.data_ptr(), dtype=cutlass.Float32), partial_layout)
            s_akk = cute.make_tensor(
                cute.recast_ptr(storage.k_prime.data_ptr(), swizzle_=tok_op_layout.inner, dtype=cutlass.BFloat16),
                tok_op_layout.outer,
            )

            raw_pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.raw_barriers.data_ptr(),
                num_stages=_K1_RAW_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
                tx_count=_K1_TX_BYTES,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            )
            cute.arch.sync_threads()

            last_token = valid_tokens - cutlass.Int32(1)
            last_block_start = (last_token // cutlass.Int32(_FACTOR_BLOCK)) * cutlass.Int32(_FACTOR_BLOCK)

            q_use = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
            k_use = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
            b_use = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), b_tma)
            g_use = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), g_tma)
            q_tiles = cute.local_tile(q_use[None, None, q_head], (CHUNK_SIZE, _WGMMA_K), (None, None))
            k_tiles = cute.local_tile(k_use[None, None, q_head], (CHUNK_SIZE, _WGMMA_K), (None, None))
            b_tiles = cute.local_tile(b_use[None, None, q_head], (CHUNK_SIZE, _WGMMA_K), (None, None))
            g_tiles = cute.local_tile(g_use[None, None, q_head], (CHUNK_SIZE, _WGMMA_K), (None, None))

            q_smem, q_gmem = cpasync.tma_partition(
                q_atom, 0, cute.make_layout(1), cute.group_modes(s_raw_q, 0, 2), cute.group_modes(q_tiles, 0, 2)
            )
            k_smem, k_gmem = cpasync.tma_partition(
                k_atom, 0, cute.make_layout(1), cute.group_modes(s_raw_k, 0, 2), cute.group_modes(k_tiles, 0, 2)
            )
            b_smem, b_gmem = cpasync.tma_partition(
                b_atom, 0, cute.make_layout(1), cute.group_modes(s_raw_b, 0, 2), cute.group_modes(b_tiles, 0, 2)
            )
            g_smem, g_gmem = cpasync.tma_partition(
                g_atom, 0, cute.make_layout(1), cute.group_modes(s_raw_g, 0, 2), cute.group_modes(g_tiles, 0, 2)
            )

            kt_tiles_g = cute.local_tile(kt_s2g_tma[None, None, qh_idx], (_WGMMA_K, CHUNK_SIZE), (None, 0))
            kt_smem, kt_gmem = cpasync.tma_partition(
                kt_s2g_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_kt_tile, 0, 2),
                cute.group_modes(kt_tiles_g, 0, 2),
            )
            kt_store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=_K1_KT_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            )

            raw_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K1_RAW_STAGES)
            raw_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K1_RAW_STAGES)

            if warp_idx == cutlass.Int32(0):
                raw_pipe.producer_acquire(raw_prod)
                bar0 = raw_pipe.producer_get_barrier(raw_prod)
                cute.copy(q_atom, q_gmem[(None, 0, cutlass.Int32(0))], q_smem[(None, raw_prod.index)], tma_bar_ptr=bar0)
                cute.copy(k_atom, k_gmem[(None, 0, cutlass.Int32(0))], k_smem[(None, raw_prod.index)], tma_bar_ptr=bar0)
                cute.copy(b_atom, b_gmem[(None, 0, cutlass.Int32(0))], b_smem[(None, raw_prod.index)], tma_bar_ptr=bar0)
                cute.copy(g_atom, g_gmem[(None, 0, cutlass.Int32(0))], g_smem[(None, raw_prod.index)], tma_bar_ptr=bar0)
                raw_pipe.producer_commit(raw_prod)
                raw_prod.advance()

            subgroup_lane = tid % cutlass.Int32(8)
            subgroup_channel = tid // cutlass.Int32(8)
            token_base = subgroup_lane * cutlass.Int32(8)

            for key_tile in cutlass.range(_RAW_KEY_TILES, unroll=1):
                base_c = key_tile * cutlass.Int32(_WGMMA_K)
                if key_tile + cutlass.Int32(1) < cutlass.Int32(_RAW_KEY_TILES):
                    if warp_idx == cutlass.Int32(0):
                        raw_pipe.producer_acquire(raw_prod)
                        bar_n = raw_pipe.producer_get_barrier(raw_prod)
                        nt = key_tile + cutlass.Int32(1)
                        cute.copy(q_atom, q_gmem[(None, 0, nt)], q_smem[(None, raw_prod.index)], tma_bar_ptr=bar_n)
                        cute.copy(k_atom, k_gmem[(None, 0, nt)], k_smem[(None, raw_prod.index)], tma_bar_ptr=bar_n)
                        cute.copy(b_atom, b_gmem[(None, 0, nt)], b_smem[(None, raw_prod.index)], tma_bar_ptr=bar_n)
                        cute.copy(g_atom, g_gmem[(None, 0, nt)], g_smem[(None, raw_prod.index)], tma_bar_ptr=bar_n)
                        raw_pipe.producer_commit(raw_prod)
                        raw_prod.advance()

                ready = raw_pipe.consumer_try_wait(raw_cons)
                raw_pipe.consumer_wait(raw_cons, ready)
                st = raw_cons.index

                kt_st = key_tile % cutlass.Int32(_K1_KT_STAGES)
                if valid_tokens == cutlass.Int32(CHUNK_SIZE):
                    lane = tid % cutlass.Int32(32)
                    tc = lane % cutlass.Int32(_WGMMA_K)
                    half = lane // cutlass.Int32(_WGMMA_K)
                    kc = base_c + tc
                    base_t = warp_idx * cutlass.Int32(_FACTOR_BLOCK)
                    inv_ln2 = cutlass.Float32(_INV_LN2)

                    local_prefix = cute.make_rmem_tensor(8, cutlass.Float32)
                    g0_val = cutlass.Float32(0.0)
                    running = cutlass.Float32(0.0)
                    for li in cutlass.range_constexpr(8):
                        lt = base_t + cutlass.Int32(2 * li) + half
                        g_here = cutlass.Float32(s_raw_g[lt, tc, st]) * inv_ln2
                        g_other = cute.arch.shuffle_sync_bfly(g_here, 16)
                        if cutlass.const_expr(li == 0):
                            if half == cutlass.Int32(0):
                                g0_val = g_here
                            else:
                                g0_val = g_other
                        pair_sum = g_here + g_other
                        if half == cutlass.Int32(0):
                            local_prefix[li] = running + g_here
                        else:
                            local_prefix[li] = running + pair_sum
                        running = running + pair_sum

                    if half == cutlass.Int32(0):
                        s_tail_block[tc, warp_idx] = running
                        s_sub_g0[tc, warp_idx] = g0_val

                    if key_tile >= cutlass.Int32(_K1_KT_STAGES):
                        if warp_idx == cutlass.Int32(0):
                            kt_store_pipe.producer_acquire()
                    cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                    s0 = s_tail_block[tc, cutlass.Int32(0)]
                    s1 = s_tail_block[tc, cutlass.Int32(1)]
                    s2 = s_tail_block[tc, cutlass.Int32(2)]
                    s3 = s_tail_block[tc, cutlass.Int32(3)]
                    g0_0 = s_sub_g0[tc, cutlass.Int32(0)]
                    g0_1 = s_sub_g0[tc, cutlass.Int32(1)]
                    g0_2 = s_sub_g0[tc, cutlass.Int32(2)]
                    g0_3 = s_sub_g0[tc, cutlass.Int32(3)]

                    delta_log2 = g0_0
                    k_ref_minus_bs = (s0 - g0_0) + g0_1
                    k_ref_rel = s0 + g0_1
                    tail_log2 = (s1 - g0_1) + s2 + s3
                    if warp_idx == cutlass.Int32(1):
                        delta_log2 = (s0 - g0_0) + g0_1
                        k_ref_minus_bs = (s1 - g0_1) + g0_2
                        k_ref_rel = s1 + g0_2
                        tail_log2 = (s2 - g0_2) + s3
                    elif warp_idx == cutlass.Int32(2):
                        delta_log2 = (s1 - g0_1) + g0_2
                        k_ref_minus_bs = (s2 - g0_2) + g0_3
                        k_ref_rel = s2 + g0_3
                        tail_log2 = s3 - g0_3
                    elif warp_idx == cutlass.Int32(3):
                        delta_log2 = (s2 - g0_2) + g0_3
                        k_ref_minus_bs = s3 - g0_3
                        k_ref_rel = s3
                        tail_log2 = cutlass.Float32(0.0)

                    if half == cutlass.Int32(0):
                        delta_val = cute.math.exp2(delta_log2, fastmath=True)
                        ws_gs_delta[chunk_idx, q_head, warp_idx, kc] = delta_val
                        if warp_idx >= cutlass.Int32(2):
                            s_gs_delta[kc, warp_idx - cutlass.Int32(2)] = delta_val
                        s_gs_split[kc, warp_idx] = _pack_split(-k_ref_minus_bs)
                        if warp_idx == cutlass.Int32(3):
                            ws_gamma_end[chunk_idx, q_head, kc] = cute.math.exp2(k_ref_minus_bs, fastmath=True)

                    tail_blk = cutlass.Float32(1.0)
                    if warp_idx < cutlass.Int32(3):
                        tail_blk = cute.math.exp2(tail_log2, fastmath=True)

                    for li in cutlass.range_constexpr(8):
                        lt = base_t + cutlass.Int32(2 * li) + half
                        lp = local_prefix[li]
                        gamma = cute.math.exp2(lp - g0_val, fastmath=True)
                        k_factor_gamma = cute.math.exp2(k_ref_rel - lp, fastmath=True)
                        tail_gamma = k_factor_gamma * tail_blk

                        rk = cutlass.Float32(s_raw_k[lt, tc, st])
                        rq = cutlass.Float32(s_raw_q[lt, tc, st])
                        rb = cutlass.Float32(s_raw_b[lt, tc, st])

                        s_q_bar[lt, kc] = cutlass.BFloat16(rq * gamma)
                        s_erase_bar[lt, kc] = cutlass.BFloat16(rb * rk * gamma)
                        s_k_prime[lt, kc] = cutlass.BFloat16(rk * k_factor_gamma)
                        s_kt_tile[tc, lt, kt_st] = cutlass.BFloat16(rk * tail_gamma)
                else:
                    local_prefix = cute.make_rmem_tensor(8, cutlass.Float32)
                    seg_total = cutlass.Float32(0.0)
                    for li in cutlass.range_constexpr(8):
                        lt = token_base + cutlass.Int32(li)
                        if lt < valid_tokens:
                            seg_total = seg_total + cutlass.Float32(s_raw_g[lt, subgroup_channel, st])
                        local_prefix[li] = seg_total

                    inc_total = seg_total
                    for log_off in cutlass.range_constexpr(3):
                        off = 1 << log_off
                        prior = cute.arch.shuffle_sync_up(inc_total, off, mask_and_clamp=0)
                        if subgroup_lane >= cutlass.Int32(off):
                            inc_total = inc_total + prior
                    carry = inc_total - seg_total
                    for li in cutlass.range_constexpr(8):
                        lt = token_base + cutlass.Int32(li)
                        if lt < valid_tokens:
                            s_raw_g[lt, subgroup_channel, st] = local_prefix[li] + carry
                        else:
                            s_raw_g[lt, subgroup_channel, st] = cutlass.Float32(0.0)
                    kt_st = key_tile % cutlass.Int32(_K1_KT_STAGES)
                    if key_tile >= cutlass.Int32(_K1_KT_STAGES):
                        if warp_idx == cutlass.Int32(0):
                            kt_store_pipe.producer_acquire()
                    cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                    if tid < cutlass.Int32(_WGMMA_K * _FACTOR_SUB_BLOCKS):
                        tc = tid % cutlass.Int32(_WGMMA_K)
                        sb = tid // cutlass.Int32(_WGMMA_K)
                        kc = base_c + tc
                        bs = sb * cutlass.Int32(_FACTOR_BLOCK)
                        delta_val = cutlass.Float32(1.0)
                        if bs < valid_tokens:
                            bs_g = cutlass.Float32(s_raw_g[bs, tc, st])
                            prev_g = cutlass.Float32(0.0)
                            if sb > cutlass.Int32(0):
                                prev_g = cutlass.Float32(s_raw_g[bs - cutlass.Int32(_FACTOR_BLOCK), tc, st])
                            delta_val = cute.math.exp2((bs_g - prev_g) * cutlass.Float32(_INV_LN2), fastmath=True)
                        if sb >= cutlass.Int32(2):
                            s_gs_delta[kc, sb - cutlass.Int32(2)] = delta_val
                        ws_gs_delta[chunk_idx, q_head, sb, kc] = delta_val

                        fold_ref = bs + cutlass.Int32(_FACTOR_BLOCK)
                        if fold_ref > last_token:
                            fold_ref = last_token
                        fold_start = bs
                        if fold_start > last_token:
                            fold_start = last_token
                        g_fold_ref = cutlass.Float32(s_raw_g[fold_ref, tc, st])
                        g_end_blk = cutlass.Float32(s_raw_g[last_token, tc, st])
                        u = (cutlass.Float32(s_raw_g[fold_start, tc, st]) - g_fold_ref) * cutlass.Float32(_INV_LN2)
                        s_gs_split[kc, sb] = _pack_split(u)
                        s_tail_block[tc, sb] = cute.math.exp2(
                            (g_end_blk - g_fold_ref) * cutlass.Float32(_INV_LN2),
                            fastmath=True,
                        )

                    if tid < cutlass.Int32(_WGMMA_K):
                        tc = tid
                        kc = base_c + tc
                        ws_gamma_end[chunk_idx, q_head, kc] = cute.math.exp2(
                            (cutlass.Float32(s_raw_g[last_token, tc, st]) - cutlass.Float32(s_raw_g[last_block_start, tc, st]))
                            * cutlass.Float32(_INV_LN2),
                            fastmath=True,
                        )
                    cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                    for linear in cutlass.range(tid, CHUNK_SIZE * _WGMMA_K, _WARP_GROUP_SIZE, unroll=1):
                        lt = linear // cutlass.Int32(_WGMMA_K)
                        tc = linear % cutlass.Int32(_WGMMA_K)
                        kc = base_c + tc
                        qv = cutlass.BFloat16(0.0)
                        ev = cutlass.BFloat16(0.0)
                        kpv = cutlass.BFloat16(0.0)
                        ktv = cutlass.BFloat16(0.0)
                        if lt < valid_tokens:
                            sb = lt // cutlass.Int32(_FACTOR_BLOCK)
                            g_val = cutlass.Float32(s_raw_g[lt, tc, st])
                            bs_g = cutlass.Float32(s_raw_g[sb * cutlass.Int32(_FACTOR_BLOCK), tc, st])
                            k_ref = (sb + cutlass.Int32(1)) * cutlass.Int32(_FACTOR_BLOCK)
                            if k_ref > last_token:
                                k_ref = last_token
                            k_ref_g = cutlass.Float32(s_raw_g[k_ref, tc, st])

                            gamma = cute.math.exp2((g_val - bs_g) * cutlass.Float32(_INV_LN2), fastmath=True)
                            k_factor_gamma = cute.math.exp2((k_ref_g - g_val) * cutlass.Float32(_INV_LN2), fastmath=True)
                            tail_gamma = k_factor_gamma * s_tail_block[tc, sb]

                            rk = cutlass.Float32(s_raw_k[lt, tc, st])
                            rq = cutlass.Float32(s_raw_q[lt, tc, st])
                            rb = cutlass.Float32(s_raw_b[lt, tc, st])

                            qv = cutlass.BFloat16(rq * gamma)
                            ev = cutlass.BFloat16(rb * rk * gamma)
                            kpv = cutlass.BFloat16(rk * k_factor_gamma)
                            ktv = cutlass.BFloat16(rk * tail_gamma)

                        s_q_bar[lt, kc] = qv
                        s_erase_bar[lt, kc] = ev
                        s_k_prime[lt, kc] = kpv
                        s_kt_tile[tc, lt, kt_st] = ktv

                cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)
                if warp_idx == cutlass.Int32(0):
                    cute.arch.fence_view_async_shared()
                    cute.copy(kt_s2g_atom, kt_smem[(None, kt_st)], kt_gmem[(None, key_tile)])
                    kt_store_pipe.producer_commit()

                raw_pipe.consumer_release(raw_cons)
                raw_cons.advance()

            # All raw reads must finish before publishing into raw_q/k/b/g.
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            if warp_idx == cutlass.Int32(0):
                cute.arch.fence_view_async_shared()
                qb_s, qb_g = cpasync.tma_partition(
                    qb_s2g_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_q_bar, 0, 2),
                    cute.group_modes(cute.local_tile(qb_s2g_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                eb_s, eb_g = cpasync.tma_partition(
                    eb_s2g_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_erase_bar, 0, 2),
                    cute.group_modes(cute.local_tile(eb_s2g_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                cute.copy(qb_s2g_atom, qb_s, qb_g[(None, qh_idx)])
                cute.copy(eb_s2g_atom, eb_s, eb_g[(None, qh_idx)])
                kt_store_pipe.producer_commit()

            _k1_publish_factor_blocks(
                tid,
                s_q_bar,
                s_erase_bar,
                s_k_prime,
                s_gs_delta,
                s_gs_split,
                s_aqk,
                s_inverse,
                s_diagonal,
                valid_tokens,
                scale,
            )
            # Publish FP32 seeds and BF16 blocks, and retire k_prime reads.
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            if warp_idx == cutlass.Int32(0):
                cute.arch.fence_view_async_shared()
                aqk_s, aqk_g = cpasync.tma_partition(
                    aqk_s2g_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_aqk, 0, 2),
                    cute.group_modes(cute.local_tile(aqk_s2g_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                cute.copy(aqk_s2g_atom, aqk_s, aqk_g[(None, qh_idx)])
                kt_store_pipe.producer_commit()

            CollectiveInverse().run(s_inverse, s_diagonal, s_partial, _K1_BARRIER)
            # Finish the FP32 reduction before s_akk overwrites s_partial.
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            for linear in cutlass.range(tid, CHUNK_SIZE * CHUNK_SIZE, _WARP_GROUP_SIZE, unroll=4):
                row = linear // cutlass.Int32(CHUNK_SIZE)
                col = linear % cutlass.Int32(CHUNK_SIZE)
                akk_val = cutlass.BFloat16(0.0)
                if row >= col:
                    akk_val = s_inverse[row, col]
                s_akk[row, col] = akk_val
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            if warp_idx == cutlass.Int32(0):
                cute.arch.fence_view_async_shared()
                akk_s, akk_g = cpasync.tma_partition(
                    akk_s2g_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_akk, 0, 2),
                    cute.group_modes(cute.local_tile(akk_s2g_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                cute.copy(akk_s2g_atom, akk_s, akk_g[(None, qh_idx)])
                kt_store_pipe.producer_commit()
                kt_store_pipe.producer_tail()


_META_THREADS = 128


class GDN2ChunkMetaKernel:
    """Single-block GPU kernel converting cu_seqlens into flat chunk descriptors."""

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        num_sequences: cutlass.Int32,
        max_chunks: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            cu_seqlens,
            seq_chunk_offsets,
            chunk_starts,
            chunk_valid_lens,
            num_sequences,
            max_chunks,
        ).launch(
            grid=(1, 1, 1),
            block=(_META_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        num_sequences: cutlass.Int32,
        max_chunks: cutlass.Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()

        # Thread 0 computes exact inclusive prefix of chunk counts across sequences.
        # For typical serving batches (N <= 256), this serial scan takes < 1 us on GPU.
        if tid == cutlass.Int32(0):
            acc = cutlass.Int32(0)
            seq_chunk_offsets[cutlass.Int32(0)] = cutlass.Int32(0)
            for s in cutlass.range(num_sequences, unroll=1):
                st = cutlass.Int32(cu_seqlens[s])
                en = cutlass.Int32(cu_seqlens[s + cutlass.Int32(1)])
                ln = en - st
                nc = (ln + cutlass.Int32(CHUNK_SIZE - 1)) // cutlass.Int32(CHUNK_SIZE)
                acc = acc + nc
                seq_chunk_offsets[s + cutlass.Int32(1)] = acc
        cute.arch.sync_threads()

        actual_chunks = cutlass.Int32(seq_chunk_offsets[num_sequences])

        # Zero-fill trailing padding chunk entries so K1 padding CTAs exit immediately.
        for c in cutlass.range(actual_chunks + tid, max_chunks, _META_THREADS, unroll=1):
            chunk_starts[c] = cutlass.Int32(0)
            chunk_valid_lens[c] = cutlass.Int32(0)

        # Populate active chunk descriptors in parallel across threads by sequence.
        for s in cutlass.range(tid, num_sequences, _META_THREADS, unroll=1):
            st = cutlass.Int32(cu_seqlens[s])
            en = cutlass.Int32(cu_seqlens[s + cutlass.Int32(1)])
            c_base = cutlass.Int32(seq_chunk_offsets[s])
            c_end = cutlass.Int32(seq_chunk_offsets[s + cutlass.Int32(1)])
            nc = c_end - c_base
            for lc in cutlass.range(nc, unroll=1):
                cs = st + lc * cutlass.Int32(CHUNK_SIZE)
                rem = en - cs
                vl = cutlass.Int32(CHUNK_SIZE)
                if rem < vl:
                    vl = rem
                chunk_starts[c_base + lc] = cs
                chunk_valid_lens[c_base + lc] = vl
