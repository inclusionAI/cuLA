# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL primitives for Hopper SM90a GDN2 prefill kernels."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T

from cula.ops._mlir_compat import llvm

from . import CHUNK_SIZE, HEAD_SIZE, MAX_SEQUENCES

_INV_LN2 = 1.4426950408889634
_WARP_GROUP_SIZE = 128
_WGMMA_K = 16
_STATE_VALUE_TILE = 64
_MAX_SEQUENCE_SCHEDULE = MAX_SEQUENCES


@cute.jit
def _device_fail_closed() -> None:
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _convert_c_layout_to_a_layout(
    c_layout: cute.Layout,
    a_value_layout,
):
    """Convert a Hopper C-fragment layout to its matching RS-A layout."""

    return cute.make_layout(
        (
            a_value_layout,
            c_layout.shape[1],
            (
                c_layout.shape[2],
                cute.size(c_layout, mode=[0]) // cute.size(a_value_layout),
            ),
        ),
        stride=(
            c_layout.stride[0],
            c_layout.stride[1],
            (
                c_layout.stride[2],
                cute.size(a_value_layout, mode=[2]) * c_layout.stride[0][2],
            ),
        ),
    )


@cute.jit
def _make_acc_into_op(
    accumulator: cute.Tensor,
    tiled_mma: cute.TiledMma,
) -> cute.Tensor:
    operand = cute.make_rmem_tensor_like(
        _convert_c_layout_to_a_layout(
            accumulator.layout,
            tiled_mma.tv_layout_A.shape[1],
        ),
        cutlass.BFloat16,
    )
    operand_as_accumulator = cute.make_tensor(
        operand.iterator,
        accumulator.layout,
    )
    operand_as_accumulator.store(
        accumulator.load().to(cutlass.BFloat16),
    )
    return operand


@cute.jit
def _fence_f32_register(reg: cutlass.Float32) -> cutlass.Float32:
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [reg.ir_value()],
            "",
            "=f,0",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        ),
    )


@cute.jit
def _fence_u32_register(reg: cutlass.Uint32) -> cutlass.Uint32:
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [reg.ir_value()],
            "",
            "=r,0",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        ),
    )


@cute.jit
def _fence_register_fragment(fragment: cute.Tensor) -> None:
    if cutlass.const_expr(fragment.element_type is cutlass.Float32):
        values = cute.recast_tensor(fragment, cutlass.Float32)
        for item in cutlass.range(cute.size(values), unroll_full=True):
            values[item] = _fence_f32_register(values[item])
    else:
        values = cute.recast_tensor(fragment, cutlass.Uint32)
        for item in cutlass.range(cute.size(values), unroll_full=True):
            values[item] = _fence_u32_register(values[item])


@cute.jit
def _wgmma_gemm(
    tiled_mma: cute.TiledMma,
    accumulator: cute.Tensor,
    operand_a: cute.Tensor,
    operand_b: cute.Tensor,
    accumulate: bool,
) -> None:
    for k_block in cutlass.range(
        cute.size(operand_a, mode=[2]),
        unroll_full=True,
    ):
        tiled_mma.set(
            warpgroup.Field.ACCUMULATE,
            accumulate or k_block != 0,
        )
        cute.gemm(
            tiled_mma,
            accumulator,
            operand_a[(None, None, k_block)],
            operand_b[(None, None, k_block)],
            accumulator,
        )


@cute.jit
def _stable_lpt32_sequence(
    cu_seqlens: cute.Tensor,
    sequence_rank: cutlass.Int32,
    num_sequences: cutlass.Int32,
    lane: cutlass.Int32,
) -> cutlass.Int32:
    """Return the stable descending chunk-count sequence for one rank."""

    if num_sequences > cutlass.Int32(_MAX_SEQUENCE_SCHEDULE):
        _device_fail_closed()

    chunk_count = cutlass.Int32(-1)
    if lane < num_sequences:
        start = cutlass.Int64(cu_seqlens[lane])
        end = cutlass.Int64(
            cu_seqlens[lane + cutlass.Int32(1)],
        )
        if start < cutlass.Int64(0) or end <= start:
            _device_fail_closed()
        chunk_count = cutlass.Int32(
            (end - start + cutlass.Int64(CHUNK_SIZE - 1)) // cutlass.Int64(CHUNK_SIZE),
        )

    rank = cutlass.Int32(0)
    for source_lane in cutlass.range(num_sequences, unroll=0):
        other_chunk_count = cute.arch.shuffle_sync(
            chunk_count,
            source_lane,
        )
        if other_chunk_count > chunk_count or (other_chunk_count == chunk_count and source_lane < lane):
            rank = rank + cutlass.Int32(1)

    selected = cutlass.Int32(-1)
    if lane < num_sequences and rank == sequence_rank:
        selected = lane
    for delta in (16, 8, 4, 2, 1):
        other_selected = cute.arch.shuffle_sync_down(
            selected,
            delta,
        )
        if other_selected > selected:
            selected = other_selected
    sequence = cute.arch.shuffle_sync(selected, 0)
    if sequence < cutlass.Int32(0):
        _device_fail_closed()
    return sequence


_FACTOR_BLOCK = 16
_FACTOR_SUB_BLOCKS = CHUNK_SIZE // _FACTOR_BLOCK

_FACTOR_UPPER_PAIRS = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


def _factor_pair_scale(
    gs_delta: cute.Tensor,
    channel: cutlass.Int32,
    query_block: int,
    key_block: int,
) -> cutlass.Float32:
    """Per-channel exp(Gs(I) - REF(J)) for an off-diagonal pair, in FP32.

    The key operand is referenced at its next block start, so adjacent pairs
    need no correction at all and the deepest product multiplies two FP32
    delta rows. Everything stays FP32 until the fragment fold: an FP16 or
    BF16 intermediate here flushes physically meaningful products to zero
    (a uniform ``g = -1`` makes the distance-two product ``exp(-32)``).

    Trace-time helper (deliberately not ``@cute.jit``).
    """

    scale_value = cutlass.Float32(1.0)
    for step in range(query_block - key_block - 1):
        scale_value = scale_value * cutlass.Float32(
            gs_delta[
                channel,
                key_block + 2 + step,
            ],
        )
    return scale_value


@cute.jit
def _factor_block_pair(
    thread_mma,
    a_tiled_copy,
    b_tiled_copy,
    a_thread_copy,
    b_thread_copy,
    left_coordinates: cute.Tensor,
    key_coordinates: cute.Tensor,
    q_blocks: cute.Tensor,
    erase_blocks: cute.Tensor,
    k_blocks: cute.Tensor,
    gs_delta: cute.Tensor,
    gs_half: cute.Tensor,
    qk_accumulator: cute.Tensor,
    erase_accumulator: cute.Tensor,
    query_block: cutlass.Constexpr,
    key_block: cutlass.Constexpr,
) -> None:
    """Accumulate one 16x16 sub-block pair for both factor matrices.

    Operand fragments stream one 16-channel k-tile at a time through
    LdMatrix tiled copies so the producer warp group stays inside its
    register budget without scalar shared-memory traffic; the shared key
    fragment is loaded once per tile and used by both matrices.

    The stored key operand carries only non-positive exponents (referenced
    at its next block start), so every fold happens here at fragment load:

    - off-diagonal pairs multiply the key fragment by the FP32 delta-row
      product ``exp(Gs(I) - REF(J)) <= 1`` (adjacent pairs need none);
    - the diagonal pair rebases both sides to the geometric midpoint of the
      block-and-gap span: both sides multiply by the same BF16 row
      ``W[I] = exp((Gs(I) - REF(I))/2)``, one load and one multiply per
      element, reconstructing ``exp(G_i - G_j)`` exactly with every folded
      operand within ``exp(+40)`` of its input at the contract boundary.
    """

    q_tiles = cute.flat_divide(
        q_blocks[None, None, query_block, 0],
        (_FACTOR_BLOCK, _WGMMA_K),
    )
    erase_tiles = cute.flat_divide(
        erase_blocks[None, None, query_block, 0],
        (_FACTOR_BLOCK, _WGMMA_K),
    )
    key_tiles = cute.flat_divide(
        k_blocks[None, None, key_block, 0],
        (_FACTOR_BLOCK, _WGMMA_K),
    )
    for key_tile in cutlass.range_constexpr(HEAD_SIZE // _WGMMA_K):
        key_slice = key_tiles[None, None, 0, key_tile]
        key_fragment = thread_mma.make_fragment_B(
            thread_mma.partition_B(key_slice),
        )
        cute.copy(
            b_tiled_copy,
            b_thread_copy.partition_S(key_slice),
            b_thread_copy.retile(key_fragment),
        )
        if cutlass.const_expr(query_block > key_block + 1):
            # Fold exp(Gs(I) - REF(J)) <= 1 into the shared key fragment:
            # the folded operand is k * exp(Gs(I) - G_j) <= |k|. Adjacent
            # pairs are exact without any correction.
            for element in cutlass.range_constexpr(
                cute.size(key_fragment),
            ):
                _, tile_channel = key_coordinates[element]
                channel = cutlass.Int32(key_tile * _WGMMA_K) + tile_channel
                pair_scale = _factor_pair_scale(
                    gs_delta,
                    channel,
                    query_block,
                    key_block,
                )
                key_fragment[element] = cutlass.BFloat16(
                    cutlass.Float32(key_fragment[element]) * pair_scale,
                )
        if cutlass.const_expr(query_block == key_block):
            # Geometric-midpoint rebase of the key side: multiplying by W
            # gives k * exp((Gs + REF)/2 - G_j), bounded by |k| * exp(+40)
            # at the contract boundary. One BF16 load and one multiply per
            # element: no division, no branch, and no separate tail row --
            # preparation baked the clamped reference into W.
            for element in cutlass.range_constexpr(
                cute.size(key_fragment),
            ):
                _, tile_channel = key_coordinates[element]
                channel = cutlass.Int32(key_tile * _WGMMA_K) + tile_channel
                key_fragment[element] = cutlass.BFloat16(
                    cutlass.Float32(key_fragment[element])
                    * cutlass.Float32(
                        gs_half[
                            channel,
                            cutlass.Int32(query_block),
                        ],
                    ),
                )

        query_slice = q_tiles[None, None, 0, key_tile]
        query_fragment = thread_mma.make_fragment_A(
            thread_mma.partition_A(query_slice),
        )
        cute.copy(
            a_tiled_copy,
            a_thread_copy.partition_S(query_slice),
            a_thread_copy.retile(query_fragment),
        )
        erase_slice = erase_tiles[None, None, 0, key_tile]
        erase_fragment = thread_mma.make_fragment_A(
            thread_mma.partition_A(erase_slice),
        )
        cute.copy(
            a_tiled_copy,
            a_thread_copy.partition_S(erase_slice),
            a_thread_copy.retile(erase_fragment),
        )
        if cutlass.const_expr(query_block == key_block):
            # Geometric-midpoint rebase of both left fragments by the same W
            # row the key side used: the products reconstruct
            # exp(G_i - G_j) exactly, and each folded operand stays within
            # exp(+40) of its input at the contract boundary.
            for element in cutlass.range_constexpr(
                cute.size(query_fragment),
            ):
                _, tile_channel = left_coordinates[element]
                channel = cutlass.Int32(key_tile * _WGMMA_K) + tile_channel
                inverse_half = cutlass.Float32(
                    gs_half[
                        channel,
                        cutlass.Int32(query_block),
                    ],
                )
                query_fragment[element] = cutlass.BFloat16(
                    cutlass.Float32(query_fragment[element]) * inverse_half,
                )
                erase_fragment[element] = cutlass.BFloat16(
                    cutlass.Float32(erase_fragment[element]) * inverse_half,
                )
        cute.gemm(
            thread_mma,
            qk_accumulator,
            query_fragment,
            key_fragment,
            qk_accumulator,
        )
        cute.gemm(
            thread_mma,
            erase_accumulator,
            erase_fragment,
            key_fragment,
            erase_accumulator,
        )


@cute.jit
def _store_factor_qk_block(
    qk_store_tiled,
    qk_store_thread,
    block_coordinates: cute.Tensor,
    aqk_blocks: cute.Tensor,
    qk_accumulator: cute.Tensor,
    valid_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    query_block: cutlass.Constexpr,
    key_block: cutlass.Constexpr,
) -> None:
    masked = cute.make_fragment_like(qk_accumulator, cutlass.BFloat16)
    for element in cutlass.range_constexpr(cute.size(qk_accumulator)):
        local_row, local_column = block_coordinates[element]
        global_row = cutlass.Int32(query_block * _FACTOR_BLOCK) + local_row
        global_column = cutlass.Int32(key_block * _FACTOR_BLOCK) + local_column
        qk_value = cutlass.Float32(0.0)
        if cutlass.const_expr(query_block == key_block):
            # Diagonal blocks: the causal test is live; the column bound is
            # implied by column <= row < valid_tokens.
            if global_row < valid_tokens and global_row >= global_column:
                qk_value = qk_accumulator[element] * scale
        else:
            # Strictly lower blocks: row >= 16*I > 16*J + 15 >= column, so
            # causality and the column bound both follow from the row bound.
            if global_row < valid_tokens:
                qk_value = qk_accumulator[element] * scale
        masked[element] = cutlass.BFloat16(qk_value)
    cute.copy(
        qk_store_tiled,
        qk_store_thread.retile(masked),
        qk_store_thread.partition_D(
            aqk_blocks[None, None, query_block, key_block],
        ),
    )


@cute.jit
def _store_factor_erase_block(
    erase_store_tiled,
    erase_store_thread,
    block_coordinates: cute.Tensor,
    inverse_blocks: cute.Tensor,
    erase_accumulator: cute.Tensor,
    valid_tokens: cutlass.Int32,
    query_block: cutlass.Constexpr,
    key_block: cutlass.Constexpr,
) -> None:
    masked = cute.make_fragment_like(erase_accumulator, cutlass.Float16)
    for element in cutlass.range_constexpr(cute.size(erase_accumulator)):
        local_row, local_column = block_coordinates[element]
        global_row = cutlass.Int32(query_block * _FACTOR_BLOCK) + local_row
        global_column = cutlass.Int32(key_block * _FACTOR_BLOCK) + local_column
        erase_value = cutlass.Float32(0.0)
        if cutlass.const_expr(query_block == key_block):
            # Diagonal blocks: keep the strict-lower test; the column bound
            # is implied by column < row < valid_tokens.
            if global_row < valid_tokens and global_row > global_column:
                erase_value = erase_accumulator[element]
        else:
            # Strictly lower blocks: row > column and the column bound both
            # follow from the row bound.
            if global_row < valid_tokens:
                erase_value = erase_accumulator[element]
        masked[element] = cutlass.Float16(erase_value)
    cute.copy(
        erase_store_tiled,
        erase_store_thread.retile(masked),
        erase_store_thread.partition_D(
            inverse_blocks[None, None, query_block, key_block],
        ),
    )
