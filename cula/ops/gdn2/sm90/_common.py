# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL primitives for Hopper SM90a GDN2 prefill kernels."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T

from cula.ops._mlir_compat import llvm

from . import CHUNK_SIZE, MAX_SEQUENCES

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
    diagonal: cute.Tensor,
    erase_accumulator: cute.Tensor,
    valid_tokens: cutlass.Int32,
    query_block: cutlass.Constexpr,
    key_block: cutlass.Constexpr,
) -> None:
    masked = cute.make_fragment_like(erase_accumulator, cutlass.BFloat16)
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
            # Save each diagonal 8x8 before conversion, including masked tail rows.
            if local_row // 8 == local_column // 8:
                diagonal[local_row % 8, local_column % 8, global_row // 8] = erase_value
        else:
            # Strictly lower blocks: row > column and the column bound both
            # follow from the row bound.
            if global_row < valid_tokens:
                erase_value = erase_accumulator[element]
        masked[element] = cutlass.BFloat16(erase_value)
    cute.copy(
        erase_store_tiled,
        erase_store_thread.retile(masked),
        erase_store_thread.partition_D(
            inverse_blocks[None, None, query_block, key_block],
        ),
    )
