# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL primitives for Hopper SM90a GDN prefill kernels."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T

from cula.ops._mlir_compat import ir, llvm

from . import MAX_SEQUENCES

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
def _precomputed_lpt32_sequence(
    seq_chunk_offsets: cute.Tensor,
    sequence_rank: cutlass.Int32,
    num_sequences: cutlass.Int32,
) -> cutlass.Int32:
    """Read the stable descending chunk-count order built by GDNChunkMetaKernel."""
    return cutlass.Int32(seq_chunk_offsets[num_sequences + cutlass.Int32(2) + sequence_rank])


@cute.jit
def _inc(p: cute.Pointer) -> cutlass.Int32:
    return cute.arch.atomic_add(p, cutlass.Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def _inc_done(p: cute.Pointer) -> cutlass.Int32:
    # The last returning RMW acquires completion of every preceding State CTA.
    return cute.arch.atomic_add(p, cutlass.Int32(1), sem="acq_rel", scope="gpu")


@cute.jit
def _cas_next(p: cute.Pointer, t: cutlass.Int32) -> cutlass.Int32:
    return cute.arch.atomic_cas(p, cmp=t, val=t + cutlass.Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def _peek(p: cute.Pointer) -> cutlass.Int32:
    return cute.arch.load(p, cutlass.Int32, sem="relaxed", scope="gpu")


@cute.jit
def _acquire(p: cute.Pointer) -> cutlass.Int32:
    return cute.arch.load(p, cutlass.Int32, sem="acquire", scope="gpu")


@cute.jit
def _release(p: cute.Pointer, value: cutlass.Int32) -> None:
    cute.arch.store(p, value, sem="release", scope="gpu")


@cute.jit
def _fence_async_global() -> None:
    cute.arch.fence_proxy("async.global")


@cute.jit
def _fence_acq_rel_gpu() -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _sleep64() -> None:
    llvm.inline_asm(
        None,
        [],
        "nanosleep.u32 64;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cutlass.dsl_user_op
def _ptr_to_i64(ptr: cute.Pointer, *, loc=None, ip=None):
    addr = ptr.toint(loc=loc, ip=ip)
    return addr.ir_value(loc=loc, ip=ip) if hasattr(addr, "ir_value") else addr


@cutlass.dsl_user_op
def _store_global_cg_f32x4(
    addr_i64,
    v0,
    v1,
    v2,
    v3,
    byte_off: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> None:
    addr = addr_i64.ir_value(loc=loc, ip=ip) if hasattr(addr_i64, "ir_value") else addr_i64
    llvm.inline_asm(
        None,
        [
            addr,
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        f"st.global.cg.v4.f32 [$0 + {int(byte_off)}], {{$1, $2, $3, $4}};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def _load_global_cg_f32x4(
    addr_i64,
    byte_off: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
):
    addr = addr_i64.ir_value(loc=loc, ip=ip) if hasattr(addr_i64, "ir_value") else addr_i64
    struct_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    ret = llvm.inline_asm(
        struct_ty,
        [addr],
        f"ld.global.cg.v4.f32 {{$0, $1, $2, $3}}, [$4 + {int(byte_off)}];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), ret, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), ret, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), ret, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), ret, [3], loc=loc, ip=ip)),
    )


@cutlass.dsl_user_op
def _store_global_cs_f32x2(
    addr_i64,
    v0,
    v1,
    *,
    loc=None,
    ip=None,
) -> None:
    addr = addr_i64.ir_value(loc=loc, ip=ip) if hasattr(addr_i64, "ir_value") else addr_i64
    llvm.inline_asm(
        None,
        [
            addr,
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def _load_global_cs_f32x2(
    addr_i64,
    *,
    loc=None,
    ip=None,
):
    addr = addr_i64.ir_value(loc=loc, ip=ip) if hasattr(addr_i64, "ir_value") else addr_i64
    struct_ty = ir.Type.parse("!llvm.struct<(f32, f32)>")
    ret = llvm.inline_asm(
        struct_ty,
        [addr],
        "ld.global.cs.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), ret, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), ret, [1], loc=loc, ip=ip)),
    )
