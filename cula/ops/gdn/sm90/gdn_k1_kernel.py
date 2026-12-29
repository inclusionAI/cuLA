# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stage 0 & Stage 1 Hopper SM90a GDN prefill kernels (WY representation).

Stage 0 (``GDNChunkMetaKernel``): single-CTA GPU builder for packed variable-length
chunk descriptors (bypassed when ``N == 1``).

Stage 1 (``GDNK1Kernel``): chunk-parallel ``(total_chunks, Hq)`` factorization,
triangular inverse, and WY projection kernel. Loads ``Q`` and ``K`` once per query
head via TMA, computes raw ``Q @ K^T`` and ``K @ K^T`` once in SS-mode WGMMA
registers, and iterates over the ``Hv // Hq`` grouped value heads to publish:
  - ``ws_aqk``: causal scaled ``(q_i . k_j) * exp(G_i - G_j) * scale``
  - ``ws_w``: ``(A_kk * exp(G_col)) @ K`` (`[64, 128]` BF16)
  - ``ws_u0``: ``A_kk @ V`` (`[64, 128]` BF16)
  - ``ws_g_factors``: ``exp(G_t)`` and ``exp(G_{L-1} - G_t)`` (`[2, 64]` FP32)
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warp, warpgroup

from . import CHUNK_SIZE, HEAD_SIZE, VALUE_SIZE
from ._common import (
    _INV_LN2,
    _MAX_SEQUENCE_SCHEDULE,
    _WARP_GROUP_SIZE,
    _WGMMA_K,
    _device_fail_closed,
    _inc,
    _wgmma_gemm,
)
from .collective_inverse_hmma import CollectiveInverse

_SMEM_ALLOCATOR = getattr(cutlass, "memory", cutlass.utils).SmemAllocator

_K1_BARRIER = 1
_K1_GATE_WARP = 2
_K1_TMA_WARP = 3
_K1_QK_TX_BYTES = 2 * CHUNK_SIZE * HEAD_SIZE * 2
_K1_V_TX_BYTES = CHUNK_SIZE * VALUE_SIZE * 2
_META_THREADS = 128


@cute.jit
def _load_smem_pair_f32(buf: cute.Tensor, idx: cutlass.Int32):
    # All 1D FP32 SMEM gate/split buffers are >=128B aligned and WGMMA C-fragment
    # column pairs (c0, c1 = c0 + 1) have even c0, so every 2-float slice is 8B aligned.
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64)
    vec = cute.make_rmem_tensor((2,), cutlass.Float32)
    cute.copy(atom, cute.make_tensor((buf.iterator + idx).align(8), cute.make_layout(2)), vec)
    return vec[0], vec[1]


@cute.jit
def _split_factors(
    lane: cutlass.Int32,
    p0: cutlass.Float32,
    p1: cutlass.Float32,
    last_g: cutlass.Float32,
    valid_tokens: cutlass.Int32,
    factors: cute.Tensor,
):
    # _scan_gates clamps every token's decay to <= 0.0 before the inclusive prefix
    # sum, so p[0] is the upper bound and p[valid_tokens - 1] (last_g) is the lower bound.
    hi = cute.arch.shuffle_sync(p0, 0)
    lo = last_g

    # Centered factors stay within 2**[-60, 60]. Wider spans use direct prefix differences.
    safe = hi - lo <= cutlass.Float32(120.0)
    if lane == cutlass.Int32(0):
        flag = cutlass.Float32(0.0)
        if safe:
            flag = cutlass.Float32(1.0)
        factors[2 * CHUNK_SIZE] = flag
    if safe:
        mid = cutlass.Float32(0.5) * lo + cutlass.Float32(0.5) * hi
        for half in cutlass.range_constexpr(2):
            t = lane + cutlass.Int32(32 * half)
            p = p0 if half == 0 else p1
            pos = cutlass.Float32(0.0)
            neg = cutlass.Float32(0.0)
            if t < valid_tokens:
                z = p - mid
                # Restore low bits lost when centering a small prefix far from zero.
                # |z| <= 60, so the quadratic term is below FP32 precision.
                correction = (p - (z + mid)) * cutlass.Float32(0.6931471805599453)
                pos = cute.math.exp2(z, fastmath=True) * (cutlass.Float32(1.0) + correction)
                neg = cute.math.exp2(-z, fastmath=True) * (cutlass.Float32(1.0) - correction)
            factors[t] = pos
            factors[CHUNK_SIZE + t] = neg


@cute.jit
def _pack4(dst: cute.Tensor, base: cutlass.Constexpr, values: cute.Tensor):
    # Convert two adjacent pairs at a time, retaining the MMA fragment's logical order.
    packed = cute.make_rmem_tensor((4,), cutlass.BFloat16)
    packed.store(values.load().to(cutlass.BFloat16))
    for i in cutlass.range_constexpr(4):
        dst[base + i] = packed[i]


@cute.jit
def _scaled_qk(
    raw_q: cutlass.Float32,
    raw_k: cutlass.Float32,
    qr: cutlass.Float32,
    kr: cutlass.Float32,
    gc: cutlass.Float32,
    scale: cutlass.Float32,
    split: cutlass.Constexpr,
    has_g: cutlass.Constexpr,
):
    if cutlass.const_expr(split):
        aq = raw_q * (qr * gc)
        ak = raw_k * (kr * gc)
    elif cutlass.const_expr(has_g):
        decay = cute.math.exp2(qr - gc, fastmath=True)
        aq = raw_q * decay * scale
        ak = raw_k * decay * kr
    else:
        aq = raw_q * scale
        ak = raw_k * kr
    return aq, ak


@cute.jit
def _qk_quad(
    valid_tokens: cutlass.Int32,
    r0: cutlass.Int32,
    r2: cutlass.Int32,
    coords: cute.Tensor,
    raw_q: cute.Tensor,
    raw_k: cute.Tensor,
    prefix: cute.Tensor,
    factors: cute.Tensor,
    seeds: cute.Tensor,
    scale: cutlass.Float32,
    aqk: cute.Tensor,
    akk: cute.Tensor,
    qr0: cutlass.Float32,
    qr2: cutlass.Float32,
    kr0: cutlass.Float32,
    kr2: cutlass.Float32,
    full_tile: cutlass.Constexpr,
    split: cutlass.Constexpr,
    has_g: cutlass.Constexpr,
    j: cutlass.Constexpr,
    q: cutlass.Constexpr,
    diagonal: cutlass.Constexpr,
):
    base = 8 * j + 4 * q
    _, c0 = coords[base]
    _, c1 = coords[base + 1]
    if cutlass.const_expr(split):
        gc0, gc1 = _load_smem_pair_f32(factors, cutlass.Int32(CHUNK_SIZE) + c0)
    elif cutlass.const_expr(has_g):
        gc0, gc1 = _load_smem_pair_f32(prefix, c0)
    else:
        gc0 = cutlass.Float32(0.0)
        gc1 = cutlass.Float32(0.0)
    qa = cute.make_rmem_tensor((4,), cutlass.Float32)
    ka = cute.make_rmem_tensor((4,), cutlass.Float32)
    for off in cutlass.range_constexpr(4):
        elem = base + off
        row = r0 if off < 2 else r2
        col = c0 if off % 2 == 0 else c1
        qr = qr0 if off < 2 else qr2
        kr = kr0 if off < 2 else kr2
        gc = gc0 if off % 2 == 0 else gc1
        qv = cutlass.Float32(0.0)
        kv = cutlass.Float32(0.0)
        # In a diagonal 16x16 tile, off//2 and q are the 8x8 row/column indices.
        if cutlass.const_expr(not diagonal or off // 2 > q):
            if cutlass.const_expr(full_tile):
                qv, kv = _scaled_qk(raw_q[elem], raw_k[elem], qr, kr, gc, scale, split, has_g)
            else:
                if row < valid_tokens:
                    qv, kv = _scaled_qk(raw_q[elem], raw_k[elem], qr, kr, gc, scale, split, has_g)
        elif cutlass.const_expr(off // 2 == q):
            if cutlass.const_expr(full_tile):
                if row > col:
                    qv, kv = _scaled_qk(raw_q[elem], raw_k[elem], qr, kr, gc, scale, split, has_g)
                elif row == col:
                    qv = raw_q[elem] * scale
            else:
                if row < valid_tokens:
                    if row > col:
                        qv, kv = _scaled_qk(raw_q[elem], raw_k[elem], qr, kr, gc, scale, split, has_g)
                    elif row == col:
                        qv = raw_q[elem] * scale
            seed = kv
            if row == col:
                seed = cutlass.Float32(1.0)
            seeds[row % 8, (col % 8) // 2, off % 2, 2 * j + q] = seed
        qa[off] = qv
        ka[off] = kv
    _pack4(aqk, base, qa)
    _pack4(akk, base, ka)


@cute.jit
def _prepare_qk(
    warp_idx: cutlass.Int32,
    valid_tokens: cutlass.Int32,
    r0: cutlass.Int32,
    r2: cutlass.Int32,
    coords: cute.Tensor,
    raw_q: cute.Tensor,
    raw_k: cute.Tensor,
    prefix: cute.Tensor,
    beta: cute.Tensor,
    seeds: cute.Tensor,
    scale: cutlass.Float32,
    aqk: cute.Tensor,
    akk: cute.Tensor,
    factors: cute.Tensor,
    full_tile: cutlass.Constexpr,
    split: cutlass.Constexpr,
    has_g: cutlass.Constexpr,
):
    br0 = beta[r0]
    br2 = beta[r2]
    if cutlass.const_expr(split):
        er0 = factors[r0]
        er2 = factors[r2]
        qr0 = er0 * scale
        qr2 = er2 * scale
        kr0 = er0 * br0
        kr2 = er2 * br2
    else:
        if cutlass.const_expr(has_g):
            qr0 = prefix[r0]
            qr2 = prefix[r2]
        else:
            qr0 = cutlass.Float32(0.0)
            qr2 = cutlass.Float32(0.0)
        kr0 = br0
        kr2 = br2
    args = (valid_tokens, r0, r2, coords, raw_q, raw_k, prefix, factors, seeds, scale, aqk, akk, qr0, qr2, kr0, kr2)
    for j in cutlass.range_constexpr(4):
        if cutlass.const_expr(j < 3):
            if warp_idx > j:
                for q in cutlass.range_constexpr(2):
                    _qk_quad(*args, full_tile, split, has_g, j, q, False)
            elif warp_idx == j:
                for q in cutlass.range_constexpr(2):
                    _qk_quad(*args, full_tile, split, has_g, j, q, True)
            elif cutlass.const_expr(j > 0):
                for off in cutlass.range_constexpr(8):
                    aqk[j * 8 + off] = cutlass.BFloat16(0.0)
                    akk[j * 8 + off] = cutlass.BFloat16(0.0)
        else:
            if warp_idx == j:
                for q in cutlass.range_constexpr(2):
                    _qk_quad(*args, full_tile, split, has_g, j, q, True)
            else:
                for off in cutlass.range_constexpr(8):
                    aqk[j * 8 + off] = cutlass.BFloat16(0.0)
                    akk[j * 8 + off] = cutlass.BFloat16(0.0)


@cute.jit
def _wy_quad(
    valid_tokens: cutlass.Int32,
    r0: cutlass.Int32,
    r2: cutlass.Int32,
    coords: cute.Tensor,
    beta: cute.Tensor,
    g_exp: cute.Tensor,
    u0: cute.Tensor,
    w: cute.Tensor,
    full_tile: cutlass.Constexpr,
    j: cutlass.Constexpr,
    q: cutlass.Constexpr,
    diagonal: cutlass.Constexpr,
):
    base = 8 * j + 4 * q
    _, c0 = coords[base]
    bc0, bc1 = _load_smem_pair_f32(beta, c0)
    bg0, bg1 = _load_smem_pair_f32(g_exp, c0)
    ua = cute.make_rmem_tensor((4,), cutlass.Float32)
    wa = cute.make_rmem_tensor((4,), cutlass.Float32)
    for off in cutlass.range_constexpr(4):
        row = r0 if off < 2 else r2
        bc = bc0 if off % 2 == 0 else bc1
        bg = bg0 if off % 2 == 0 else bg1
        inv = cutlass.Float32(0.0)
        if cutlass.const_expr(not diagonal or off // 2 >= q):
            if cutlass.const_expr(full_tile):
                inv = cutlass.Float32(w[base + off])
            else:
                if row < valid_tokens:
                    inv = cutlass.Float32(w[base + off])
        if cutlass.const_expr(diagonal and off // 2 < q):
            ua[off] = cutlass.Float32(0.0)
            wa[off] = cutlass.Float32(0.0)
        else:
            ua[off] = inv * bc
            wa[off] = inv * bg
    _pack4(u0, base, ua)
    _pack4(w, base, wa)


@cute.jit
def _prepare_wy(
    warp_idx: cutlass.Int32,
    valid_tokens: cutlass.Int32,
    r0_qk: cutlass.Int32,
    r2_qk: cutlass.Int32,
    qk_coords: cute.Tensor,
    s_beta: cute.Tensor,
    s_g_exp: cute.Tensor,
    u0_bf16: cute.Tensor,
    kk_bf16: cute.Tensor,
    full_tile: cutlass.Constexpr,
):
    args = (valid_tokens, r0_qk, r2_qk, qk_coords, s_beta, s_g_exp, u0_bf16, kk_bf16)
    for j in cutlass.range_constexpr(4):
        if cutlass.const_expr(j < 3):
            if warp_idx > j:
                for q in cutlass.range_constexpr(2):
                    _wy_quad(*args, full_tile, j, q, False)
            elif warp_idx == j:
                for q in cutlass.range_constexpr(2):
                    _wy_quad(*args, full_tile, j, q, True)
            elif cutlass.const_expr(j > 0):
                for off in cutlass.range_constexpr(8):
                    u0_bf16[j * 8 + off] = cutlass.BFloat16(0.0)
                    kk_bf16[j * 8 + off] = cutlass.BFloat16(0.0)
        else:
            if warp_idx == j:
                for q in cutlass.range_constexpr(2):
                    _wy_quad(*args, full_tile, j, q, True)
            else:
                for off in cutlass.range_constexpr(8):
                    u0_bf16[j * 8 + off] = cutlass.BFloat16(0.0)
                    kk_bf16[j * 8 + off] = cutlass.BFloat16(0.0)


class GDNK1Kernel:
    """Chunk-parallel shared-QK intra-chunk factorization, inverse, and WY kernel."""

    def __init__(
        self,
        *,
        gva_ratio: int = 1,
        single_sequence: bool = False,
        strided_inputs: bool = False,
        has_g: bool = True,
        has_beta: bool = True,
        fold_scale: bool = False,
        clear_stage2_control: bool = False,
        inline_meta: bool = False,
    ) -> None:
        assert not (clear_stage2_control and inline_meta)
        assert not (clear_stage2_control and not single_sequence)
        assert not (inline_meta and single_sequence)
        self.gva_ratio = gva_ratio
        self.single_sequence = single_sequence
        self.strided_inputs = strided_inputs
        self.has_g = has_g
        self.has_beta = has_beta
        self.fold_scale = fold_scale
        self.clear_stage2_control = clear_stage2_control
        self.inline_meta = inline_meta
        # Use one predicate for both async copies and their wait. Optional
        # inputs use the same masked scalar loader on every head.
        self.stage_gates = gva_ratio == 3 and has_g and has_beta

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        g: cute.Tensor,
        beta: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        ws_aqk: cute.Tensor,
        ws_w: cute.Tensor,
        ws_u0: cute.Tensor,
        ws_g_factors: cute.Tensor,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        seq_chunk_offsets: cute.Tensor,
        k1_counter: cute.Tensor,
        num_sequences: cutlass.Int32,
        sm_count: cutlass.Int32,
        cu_seqlens: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        qk_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, CHUNK_SIZE, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        wy_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, HEAD_SIZE, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        qk_mma = cute.make_tiled_mma(cute.make_mma_atom(qk_op), cute.make_layout((1, 1, 1)))
        wy_mma = cute.make_tiled_mma(cute.make_mma_atom(wy_op), cute.make_layout((1, 1, 1)))

        op_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        qk_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE), (0, 1))
        tok_op_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, CHUNK_SIZE), (0, 1))
        inv_layout = cute.make_layout((CHUNK_SIZE, CHUNK_SIZE), stride=(CHUNK_SIZE + 8, 1))

        q_heads = cute.size(q, mode=[1])
        v_heads = cute.size(v, mode=[1])
        token_extent = cute.size(q, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            q_g = cute.make_tensor(
                q.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q.stride[0], 1, q.stride[1])),
            )
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(k.stride[0], 1, k.stride[1])),
            )
            v_g = cute.make_tensor(
                v.iterator,
                cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v.stride[0], 1, v.stride[1])),
            )
        else:
            raw_qk_gl = cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE))
            raw_v_gl = cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v_heads * VALUE_SIZE, 1, VALUE_SIZE))
            q_g = cute.make_tensor(q.iterator, raw_qk_gl)
            k_g = cute.make_tensor(k.iterator, raw_qk_gl)
            v_g = cute.make_tensor(v.iterator, raw_v_gl)

        q_atom, q_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), q_g, qk_layout, (CHUNK_SIZE, HEAD_SIZE))
        k_atom, k_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), k_g, qk_layout, (CHUNK_SIZE, HEAD_SIZE))
        v_atom, v_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), v_g, qk_layout, (CHUNK_SIZE, VALUE_SIZE)
        )

        vh_chunks = total_chunks * num_v_heads
        ws_tok_gl = cute.make_layout((CHUNK_SIZE, CHUNK_SIZE, vh_chunks), stride=(CHUNK_SIZE, 1, CHUNK_SIZE * CHUNK_SIZE))
        ws_key_gl = cute.make_layout((CHUNK_SIZE, HEAD_SIZE, vh_chunks), stride=(HEAD_SIZE, 1, CHUNK_SIZE * HEAD_SIZE))
        aqk_s2g_atom, aqk_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_aqk.iterator, ws_tok_gl),
            tok_op_layout,
            (CHUNK_SIZE, CHUNK_SIZE),
        )
        w_s2g_atom, w_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_w.iterator, ws_key_gl),
            qk_layout,
            (CHUNK_SIZE, HEAD_SIZE),
        )
        u0_s2g_atom, u0_s2g_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.make_tensor(ws_u0.iterator, ws_key_gl),
            qk_layout,
            (CHUNK_SIZE, VALUE_SIZE),
        )

        meta_table_elems = (_MAX_SEQUENCE_SCHEDULE + 1) if self.inline_meta else 1

        @cute.struct
        class SharedStorage:
            # Place 1024B-aligned swizzled matrix buffers first (zero inter-buffer padding).
            # raw_q (16 KiB): Q -> AQK and AKK_U0 (8 KiB each)
            raw_q: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            # raw_k (16 KiB): persistent s_k / s_k_ds across all GVA value heads
            raw_k: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            # raw_v (16 KiB): V -> U0 per value head
            raw_v: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            # inv_scratch (16 KiB): s_inverse / s_diagonal / s_partial -> s_out_w (16 KiB)
            inv_scratch: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            # akk_buf (8 KiB): optional split factors, then s_akk_w for WGMMA W
            akk_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(tok_op_layout)], 1024]
            g_prefix: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, CHUNK_SIZE], 128]
            g_exp: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, CHUNK_SIZE], 128]
            beta_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, CHUNK_SIZE], 128]
            qk_barriers: cute.struct.MemRange[cutlass.Int64, 2]
            v_barriers: cute.struct.MemRange[cutlass.Int64, 2]
            s_next_tile: cute.struct.MemRange[cutlass.Int32, 1]
            seq_off: cute.struct.MemRange[cutlass.Int32, meta_table_elems]
            seq_cu: cute.struct.MemRange[cutlass.Int32, meta_table_elems]

        assert cute.cosize(qk_layout) == 8192
        assert cute.cosize(tok_op_layout) == 4096
        assert cute.cosize(inv_layout) == 4600
        self.shared_storage = SharedStorage
        smem_bytes = self.shared_storage.size_in_bytes()
        # 72 KiB of matrix storage plus one gate slot, four mbarriers, s_next_tile, and optional inline meta tables
        # (<= 73 KiB without inline_meta, <= 74 KiB with inline_meta; strictly 3 CTAs/SM on H20).
        max_smem_bytes = 74 * 1024 if self.inline_meta else 73 * 1024
        assert smem_bytes <= max_smem_bytes

        total_tiles = num_q_heads * total_chunks
        grid_x = total_tiles
        grid_y = cutlass.Int32(1)
        if cutlass.const_expr(not self.single_sequence):
            wave_slots = sm_count * cutlass.Int32(3)
            if wave_slots < grid_x:
                grid_x = wave_slots
        else:
            stream_min = cutlass.Int32(512)
            if total_tiles >= stream_min:
                wave_slots = sm_count * cutlass.Int32(3)
                if wave_slots < grid_x:
                    grid_x = wave_slots

        self.kernel(
            q_atom,
            q_tma,
            k_atom,
            k_tma,
            v_atom,
            v_tma,
            aqk_s2g_atom,
            aqk_s2g_tma,
            w_s2g_atom,
            w_s2g_tma,
            u0_s2g_atom,
            u0_s2g_tma,
            g,
            beta,
            chunk_starts,
            chunk_valid_lens,
            ws_g_factors,
            seq_chunk_offsets,
            k1_counter,
            cu_seqlens,
            total_tokens,
            total_chunks,
            num_q_heads,
            num_v_heads,
            num_sequences,
            scale,
            qk_mma,
            wy_mma,
            qk_layout,
            tok_op_layout,
            inv_layout,
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(_WARP_GROUP_SIZE, 1, 1),
            min_blocks_per_mp=3,
            smem=smem_bytes,
            stream=stream,
        )

    @cute.jit
    def _store_wy(self, acc: cute.Tensor, dst: cute.Tensor, tid: cutlass.Int32):
        # The m64n128 accumulator consists of eight consecutive m64n16
        # fragments. Convert only the eight values needed by one STMatrix.x4.
        op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, 16, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        mma = cute.make_tiled_mma(cute.make_mma_atom(op), cute.make_layout((1, 1, 1)))
        atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
        copy = cute.make_tiled_copy_C(atom, mma)
        thr = copy.get_slice(tid)
        pub = cute.make_rmem_tensor(mma.get_slice(tid).partition_shape_C((CHUNK_SIZE, 16)), cutlass.BFloat16)
        tiles = cute.flat_divide(dst, (CHUNK_SIZE, 16))
        assert cute.size(pub) == 8
        assert cute.size(acc) == 64
        acc_slices = cute.make_tensor(acc.iterator, cute.make_layout((8, 8), stride=(1, 8)))
        pub_vec = cute.make_tensor(pub.iterator, cute.make_layout((8,), stride=(1,)))
        for j in cutlass.range_constexpr(8):
            pub_vec.store(acc_slices[None, j].load().to(cutlass.BFloat16))
            tile = thr.partition_D(tiles[None, None, 0, j])
            cute.copy(copy, thr.retile(pub), cute.make_tensor(tile.iterator.align(16), tile.layout))

    @cute.jit
    def _tile_coords(self, tile: cutlass.Int32, chunks: cutlass.Int32, heads: cutlass.Int32):
        # State consumers start at chunk zero. Use the same reversed mapping
        # for both the current tile and the lookahead TMA coordinates.
        physical_chunk = tile // heads
        return chunks - 1 - physical_chunk, tile - physical_chunk * heads

    @cute.jit
    def _lookup_inline_chunk(
        self,
        chunk_idx: cutlass.Int32,
        s_seq_off: cute.Tensor,
        s_cu: cute.Tensor,
    ):
        seq = cutlass.Int32(0)
        for bit in cutlass.range_constexpr(5):
            mid = seq + cutlass.Int32(16 >> bit)
            if s_seq_off[mid] <= chunk_idx:
                seq = mid
        chunk_start = s_cu[seq] + (chunk_idx - s_seq_off[seq]) * cutlass.Int32(CHUNK_SIZE)
        valid_tokens = cutlass.Int32(CHUNK_SIZE)
        rem = s_cu[seq + cutlass.Int32(1)] - chunk_start
        if rem < valid_tokens:
            valid_tokens = rem
        return chunk_start, valid_tokens

    @cute.jit
    def _load_qk(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        s_q: cute.Tensor,
        s_k: cute.Tensor,
        chunk_start: cutlass.Int32,
        q_head: cutlass.Int32,
        qk_pipe: pipeline.PipelineTmaAsync,
        qk_prod: pipeline.PipelineState,
    ):
        q_use = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
        k_use = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
        q_tile = cute.zipped_divide(q_use[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
        ]
        k_tile = cute.zipped_divide(k_use[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
        ]
        q_s, q_g_p = cpasync.tma_partition(
            q_atom, 0, cute.make_layout(1), cute.group_modes(s_q, 0, 2), cute.group_modes(q_tile, 0, 2)
        )
        k_s, k_g_p = cpasync.tma_partition(
            k_atom, 0, cute.make_layout(1), cute.group_modes(s_k, 0, 2), cute.group_modes(k_tile, 0, 2)
        )
        qk_pipe.producer_acquire(qk_prod)
        bar0 = qk_pipe.producer_get_barrier(qk_prod)
        cute.copy(q_atom, q_g_p, q_s, tma_bar_ptr=bar0)
        cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar0)
        qk_pipe.producer_commit(qk_prod)

    @cute.jit
    def _load_v(
        self,
        atom: cute.CopyAtom,
        view: cute.Tensor,
        s_v: cute.Tensor,
        head: cutlass.Int32,
        pipe: pipeline.PipelineTmaAsync,
        prod: pipeline.PipelineState,
    ):
        tile = cute.zipped_divide(view[None, None, head], (CHUNK_SIZE, VALUE_SIZE))[
            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
        ]
        dst, src = cpasync.tma_partition(
            atom, 0, cute.make_layout(1), cute.group_modes(s_v, 0, 2), cute.group_modes(tile, 0, 2)
        )
        pipe.producer_acquire(prod)
        cute.copy(atom, src, dst, tma_bar_ptr=pipe.producer_get_barrier(prod))
        pipe.producer_commit(prod)

    @cute.jit
    def _load_gates(
        self,
        g: cute.Tensor,
        beta: cute.Tensor,
        chunk_start: cutlass.Int32,
        valid_tokens: cutlass.Int32,
        gate_head: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        t0 = lane
        t1 = lane + cutlass.Int32(32)
        g0 = cutlass.Float32(0.0)
        g1 = cutlass.Float32(0.0)
        b0 = cutlass.Float32(0.0)
        b1 = cutlass.Float32(0.0)
        if t0 < valid_tokens:
            if cutlass.const_expr(self.has_g):
                g0 = cutlass.Float32(g[chunk_start + t0, gate_head])
            if cutlass.const_expr(self.has_beta):
                b0 = cutlass.Float32(beta[chunk_start + t0, gate_head])
            else:
                b0 = cutlass.Float32(1.0)
        if t1 < valid_tokens:
            if cutlass.const_expr(self.has_g):
                g1 = cutlass.Float32(g[chunk_start + t1, gate_head])
            if cutlass.const_expr(self.has_beta):
                b1 = cutlass.Float32(beta[chunk_start + t1, gate_head])
            else:
                b1 = cutlass.Float32(1.0)
        return g0, g1, b0, b1

    @cute.jit
    def _stage_gate(
        self,
        gate: cute.Tensor,
        slot: cute.Tensor,
        chunk_start: cutlass.Int32,
        valid_tokens: cutlass.Int32,
        head: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        # Tokens are strided in global memory. Each lane copies one FP32
        # per half, forming a source address only for a valid token.
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=32)
        scalar = cute.make_layout(1)
        for half in cutlass.range_constexpr(2):
            t = lane + cutlass.Int32(32 * half)
            if t < valid_tokens:
                src = cute.domain_offset((chunk_start + t, head), gate)
                cute.copy(atom, cute.make_tensor(src.iterator, scalar), cute.make_tensor(slot.iterator + t, scalar))
            else:
                slot[t] = cutlass.Float32(0.0)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _scan_gates(
        self,
        lane: cutlass.Int32,
        g0: cutlass.Float32,
        g1: cutlass.Float32,
        valid_tokens: cutlass.Int32,
        chunk_idx: cutlass.Int32,
        gate_head: cutlass.Int32,
        scale: cutlass.Float32,
        s_g_prefix: cute.Tensor,
        s_g_exp: cute.Tensor,
        s_beta: cute.Tensor,
        s_split: cute.Tensor,
        ws_g_factors: cute.Tensor,
    ):
        t0 = lane
        t1 = lane + cutlass.Int32(32)
        if cutlass.const_expr(not self.has_g):
            # Every head needs its own workspace factors, even with no decay.
            # Publish the identity directly, including explicit zeros on tails.
            for half in cutlass.range_constexpr(2):
                t = t0 if half == 0 else t1
                factor = cutlass.Float32(0.0)
                if t < valid_tokens:
                    factor = cutlass.Float32(1.0)
                s_g_prefix[t] = cutlass.Float32(0.0)
                if cutlass.const_expr(self.has_beta):
                    s_g_exp[t] = factor * s_beta[t]
                else:
                    s_g_exp[t] = factor
                if cutlass.const_expr(self.fold_scale):
                    ws_g_factors[chunk_idx, gate_head, cutlass.Int32(0), t] = factor * scale
                else:
                    ws_g_factors[chunk_idx, gate_head, cutlass.Int32(0), t] = factor
                ws_g_factors[chunk_idx, gate_head, cutlass.Int32(1), t] = factor
        else:
            inv_ln2 = cutlass.Float32(_INV_LN2)
            p0 = g0 * inv_ln2
            p1 = g1 * inv_ln2
            if p0 > cutlass.Float32(0.0):
                p0 = cutlass.Float32(0.0)
            if p1 > cutlass.Float32(0.0):
                p1 = cutlass.Float32(0.0)
            for log_off in cutlass.range_constexpr(5):
                off = 1 << log_off
                v0_sh = cute.arch.shuffle_sync_up(p0, off, mask_and_clamp=0)
                v1_sh = cute.arch.shuffle_sync_up(p1, off, mask_and_clamp=0)
                if lane >= cutlass.Int32(off):
                    p0 = p0 + v0_sh
                    p1 = p1 + v1_sh
            carry = cute.arch.shuffle_sync(p0, 31)
            p1 = p1 + carry
            s_g_prefix[t0] = p0
            s_g_prefix[t1] = p1
            last_t = valid_tokens - cutlass.Int32(1)
            last_g = cute.arch.shuffle_sync(p0, last_t)
            if last_t >= cutlass.Int32(32):
                last_g = cute.arch.shuffle_sync(p1, last_t - cutlass.Int32(32))
            _split_factors(lane, p0, p1, last_g, valid_tokens, s_split)
            for half in cutlass.range_constexpr(2):
                t = t0 if half == 0 else t1
                p = p0 if half == 0 else p1
                gf0 = cutlass.Float32(0.0)
                gf1 = cutlass.Float32(0.0)
                if t < valid_tokens:
                    gf0 = cute.math.exp2(p, fastmath=True)
                    gf1 = cute.math.exp2(last_g - p, fastmath=True)
                if cutlass.const_expr(self.has_beta):
                    s_g_exp[t] = gf0 * s_beta[t]
                else:
                    s_g_exp[t] = gf0
                if cutlass.const_expr(self.fold_scale):
                    ws_g_factors[chunk_idx, gate_head, cutlass.Int32(0), t] = gf0 * scale
                else:
                    ws_g_factors[chunk_idx, gate_head, cutlass.Int32(0), t] = gf0
                ws_g_factors[chunk_idx, gate_head, cutlass.Int32(1), t] = gf1

    @cute.jit
    def _run_gva(
        self,
        storage,
        tid: cutlass.Int32,
        first_tile: cutlass.Int32,
        grid_x: cutlass.Int32,
        actual_chunks: cutlass.Int32,
        active_tiles: cutlass.Int32,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        v_atom: cute.CopyAtom,
        v_tma: cute.Tensor,
        aqk_s2g_atom: cute.CopyAtom,
        aqk_s2g_tma: cute.Tensor,
        w_s2g_atom: cute.CopyAtom,
        w_s2g_tma: cute.Tensor,
        u0_s2g_atom: cute.CopyAtom,
        u0_s2g_tma: cute.Tensor,
        g: cute.Tensor,
        beta: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        ws_g_factors: cute.Tensor,
        k1_counter: cute.Tensor,
        total_tokens: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        qk_mma: cute.TiledMma,
        wy_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        inv_layout: cute.Layout,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % cutlass.Int32(32)
        gva_ratio = cutlass.Int32(self.gva_ratio)
        qk_ds_layout = cute.select(qk_layout, [1, 0])
        meta_table_elems = (_MAX_SEQUENCE_SCHEDULE + 1) if self.inline_meta else 1
        meta_layout = cute.make_layout((meta_table_elems,), stride=(1,))
        s_seq_off = storage.seq_off.get_tensor(meta_layout)
        s_cu = storage.seq_cu.get_tensor(meta_layout)

        s_q = storage.raw_q.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_aqk = cute.make_tensor(
            cute.recast_ptr(storage.raw_q.data_ptr(), swizzle_=tok_op_layout.inner, dtype=cutlass.BFloat16),
            tok_op_layout.outer,
        )
        s_akk_u0 = cute.make_tensor(
            cute.recast_ptr(storage.raw_q.data_ptr() + 4096, swizzle_=tok_op_layout.inner, dtype=cutlass.BFloat16),
            tok_op_layout.outer,
        )

        s_k = storage.raw_k.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_k_ds = storage.raw_k.get_tensor(qk_ds_layout.outer, swizzle=qk_ds_layout.inner)

        s_v = storage.raw_v.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_v_ds = storage.raw_v.get_tensor(qk_ds_layout.outer, swizzle=qk_ds_layout.inner)
        s_out_u0 = s_v

        s_out_w = storage.inv_scratch.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_inverse = cute.make_tensor(
            cute.recast_ptr(storage.inv_scratch.data_ptr(), dtype=cutlass.BFloat16),
            inv_layout,
        )
        diag_layout = cute.make_layout((8, 4, 2, 8), stride=(4, 1, 32, 64))
        partial_layout = cute.make_layout((32, (4, 2), 2), stride=(4, (1, 128), 256))
        assert cute.cosize(diag_layout) == 512
        assert cute.cosize(partial_layout) == 512
        s_diagonal = cute.make_tensor(
            cute.recast_ptr(storage.inv_scratch.data_ptr(), dtype=cutlass.Float32) + 2304,
            diag_layout,
        )
        s_partial = cute.make_tensor(
            cute.recast_ptr(storage.inv_scratch.data_ptr(), dtype=cutlass.Float32) + 2816,
            partial_layout,
        )

        s_akk_w = storage.akk_buf.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
        # The 516 B split view is dead at the Loop 1 exit barrier, before
        # WY publishes s_akk_w. GVA's next scan starts after W retires.
        s_split = cute.make_tensor(
            cute.recast_ptr(storage.akk_buf.data_ptr(), dtype=cutlass.Float32), cute.make_layout(2 * CHUNK_SIZE + 1)
        )
        gate_layout = cute.make_layout((CHUNK_SIZE,), stride=(1,))
        s_g_prefix = storage.g_prefix.get_tensor(gate_layout)
        s_g_exp = storage.g_exp.get_tensor(gate_layout)
        s_beta = storage.beta_buf.get_tensor(gate_layout)
        s_next_tile = storage.s_next_tile.get_tensor(cute.make_layout((1,), stride=(1,)))

        qk_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.qk_barriers.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K1_QK_TX_BYTES,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        v_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.v_barriers.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K1_V_TX_BYTES,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        store_pipe = pipeline.PipelineTmaStore.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        )
        cute.arch.sync_threads()

        qk_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        qk_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        v_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        qk_thr = qk_mma.get_slice(tid)
        qk_coords = qk_thr.partition_C(cute.make_identity_tensor((CHUNK_SIZE, CHUNK_SIZE)))
        r0_qk, _ = qk_coords[0]
        r2_qk, _ = qk_coords[2]
        q_op_a = qk_thr.make_fragment_A(qk_thr.partition_A(s_q))
        k_op_a = qk_thr.make_fragment_A(qk_thr.partition_A(s_k))
        k_op_b = qk_thr.make_fragment_B(qk_thr.partition_B(s_k))

        aqk_r2s_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
            cutlass.BFloat16,
        )
        aqk_r2s_copy = cute.make_tiled_copy_C(aqk_r2s_atom, qk_mma)
        aqk_copy_thr = aqk_r2s_copy.get_slice(tid)
        aqk_dst_raw = aqk_copy_thr.partition_D(s_aqk)
        aqk_dst = cute.make_tensor(aqk_dst_raw.iterator.align(16), aqk_dst_raw.layout)
        akk_u0_dst_raw = aqk_copy_thr.partition_D(s_akk_u0)
        akk_u0_dst = cute.make_tensor(akk_u0_dst_raw.iterator.align(16), akk_u0_dst_raw.layout)
        akk_w_dst_raw = aqk_copy_thr.partition_D(s_akk_w)
        akk_w_dst = cute.make_tensor(akk_w_dst_raw.iterator.align(16), akk_w_dst_raw.layout)

        inv_s2r_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            cutlass.BFloat16,
        )
        inv_mma16_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, 16, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        inv_mma16 = cute.make_tiled_mma(cute.make_mma_atom(inv_mma16_op), cute.make_layout((1, 1, 1)))
        inv_r2s_copy = cute.make_tiled_copy_C(aqk_r2s_atom, inv_mma16)
        inv_r2s_thr = inv_r2s_copy.get_slice(tid)
        inv_s2r_copy = cute.make_tiled_copy_C(inv_s2r_atom, inv_mma16)
        inv_s2r_thr = inv_s2r_copy.get_slice(tid)
        inv_tiles = cute.flat_divide(s_inverse, (CHUNK_SIZE, 16))
        inv_c_layout = cute.make_layout(inv_mma16.get_slice(tid).partition_shape_C((CHUNK_SIZE, 16)))
        assert cute.size(inv_c_layout) == 8
        inv_tiles_layout = cute.make_layout(
            (inv_c_layout.shape[0], inv_c_layout.shape[1], inv_c_layout.shape[2], 4),
            stride=(inv_c_layout.stride[0], inv_c_layout.stride[1], inv_c_layout.stride[2], 8),
        )

        wy_thr = wy_mma.get_slice(tid)
        akk_w_op_a = wy_thr.make_fragment_A(wy_thr.partition_A(s_akk_w))
        akk_u0_op_a = wy_thr.make_fragment_A(wy_thr.partition_A(s_akk_u0))
        k_ds_op_b = wy_thr.make_fragment_B(wy_thr.partition_B(s_k_ds))
        v_ds_op_b = wy_thr.make_fragment_B(wy_thr.partition_B(s_v_ds))

        aqk_s, aqk_g = cpasync.tma_partition(
            aqk_s2g_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_aqk, 0, 2),
            cute.group_modes(cute.local_tile(aqk_s2g_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
        )
        w_s, w_g = cpasync.tma_partition(
            w_s2g_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_out_w, 0, 2),
            cute.group_modes(cute.local_tile(w_s2g_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
        )
        u0_s, u0_g = cpasync.tma_partition(
            u0_s2g_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_out_u0, 0, 2),
            cute.group_modes(cute.local_tile(u0_s2g_tma, (CHUNK_SIZE, VALUE_SIZE), (0, 0, None)), 0, 2),
        )

        tile_idx = first_tile
        while tile_idx < active_tiles:
            chunk_idx, q_head = self._tile_coords(tile_idx, actual_chunks, num_q_heads)
            if cutlass.const_expr(self.single_sequence):
                chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                valid_tokens = cutlass.Int32(CHUNK_SIZE)
                rem = total_tokens - chunk_start
                if rem < valid_tokens:
                    valid_tokens = rem
            elif cutlass.const_expr(self.inline_meta):
                chunk_start, valid_tokens = self._lookup_inline_chunk(chunk_idx, s_seq_off, s_cu)
            else:
                chunk_start = cutlass.Int32(chunk_starts[chunk_idx])
                valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])

            v_head0 = q_head * gva_ratio
            v_base_view = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), v_tma)

            # Prime both pipes on wave 0. Later tiles already posted lookahead
            # Q/K between the preceding tile's Barrier #G and final U0 store.
            if warp_idx == cutlass.Int32(_K1_TMA_WARP) and tile_idx == first_tile:
                self._load_qk(q_atom, q_tma, k_atom, k_tma, s_q, s_k, chunk_start, q_head, qk_pipe, qk_prod)
                qk_prod.advance()
                self._load_v(v_atom, v_base_view, s_v, v_head0, v_pipe, v_prod)
                v_prod.advance()

            # Overlap Phase 0: load head-0 gates while waiting for Q/K TMA.
            g0 = cutlass.Float32(0.0)
            g1 = cutlass.Float32(0.0)
            b0 = cutlass.Float32(0.0)
            b1 = cutlass.Float32(0.0)
            if warp_idx == cutlass.Int32(_K1_GATE_WARP):
                g0, g1, b0, b1 = self._load_gates(g, beta, chunk_start, valid_tokens, v_head0, lane)

            ready = qk_pipe.consumer_try_wait(qk_cons)
            qk_pipe.consumer_wait(qk_cons, ready)
            raw_qk_acc = qk_thr.make_fragment_C(qk_thr.partition_shape_C((CHUNK_SIZE, CHUNK_SIZE)))
            raw_kk_acc = qk_thr.make_fragment_C(qk_thr.partition_shape_C((CHUNK_SIZE, CHUNK_SIZE)))
            warpgroup.fence()
            _wgmma_gemm(qk_mma, raw_qk_acc, q_op_a, k_op_b, False)
            _wgmma_gemm(qk_mma, raw_kk_acc, k_op_a, k_op_b, False)
            warpgroup.commit_group()

            if warp_idx == cutlass.Int32(_K1_TMA_WARP) and tile_idx != first_tile:
                # Q/K are already in use. Retire previous tile's W and U0 before V
                # writes raw_v and before the post-scan barrier frees inv_scratch.
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                self._load_v(v_atom, v_base_view, s_v, v_head0, v_pipe, v_prod)
                v_prod.advance()

            if warp_idx == cutlass.Int32(_K1_GATE_WARP):
                s_beta[lane] = b0
                s_beta[lane + cutlass.Int32(32)] = b1
                self._scan_gates(
                    lane,
                    g0,
                    g1,
                    valid_tokens,
                    chunk_idx,
                    v_head0,
                    scale,
                    s_g_prefix,
                    s_g_exp,
                    s_beta,
                    s_split,
                    ws_g_factors,
                )

            warpgroup.wait_group(0)
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            # Keep one compact loop across all value heads so GVA stays <= 168 regs (3 CTAs/SM).
            for r in cutlass.range(self.gva_ratio, unroll=1):
                v_head = v_head0 + r
                vh_idx = chunk_idx * num_v_heads + v_head

                aqk_bf16 = cute.make_fragment_like(raw_qk_acc, cutlass.BFloat16)
                kk_bf16 = cute.make_fragment_like(raw_qk_acc, cutlass.BFloat16)
                qk_args = (
                    warp_idx,
                    valid_tokens,
                    r0_qk,
                    r2_qk,
                    qk_coords,
                    raw_qk_acc,
                    raw_kk_acc,
                    s_g_prefix,
                    s_beta,
                    s_diagonal,
                    scale,
                    aqk_bf16,
                    kk_bf16,
                )
                if valid_tokens == cutlass.Int32(CHUNK_SIZE):
                    if cutlass.const_expr(self.has_g):
                        if s_split[2 * CHUNK_SIZE] > cutlass.Float32(0.0):
                            _prepare_qk(*qk_args, s_split, full_tile=True, split=True, has_g=True)
                        else:
                            _prepare_qk(*qk_args, s_split, full_tile=True, split=False, has_g=True)
                    else:
                        _prepare_qk(*qk_args, s_split, full_tile=True, split=False, has_g=False)
                else:
                    if cutlass.const_expr(self.has_g):
                        if s_split[2 * CHUNK_SIZE] > cutlass.Float32(0.0):
                            _prepare_qk(*qk_args, s_split, full_tile=False, split=True, has_g=True)
                        else:
                            _prepare_qk(*qk_args, s_split, full_tile=False, split=False, has_g=True)
                    else:
                        _prepare_qk(*qk_args, s_split, full_tile=False, split=False, has_g=False)

                cute.copy(aqk_r2s_copy, aqk_copy_thr.retile(aqk_bf16), aqk_dst)
                kk_tiles = cute.make_tensor(kk_bf16.iterator, inv_tiles_layout)
                for j in cutlass.range_constexpr(4):
                    if warp_idx >= cutlass.Int32(j):
                        inv_tile = inv_r2s_thr.partition_D(inv_tiles[None, None, 0, j])
                        cute.copy(
                            inv_r2s_copy,
                            inv_r2s_thr.retile(kk_tiles[None, None, None, j]),
                            cute.make_tensor(inv_tile.iterator.align(16), inv_tile.layout),
                        )
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                CollectiveInverse(garbage_filled_diagonal=False).run_local(s_inverse, s_diagonal)
                cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                # Loop 1 was the last reader of this head's prefix.
                if cutlass.const_expr(self.stage_gates):
                    if warp_idx == cutlass.Int32(_K1_GATE_WARP) and r + cutlass.Int32(1) < gva_ratio:
                        self._stage_gate(g, s_g_prefix, chunk_start, valid_tokens, v_head + cutlass.Int32(1), lane)

                if warp_idx == cutlass.Int32(_K1_TMA_WARP):
                    cute.copy(aqk_s2g_atom, aqk_s, aqk_g[(None, vh_idx)])
                    store_pipe.producer_commit()
                    if r > cutlass.Int32(0):
                        # Only the new AQK may remain in flight when V replaces U0.
                        store_pipe.producer_acquire()
                        self._load_v(v_atom, v_base_view, s_v, v_head, v_pipe, v_prod)
                        v_prod.advance()

                # Warps 0/1 start Level 3 alongside AQK and gate copies.
                if cutlass.const_expr(self.single_sequence):
                    CollectiveInverse().run_cross_warp(s_inverse, s_partial, _K1_BARRIER)
                else:
                    CollectiveInverse().run_cross_warp(s_inverse, s_partial, _K1_BARRIER, valid_tokens)
                cute.arch.sync_warp()
                for j in cutlass.range_constexpr(4):
                    if warp_idx >= cutlass.Int32(j):
                        inv_tile = inv_s2r_thr.partition_S(inv_tiles[None, None, 0, j])
                        cute.copy(
                            inv_s2r_copy,
                            cute.make_tensor(inv_tile.iterator.align(16), inv_tile.layout),
                            inv_s2r_thr.retile(kk_tiles[None, None, None, j]),
                        )
                wy_args = (warp_idx, valid_tokens, r0_qk, r2_qk, qk_coords, s_beta, s_g_exp, aqk_bf16, kk_bf16)
                if valid_tokens == cutlass.Int32(CHUNK_SIZE):
                    _prepare_wy(*wy_args, full_tile=True)
                else:
                    _prepare_wy(*wy_args, full_tile=False)
                cute.copy(aqk_r2s_copy, aqk_copy_thr.retile(aqk_bf16), akk_u0_dst)
                cute.copy(aqk_r2s_copy, aqk_copy_thr.retile(kk_bf16), akk_w_dst)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                wy_acc = wy_thr.make_fragment_C(wy_thr.partition_shape_C((CHUNK_SIZE, HEAD_SIZE)))
                warpgroup.fence()
                _wgmma_gemm(wy_mma, wy_acc, akk_w_op_a, k_ds_op_b, False)
                warpgroup.commit_group()

                # Beta remains live through Loop 2; overlap its prefetch with W WGMMA.
                if cutlass.const_expr(self.stage_gates):
                    if warp_idx == cutlass.Int32(_K1_GATE_WARP) and r + cutlass.Int32(1) < gva_ratio:
                        self._stage_gate(beta, s_beta, chunk_start, valid_tokens, v_head + cutlass.Int32(1), lane)

                warpgroup.wait_group(0)

                self._store_wy(wy_acc, s_out_w, tid)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                v_ready = v_pipe.consumer_try_wait(v_cons)
                v_pipe.consumer_wait(v_cons, v_ready)
                warpgroup.fence()
                _wgmma_gemm(wy_mma, wy_acc, akk_u0_op_a, v_ds_op_b, False)
                warpgroup.commit_group()

                if warp_idx == cutlass.Int32(_K1_TMA_WARP):
                    cute.copy(w_s2g_atom, w_s, w_g[(None, vh_idx)])
                    store_pipe.producer_commit()

                # Warp 2 finishes the next head's scan during U0. Barrier #G below
                # publishes the scan and beta and retires V reads before U0 overwrites raw_v.
                if warp_idx == cutlass.Int32(_K1_GATE_WARP) and r + cutlass.Int32(1) < gva_ratio:
                    next_head = v_head + cutlass.Int32(1)
                    if cutlass.const_expr(self.stage_gates):
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_warp()
                        ng0 = s_g_prefix[lane]
                        ng1 = s_g_prefix[lane + cutlass.Int32(32)]
                    else:
                        ng0, ng1, nb0, nb1 = self._load_gates(g, beta, chunk_start, valid_tokens, next_head, lane)
                        s_beta[lane] = nb0
                        s_beta[lane + cutlass.Int32(32)] = nb1
                    self._scan_gates(
                        lane,
                        ng0,
                        ng1,
                        valid_tokens,
                        chunk_idx,
                        next_head,
                        scale,
                        s_g_prefix,
                        s_g_exp,
                        s_beta,
                        s_split,
                        ws_g_factors,
                    )

                warpgroup.wait_group(0)
                cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                if r + cutlass.Int32(1) == gva_ratio:
                    qk_pipe.consumer_release(qk_cons)
                    qk_cons.advance()
                    if warp_idx == cutlass.Int32(_K1_TMA_WARP):
                        next_t = active_tiles
                        if lane == cutlass.Int32(0):
                            if active_tiles > grid_x:
                                old = _inc(k1_counter.iterator)
                                next_t = grid_x + old
                                if old == active_tiles - cutlass.Int32(1):
                                    cute.arch.store(
                                        k1_counter.iterator,
                                        cutlass.Int32(0),
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                            s_next_tile[0] = next_t
                        next_t = cute.arch.shuffle_sync(next_t, 0)
                        if next_t < active_tiles:
                            next_chunk, next_q_head = self._tile_coords(next_t, actual_chunks, num_q_heads)
                            if cutlass.const_expr(self.single_sequence):
                                next_start = next_chunk * cutlass.Int32(CHUNK_SIZE)
                            elif cutlass.const_expr(self.inline_meta):
                                next_start, _ = self._lookup_inline_chunk(next_chunk, s_seq_off, s_cu)
                            else:
                                next_start = cutlass.Int32(chunk_starts[next_chunk])
                            # Retire AQK and W before lookahead Q reuses raw_q.
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                            self._load_qk(
                                q_atom,
                                q_tma,
                                k_atom,
                                k_tma,
                                s_q,
                                s_k,
                                next_start,
                                next_q_head,
                                qk_pipe,
                                qk_prod,
                            )
                            qk_prod.advance()

                self._store_wy(wy_acc, s_out_u0, tid)
                cute.arch.fence_proxy("async.shared", space="cta")
                if warp_idx == cutlass.Int32(_K1_TMA_WARP) and r + cutlass.Int32(1) < gva_ratio:
                    # Retire [AQK_r, W_r] before Barrier #H (U0_r is not issued yet) so
                    # r + 1 can immediately reuse raw_q and inv_scratch without Barrier #0.
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

                if warp_idx == cutlass.Int32(_K1_TMA_WARP):
                    cute.copy(u0_s2g_atom, u0_s, u0_g[(None, vh_idx)])
                    store_pipe.producer_commit()

                v_pipe.consumer_release(v_cons)
                v_cons.advance()

            tile_idx = cute.arch.make_warp_uniform(s_next_tile[0])

        if warp_idx == cutlass.Int32(_K1_TMA_WARP):
            store_pipe.producer_tail()

    @cute.jit
    def _run_mha(
        self,
        storage,
        tid: cutlass.Int32,
        first_tile: cutlass.Int32,
        grid_x: cutlass.Int32,
        actual_chunks: cutlass.Int32,
        active_tiles: cutlass.Int32,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        v_atom: cute.CopyAtom,
        v_tma: cute.Tensor,
        aqk_s2g_atom: cute.CopyAtom,
        aqk_s2g_tma: cute.Tensor,
        w_s2g_atom: cute.CopyAtom,
        w_s2g_tma: cute.Tensor,
        u0_s2g_atom: cute.CopyAtom,
        u0_s2g_tma: cute.Tensor,
        g: cute.Tensor,
        beta: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        ws_g_factors: cute.Tensor,
        k1_counter: cute.Tensor,
        total_tokens: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        qk_mma: cute.TiledMma,
        wy_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        inv_layout: cute.Layout,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % cutlass.Int32(32)
        qk_ds_layout = cute.select(qk_layout, [1, 0])
        meta_table_elems = (_MAX_SEQUENCE_SCHEDULE + 1) if self.inline_meta else 1
        meta_layout = cute.make_layout((meta_table_elems,), stride=(1,))
        s_seq_off = storage.seq_off.get_tensor(meta_layout)
        s_cu = storage.seq_cu.get_tensor(meta_layout)

        s_q = storage.raw_q.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_aqk = cute.make_tensor(
            cute.recast_ptr(storage.raw_q.data_ptr(), swizzle_=tok_op_layout.inner, dtype=cutlass.BFloat16),
            tok_op_layout.outer,
        )
        s_akk_u0 = cute.make_tensor(
            cute.recast_ptr(storage.raw_q.data_ptr() + 4096, swizzle_=tok_op_layout.inner, dtype=cutlass.BFloat16),
            tok_op_layout.outer,
        )

        s_k = storage.raw_k.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_k_ds = storage.raw_k.get_tensor(qk_ds_layout.outer, swizzle=qk_ds_layout.inner)

        s_v = storage.raw_v.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_v_ds = storage.raw_v.get_tensor(qk_ds_layout.outer, swizzle=qk_ds_layout.inner)
        s_out_u0 = s_v

        s_out_w = storage.inv_scratch.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_inverse = cute.make_tensor(
            cute.recast_ptr(storage.inv_scratch.data_ptr(), dtype=cutlass.BFloat16),
            inv_layout,
        )
        diag_layout = cute.make_layout((8, 4, 2, 8), stride=(4, 1, 32, 64))
        partial_layout = cute.make_layout((32, (4, 2), 2), stride=(4, (1, 128), 256))
        assert cute.cosize(diag_layout) == 512
        assert cute.cosize(partial_layout) == 512
        s_diagonal = cute.make_tensor(
            cute.recast_ptr(storage.inv_scratch.data_ptr(), dtype=cutlass.Float32) + 2304,
            diag_layout,
        )
        s_partial = cute.make_tensor(
            cute.recast_ptr(storage.inv_scratch.data_ptr(), dtype=cutlass.Float32) + 2816,
            partial_layout,
        )

        s_akk_w = storage.akk_buf.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
        # The 516 B split view is dead at the Loop 1 exit barrier, before WY publishes s_akk_w.
        s_split = cute.make_tensor(
            cute.recast_ptr(storage.akk_buf.data_ptr(), dtype=cutlass.Float32), cute.make_layout(2 * CHUNK_SIZE + 1)
        )
        gate_layout = cute.make_layout((CHUNK_SIZE,), stride=(1,))
        s_g_prefix = storage.g_prefix.get_tensor(gate_layout)
        s_g_exp = storage.g_exp.get_tensor(gate_layout)
        s_beta = storage.beta_buf.get_tensor(gate_layout)

        qk_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.qk_barriers.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K1_QK_TX_BYTES,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        v_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.v_barriers.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K1_V_TX_BYTES,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        store_pipe = pipeline.PipelineTmaStore.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        )
        cute.arch.sync_threads()

        qk_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        qk_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        v_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        qk_thr = qk_mma.get_slice(tid)
        qk_coords = qk_thr.partition_C(cute.make_identity_tensor((CHUNK_SIZE, CHUNK_SIZE)))
        r0_qk, _ = qk_coords[0]
        r2_qk, _ = qk_coords[2]
        q_op_a = qk_thr.make_fragment_A(qk_thr.partition_A(s_q))
        k_op_a = qk_thr.make_fragment_A(qk_thr.partition_A(s_k))
        k_op_b = qk_thr.make_fragment_B(qk_thr.partition_B(s_k))

        aqk_r2s_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
            cutlass.BFloat16,
        )
        aqk_r2s_copy = cute.make_tiled_copy_C(aqk_r2s_atom, qk_mma)
        aqk_copy_thr = aqk_r2s_copy.get_slice(tid)
        aqk_dst_raw = aqk_copy_thr.partition_D(s_aqk)
        aqk_dst = cute.make_tensor(aqk_dst_raw.iterator.align(16), aqk_dst_raw.layout)
        akk_u0_dst_raw = aqk_copy_thr.partition_D(s_akk_u0)
        akk_u0_dst = cute.make_tensor(akk_u0_dst_raw.iterator.align(16), akk_u0_dst_raw.layout)
        akk_w_dst_raw = aqk_copy_thr.partition_D(s_akk_w)
        akk_w_dst = cute.make_tensor(akk_w_dst_raw.iterator.align(16), akk_w_dst_raw.layout)

        inv_s2r_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            cutlass.BFloat16,
        )
        inv_mma16_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, 16, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        inv_mma16 = cute.make_tiled_mma(cute.make_mma_atom(inv_mma16_op), cute.make_layout((1, 1, 1)))
        inv_r2s_copy = cute.make_tiled_copy_C(aqk_r2s_atom, inv_mma16)
        inv_r2s_thr = inv_r2s_copy.get_slice(tid)
        inv_s2r_copy = cute.make_tiled_copy_C(inv_s2r_atom, inv_mma16)
        inv_s2r_thr = inv_s2r_copy.get_slice(tid)
        inv_tiles = cute.flat_divide(s_inverse, (CHUNK_SIZE, 16))
        inv_c_layout = cute.make_layout(inv_mma16.get_slice(tid).partition_shape_C((CHUNK_SIZE, 16)))
        assert cute.size(inv_c_layout) == 8
        inv_tiles_layout = cute.make_layout(
            (inv_c_layout.shape[0], inv_c_layout.shape[1], inv_c_layout.shape[2], 4),
            stride=(inv_c_layout.stride[0], inv_c_layout.stride[1], inv_c_layout.stride[2], 8),
        )

        wy_thr = wy_mma.get_slice(tid)
        akk_w_op_a = wy_thr.make_fragment_A(wy_thr.partition_A(s_akk_w))
        akk_u0_op_a = wy_thr.make_fragment_A(wy_thr.partition_A(s_akk_u0))
        k_ds_op_b = wy_thr.make_fragment_B(wy_thr.partition_B(s_k_ds))
        v_ds_op_b = wy_thr.make_fragment_B(wy_thr.partition_B(s_v_ds))

        aqk_s, aqk_g = cpasync.tma_partition(
            aqk_s2g_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_aqk, 0, 2),
            cute.group_modes(cute.local_tile(aqk_s2g_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
        )
        w_s, w_g = cpasync.tma_partition(
            w_s2g_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_out_w, 0, 2),
            cute.group_modes(cute.local_tile(w_s2g_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
        )
        u0_s, u0_g = cpasync.tma_partition(
            u0_s2g_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_out_u0, 0, 2),
            cute.group_modes(cute.local_tile(u0_s2g_tma, (CHUNK_SIZE, VALUE_SIZE), (0, 0, None)), 0, 2),
        )

        tile_idx = first_tile
        while tile_idx < active_tiles:
            chunk_idx, q_head = self._tile_coords(tile_idx, actual_chunks, num_q_heads)
            if cutlass.const_expr(self.single_sequence):
                chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                valid_tokens = cutlass.Int32(CHUNK_SIZE)
                rem = total_tokens - chunk_start
                if rem < valid_tokens:
                    valid_tokens = rem
            elif cutlass.const_expr(self.inline_meta):
                chunk_start, valid_tokens = self._lookup_inline_chunk(chunk_idx, s_seq_off, s_cu)
            else:
                chunk_start = cutlass.Int32(chunk_starts[chunk_idx])
                valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])

            v_head = q_head
            vh_idx = chunk_idx * num_v_heads + v_head
            v_base_view = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), v_tma)

            # Prime both pipes on wave 0. Later Q/K loads were posted before
            # the preceding tile's final W/U0 store.
            if warp_idx == cutlass.Int32(_K1_TMA_WARP) and tile_idx == first_tile:
                self._load_qk(q_atom, q_tma, k_atom, k_tma, s_q, s_k, chunk_start, q_head, qk_pipe, qk_prod)
                qk_prod.advance()
                self._load_v(v_atom, v_base_view, s_v, v_head, v_pipe, v_prod)
                v_prod.advance()

            g0 = cutlass.Float32(0.0)
            g1 = cutlass.Float32(0.0)
            b0 = cutlass.Float32(0.0)
            b1 = cutlass.Float32(0.0)
            if warp_idx == cutlass.Int32(_K1_GATE_WARP):
                if cutlass.const_expr(self.has_g and self.has_beta):
                    if tile_idx == first_tile:
                        g0, g1, b0, b1 = self._load_gates(g, beta, chunk_start, valid_tokens, v_head, lane)
                else:
                    g0, g1, b0, b1 = self._load_gates(g, beta, chunk_start, valid_tokens, v_head, lane)

            ready = qk_pipe.consumer_try_wait(qk_cons)
            qk_pipe.consumer_wait(qk_cons, ready)
            raw_qk_acc = qk_thr.make_fragment_C(qk_thr.partition_shape_C((CHUNK_SIZE, CHUNK_SIZE)))
            raw_kk_acc = qk_thr.make_fragment_C(qk_thr.partition_shape_C((CHUNK_SIZE, CHUNK_SIZE)))
            warpgroup.fence()
            _wgmma_gemm(qk_mma, raw_qk_acc, q_op_a, k_op_b, False)
            _wgmma_gemm(qk_mma, raw_kk_acc, k_op_a, k_op_b, False)
            warpgroup.commit_group()

            if warp_idx == cutlass.Int32(_K1_TMA_WARP) and tile_idx != first_tile:
                # Q/K are already in use. Retire W and U0 before V writes
                # raw_v and before the post-scan barrier frees inv_scratch.
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                self._load_v(v_atom, v_base_view, s_v, v_head, v_pipe, v_prod)
                v_prod.advance()

            if warp_idx == cutlass.Int32(_K1_GATE_WARP):
                if cutlass.const_expr(self.has_g and self.has_beta):
                    if tile_idx != first_tile:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_warp()
                        g0 = s_g_prefix[lane]
                        g1 = s_g_prefix[lane + cutlass.Int32(32)]
                    else:
                        s_beta[lane] = b0
                        s_beta[lane + cutlass.Int32(32)] = b1
                else:
                    s_beta[lane] = b0
                    s_beta[lane + cutlass.Int32(32)] = b1
                self._scan_gates(
                    lane,
                    g0,
                    g1,
                    valid_tokens,
                    chunk_idx,
                    v_head,
                    scale,
                    s_g_prefix,
                    s_g_exp,
                    s_beta,
                    s_split,
                    ws_g_factors,
                )

            warpgroup.wait_group(0)
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            aqk_bf16 = cute.make_fragment_like(raw_qk_acc, cutlass.BFloat16)
            kk_bf16 = cute.make_fragment_like(raw_qk_acc, cutlass.BFloat16)
            qk_args = (
                warp_idx,
                valid_tokens,
                r0_qk,
                r2_qk,
                qk_coords,
                raw_qk_acc,
                raw_kk_acc,
                s_g_prefix,
                s_beta,
                s_diagonal,
                scale,
                aqk_bf16,
                kk_bf16,
            )
            if valid_tokens == cutlass.Int32(CHUNK_SIZE):
                if cutlass.const_expr(self.has_g):
                    if s_split[2 * CHUNK_SIZE] > cutlass.Float32(0.0):
                        _prepare_qk(*qk_args, s_split, full_tile=True, split=True, has_g=True)
                    else:
                        _prepare_qk(*qk_args, s_split, full_tile=True, split=False, has_g=True)
                else:
                    _prepare_qk(*qk_args, s_split, full_tile=True, split=False, has_g=False)
            else:
                if cutlass.const_expr(self.has_g):
                    if s_split[2 * CHUNK_SIZE] > cutlass.Float32(0.0):
                        _prepare_qk(*qk_args, s_split, full_tile=False, split=True, has_g=True)
                    else:
                        _prepare_qk(*qk_args, s_split, full_tile=False, split=False, has_g=True)
                else:
                    _prepare_qk(*qk_args, s_split, full_tile=False, split=False, has_g=False)

            cute.copy(aqk_r2s_copy, aqk_copy_thr.retile(aqk_bf16), aqk_dst)
            kk_tiles = cute.make_tensor(kk_bf16.iterator, inv_tiles_layout)
            for j in cutlass.range_constexpr(4):
                if warp_idx >= cutlass.Int32(j):
                    inv_tile = inv_r2s_thr.partition_D(inv_tiles[None, None, 0, j])
                    cute.copy(
                        inv_r2s_copy,
                        inv_r2s_thr.retile(kk_tiles[None, None, None, j]),
                        cute.make_tensor(inv_tile.iterator.align(16), inv_tile.layout),
                    )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            CollectiveInverse(garbage_filled_diagonal=False).run_local(s_inverse, s_diagonal)
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            if warp_idx == cutlass.Int32(_K1_TMA_WARP):
                cute.copy(aqk_s2g_atom, aqk_s, aqk_g[(None, vh_idx)])
                store_pipe.producer_commit()

            if cutlass.const_expr(self.single_sequence):
                CollectiveInverse().run_cross_warp(s_inverse, s_partial, _K1_BARRIER)
            else:
                CollectiveInverse().run_cross_warp(s_inverse, s_partial, _K1_BARRIER, valid_tokens)
            cute.arch.sync_warp()
            for j in cutlass.range_constexpr(4):
                if warp_idx >= cutlass.Int32(j):
                    inv_tile = inv_s2r_thr.partition_S(inv_tiles[None, None, 0, j])
                    cute.copy(
                        inv_s2r_copy,
                        cute.make_tensor(inv_tile.iterator.align(16), inv_tile.layout),
                        inv_s2r_thr.retile(kk_tiles[None, None, None, j]),
                    )
            wy_args = (warp_idx, valid_tokens, r0_qk, r2_qk, qk_coords, s_beta, s_g_exp, aqk_bf16, kk_bf16)
            if valid_tokens == cutlass.Int32(CHUNK_SIZE):
                _prepare_wy(*wy_args, full_tile=True)
            else:
                _prepare_wy(*wy_args, full_tile=False)
            cute.copy(aqk_r2s_copy, aqk_copy_thr.retile(aqk_bf16), akk_u0_dst)
            cute.copy(aqk_r2s_copy, aqk_copy_thr.retile(kk_bf16), akk_w_dst)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            # Raw accumulators are dead. Overlap W and U0 with sunken V consumer_wait.
            w_acc = wy_thr.make_fragment_C(wy_thr.partition_shape_C((CHUNK_SIZE, HEAD_SIZE)))
            warpgroup.fence()
            _wgmma_gemm(wy_mma, w_acc, akk_w_op_a, k_ds_op_b, False)
            warpgroup.commit_group()

            v_ready = v_pipe.consumer_try_wait(v_cons)
            v_pipe.consumer_wait(v_cons, v_ready)
            u_acc = wy_thr.make_fragment_C(wy_thr.partition_shape_C((CHUNK_SIZE, VALUE_SIZE)))
            warpgroup.fence()
            _wgmma_gemm(wy_mma, u_acc, akk_u0_op_a, v_ds_op_b, False)
            warpgroup.commit_group()

            warpgroup.wait_group(1)
            self._store_wy(w_acc, s_out_w, tid)
            cute.arch.fence_proxy("async.shared", space="cta")
            warpgroup.wait_group(0)
            # Barrier #G: publish s_out_w for TMA W store and retire all K, V, and AKK_U0
            # reads before lookahead Q/K, lookahead g/beta, and U0 overwrite SMEM.
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            qk_pipe.consumer_release(qk_cons)
            qk_cons.advance()

            if warp_idx == cutlass.Int32(_K1_TMA_WARP):
                if tile_idx + grid_x < active_tiles:
                    next_chunk, next_q_head = self._tile_coords(tile_idx + grid_x, actual_chunks, num_q_heads)
                    if cutlass.const_expr(self.single_sequence):
                        next_start = next_chunk * cutlass.Int32(CHUNK_SIZE)
                    elif cutlass.const_expr(self.inline_meta):
                        next_start, _ = self._lookup_inline_chunk(next_chunk, s_seq_off, s_cu)
                    else:
                        next_start = cutlass.Int32(chunk_starts[next_chunk])
                    # Retire AQK before lookahead Q reuses raw_q, then issue W S2G
                    # so W store overlaps with _store_wy(u_acc) below.
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    self._load_qk(
                        q_atom,
                        q_tma,
                        k_atom,
                        k_tma,
                        s_q,
                        s_k,
                        next_start,
                        next_q_head,
                        qk_pipe,
                        qk_prod,
                    )
                    qk_prod.advance()
                cute.copy(w_s2g_atom, w_s, w_g[(None, vh_idx)])
                store_pipe.producer_commit()

            if cutlass.const_expr(self.has_g and self.has_beta):
                if warp_idx == cutlass.Int32(_K1_GATE_WARP) and tile_idx + grid_x < active_tiles:
                    next_t = tile_idx + grid_x
                    next_chunk, next_q_head = self._tile_coords(next_t, actual_chunks, num_q_heads)
                    if cutlass.const_expr(self.single_sequence):
                        next_start = next_chunk * cutlass.Int32(CHUNK_SIZE)
                        next_valid = cutlass.Int32(CHUNK_SIZE)
                        next_rem = total_tokens - next_start
                        if next_rem < next_valid:
                            next_valid = next_rem
                    elif cutlass.const_expr(self.inline_meta):
                        next_start, next_valid = self._lookup_inline_chunk(next_chunk, s_seq_off, s_cu)
                    else:
                        next_start = cutlass.Int32(chunk_starts[next_chunk])
                        next_valid = cutlass.Int32(chunk_valid_lens[next_chunk])
                    self._stage_gate(g, s_g_prefix, next_start, next_valid, next_q_head, lane)
                    self._stage_gate(beta, s_beta, next_start, next_valid, next_q_head, lane)

            self._store_wy(u_acc, s_out_u0, tid)
            # Barrier #H: publish s_out_u0 for TMA U0 store.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=_K1_BARRIER, number_of_threads=_WARP_GROUP_SIZE)

            if warp_idx == cutlass.Int32(_K1_TMA_WARP):
                cute.copy(u0_s2g_atom, u0_s, u0_g[(None, vh_idx)])
                store_pipe.producer_commit()

            v_pipe.consumer_release(v_cons)
            v_cons.advance()

            tile_idx = tile_idx + grid_x

        if warp_idx == cutlass.Int32(_K1_TMA_WARP):
            store_pipe.producer_tail()

    @cute.kernel
    def kernel(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        v_atom: cute.CopyAtom,
        v_tma: cute.Tensor,
        aqk_s2g_atom: cute.CopyAtom,
        aqk_s2g_tma: cute.Tensor,
        w_s2g_atom: cute.CopyAtom,
        w_s2g_tma: cute.Tensor,
        u0_s2g_atom: cute.CopyAtom,
        u0_s2g_tma: cute.Tensor,
        g: cute.Tensor,
        beta: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        ws_g_factors: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        k1_counter: cute.Tensor,
        cu_seqlens: cute.Tensor,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sequences: cutlass.Int32,
        scale: cutlass.Float32,
        qk_mma: cute.TiledMma,
        wy_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        inv_layout: cute.Layout,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        block_x, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        allocator = _SMEM_ALLOCATOR()
        storage = allocator.allocate(self.shared_storage)

        actual_chunks = total_chunks
        if cutlass.const_expr(self.clear_stage2_control):
            if block_x == cutlass.Int32(0):
                clear_words = cutlass.Int32(cute.size(seq_chunk_offsets, mode=[0]))
                for z in cutlass.range(tid, clear_words, _WARP_GROUP_SIZE, unroll=1):
                    seq_chunk_offsets[z] = cutlass.Int32(0)
        elif cutlass.const_expr(self.inline_meta):
            meta_layout = cute.make_layout((_MAX_SEQUENCE_SCHEDULE + 1,), stride=(1,))
            s_seq_off = storage.seq_off.get_tensor(meta_layout)
            s_cu = storage.seq_cu.get_tensor(meta_layout)
            if tid < cutlass.Int32(32):
                nc = cutlass.Int32(0)
                if tid < num_sequences:
                    st_64 = cutlass.Int64(cu_seqlens[tid])
                    en_64 = cutlass.Int64(cu_seqlens[tid + cutlass.Int32(1)])
                    if block_x == cutlass.Int32(0):
                        if st_64 < cutlass.Int64(0) or en_64 <= st_64:
                            _device_fail_closed()
                    s_cu[tid] = cutlass.Int32(st_64)
                    if tid == num_sequences - cutlass.Int32(1):
                        s_cu[num_sequences] = cutlass.Int32(en_64)
                    nc = cutlass.Int32((en_64 - st_64 + cutlass.Int64(CHUNK_SIZE - 1)) // cutlass.Int64(CHUNK_SIZE))
                pref = nc
                for log_off in cutlass.range_constexpr(5):
                    off = 1 << log_off
                    prior = cute.arch.shuffle_sync_up(pref, off, mask_and_clamp=0)
                    if tid >= cutlass.Int32(off):
                        pref = pref + prior
                if tid == cutlass.Int32(0):
                    s_seq_off[cutlass.Int32(0)] = cutlass.Int32(0)
                s_seq_off[tid + cutlass.Int32(1)] = pref
                if block_x == cutlass.Int32(0):
                    if tid == cutlass.Int32(0):
                        seq_chunk_offsets[cutlass.Int32(0)] = cutlass.Int32(0)
                    if tid < num_sequences:
                        seq_chunk_offsets[tid + cutlass.Int32(1)] = pref
                    nc0 = cute.arch.shuffle_sync(nc, 0)
                    mismatch = cutlass.Int32(0)
                    if tid < num_sequences and nc != nc0:
                        mismatch = cutlass.Int32(1)
                    for log_off in cutlass.range_constexpr(5):
                        mismatch = mismatch + cute.arch.shuffle_sync_bfly(
                            mismatch,
                            offset=16 >> log_off,
                            mask=-1,
                            mask_and_clamp=31,
                        )
                    if tid == cutlass.Int32(0):
                        common = cutlass.Int32(0)
                        if mismatch == cutlass.Int32(0):
                            common = nc0
                        seq_chunk_offsets[num_sequences + cutlass.Int32(1)] = common
                    count = cutlass.Int32(-1)
                    if tid < num_sequences:
                        count = nc
                    rank = cutlass.Int32(0)
                    for src in cutlass.range(num_sequences, unroll=0):
                        other = cute.arch.shuffle_sync(count, src)
                        if other > count or (other == count and src < tid):
                            rank = rank + cutlass.Int32(1)
                    if tid < num_sequences:
                        seq_chunk_offsets[num_sequences + cutlass.Int32(2) + rank] = tid
            if block_x == cutlass.Int32(0):
                meta_words = cutlass.Int32(cute.size(seq_chunk_offsets, mode=[0]))
                counter_off = (
                    (num_sequences + cutlass.Int32(2 + _MAX_SEQUENCE_SCHEDULE + 3)) // cutlass.Int32(4)
                ) * cutlass.Int32(4)
                for z in cutlass.range(counter_off + tid, meta_words, _WARP_GROUP_SIZE, unroll=1):
                    seq_chunk_offsets[z] = cutlass.Int32(0)
            cute.arch.sync_threads()
            actual_chunks = cute.arch.make_warp_uniform(s_seq_off[num_sequences])
        elif cutlass.const_expr(not self.single_sequence):
            actual_chunks = cutlass.Int32(seq_chunk_offsets[num_sequences])
        active_tiles = actual_chunks * num_q_heads
        first_tile = block_x

        if first_tile < active_tiles:
            if cutlass.const_expr(self.gva_ratio > 1):
                self._run_gva(
                    storage,
                    tid,
                    first_tile,
                    grid_x,
                    actual_chunks,
                    active_tiles,
                    q_atom,
                    q_tma,
                    k_atom,
                    k_tma,
                    v_atom,
                    v_tma,
                    aqk_s2g_atom,
                    aqk_s2g_tma,
                    w_s2g_atom,
                    w_s2g_tma,
                    u0_s2g_atom,
                    u0_s2g_tma,
                    g,
                    beta,
                    chunk_starts,
                    chunk_valid_lens,
                    ws_g_factors,
                    k1_counter,
                    total_tokens,
                    num_q_heads,
                    num_v_heads,
                    scale,
                    qk_mma,
                    wy_mma,
                    qk_layout,
                    tok_op_layout,
                    inv_layout,
                )
            else:
                self._run_mha(
                    storage,
                    tid,
                    first_tile,
                    grid_x,
                    actual_chunks,
                    active_tiles,
                    q_atom,
                    q_tma,
                    k_atom,
                    k_tma,
                    v_atom,
                    v_tma,
                    aqk_s2g_atom,
                    aqk_s2g_tma,
                    w_s2g_atom,
                    w_s2g_tma,
                    u0_s2g_atom,
                    u0_s2g_tma,
                    g,
                    beta,
                    chunk_starts,
                    chunk_valid_lens,
                    ws_g_factors,
                    k1_counter,
                    total_tokens,
                    num_q_heads,
                    num_v_heads,
                    scale,
                    qk_mma,
                    wy_mma,
                    qk_layout,
                    tok_op_layout,
                    inv_layout,
                )


class GDNChunkMetaKernel:
    """Build offsets, common chunk count (zero for mixed lengths), and stable LPT order."""

    from . import _common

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
        meta_words = cutlass.Int32(cute.size(seq_chunk_offsets, mode=[0]))
        self.kernel(
            cu_seqlens,
            seq_chunk_offsets,
            chunk_starts,
            chunk_valid_lens,
            num_sequences,
            max_chunks,
            meta_words,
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
        meta_words: cutlass.Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()

        if tid == cutlass.Int32(0):
            acc = cutlass.Int32(0)
            common = cutlass.Int32(-1)
            seq_chunk_offsets[cutlass.Int32(0)] = acc
            for s in cutlass.range(num_sequences, unroll=1):
                st = cutlass.Int64(cu_seqlens[s])
                en = cutlass.Int64(cu_seqlens[s + cutlass.Int32(1)])
                if st < cutlass.Int64(0) or en <= st:
                    self._common._device_fail_closed()
                nc = cutlass.Int32((en - st + cutlass.Int64(CHUNK_SIZE - 1)) // cutlass.Int64(CHUNK_SIZE))
                if s == cutlass.Int32(0):
                    common = nc
                elif nc != common:
                    common = cutlass.Int32(0)
                acc = acc + nc
                seq_chunk_offsets[s + cutlass.Int32(1)] = acc
            seq_chunk_offsets[num_sequences + cutlass.Int32(1)] = common
        cute.arch.sync_threads()

        counter_off = (
            (num_sequences + cutlass.Int32(2 + self._common._MAX_SEQUENCE_SCHEDULE + 3)) // cutlass.Int32(4)
        ) * cutlass.Int32(4)
        for z in cutlass.range(counter_off + tid, meta_words, _META_THREADS, unroll=1):
            seq_chunk_offsets[z] = cutlass.Int32(0)

        # Warp 0 ranks each real lane once. All lanes participate in every shuffle.
        if tid < cutlass.Int32(32) and num_sequences <= cutlass.Int32(self._common._MAX_SEQUENCE_SCHEDULE):
            count = cutlass.Int32(-1)
            if tid < num_sequences:
                count = seq_chunk_offsets[tid + cutlass.Int32(1)] - seq_chunk_offsets[tid]
            rank = cutlass.Int32(0)
            for src in cutlass.range(num_sequences, unroll=0):
                other = cute.arch.shuffle_sync(count, src)
                if other > count or (other == count and src < tid):
                    rank = rank + cutlass.Int32(1)
            if tid < num_sequences:
                seq_chunk_offsets[num_sequences + cutlass.Int32(2) + rank] = tid

        actual_chunks = cutlass.Int32(seq_chunk_offsets[num_sequences])

        for c in cutlass.range(actual_chunks + tid, max_chunks, _META_THREADS, unroll=1):
            chunk_starts[c] = cutlass.Int32(0)
            chunk_valid_lens[c] = cutlass.Int32(0)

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
