#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 CuTe DSL kernel for Lightning Attention prefill.

Correctness-first Ampere port of the SM90 kernel: one CTA owns one
(value-head, value-32-row tile) and walks chunks of 64 tokens sequentially so
the recurrent state never leaves shared memory.  All four chunk GEMMs use
warp-level ``mma.sync.m16n8k16`` (BF16 in, FP32 accumulate).  The public
wrapper owns validation, compilation and launch.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.utils import SmemAllocator

TARGET_ARCH = "sm_80"
SUPPORTED_CUTLASS_DSL_SPECIFIER = ">=4.6.2,<4.9"

CHUNK_TOKENS = 64
HEAD_DIM = 128
VALUE_DIM = 128
VALUE_TILE = 32
NUM_VALUE_TILES = VALUE_DIM // VALUE_TILE  # grid x dimension
THREADS_PER_CTA = 128
DECAY_LUT_ENTRIES = 65

# Padded row strides keep every row 16-byte aligned; ldmatrix is not used yet,
# so padding exists only for alignment and to soften bank conflicts.
_QK_PAD = 8
_V_PAD = 8
_QK_STRIDE = HEAD_DIM + _QK_PAD
_V_STRIDE = VALUE_TILE + _V_PAD
_M_STRIDE = CHUNK_TOKENS + _QK_PAD


class LightningSm80PrefillKernel:
    """Compile-time specialization for fixed or packed prefill semantics."""

    def __init__(
        self,
        *,
        batch_size: int,
        sequence_length: int,
        qk_heads: int,
        value_heads: int,
        decay_heads: int,
        needs_initial_state: bool = False,
        needs_final_state: bool = False,
        is_varlen: bool = False,
        num_sequences: int | None = None,
        state_pool_size: int | None = None,
        generated_state_indices: bool = False,
    ):
        if value_heads < qk_heads or value_heads % qk_heads:
            raise ValueError("value_heads must be >= qk_heads with an integral GVA group")
        if decay_heads not in {qk_heads, value_heads}:
            raise ValueError("decay_heads must equal qk_heads or value_heads")
        if generated_state_indices and not is_varlen:
            raise ValueError("generated state indices require packed varlen mode")
        if is_varlen:
            if batch_size != 1:
                raise ValueError("packed varlen requires physical batch size one")
            if num_sequences is None or state_pool_size is None:
                raise ValueError("packed varlen requires num_sequences and state_pool_size")
            if not (needs_initial_state and needs_final_state):
                raise ValueError("packed varlen requires in-place initial/final state support")
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.qk_heads = qk_heads
        self.value_heads = value_heads
        self.decay_heads = decay_heads
        self.group_size = value_heads // qk_heads
        self.needs_initial_state = needs_initial_state
        self.needs_final_state = needs_final_state
        self.is_varlen = is_varlen
        self.num_sequences = num_sequences
        self.state_pool_size = state_pool_size
        self.generated_state_indices = generated_state_indices

    @cute.jit
    def __call__(
        self,
        q_in: cute.Tensor,
        k_in: cute.Tensor,
        v_in: cute.Tensor,
        decay_s: cute.Tensor,
        initial_state_in: cute.Tensor,
        final_state_in: cute.Tensor,
        cu_seqlens_in: cute.Tensor,
        initial_state_indices_in: cute.Tensor,
        scale: cutlass.Float32,
        sequence_length: cutlass.Int32,
        output_in: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(q_in.element_type != cutlass.BFloat16):
            raise TypeError("Q must use BF16 elements")
        if cutlass.const_expr(k_in.element_type != cutlass.BFloat16):
            raise TypeError("K must use BF16 elements")
        if cutlass.const_expr(v_in.element_type != cutlass.BFloat16):
            raise TypeError("V must use BF16 elements")
        if cutlass.const_expr(decay_s.element_type != cutlass.Float32):
            raise TypeError("decay_s must use FP32 elements")
        if cutlass.const_expr(initial_state_in.element_type != cutlass.Float32):
            raise TypeError("initial state placeholder must use FP32 elements")
        if cutlass.const_expr(final_state_in.element_type != cutlass.Float32):
            raise TypeError("final state placeholder must use FP32 elements")
        if cutlass.const_expr(output_in.element_type != cutlass.BFloat16):
            raise TypeError("output must use BF16 elements")

        B = self.batch_size
        T = sequence_length
        specialized_T = self.sequence_length
        H = self.qk_heads
        HV = self.value_heads
        D = HEAD_DIM
        state_batches = self.state_pool_size if self.is_varlen else B
        if cutlass.const_expr(cute.size(q_in) != B * specialized_T * H * D):
            raise ValueError("Q size does not match the compiled specialization")
        if cutlass.const_expr(cute.size(k_in) != B * specialized_T * H * D):
            raise ValueError("K size does not match the compiled specialization")
        if cutlass.const_expr(cute.size(v_in) != B * specialized_T * HV * D):
            raise ValueError("V size does not match the compiled specialization")
        if cutlass.const_expr(cute.size(output_in) != B * specialized_T * HV * D):
            raise ValueError("output size does not match the compiled specialization")
        if cutlass.const_expr(cute.size(decay_s) != self.decay_heads):
            raise ValueError("decay_s size does not match the compiled specialization")
        if cutlass.const_expr(self.is_varlen):
            if cutlass.const_expr(cute.size(cu_seqlens_in) != self.num_sequences + 1):
                raise ValueError("cu_seqlens size does not match the compiled specialization")
            if cutlass.const_expr(cute.size(initial_state_indices_in) != self.num_sequences):
                raise ValueError("initial_state_indices size does not match the compiled specialization")

        q_layout = cute.make_layout((T, D, (H, B)), stride=(D * H, 1, (D, D * H * T)))
        vo_layout = cute.make_layout((T, D, (HV, B)), stride=(D * HV, 1, (D, D * HV * T)))
        state_layout = cute.make_layout(
            (VALUE_DIM, HEAD_DIM, (HV, state_batches)),
            stride=(HEAD_DIM, 1, (HEAD_DIM * VALUE_DIM, HV * HEAD_DIM * VALUE_DIM)),
        )
        q = cute.make_tensor(q_in.iterator, q_layout)
        k_t = cute.make_tensor(k_in.iterator, q_layout)
        v_t = cute.make_tensor(v_in.iterator, vo_layout)
        output = cute.make_tensor(output_in.iterator, vo_layout)
        initial_state = cute.make_tensor(initial_state_in.iterator, state_layout)
        final_state = cute.make_tensor(final_state_in.iterator, state_layout)

        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        op = warp.MmaF16BF16Op(bf16, f32, (16, 8, 16))
        qk_mma = cute.make_tiled_mma(op, cute.make_layout((4, 1, 1)), permutation_mnk=(64, 64, 16))
        o_mma = cute.make_tiled_mma(op, cute.make_layout((4, 1, 1)), permutation_mnk=(64, 32, 16))
        state_mma = cute.make_tiled_mma(op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, 128, 16))

        q_layout_smem = cute.make_layout((CHUNK_TOKENS, HEAD_DIM), stride=(_QK_STRIDE, 1))
        k_layout_smem = cute.make_layout((CHUNK_TOKENS, HEAD_DIM), stride=(_QK_STRIDE, 1))
        v_layout_smem = cute.make_layout((CHUNK_TOKENS, VALUE_TILE), stride=(_V_STRIDE, 1))
        m_layout_smem = cute.make_layout((CHUNK_TOKENS, CHUNK_TOKENS), stride=(_M_STRIDE, 1))
        state_layout_smem = cute.make_layout((VALUE_TILE, HEAD_DIM), stride=(_QK_STRIDE, 1))
        state_bf16_layout_smem = cute.make_layout((VALUE_TILE, HEAD_DIM), stride=(_QK_STRIDE, 1))
        # Transposed logical views over the same buffers, used as MMA B operands.
        k_transposed_layout = cute.make_layout((HEAD_DIM, CHUNK_TOKENS), stride=(1, _QK_STRIDE))
        v_transposed_layout = cute.make_layout((VALUE_TILE, CHUNK_TOKENS), stride=(1, _V_STRIDE))

        # 128-bit cp.async copies for the full-chunk load path (Q/K: 64x128, V: 64x32).
        cp_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            bf16,
            num_bits_per_copy=128,
        )
        copy_qk = cute.make_tiled_copy_tv(
            cp_atom,
            cute.make_layout((8, 16), stride=(16, 1)),
            cute.make_layout((1, 8)),
        )
        copy_v = cute.make_tiled_copy_tv(
            cp_atom,
            cute.make_layout((32, 4), stride=(4, 1)),
            cute.make_layout((1, 8)),
        )

        @cute.struct
        class SharedStorage:
            decay_lut: cute.struct.Align[cute.struct.MemRange[f32, DECAY_LUT_ENTRIES], 128]
            q: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_layout_smem)], 128]
            k: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_layout_smem)], 128]
            v: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(v_layout_smem)], 128]
            m: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(m_layout_smem)], 128]
            state: cute.struct.Align[cute.struct.MemRange[f32, cute.cosize(state_layout_smem)], 128]
            state_bf16: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(state_bf16_layout_smem)], 128]

        self.shared_storage = SharedStorage

        grid = (NUM_VALUE_TILES, HV, self.num_sequences if self.is_varlen else B)
        self.kernel(
            q,
            k_t,
            v_t,
            decay_s,
            initial_state,
            final_state,
            cu_seqlens_in,
            initial_state_indices_in,
            output,
            scale,
            sequence_length,
            q_layout_smem,
            k_layout_smem,
            v_layout_smem,
            m_layout_smem,
            state_layout_smem,
            state_bf16_layout_smem,
            k_transposed_layout,
            v_transposed_layout,
            qk_mma,
            o_mma,
            state_mma,
            copy_qk,
            copy_v,
        ).launch(grid=grid, block=(THREADS_PER_CTA, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k_t: cute.Tensor,
        v_t: cute.Tensor,
        decay_s: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        initial_state_indices: cute.Tensor,
        output: cute.Tensor,
        scale: cutlass.Float32,
        sequence_length: cutlass.Int32,
        q_layout_smem: cute.Layout,
        k_layout_smem: cute.Layout,
        v_layout_smem: cute.Layout,
        m_layout_smem: cute.Layout,
        state_layout_smem: cute.Layout,
        state_bf16_layout_smem: cute.Layout,
        k_transposed_layout: cute.Layout,
        v_transposed_layout: cute.Layout,
        qk_mma: cute.TiledMma,
        o_mma: cute.TiledMma,
        state_mma: cute.TiledMma,
        copy_qk: cute.TiledCopy,
        copy_v: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        value_tile_idx, value_head_idx, batch_idx = cute.arch.block_idx()
        value_base = cutlass.Int32(value_tile_idx * VALUE_TILE)
        qk_head_idx = value_head_idx // cutlass.Int32(self.group_size)
        decay_head_idx = value_head_idx
        if cutlass.const_expr(self.decay_heads == self.qk_heads):
            decay_head_idx = qk_head_idx

        tensor_batch_idx = batch_idx
        state_idx = batch_idx
        sequence_bos = cutlass.Int32(0)
        sequence_length_use = sequence_length
        active_i = cutlass.Int32(1)
        if cutlass.const_expr(self.is_varlen):
            tensor_batch_idx = cutlass.Int32(0)
            raw_bos = cu_seqlens[batch_idx]
            raw_eos = cu_seqlens[batch_idx + cutlass.Int32(1)]
            raw_state_idx = initial_state_indices[batch_idx]
            duplicate = cutlass.Int32(0)
            overlap = cutlass.Int32(0)
            for prev in cutlass.range(batch_idx, unroll=1):
                prev_bos = cu_seqlens[prev]
                prev_eos = cu_seqlens[prev + cutlass.Int32(1)]
                if prev_bos < prev_eos:  # empty/inverted earlier ranges cannot overlap
                    if raw_bos < prev_eos:
                        if prev_bos < raw_eos:
                            overlap = cutlass.Int32(1)
                if cutlass.const_expr(not self.generated_state_indices):
                    if initial_state_indices[prev] == raw_state_idx:
                        duplicate = cutlass.Int32(1)
            valid_i = cutlass.Int32(0)
            if raw_bos >= cutlass.Int32(0):
                if raw_eos > raw_bos:
                    if raw_eos <= sequence_length:
                        if raw_state_idx >= cutlass.Int32(0):
                            if raw_state_idx < cutlass.Int32(self.state_pool_size):
                                if duplicate == cutlass.Int32(0):
                                    if overlap == cutlass.Int32(0):
                                        valid_i = cutlass.Int32(1)
            active_i = valid_i
            if valid_i != cutlass.Int32(0):
                sequence_bos = raw_bos
                sequence_length_use = raw_eos - raw_bos
                state_idx = raw_state_idx
            else:
                sequence_bos = cutlass.Int32(0)
                sequence_length_use = cutlass.Int32(0)
                state_idx = cutlass.Int32(0)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_lut = storage.decay_lut.get_tensor(cute.make_layout((DECAY_LUT_ENTRIES,)))
        s_q = cute.make_tensor(storage.q.data_ptr(), q_layout_smem)
        s_k = cute.make_tensor(storage.k.data_ptr(), k_layout_smem)
        s_v = cute.make_tensor(storage.v.data_ptr(), v_layout_smem)
        s_m = cute.make_tensor(storage.m.data_ptr(), m_layout_smem)
        s_state = cute.make_tensor(storage.state.data_ptr(), state_layout_smem)
        s_state_bf16 = cute.make_tensor(storage.state_bf16.data_ptr(), state_bf16_layout_smem)
        s_k_transposed = cute.make_tensor(storage.k.data_ptr(), k_transposed_layout)
        s_v_transposed = cute.make_tensor(storage.v.data_ptr(), v_transposed_layout)

        # Decay LUT: lut[d] = exp(-decay_s * d), d = 0..64.
        if tidx == cutlass.Int32(0):
            decay_lambda = cute.exp(-decay_s[decay_head_idx], fastmath=False)
            running = cutlass.Float32(1.0)
            for entry in cutlass.range(DECAY_LUT_ENTRIES):
                s_lut[entry] = running
                running = running * decay_lambda

        q_head = q[(None, None, (qk_head_idx, tensor_batch_idx))]
        k_head = k_t[(None, None, (qk_head_idx, tensor_batch_idx))]
        v_head = v_t[(None, None, (value_head_idx, tensor_batch_idx))]
        o_head = output[(None, None, (value_head_idx, tensor_batch_idx))]
        initial_head = initial_state[(None, None, (value_head_idx, state_idx))]
        final_head = final_state[(None, None, (value_head_idx, state_idx))]
        if cutlass.const_expr(self.is_varlen):
            q_head = cute.domain_offset((sequence_bos, cutlass.Int32(0)), q_head)
            k_head = cute.domain_offset((sequence_bos, cutlass.Int32(0)), k_head)
            v_head = cute.domain_offset((sequence_bos, cutlass.Int32(0)), v_head)
            o_head = cute.domain_offset((sequence_bos, cutlass.Int32(0)), o_head)

        # --- state load / zero ---
        for row in cutlass.range(VALUE_TILE):
            value_row = cutlass.Int32(value_base + row)
            loaded = cutlass.Float32(0.0)
            if cutlass.const_expr(self.needs_initial_state):
                if active_i != cutlass.Int32(0):
                    loaded = initial_head[value_row, tidx]
            s_state[row, tidx] = loaded
        cute.arch.sync_threads()
        for row in cutlass.range(VALUE_TILE):
            s_state_bf16[row, tidx] = cutlass.BFloat16(s_state[row, tidx])
        cute.arch.sync_threads()

        # --- MMA partitioning setup ---
        thr_qk = qk_mma.get_slice(tidx)
        tCrA_qk = qk_mma.make_fragment_A(thr_qk.partition_A(s_q))
        tCrB_qk = qk_mma.make_fragment_B(thr_qk.partition_B(s_k))
        tCrC_qk = qk_mma.make_fragment_C(thr_qk.partition_shape_C((CHUNK_TOKENS, CHUNK_TOKENS)))
        tCcC_qk = thr_qk.partition_C(cute.make_identity_tensor((CHUNK_TOKENS, CHUNK_TOKENS)))
        uatom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16)
        tcA_qk = cute.make_tiled_copy_A(uatom, qk_mma)
        tcB_qk = cute.make_tiled_copy_B(uatom, qk_mma)
        tArA_qk = tcA_qk.get_slice(tidx).retile(tCrA_qk)
        tSsQ_qk = tcA_qk.get_slice(tidx).partition_S(s_q)
        tBrB_qk = tcB_qk.get_slice(tidx).retile(tCrB_qk)
        tSsK_qk = tcB_qk.get_slice(tidx).partition_S(s_k)
        tcC_qk = cute.make_tiled_copy_C(uatom, qk_mma)
        tcC_qk_slice = tcC_qk.get_slice(tidx)
        tCsM_qk = tcC_qk_slice.partition_D(s_m)
        qk_a_retile = tcC_qk_slice.retile(tCrC_qk)

        thr_o = o_mma.get_slice(tidx)
        tCrA_oq = o_mma.make_fragment_A(thr_o.partition_A(s_q))
        tCrA_om = o_mma.make_fragment_A(thr_o.partition_A(s_m))
        tCrB_os = o_mma.make_fragment_B(thr_o.partition_B(s_state_bf16))
        tCrB_ov = o_mma.make_fragment_B(thr_o.partition_B(s_v_transposed))
        tCrO = o_mma.make_fragment_C(thr_o.partition_shape_C((CHUNK_TOKENS, VALUE_TILE)))
        tCcO = thr_o.partition_C(cute.make_identity_tensor((CHUNK_TOKENS, VALUE_TILE)))
        tcA_q = cute.make_tiled_copy_A(uatom, o_mma)
        tcB_o = cute.make_tiled_copy_B(uatom, o_mma)
        tAsA_q = tcA_q.get_slice(tidx).retile(tCrA_oq)
        tSsQ_o = tcA_q.get_slice(tidx).partition_S(s_q)
        tAsA_m = tcA_q.get_slice(tidx).retile(tCrA_om)
        tSsM_o = tcA_q.get_slice(tidx).partition_S(s_m)
        tBsA_s = tcB_o.get_slice(tidx).retile(tCrB_os)
        tSsSb_o = tcB_o.get_slice(tidx).partition_S(s_state_bf16)
        tBsA_v = tcB_o.get_slice(tidx).retile(tCrB_ov)
        tSsV_o = tcB_o.get_slice(tidx).partition_S(s_v_transposed)

        thr_s = state_mma.get_slice(tidx)
        tCrA_s = state_mma.make_fragment_A(thr_s.partition_A(s_v_transposed))
        tCrB_s = state_mma.make_fragment_B(thr_s.partition_B(s_k_transposed))
        tCrS = state_mma.make_fragment_C(thr_s.partition_shape_C((VALUE_TILE, HEAD_DIM)))
        tCcA_s = thr_s.partition_A(cute.make_identity_tensor((VALUE_TILE, CHUNK_TOKENS)))
        tCcS = thr_s.partition_C(cute.make_identity_tensor((VALUE_TILE, HEAD_DIM)))
        tcA_s = cute.make_tiled_copy_A(uatom, state_mma)
        tcB_s = cute.make_tiled_copy_B(uatom, state_mma)
        tAsA_s = tcA_s.get_slice(tidx).retile(tCrA_s)
        tSsV_s = tcA_s.get_slice(tidx).partition_S(s_v_transposed)
        tBsA_s2 = tcB_s.get_slice(tidx).retile(tCrB_s)
        tSsK_s = tcB_s.get_slice(tidx).partition_S(s_k_transposed)

        num_chunks = (sequence_length_use + cutlass.Int32(CHUNK_TOKENS - 1)) // cutlass.Int32(CHUNK_TOKENS)

        for chunk in cutlass.range(num_chunks, unroll=1):
            token_base = chunk * cutlass.Int32(CHUNK_TOKENS)
            valid_tokens = sequence_length_use - token_base
            if chunk < num_chunks - cutlass.Int32(1):
                valid_tokens = cutlass.Int32(CHUNK_TOKENS)

            # --- load Q / K / V tiles ---
            if valid_tokens == cutlass.Int32(CHUNK_TOKENS):
                g_q = cute.local_tile(q_head, (CHUNK_TOKENS, HEAD_DIM), (chunk, cutlass.Int32(0)))
                g_k = cute.local_tile(k_head, (CHUNK_TOKENS, HEAD_DIM), (chunk, cutlass.Int32(0)))
                g_v = cute.local_tile(v_head, (CHUNK_TOKENS, VALUE_TILE), (chunk, cutlass.Int32(value_tile_idx)))
                thr_cp_qk = copy_qk.get_slice(tidx)
                tQgQ = thr_cp_qk.partition_S(g_q)
                tQsQl = thr_cp_qk.partition_D(s_q)
                tQgK = thr_cp_qk.partition_S(g_k)
                tQsKl = thr_cp_qk.partition_D(s_k)
                thr_cp_v = copy_v.get_slice(tidx)
                tVgV = thr_cp_v.partition_S(g_v)
                tVsV = thr_cp_v.partition_D(s_v)
                # 128-bit cp.async needs explicit 16-byte alignment on both sides.
                tQgQ = cute.make_tensor(tQgQ.iterator.align(16), tQgQ.layout)
                tQsQl = cute.make_tensor(tQsQl.iterator.align(16), tQsQl.layout)
                tQgK = cute.make_tensor(tQgK.iterator.align(16), tQgK.layout)
                tQsKl = cute.make_tensor(tQsKl.iterator.align(16), tQsKl.layout)
                tVgV = cute.make_tensor(tVgV.iterator.align(16), tVgV.layout)
                tVsV = cute.make_tensor(tVsV.iterator.align(16), tVsV.layout)
                for mi in cutlass.range_constexpr(cute.size(tQgQ, mode=[1])):
                    cute.copy(copy_qk, tQgQ[None, mi, 0], tQsQl[None, mi, 0])
                    cute.copy(copy_qk, tQgK[None, mi, 0], tQsKl[None, mi, 0])
                for mi in cutlass.range_constexpr(cute.size(tVgV, mode=[1])):
                    cute.copy(copy_v, tVgV[None, mi, 0], tVsV[None, mi, 0])
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            else:
                # Tail chunk only: zero-fill rows past the sequence end.
                for row in cutlass.range(CHUNK_TOKENS):
                    loaded = cutlass.BFloat16(0.0)
                    if row < valid_tokens:
                        loaded = q_head[token_base + row, tidx]
                    s_q[row, tidx] = loaded
                for row in cutlass.range(CHUNK_TOKENS):
                    loaded = cutlass.BFloat16(0.0)
                    if row < valid_tokens:
                        loaded = k_head[token_base + row, tidx]
                    s_k[row, tidx] = loaded
                for item in cutlass.range(CHUNK_TOKENS * VALUE_TILE // THREADS_PER_CTA):
                    flat = item * cutlass.Int32(THREADS_PER_CTA) + tidx
                    token = flat // cutlass.Int32(VALUE_TILE)
                    value_col = flat % cutlass.Int32(VALUE_TILE)
                    loaded = cutlass.BFloat16(0.0)
                    if token < valid_tokens:
                        loaded = v_head[token_base + token, value_base + value_col]
                    s_v[token, value_col] = loaded
            cute.arch.sync_threads()

            # --- QK^T with causal decay mask -> s_m (BF16) ---
            tCrC_qk.fill(0.0)
            for kb in cutlass.range(cute.size(tCrA_qk, mode=[2]), unroll_full=True):
                cute.copy(tcA_qk, tSsQ_qk[None, None, kb], tArA_qk[None, None, kb])
                cute.copy(tcB_qk, tSsK_qk[None, None, kb], tBrB_qk[None, None, kb])
                cute.gemm(qk_mma, tCrC_qk, tCrA_qk[None, None, kb], tCrB_qk[None, None, kb], tCrC_qk)
            for item in cutlass.range_constexpr(cute.size(tCrC_qk)):
                crd = tCcC_qk[item]
                query_token = crd[0]
                key_token = crd[1]
                masked = cutlass.Float32(0.0)
                if query_token < valid_tokens:
                    if key_token <= query_token:
                        masked = tCrC_qk[item] * s_lut[query_token - key_token]
                tCrC_qk[item] = masked
            qk_bf16 = cute.make_fragment_like(qk_a_retile, cutlass.BFloat16)
            qk_bf16.store(qk_a_retile.load().to(cutlass.BFloat16))
            cute.copy(tcC_qk, qk_bf16, tCsM_qk)
            cute.arch.sync_threads()

            # --- O = Q @ S^T (inter, decay-scaled) + M @ V (intra) ---
            tCrO.fill(0.0)
            for kb in cutlass.range(cute.size(tCrA_oq, mode=[2]), unroll_full=True):
                cute.copy(tcA_q, tSsQ_o[None, None, kb], tAsA_q[None, None, kb])
                cute.copy(tcB_o, tSsSb_o[None, None, kb], tBsA_s[None, None, kb])
                cute.gemm(o_mma, tCrO, tCrA_oq[None, None, kb], tCrB_os[None, None, kb], tCrO)
            for item in cutlass.range_constexpr(cute.size(tCrO)):
                token = tCcO[item][0]
                tCrO[item] = tCrO[item] * s_lut[token + cutlass.Int32(1)]
            for kb in cutlass.range(cute.size(tCrA_om, mode=[2]), unroll_full=True):
                cute.copy(tcA_q, tSsM_o[None, None, kb], tAsA_m[None, None, kb])
                cute.copy(tcB_o, tSsV_o[None, None, kb], tBsA_v[None, None, kb])
                cute.gemm(o_mma, tCrO, tCrA_om[None, None, kb], tCrB_ov[None, None, kb], tCrO)

            # --- store output (scale applied here) ---
            for item in cutlass.range_constexpr(cute.size(tCrO)):
                crd = tCcO[item]
                token = crd[0]
                value_col = crd[1]
                if token < valid_tokens:
                    o_head[token_base + token, value_base + value_col] = cutlass.BFloat16(tCrO[item] * scale)

            # --- state update: S = decay*S + Vw^T @ K ---
            tCrS.fill(0.0)
            for kb in cutlass.range(cute.size(tCrA_s, mode=[2]), unroll_full=True):
                cute.copy(tcA_s, tSsV_s[None, None, kb], tAsA_s[None, None, kb])
                for item in cutlass.range_constexpr(cute.size(tCrA_s)):
                    token = tCcA_s[item][1]
                    weighted = cutlass.Float32(0.0)
                    if token < valid_tokens:
                        weighted = cutlass.Float32(tCrA_s[item]) * s_lut[valid_tokens - cutlass.Int32(1) - token]
                    tCrA_s[item] = cutlass.BFloat16(weighted)
                cute.copy(tcB_s, tSsK_s[None, None, kb], tBsA_s2[None, None, kb])
                cute.gemm(state_mma, tCrS, tCrA_s[None, None, kb], tCrB_s[None, None, kb], tCrS)
            block_decay = s_lut[valid_tokens]
            for item in cutlass.range_constexpr(cute.size(tCrS)):
                crd = tCcS[item]
                value_row = crd[0]
                key_col = crd[1]
                s_state[value_row, key_col] = s_state[value_row, key_col] * block_decay + tCrS[item]
            cute.arch.sync_threads()
            for row in cutlass.range(VALUE_TILE):
                s_state_bf16[row, tidx] = cutlass.BFloat16(s_state[row, tidx])
            cute.arch.sync_threads()

        if cutlass.const_expr(self.needs_final_state):
            if active_i != cutlass.Int32(0):
                for row in cutlass.range(VALUE_TILE):
                    final_head[cutlass.Int32(value_base + row), tidx] = s_state[row, tidx]
