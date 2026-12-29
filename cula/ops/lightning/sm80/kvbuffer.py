# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 correctness-first kernels: KV-buffer verify, state update and fused update."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

TARGET_ARCH = "sm_80"
HEAD_DIM = 128
TILE_V = 32
NUM_WARPS = 4
THREADS_PER_CTA = NUM_WARPS * 32
ROWS_PER_WARP = TILE_V // NUM_WARPS  # 8
VEC = HEAD_DIM // 32  # 4


class LightningSm80VerifyKvbufferKernel:
    def __init__(self, *, batch: int, num_tokens: int, qk_heads: int, value_heads: int, pool_size: int, write_kv: bool):
        self.batch = batch
        self.num_tokens = num_tokens
        self.qk_heads = qk_heads
        self.value_heads = value_heads
        self.pool_size = pool_size
        self.group_size = value_heads // qk_heads
        self.write_kv = write_kv

    @cute.jit
    def __call__(
        self,
        s: cute.Tensor,
        decay_scales: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        h0_indices: cute.Tensor,
        k_buf: cute.Tensor,
        v_buf: cute.Tensor,
        softmax_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(s, decay_scales, q, k, v, out, h0_indices, k_buf, v_buf, softmax_scale).launch(
            grid=(HEAD_DIM // TILE_V, self.value_heads, self.batch),
            block=(THREADS_PER_CTA, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        s: cute.Tensor,
        decay_scales: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        h0_indices: cute.Tensor,
        k_buf: cute.Tensor,
        v_buf: cute.Tensor,
        softmax_scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        v_tile_idx, value_head_idx, batch_idx = cute.arch.block_idx()
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        qk_head_idx = value_head_idx // cutlass.Int32(self.group_size)
        d_base = lane * cutlass.Int32(VEC)
        row_base = v_tile_idx * cutlass.Int32(TILE_V) + warp * cutlass.Int32(ROWS_PER_WARP)
        h0 = h0_indices[batch_idx]
        if h0 >= cutlass.Int32(0) and h0 < cutlass.Int32(self.pool_size):
            decay = cute.exp(-cutlass.Float32(decay_scales[qk_head_idx]), fastmath=False)
            r_q = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
            r_k = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
            r_h = cute.make_rmem_tensor(cute.make_layout((ROWS_PER_WARP, VEC), stride=(VEC, 1)), cutlass.Float32)
            for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                s_tile = cute.local_tile(s, (1, 1, 1, VEC), (h0, value_head_idx, row_base + slot, lane))
                cute.autovec_copy(s_tile, cute.slice_(r_h, (slot, None)))

            if cutlass.const_expr(self.write_kv):
                # Later duplicate writers skip cache writes; out is still
                # computed from the read-only state shared by all batches.
                duplicate = cutlass.Int32(0)
                for prev_b in cutlass.range(batch_idx, unroll=1):
                    if h0_indices[prev_b] == h0:
                        duplicate = cutlass.Int32(1)
                if duplicate == cutlass.Int32(0):
                    # Copy original k/v before the loop writes out (out may alias v).
                    if v_tile_idx == cutlass.Int32(0):
                        if value_head_idx % cutlass.Int32(self.group_size) == cutlass.Int32(0):
                            for t in cutlass.range(self.num_tokens, unroll=1):
                                k_buf[h0, t, qk_head_idx, tidx] = k[batch_idx, t, qk_head_idx, tidx]
                    if lane == cutlass.Int32(0):
                        for t in cutlass.range(self.num_tokens, unroll=1):
                            for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                                v_buf[h0, t, value_head_idx, row_base + slot] = v[
                                    batch_idx, t, value_head_idx, row_base + slot
                                ]

            for t in cutlass.range(self.num_tokens, unroll=1):
                for j in cutlass.range_constexpr(VEC):
                    r_q[j] = cutlass.Float32(q[batch_idx, t, qk_head_idx, d_base + j]) * softmax_scale
                    r_k[j] = cutlass.Float32(k[batch_idx, t, qk_head_idx, d_base + j])
                for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                    v_val = v[batch_idx, t, value_head_idx, row_base + slot]
                    dot = cutlass.Float32(0.0)
                    for j in cutlass.range_constexpr(VEC):
                        h_new = r_h[slot, j] * decay + r_k[j] * v_val
                        r_h[slot, j] = h_new
                        dot = dot + h_new * r_q[j]
                    for offset in [16, 8, 4, 2, 1]:
                        dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=offset, mask=-1, mask_and_clamp=31)
                    if lane == cutlass.Int32(0):
                        out[batch_idx, t, value_head_idx, row_base + slot] = dot


class LightningSm80StateUpdateKvbufferKernel:
    def __init__(
        self,
        *,
        batch: int,
        num_tokens: int,
        qk_heads: int,
        value_heads: int,
        pool_size: int,
        num_layers: int = 1,
        fused: bool = False,
    ):
        self.batch = batch
        self.num_tokens = num_tokens
        self.qk_heads = qk_heads
        self.value_heads = value_heads
        self.pool_size = pool_size
        self.group_size = value_heads // qk_heads
        self.num_layers = num_layers
        self.fused = fused

    @cute.jit
    def __call__(
        self,
        k_buf: cute.Tensor,
        v_buf: cute.Tensor,
        s: cute.Tensor,
        decay_scales: cute.Tensor,
        h0_indices: cute.Tensor,
        accepted_len: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.fused):
            grid = (HEAD_DIM // TILE_V, self.value_heads, self.batch * self.num_layers)
        else:
            grid = (HEAD_DIM // TILE_V, self.value_heads, self.batch)
        self.kernel(k_buf, v_buf, s, decay_scales, h0_indices, accepted_len).launch(
            grid=grid, block=(THREADS_PER_CTA, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        k_buf: cute.Tensor,
        v_buf: cute.Tensor,
        s: cute.Tensor,
        decay_scales: cute.Tensor,
        h0_indices: cute.Tensor,
        accepted_len: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        v_tile_idx, value_head_idx, zb = cute.arch.block_idx()
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        qk_head_idx = value_head_idx // cutlass.Int32(self.group_size)
        d_base = lane * cutlass.Int32(VEC)
        row_base = v_tile_idx * cutlass.Int32(TILE_V) + warp * cutlass.Int32(ROWS_PER_WARP)

        if cutlass.const_expr(self.fused):
            layer_idx = zb // cutlass.Int32(self.batch)
            batch_idx = zb % cutlass.Int32(self.batch)
        else:
            layer_idx = cutlass.Int32(0)
            batch_idx = zb

        h0 = h0_indices[batch_idx]
        accepted = accepted_len[batch_idx]
        duplicate = cutlass.Int32(0)
        if h0 >= cutlass.Int32(0) and h0 < cutlass.Int32(self.pool_size):
            for prev_b in cutlass.range(batch_idx, unroll=1):
                if h0_indices[prev_b] == h0:
                    duplicate = cutlass.Int32(1)
        if h0 >= cutlass.Int32(0) and h0 < cutlass.Int32(self.pool_size):
            if duplicate == cutlass.Int32(0):
                if accepted > cutlass.Int32(0) and accepted <= cutlass.Int32(self.num_tokens):
                    if cutlass.const_expr(self.fused):
                        decay = cute.exp(-cutlass.Float32(decay_scales[layer_idx, qk_head_idx]), fastmath=False)
                    else:
                        decay = cute.exp(-cutlass.Float32(decay_scales[qk_head_idx]), fastmath=False)
                    r_k = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
                    r_h = cute.make_rmem_tensor(cute.make_layout((ROWS_PER_WARP, VEC), stride=(VEC, 1)), cutlass.Float32)
                    if cutlass.const_expr(self.fused):
                        for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                            for j in cutlass.range_constexpr(VEC):
                                r_h[slot, j] = s[layer_idx, h0, value_head_idx, row_base + slot, d_base + j]
                        for i_t in cutlass.range(accepted, unroll=1):
                            for j in cutlass.range_constexpr(VEC):
                                r_k[j] = cutlass.Float32(k_buf[layer_idx, h0, i_t, qk_head_idx, d_base + j])
                            for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                                v_val = v_buf[layer_idx, h0, i_t, value_head_idx, row_base + slot]
                                for j in cutlass.range_constexpr(VEC):
                                    r_h[slot, j] = r_h[slot, j] * decay + r_k[j] * v_val
                        for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                            for j in cutlass.range_constexpr(VEC):
                                s[layer_idx, h0, value_head_idx, row_base + slot, d_base + j] = r_h[slot, j]
                    else:
                        for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                            for j in cutlass.range_constexpr(VEC):
                                r_h[slot, j] = s[h0, value_head_idx, row_base + slot, d_base + j]
                        for i_t in cutlass.range(accepted, unroll=1):
                            for j in cutlass.range_constexpr(VEC):
                                r_k[j] = cutlass.Float32(k_buf[h0, i_t, qk_head_idx, d_base + j])
                            for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                                v_val = v_buf[h0, i_t, value_head_idx, row_base + slot]
                                for j in cutlass.range_constexpr(VEC):
                                    r_h[slot, j] = r_h[slot, j] * decay + r_k[j] * v_val
                        for slot in cutlass.range_constexpr(ROWS_PER_WARP):
                            for j in cutlass.range_constexpr(VEC):
                                s[h0, value_head_idx, row_base + slot, d_base + j] = r_h[slot, j]
