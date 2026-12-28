# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 CuTe DSL kernel: Lightning Attention multi-token (MTP) decode.

Recurrence per (batch b, value head hv, value row v), h held in registers across
all T steps:
    h_t = exp(-decay_scales[h]) * h_{t-1} + k_t (x) v_t
    o_t = (h_t . q_t) * scale
Grid (V / TILE_V, HV, B); 128 threads = 4 warps; each warp owns
ROWS_PER_GROUP = TILE_V / 4 value rows, 8 rows per warp. Each lane owns 4
contiguous K elements (32 lanes * 4 = 128).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

TARGET_ARCH = "sm_80"
HEAD_DIM = 128
TILE_V = 32
NUM_WARPS = 4
THREADS_PER_CTA = NUM_WARPS * 32
ROWS_PER_GROUP = TILE_V // NUM_WARPS  # 8
VEC = HEAD_DIM // 32  # 4


class LightningSm80MtpDecodeKernel:
    def __init__(
        self,
        *,
        batch: int,
        num_tokens: int,
        qk_heads: int,
        value_heads: int,
        pool_size: int,
        cache_intermediate_states: bool,
        disable_state_update: bool,
    ):
        self.batch = batch
        self.num_tokens = num_tokens
        self.qk_heads = qk_heads
        self.value_heads = value_heads
        self.pool_size = pool_size
        self.group_size = value_heads // qk_heads
        self.cache_intermediate_states = cache_intermediate_states
        self.disable_state_update = disable_state_update

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        s: cute.Tensor,
        intermediate_states: cute.Tensor,
        out: cute.Tensor,
        decay_scales: cute.Tensor,
        s_offsets: cute.Tensor,
        softmax_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        B = self.batch
        HV = self.value_heads
        grid = (HEAD_DIM // TILE_V, HV, B)
        self.kernel(q, k, v, s, intermediate_states, out, decay_scales, s_offsets, softmax_scale).launch(
            grid=grid, block=(THREADS_PER_CTA, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        s: cute.Tensor,
        intermediate_states: cute.Tensor,
        out: cute.Tensor,
        decay_scales: cute.Tensor,
        s_offsets: cute.Tensor,
        softmax_scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        v_tile_idx, value_head_idx, batch_idx = cute.arch.block_idx()
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        qk_head_idx = value_head_idx // cutlass.Int32(self.group_size)
        d_base = lane * cutlass.Int32(VEC)
        row_base = v_tile_idx * cutlass.Int32(TILE_V) + warp * cutlass.Int32(ROWS_PER_GROUP)

        cache_idx = s_offsets[batch_idx]
        duplicate = cutlass.Int32(0)
        if cutlass.const_expr(not self.disable_state_update):
            if cache_idx >= cutlass.Int32(0) and cache_idx < cutlass.Int32(self.pool_size):
                for prev_b in cutlass.range(batch_idx, unroll=1):
                    if s_offsets[prev_b] == cache_idx:
                        duplicate = cutlass.Int32(1)
        if cache_idx >= cutlass.Int32(0) and cache_idx < cutlass.Int32(self.pool_size):
            if duplicate == cutlass.Int32(0):
                decay = cute.exp(-cutlass.Float32(decay_scales[qk_head_idx]), fastmath=False)

                r_q = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
                r_k = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
                r_h = cute.make_rmem_tensor(cute.make_layout((ROWS_PER_GROUP, VEC), stride=(VEC, 1)), cutlass.Float32)
                for slot in cutlass.range_constexpr(ROWS_PER_GROUP):
                    s_tile = cute.local_tile(s, (1, 1, 1, VEC), (cache_idx, value_head_idx, row_base + slot, lane))
                    cute.autovec_copy(s_tile, cute.slice_(r_h, (slot, None)))

                for t in cutlass.range(self.num_tokens, unroll=1):
                    for j in cutlass.range_constexpr(VEC):
                        r_q[j] = cutlass.Float32(q[batch_idx, t, qk_head_idx, d_base + j]) * softmax_scale
                        r_k[j] = cutlass.Float32(k[batch_idx, t, qk_head_idx, d_base + j])

                    for slot in cutlass.range_constexpr(ROWS_PER_GROUP):
                        v_val = v[batch_idx, t, value_head_idx, row_base + slot]
                        dot = cutlass.Float32(0.0)
                        for j in cutlass.range_constexpr(VEC):
                            h_new = r_h[slot, j] * decay + r_k[j] * v_val
                            r_h[slot, j] = h_new
                            dot = dot + h_new * r_q[j]
                        if cutlass.const_expr(self.cache_intermediate_states):
                            flat_idx = (
                                batch_idx * cutlass.Int32(self.num_tokens * self.value_heads)
                                + t * cutlass.Int32(self.value_heads)
                                + value_head_idx
                            )
                            inter_tile = cute.local_tile(intermediate_states, (1, 1, VEC), (flat_idx, row_base + slot, lane))
                            cute.autovec_copy(cute.slice_(r_h, (slot, None)), inter_tile)
                        for offset in [16, 8, 4, 2, 1]:
                            dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=offset, mask=-1, mask_and_clamp=31)
                        if lane == cutlass.Int32(0):
                            out[batch_idx, t, value_head_idx, row_base + slot] = dot

                if cutlass.const_expr(not self.disable_state_update):
                    for slot in cutlass.range_constexpr(ROWS_PER_GROUP):
                        s_tile = cute.local_tile(s, (1, 1, 1, VEC), (cache_idx, value_head_idx, row_base + slot, lane))
                        cute.autovec_copy(cute.slice_(r_h, (slot, None)), s_tile)
