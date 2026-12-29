# SM80 Lightning Attention decode kernel (correctness-first)

"""Correctness-first SM80 CuTe DSL kernel for single-token Lightning decode.

Recurrence per (batch b, value head hv, value row v):
    S[v, :] = exp(-decay_scales[hv]) * S[v, :] + k[b, h, :] * v[b, hv, v]
    out[b, hv, v] = softmax_scale * dot(q[b, h, :], S[v, :])

Grid: (V / TILE_V, B, HV). 128 threads = 4 warps; each warp owns
TILE_V / 4 = 2 value rows. Each lane owns 4 contiguous K elements, so state
loads/stores are 16-byte vectorizable and the dot product needs a single
warp reduction.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

TARGET_ARCH = "sm_80"
HEAD_DIM = 128
TILE_V = 8
NUM_WARPS = 4
THREADS_PER_CTA = NUM_WARPS * 32
ROWS_PER_WARP = TILE_V // NUM_WARPS
VEC = HEAD_DIM // 32  # 4 elements per lane


class LightningSm80DecodeKernel:
    def __init__(self, batch: int, qk_heads: int, value_heads: int, pool_size: int):
        self.batch = batch
        self.qk_heads = qk_heads
        self.value_heads = value_heads
        self.pool_size = pool_size
        self.group_size = value_heads // qk_heads

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        s: cute.Tensor,
        out: cute.Tensor,
        decay_scales: cute.Tensor,
        s_offsets: cute.Tensor,
        softmax_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        B = self.batch
        HV = self.value_heads
        if cutlass.const_expr(q.element_type != cutlass.BFloat16):
            raise TypeError("q must use BF16 elements")
        if cutlass.const_expr(k.element_type != cutlass.BFloat16):
            raise TypeError("k must use BF16 elements")
        if cutlass.const_expr(v.element_type != cutlass.BFloat16):
            raise TypeError("v must use BF16 elements")
        if cutlass.const_expr(out.element_type != cutlass.BFloat16):
            raise TypeError("out must use BF16 elements")
        if cutlass.const_expr(s.element_type != cutlass.Float32):
            raise TypeError("s must use FP32 elements")
        self.kernel(q, k, v, s, out, decay_scales, s_offsets, softmax_scale).launch(
            grid=(HEAD_DIM // TILE_V, B, HV),
            block=(THREADS_PER_CTA, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        s: cute.Tensor,
        out: cute.Tensor,
        decay_scales: cute.Tensor,
        s_offsets: cute.Tensor,
        softmax_scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        v_tile_idx, batch_idx, value_head_idx = cute.arch.block_idx()
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        qk_head_idx = value_head_idx // cutlass.Int32(self.group_size)

        d_base = lane * cutlass.Int32(VEC)
        slot = s_offsets[batch_idx]
        # Invalid pool slots and later duplicate writers are skipped entirely:
        # no state loads/stores and the corresponding out row is left unchanged.
        if slot >= cutlass.Int32(0) and slot < cutlass.Int32(self.pool_size):
            duplicate = cutlass.Int32(0)
            for prev_b in cutlass.range(batch_idx, unroll=1):
                if s_offsets[prev_b] == slot:
                    duplicate = cutlass.Int32(1)
            if duplicate == cutlass.Int32(0):
                r_q = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
                r_k = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
                for i in cutlass.range_constexpr(VEC):
                    r_q[i] = cutlass.Float32(q[batch_idx, qk_head_idx, d_base + i]) * softmax_scale
                    r_k[i] = cutlass.Float32(k[batch_idx, qk_head_idx, d_base + i])

                decay = cute.exp(-cutlass.Float32(decay_scales[value_head_idx]), fastmath=False)
                pool_row = slot * cutlass.Int32(self.value_heads) + value_head_idx

                r_s = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.Float32)
                for r in cutlass.range_constexpr(ROWS_PER_WARP):
                    value_row = v_tile_idx * cutlass.Int32(TILE_V) + warp * cutlass.Int32(ROWS_PER_WARP) + r
                    v_val = cutlass.Float32(v[batch_idx, value_head_idx, value_row])
                    dot = cutlass.Float32(0.0)
                    s_tile = cute.local_tile(s, (1, 1, VEC), (pool_row, value_row, lane))
                    cute.autovec_copy(s_tile, r_s)
                    for i in cutlass.range_constexpr(VEC):
                        s_new = r_s[i] * decay + r_k[i] * v_val
                        r_s[i] = s_new
                        dot = dot + s_new * r_q[i]
                    cute.autovec_copy(r_s, s_tile)
                    for offset in [16, 8, 4, 2, 1]:
                        dot = dot + cute.arch.shuffle_sync_bfly(
                            dot,
                            offset=offset,
                            mask=-1,
                            mask_and_clamp=31,
                        )
                    if lane == cutlass.Int32(0):
                        out[batch_idx, value_head_idx, value_row] = cutlass.BFloat16(dot)
