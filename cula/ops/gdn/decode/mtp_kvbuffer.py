# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 CuTe DSL Fused Short-Conv1d + GDN MTP KVBuffer Verify & Flush.

Exploits GDN's scalar decay ``alpha_t = exp(g_t)`` in chunkwise parallel MTP
verification (``T = 1..8``) and compact KVBuffer state flush:

  - Every decay factor ``r(t, i) = prod_{i < j <= t} alpha_j`` is a SCALAR
    ordered product (zero division -> overflow/underflow-safe).
  - Compact scratch triplet stores:
      * ``d_buffer``: ``[N, T, HV, V]`` fp32 (pseudo-values ``u_t``)
      * ``k_buffer``: ``[N, T, HV, K]`` fp32 (normalized keys ``k_t``)
      * ``g_buffer``: ``[N, T, HV]``    fp32 (SCALAR decay ``alpha_t = exp(g_t)`` —
                                              128x smaller than KDA's per-K buffer!)
  - Streamed ``ilp_rows`` (2 or 4) 3-phase architecture keeps register count
    ~64-80 regs/thread (down from 255!) for high SM90 occupancy and 0 spills.
"""

from __future__ import annotations

import logging

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.typing import Int32

from cula.ops.gdn.decode.common import (
    WCONV,
    dl_compact_dyn0,
    dl_dyn_1d,
    dl_dyn_leading,
    dl_static,
    get_cached_stream,
    get_const_int32_vector,
    get_dummy_tensor,
    get_qk_arrival_counters,
    get_zero_1d,
    mma_m16n8k8_tf32,
    normalize_head_vector,
    normalize_scalar_gate_tensor,
    normalize_state_indices,
    normalize_state_source,
    prepare_output_tensor,
    smem_allocator,
    validate_cuda_tensor,
    validate_head_geometry,
)
from cula.ops.gdn.decode.mtp_conv import _announce_qk_read_complete
from cula.ops.gdn.decode.recurrent import _compute_scalar_alpha_beta

logger = logging.getLogger(__name__)

_compiled_kvb_verify_kernels: dict[tuple, object] = {}
_compiled_kvb_tc_kernels: dict[tuple, object] = {}
_compiled_flush_kernels: dict[tuple, object] = {}
_compiled_flush_ml_kernels: dict[tuple, object] = {}


@cute.kernel
def gdn_conv_mtp_kvbuffer_kernel(
    mixed_qkv: cute.Tensor,  # [N*T, D] bf16
    conv_weight: cute.Tensor,  # [D, 4] fp32
    conv_bias: cute.Tensor,  # [D] fp32
    conv_state_in: cute.Tensor,  # [lines, D, 3] fp32
    conv_state_out: cute.Tensor,  # [lines, D, 3] fp32
    conv_state_indices: cute.Tensor,  # [N] int32
    qk_arrival_counters: cute.Tensor,  # [N*H] int32
    inter_conv_window: cute.Tensor,  # [inter_lines, T, D, 3] fp32
    inter_state_indices: cute.Tensor,  # [N] int32
    h0_source: cute.Tensor,  # [slots, HV, V, K] fp32/bf16/fp16
    A_log: cute.Tensor,  # [HV] fp32
    g_in: cute.Tensor,  # [N, T, HV] fp32/bf16
    dt_bias: cute.Tensor,  # [HV] fp32
    b_in: cute.Tensor,  # [N, T, HV] fp32/bf16
    o: cute.Tensor,  # [N, T, HV, V] bf16
    h0_indices: cute.Tensor,  # [N] int32
    d_buf: cute.Tensor,  # [N, T, HV, V] fp32
    k_buf: cute.Tensor,  # [N, T, HV, K] fp32
    g_buf: cute.Tensor,  # [N, T, HV] fp32 (scalar alpha_t = exp(g_t))
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    write_conv_state: cutlass.Constexpr[bool],
    conv_state_inplace: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
    write_ubuf: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """4-warp (128-thread) streamed-ILP chunkwise parallel GDN conv1d + KVBuffer verify.

    Streams ``rows_per_warp`` in ``ilp_rows`` (2 or 4) chunks and computes
    ``S0 @ k_t``, ``S0 @ q_t``, and forward-sub ``u_t`` on the fly per token ->
    drops register usage from 255 -> ~64-72 regs/thread (>4x higher occupancy!).
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    rows_per_warp: cutlass.Constexpr[int] = tile_v // num_warps

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    conv_lines = conv_state_in.layout.shape[0]
    cs_idx = conv_state_indices[i_n]
    cache_idx = h0_indices[i_n]
    iw_idx = inter_state_indices[i_n]
    is_qk_owner = (i_v == num_v_tiles - 1) and (i_hv % (HV // H) == (HV // H) - 1)

    q_base = i_h * K
    k_base = H * K + i_h * K
    v_tile_base = i_v * tile_v
    bos = i_n * T

    smem = smem_allocator()
    sQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 8, 1)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 8, 1)), 16)
    sV = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, tile_v), stride=(tile_v + 4, 1)), 16)
    sAlpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBcum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sSuf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sL = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, T), stride=(T + 1, 1)), 16)
    sP = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, T), stride=(T + 1, 1)), 16)
    sRollQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)
    sRollK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)

    valid = (cache_idx >= 0) and (cache_idx < pool_size) and (cs_idx >= 0) and (cs_idx < conv_lines)
    if valid:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        # Stage 1: Parallel Q/K/V conv1d + SiLU + L2Norm + scalar alpha/beta.
        r_pq = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_pk = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_w4 = cute.make_rmem_tensor(cute.make_layout((W,), stride=(1,)), cutlass.Float32)

        if cutlass.const_expr(T == 1):
            if warp == 0:
                for c in cutlass.range_constexpr(vec_size):
                    kc = vec_size * lane + c
                    qch = q_base + kc
                    cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (qch, 0))), r_w4)
                    h0 = cutlass.Float32(conv_state_in[cs_idx, qch, 0])
                    h1 = cutlass.Float32(conv_state_in[cs_idx, qch, 1])
                    h2 = cutlass.Float32(conv_state_in[cs_idx, qch, 2])
                    xq = cutlass.Float32(mixed_qkv[bos, qch])
                    acc_q = cutlass.Float32(conv_bias[qch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                    acc_q = acc_q + h0 * r_w4[0] + h1 * r_w4[1] + h2 * r_w4[2] + xq * r_w4[3]
                    sq = acc_q * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc_q, fastmath=fast_math)))
                    r_pq[c] = cutlass.Float32(cutlass.BFloat16(sq))
                    if cutlass.const_expr(write_conv_state):
                        sRollQ[kc, 0] = h1
                        sRollQ[kc, 1] = h2
                        sRollQ[kc, 2] = xq
                    if cutlass.const_expr(save_conv_window):
                        if is_qk_owner and iw_idx >= 0:
                            inter_conv_window[iw_idx, 0, qch, 0] = h1
                            inter_conv_window[iw_idx, 0, qch, 1] = h2
                            inter_conv_window[iw_idx, 0, qch, 2] = xq
                if cutlass.const_expr(use_qk_l2norm):
                    sum_q = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        sum_q += r_pq[c] * r_pq[c]
                    for off in [16, 8, 4, 2, 1]:
                        sum_q += cute.arch.shuffle_sync_bfly(sum_q, offset=off, mask=-1, mask_and_clamp=31)
                    inv_q = cute.rsqrt(sum_q + 1e-6, fastmath=fast_math) * scale
                    for c in cutlass.range_constexpr(vec_size):
                        r_pq[c] = r_pq[c] * inv_q
                else:
                    for c in cutlass.range_constexpr(vec_size):
                        r_pq[c] = r_pq[c] * scale
                cute.autovec_copy(r_pq, cute.coalesce(cute.local_tile(sQ, (1, vec_size), (0, lane))))
                if lane == 0:
                    a_val, b_val = _compute_scalar_alpha_beta(
                        g_in[i_n, 0, i_hv],
                        b_in[i_n, 0, i_hv],
                        r_exp_A,
                        r_dtb,
                        use_gate_in_kernel,
                        has_dt_bias,
                        use_lower_bound,
                        lower_bound,
                        softplus_beta,
                        softplus_threshold,
                        apply_beta_sigmoid,
                        allow_neg_eigval,
                        fast_math,
                    )
                    sAlpha[0] = a_val
                    sBeta[0] = b_val
                    if cutlass.const_expr(write_ubuf):
                        if i_v == 0:
                            g_buf[i_n, 0, i_hv] = a_val
            elif warp == 1:
                for c in cutlass.range_constexpr(vec_size):
                    kc = vec_size * lane + c
                    kch = k_base + kc
                    cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (kch, 0))), r_w4)
                    h0 = cutlass.Float32(conv_state_in[cs_idx, kch, 0])
                    h1 = cutlass.Float32(conv_state_in[cs_idx, kch, 1])
                    h2 = cutlass.Float32(conv_state_in[cs_idx, kch, 2])
                    xk = cutlass.Float32(mixed_qkv[bos, kch])
                    acc_k = cutlass.Float32(conv_bias[kch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                    acc_k = acc_k + h0 * r_w4[0] + h1 * r_w4[1] + h2 * r_w4[2] + xk * r_w4[3]
                    sk = acc_k * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc_k, fastmath=fast_math)))
                    r_pk[c] = cutlass.Float32(cutlass.BFloat16(sk))
                    if cutlass.const_expr(write_conv_state):
                        sRollK[kc, 0] = h1
                        sRollK[kc, 1] = h2
                        sRollK[kc, 2] = xk
                    if cutlass.const_expr(save_conv_window):
                        if is_qk_owner and iw_idx >= 0:
                            inter_conv_window[iw_idx, 0, kch, 0] = h1
                            inter_conv_window[iw_idx, 0, kch, 1] = h2
                            inter_conv_window[iw_idx, 0, kch, 2] = xk
                if cutlass.const_expr(use_qk_l2norm):
                    sum_k = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        sum_k += r_pk[c] * r_pk[c]
                    for off in [16, 8, 4, 2, 1]:
                        sum_k += cute.arch.shuffle_sync_bfly(sum_k, offset=off, mask=-1, mask_and_clamp=31)
                    inv_k = cute.rsqrt(sum_k + 1e-6, fastmath=fast_math)
                    for c in cutlass.range_constexpr(vec_size):
                        r_pk[c] = r_pk[c] * inv_k
                cute.autovec_copy(r_pk, cute.coalesce(cute.local_tile(sK, (1, vec_size), (0, lane))))
                if cutlass.const_expr(write_ubuf):
                    if i_v == 0:
                        cute.autovec_copy(
                            r_pk, cute.coalesce(cute.local_tile(k_buf, (1, 1, 1, vec_size), (i_n, 0, i_hv, lane)))
                        )
            else:
                v_tid = tidx - 64
                for vp in cutlass.range_constexpr((tile_v + 63) // 64):
                    v_local = vp * 64 + v_tid
                    if v_local < tile_v:
                        vch = 2 * H * K + i_hv * V + v_tile_base + v_local
                        cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (vch, 0))), r_w4)
                        vh0 = cutlass.Float32(conv_state_in[cs_idx, vch, 0])
                        vh1 = cutlass.Float32(conv_state_in[cs_idx, vch, 1])
                        vh2 = cutlass.Float32(conv_state_in[cs_idx, vch, 2])
                        xv = cutlass.Float32(mixed_qkv[bos, vch])
                        vb = cutlass.Float32(conv_bias[vch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                        acc = vb + vh0 * r_w4[0] + vh1 * r_w4[1] + vh2 * r_w4[2] + xv * r_w4[3]
                        silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                        sV[0, v_local] = cutlass.Float32(cutlass.BFloat16(silu))
                        if cutlass.const_expr(save_conv_window):
                            if iw_idx >= 0:
                                inter_conv_window[iw_idx, 0, vch, 0] = vh1
                                inter_conv_window[iw_idx, 0, vch, 1] = vh2
                                inter_conv_window[iw_idx, 0, vch, 2] = xv
                        if cutlass.const_expr(write_conv_state):
                            conv_state_out[cs_idx, vch, 0] = vh1
                            conv_state_out[cs_idx, vch, 1] = vh2
                            conv_state_out[cs_idx, vch, 2] = xv
        else:
            if cutlass.const_expr(write_conv_state):
                if warp == 0:
                    for c in cutlass.range_constexpr(vec_size):
                        kc = vec_size * lane + c
                        qch = q_base + kc
                        kch = k_base + kc
                        for w in cutlass.range_constexpr(W - 1):
                            p = T - (W - 1) + w
                            if cutlass.const_expr(p >= 0):
                                sRollQ[kc, w] = cutlass.Float32(mixed_qkv[bos + p, qch])
                                sRollK[kc, w] = cutlass.Float32(mixed_qkv[bos + p, kch])
                            else:
                                sRollQ[kc, w] = cutlass.Float32(conv_state_in[cs_idx, qch, p + (W - 1)])
                                sRollK[kc, w] = cutlass.Float32(conv_state_in[cs_idx, kch, p + (W - 1)])

            for i_t in cutlass.range_constexpr(T):
                if i_t % num_warps == warp:
                    for c in cutlass.range_constexpr(vec_size):
                        qch = q_base + vec_size * lane + c
                        kch = k_base + vec_size * lane + c
                        cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (qch, 0))), r_w4)
                        acc_q = cutlass.Float32(conv_bias[qch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                        for m in cutlass.range_constexpr(W):
                            p = i_t - (W - 1) + m
                            if cutlass.const_expr(p >= 0):
                                xq = cutlass.Float32(mixed_qkv[bos + p, qch])
                            else:
                                xq = cutlass.Float32(conv_state_in[cs_idx, qch, p + (W - 1)])
                            acc_q = acc_q + xq * r_w4[m]
                        cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (kch, 0))), r_w4)
                        acc_k = cutlass.Float32(conv_bias[kch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                        for m in cutlass.range_constexpr(W):
                            p = i_t - (W - 1) + m
                            if cutlass.const_expr(p >= 0):
                                xk = cutlass.Float32(mixed_qkv[bos + p, kch])
                            else:
                                xk = cutlass.Float32(conv_state_in[cs_idx, kch, p + (W - 1)])
                            acc_k = acc_k + xk * r_w4[m]
                        sq = acc_q * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc_q, fastmath=fast_math)))
                        sk = acc_k * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc_k, fastmath=fast_math)))
                        r_pq[c] = cutlass.Float32(cutlass.BFloat16(sq))
                        r_pk[c] = cutlass.Float32(cutlass.BFloat16(sk))

                        if cutlass.const_expr(save_conv_window):
                            if is_qk_owner and iw_idx >= 0:
                                for wv in cutlass.range_constexpr(W - 1):
                                    pw = i_t - (W - 2) + wv
                                    if cutlass.const_expr(pw >= 0):
                                        inter_conv_window[iw_idx, i_t, qch, wv] = cutlass.Float32(mixed_qkv[bos + pw, qch])
                                        inter_conv_window[iw_idx, i_t, kch, wv] = cutlass.Float32(mixed_qkv[bos + pw, kch])
                                    else:
                                        inter_conv_window[iw_idx, i_t, qch, wv] = cutlass.Float32(
                                            conv_state_in[cs_idx, qch, pw + (W - 1)]
                                        )
                                        inter_conv_window[iw_idx, i_t, kch, wv] = cutlass.Float32(
                                            conv_state_in[cs_idx, kch, pw + (W - 1)]
                                        )

                    if cutlass.const_expr(use_qk_l2norm):
                        sum_q = cutlass.Float32(0.0)
                        sum_k = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(vec_size):
                            sum_q += r_pq[c] * r_pq[c]
                            sum_k += r_pk[c] * r_pk[c]
                        for off in [16, 8, 4, 2, 1]:
                            sum_q += cute.arch.shuffle_sync_bfly(sum_q, offset=off, mask=-1, mask_and_clamp=31)
                            sum_k += cute.arch.shuffle_sync_bfly(sum_k, offset=off, mask=-1, mask_and_clamp=31)
                        inv_q = cute.rsqrt(sum_q + 1e-6, fastmath=fast_math) * scale
                        inv_k = cute.rsqrt(sum_k + 1e-6, fastmath=fast_math)
                        for c in cutlass.range_constexpr(vec_size):
                            r_pq[c] = r_pq[c] * inv_q
                            r_pk[c] = r_pk[c] * inv_k
                    else:
                        for c in cutlass.range_constexpr(vec_size):
                            r_pq[c] = r_pq[c] * scale

                    cute.autovec_copy(r_pq, cute.coalesce(cute.local_tile(sQ, (1, vec_size), (i_t, lane))))
                    cute.autovec_copy(r_pk, cute.coalesce(cute.local_tile(sK, (1, vec_size), (i_t, lane))))
                    if cutlass.const_expr(write_ubuf):
                        if i_v == 0:
                            cute.autovec_copy(
                                r_pk, cute.coalesce(cute.local_tile(k_buf, (1, 1, 1, vec_size), (i_n, i_t, i_hv, lane)))
                            )

                    if lane == 0:
                        a_val, b_val = _compute_scalar_alpha_beta(
                            g_in[i_n, i_t, i_hv],
                            b_in[i_n, i_t, i_hv],
                            r_exp_A,
                            r_dtb,
                            use_gate_in_kernel,
                            has_dt_bias,
                            use_lower_bound,
                            lower_bound,
                            softplus_beta,
                            softplus_threshold,
                            apply_beta_sigmoid,
                            allow_neg_eigval,
                            fast_math,
                        )
                        sAlpha[i_t] = a_val
                        sBeta[i_t] = b_val
                        if cutlass.const_expr(write_ubuf):
                            if i_v == 0:
                                g_buf[i_n, i_t, i_hv] = a_val

            # Cooperative V-Conv1d -> sV[T, tile_v] + V conv_state roll.
            if tidx < tile_v:
                vch = 2 * H * K + i_hv * V + v_tile_base + tidx
                cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (vch, 0))), r_w4)
                vh0 = cutlass.Float32(conv_state_in[cs_idx, vch, 0])
                vh1 = cutlass.Float32(conv_state_in[cs_idx, vch, 1])
                vh2 = cutlass.Float32(conv_state_in[cs_idx, vch, 2])
                vb = cutlass.Float32(conv_bias[vch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                for i_t in cutlass.range_constexpr(T):
                    xv = cutlass.Float32(mixed_qkv[bos + i_t, vch])
                    acc = vb + vh0 * r_w4[0] + vh1 * r_w4[1] + vh2 * r_w4[2] + xv * r_w4[3]
                    vh0 = vh1
                    vh1 = vh2
                    vh2 = xv
                    if cutlass.const_expr(save_conv_window):
                        if iw_idx >= 0:
                            inter_conv_window[iw_idx, i_t, vch, 0] = vh0
                            inter_conv_window[iw_idx, i_t, vch, 1] = vh1
                            inter_conv_window[iw_idx, i_t, vch, 2] = vh2
                    silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                    sV[i_t, tidx] = cutlass.Float32(cutlass.BFloat16(silu))
                if cutlass.const_expr(write_conv_state):
                    conv_state_out[cs_idx, vch, 0] = vh0
                    conv_state_out[cs_idx, vch, 1] = vh1
                    conv_state_out[cs_idx, vch, 2] = vh2

        cute.arch.barrier()

        # Stage 2: prefix/suffix scalar decays, Q/K conv_state commit, and causal Gram L/P.
        if tidx == 0:
            bcum = cutlass.Float32(1.0)
            for i_t in cutlass.range_constexpr(T):
                bcum = bcum * sAlpha[i_t]
                sBcum[i_t] = bcum
            suf = cutlass.Float32(1.0)
            for tt in cutlass.range_constexpr(T):
                i_t = T - 1 - tt
                sSuf[i_t] = suf
                suf = suf * sAlpha[i_t]

        if cutlass.const_expr(write_conv_state):
            if warp == 0:
                if cutlass.const_expr(conv_state_inplace):
                    counter_idx = i_n * H + i_h
                    expected_arrivals = num_v_tiles * (HV // H)
                    if _announce_qk_read_complete(qk_arrival_counters, counter_idx, expected_arrivals, lane):
                        for c in cutlass.range_constexpr(vec_size):
                            kc = vec_size * lane + c
                            qch = q_base + kc
                            kch = k_base + kc
                            for w in cutlass.range_constexpr(W - 1):
                                conv_state_out[cs_idx, qch, w] = sRollQ[kc, w]
                                conv_state_out[cs_idx, kch, w] = sRollK[kc, w]
                        if lane == 0:
                            qk_arrival_counters[counter_idx] = Int32(0)
                else:
                    if is_qk_owner:
                        for c in cutlass.range_constexpr(vec_size):
                            kc = vec_size * lane + c
                            qch = q_base + kc
                            kch = k_base + kc
                            for w in cutlass.range_constexpr(W - 1):
                                conv_state_out[cs_idx, qch, w] = sRollQ[kc, w]
                                conv_state_out[cs_idx, kch, w] = sRollK[kc, w]

        # Batched Gram L/P across 4 warps: each warp computes all its (i_t, i_i) partial dots
        # first, then performs ONE single batched 5-stage butterfly reduction!
        total_pairs: cutlass.Constexpr[int] = (T * (T - 1)) // 2 + (T * (T + 1)) // 2
        max_slots: cutlass.Constexpr[int] = (total_pairs + num_warps - 1) // num_warps
        r_gdot = cute.make_rmem_tensor(cute.make_layout((max_slots,), stride=(1,)), cutlass.Float32)
        for s in cutlass.range_constexpr(max_slots):
            r_gdot[s] = cutlass.Float32(0.0)

        pair_idx = 0
        for i_t in cutlass.range_constexpr(T):
            for i_i in cutlass.range_constexpr(i_t):
                if warp == pair_idx % num_warps:
                    slot = pair_idx // num_warps
                    dot_kk = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        dot_kk += sK[i_t, vec_size * lane + c] * sK[i_i, vec_size * lane + c]
                    r_gdot[slot] = dot_kk
                pair_idx += 1
        for i_t in cutlass.range_constexpr(T):
            for i_i in cutlass.range_constexpr(i_t + 1):
                if warp == pair_idx % num_warps:
                    slot = pair_idx // num_warps
                    dot_qk = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        dot_qk += sQ[i_t, vec_size * lane + c] * sK[i_i, vec_size * lane + c]
                    r_gdot[slot] = dot_qk
                pair_idx += 1

        for off in [16, 8, 4, 2, 1]:
            for s in cutlass.range_constexpr(max_slots):
                r_gdot[s] = r_gdot[s] + cute.arch.shuffle_sync_bfly(r_gdot[s], offset=off, mask=-1, mask_and_clamp=31)

        if lane == 0:
            pair_idx = 0
            for i_t in cutlass.range_constexpr(T):
                for i_i in cutlass.range_constexpr(i_t):
                    if warp == pair_idx % num_warps:
                        ratio = cutlass.Float32(1.0)
                        for j in cutlass.range_constexpr(i_t - i_i):
                            ratio = ratio * sAlpha[i_i + 1 + j]
                        sL[i_t, i_i] = sBeta[i_t] * ratio * r_gdot[pair_idx // num_warps]
                    pair_idx += 1
            for i_t in cutlass.range_constexpr(T):
                for i_i in cutlass.range_constexpr(i_t + 1):
                    if warp == pair_idx % num_warps:
                        ratio = cutlass.Float32(1.0)
                        for j in cutlass.range_constexpr(i_t - i_i):
                            ratio = ratio * sAlpha[i_i + 1 + j]
                        sP[i_t, i_i] = ratio * r_gdot[pair_idx // num_warps]
                    pair_idx += 1

        cute.arch.barrier()

        # Stage 3: Stream ilp_rows V-rows at a time, overwriting sV in-place with u_t
        # (eliminates the 16-reg r_u[T, ilp_rows] array -> drops registers from 80 to <=64!).
        num_chunks: cutlass.Constexpr[int] = rows_per_warp // ilp_rows
        r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_sk = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)
        r_sq = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)

        for chunk in cutlass.range_constexpr(num_chunks):
            v_local_base = warp * rows_per_warp + chunk * ilp_rows
            v_base = v_tile_base + v_local_base

            for r in cutlass.range_constexpr(ilp_rows):
                h_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                if cutlass.const_expr(state_is_fp32):
                    cute.autovec_copy(h_tile, cute.slice_(r_h, (r, None)))
                else:
                    cute.autovec_copy(h_tile, r_h_io)
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[r, c] = cutlass.Float32(r_h_io[c])

            for i_t in cutlass.range_constexpr(T):
                cute.autovec_copy(cute.local_tile(sK, (1, vec_size), (i_t, lane)), r_k)
                cute.autovec_copy(cute.local_tile(sQ, (1, vec_size), (i_t, lane)), r_q)
                for r in cutlass.range_constexpr(ilp_rows):
                    dk0 = cutlass.Float32(0.0)
                    dk1 = cutlass.Float32(0.0)
                    dq0 = cutlass.Float32(0.0)
                    dq1 = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(0, vec_size, 2):
                        h0 = r_h[r, c]
                        h1 = r_h[r, c + 1]
                        dk0 += h0 * r_k[c]
                        dk1 += h1 * r_k[c + 1]
                        dq0 += h0 * r_q[c]
                        dq1 += h1 * r_q[c + 1]
                    r_sk[r] = dk0 + dk1
                    r_sq[r] = dq0 + dq1

                for off in [16, 8, 4, 2, 1]:
                    for r in cutlass.range_constexpr(ilp_rows):
                        r_sk[r] += cute.arch.shuffle_sync_bfly(r_sk[r], offset=off, mask=-1, mask_and_clamp=31)
                        r_sq[r] += cute.arch.shuffle_sync_bfly(r_sq[r], offset=off, mask=-1, mask_and_clamp=31)

                bt = sBeta[i_t]
                bc = sBcum[i_t]
                ov_lane = cutlass.Float32(0.0)
                u_lane = cutlass.Float32(0.0)
                if lane < ilp_rows:
                    r_idx = lane
                    v_col_local = v_local_base + r_idx
                    sk_val = cutlass.Float32(0.0)
                    sq_val = cutlass.Float32(0.0)
                    for r in cutlass.range_constexpr(ilp_rows):
                        if r_idx == r:
                            sk_val = r_sk[r]
                            sq_val = r_sq[r]
                    u_lane = bt * (sV[i_t, v_col_local] - bc * sk_val)
                    for i_i in cutlass.range_constexpr(i_t):
                        u_lane = u_lane - sL[i_t, i_i] * sV[i_i, v_col_local]
                    sV[i_t, v_col_local] = u_lane

                    ov_lane = bc * sq_val
                    for i_i in cutlass.range_constexpr(i_t):
                        ov_lane = ov_lane + sP[i_t, i_i] * sV[i_i, v_col_local]
                    ov_lane = ov_lane + sP[i_t, i_t] * u_lane

                    o[(i_n, i_t, i_hv, v_base + r_idx)] = cutlass.BFloat16(ov_lane)
                    if cutlass.const_expr(write_ubuf):
                        d_buf[(i_n, i_t, i_hv, v_base + r_idx)] = u_lane

            if cutlass.const_expr(not disable_state_update):
                cute.arch.sync_warp()
                b_last = sBcum[T - 1]
                for r in cutlass.range_constexpr(ilp_rows):
                    for c in cutlass.range_constexpr(vec_size):
                        acc_s = b_last * r_h[r, c]
                        for i_t in cutlass.range_constexpr(T):
                            acc_s = acc_s + sV[i_t, v_local_base + r] * sK[i_t, vec_size * lane + c] * sSuf[i_t]
                        r_h[r, c] = acc_s
                    h_out = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                    if cutlass.const_expr(state_is_fp32):
                        cute.autovec_copy(cute.slice_(r_h, (r, None)), h_out)
                    else:
                        for c in cutlass.range_constexpr(vec_size):
                            r_h_io[c] = h0_source.element_type(r_h[r, c])
                        cute.autovec_copy(r_h_io, h_out)
    else:
        if tidx < tile_v:
            for i_t in cutlass.range_constexpr(T):
                o[(i_n, i_t, i_hv, v_tile_base + tidx)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_conv_mtp_kvbuffer(
    mixed_qkv: cute.Tensor,
    conv_weight: cute.Tensor,
    conv_bias: cute.Tensor,
    conv_state_in: cute.Tensor,
    conv_state_out: cute.Tensor,
    conv_state_indices: cute.Tensor,
    qk_arrival_counters: cute.Tensor,
    inter_conv_window: cute.Tensor,
    inter_state_indices: cute.Tensor,
    h0_source: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    d_buf: cute.Tensor,
    k_buf: cute.Tensor,
    g_buf: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    write_conv_state: cutlass.Constexpr[bool],
    conv_state_inplace: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
    write_ubuf: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_size = n_indices * HV * num_v_tiles
    smem_bytes = 2 * 4 * T * (K + 8) + 4 * T * (tile_v + 4) + 4 * 4 * T + 2 * 4 * T * (T + 1) + 2 * 4 * K * (W - 1) + 256
    gdn_conv_mtp_kvbuffer_kernel(
        mixed_qkv,
        conv_weight,
        conv_bias,
        conv_state_in,
        conv_state_out,
        conv_state_indices,
        qk_arrival_counters,
        inter_conv_window,
        inter_state_indices,
        h0_source,
        A_log,
        g_in,
        dt_bias,
        b_in,
        o,
        h0_indices,
        d_buf,
        k_buf,
        g_buf,
        vec_size,
        num_v_tiles,
        ilp_rows,
        tile_v,
        softplus_beta,
        softplus_threshold,
        scale,
        HV,
        T,
        H,
        K,
        V,
        W,
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        write_conv_state,
        conv_state_inplace,
        save_conv_window,
        write_ubuf,
        has_bias,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


@cute.kernel
def gdn_conv_mtp_kvbuffer_tc_kernel(
    mixed_qkv: cute.Tensor,  # [N*T, D] bf16
    conv_weight: cute.Tensor,  # [D, 4] fp32
    conv_bias: cute.Tensor,  # [D] fp32
    conv_state_in: cute.Tensor,  # [lines, D, 3] fp32
    conv_state_out: cute.Tensor,  # [lines, D, 3] fp32
    conv_state_indices: cute.Tensor,  # [N] int32
    qk_arrival_counters: cute.Tensor,  # [N*H] int32
    inter_conv_window: cute.Tensor,  # [inter_lines, T, D, 3] fp32
    inter_state_indices: cute.Tensor,  # [N] int32
    h0_source: cute.Tensor,  # [slots, HV, V, K] fp32/bf16/fp16
    A_log: cute.Tensor,  # [HV] fp32
    g_in: cute.Tensor,  # [N, T, HV] fp32/bf16
    dt_bias: cute.Tensor,  # [HV] fp32
    b_in: cute.Tensor,  # [N, T, HV] fp32/bf16
    o: cute.Tensor,  # [N, T, HV, V] bf16
    h0_indices: cute.Tensor,  # [N] int32
    d_buf: cute.Tensor,  # [N, T, HV, V] fp32
    k_buf: cute.Tensor,  # [N, T, HV, K] fp32
    g_buf: cute.Tensor,  # [N, T, HV] fp32
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    write_conv_state: cutlass.Constexpr[bool],
    conv_state_inplace: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
    write_ubuf: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """Hopper SM90 TF32 Tensor Core Fused Conv1d + GDN MTP KVBuffer Verify (tile_v=64).

    Exploits constant initial state ``S0`` across all ``T`` candidate tokens to compute
    ``S0 @ [k_0..k_{T-1}, q_0..q_{T-1}]`` in a single pass via ``mma.sync.m16n8k8`` (TF32):
      - 4 warps × 16 V-rows/warp = 64 V-rows/CTA (each warp owns 1 M=16 MMA tile);
      - T <= 4: 1 single N=8 MMA tile computes ALL keys & queries with ZERO warp shuffles;
      - T = 5..8: 2 N=8 MMA tiles share the exact same S0 DRAM load;
      - Stage 3 uses ZERO CTA barriers and <= 56 regs/thread -> pushes FusedKVB toward
        the read-only HBM3 roofline!
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    num_m_tiles: cutlass.Constexpr[int] = tile_v // 64
    two_tiles: cutlass.Constexpr[bool] = T > 4

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    conv_lines = conv_state_in.layout.shape[0]
    cs_idx = conv_state_indices[i_n]
    cache_idx = h0_indices[i_n]
    iw_idx = inter_state_indices[i_n]
    is_qk_owner = (i_v == num_v_tiles - 1) and (i_hv % (HV // H) == (HV // H) - 1)

    q_base = i_h * K
    k_base = H * K + i_h * K
    v_tile_base = i_v * tile_v
    bos = i_n * T

    smem = smem_allocator()
    # sXK / sXQ: stride K+4 guarantees 0 bank conflicts for mma.sync B-operand loads (gid=0..7, tid=0..3).
    sXK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8, K), stride=(K + 4, 1)), 16)
    if cutlass.const_expr(two_tiles):
        sXQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8, K), stride=(K + 4, 1)), 16)
    sV = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, tile_v), stride=(tile_v + 4, 1)), 16)
    sAlpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBcum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sSuf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sL = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, T), stride=(T + 1, 1)), 16)
    sP = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, T), stride=(T + 1, 1)), 16)
    sRollQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)
    sRollK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)
    # Per-warp [16, 32] XOR-swizzled S0 staging tile (stride=32, 0 STS.128 & 0 LDS bank conflicts!).
    sA = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 32), stride=(16 * 32, 32, 1)), 16)
    # Per-warp [16, 8] MMA output tile (2 tiles if T > 4).
    sDK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 8), stride=(16 * 9, 9, 1)), 16)
    if cutlass.const_expr(two_tiles):
        sDQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 8), stride=(16 * 9, 9, 1)), 16)

    valid = (cache_idx >= 0) and (cache_idx < pool_size) and (cs_idx >= 0) and (cs_idx < conv_lines)
    if valid:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        # Zero-init padded rows of sXK/sXQ when needed (clean under initcheck).
        if cutlass.const_expr(not two_tiles and 2 * T < 8):
            for row in cutlass.range_constexpr(2 * T, 8):
                if row % num_warps == warp:
                    for c in cutlass.range_constexpr(vec_size):
                        sXK[row, vec_size * lane + c] = cutlass.Float32(0.0)
        if cutlass.const_expr(two_tiles and T < 8):
            for row in cutlass.range_constexpr(T, 8):
                if row % num_warps == warp:
                    for c in cutlass.range_constexpr(vec_size):
                        sXK[row, vec_size * lane + c] = cutlass.Float32(0.0)
                        sXQ[row, vec_size * lane + c] = cutlass.Float32(0.0)

        # ---- Stage 1: Parallel Q/K/V Conv1d + SiLU + L2Norm + scalar alpha/beta ----
        r_pq = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_pk = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_w4 = cute.make_rmem_tensor(cute.make_layout((W,), stride=(1,)), cutlass.Float32)

        if cutlass.const_expr(write_conv_state):
            if warp == 0:
                for c in cutlass.range_constexpr(vec_size):
                    kc = vec_size * lane + c
                    qch = q_base + kc
                    kch = k_base + kc
                    for w in cutlass.range_constexpr(W - 1):
                        p = T - (W - 1) + w
                        if cutlass.const_expr(p >= 0):
                            sRollQ[kc, w] = cutlass.Float32(mixed_qkv[bos + p, qch])
                            sRollK[kc, w] = cutlass.Float32(mixed_qkv[bos + p, kch])
                        else:
                            sRollQ[kc, w] = cutlass.Float32(conv_state_in[cs_idx, qch, p + (W - 1)])
                            sRollK[kc, w] = cutlass.Float32(conv_state_in[cs_idx, kch, p + (W - 1)])

        for i_t in cutlass.range_constexpr(T):
            if i_t % num_warps == warp:
                for c in cutlass.range_constexpr(vec_size):
                    qch = q_base + vec_size * lane + c
                    kch = k_base + vec_size * lane + c
                    cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (qch, 0))), r_w4)
                    acc_q = cutlass.Float32(conv_bias[qch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                    for m in cutlass.range_constexpr(W):
                        p = i_t - (W - 1) + m
                        xq = (
                            cutlass.Float32(mixed_qkv[bos + p, qch])
                            if cutlass.const_expr(p >= 0)
                            else cutlass.Float32(conv_state_in[cs_idx, qch, p + (W - 1)])
                        )
                        acc_q = acc_q + xq * r_w4[m]
                    cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (kch, 0))), r_w4)
                    acc_k = cutlass.Float32(conv_bias[kch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                    for m in cutlass.range_constexpr(W):
                        p = i_t - (W - 1) + m
                        xk = (
                            cutlass.Float32(mixed_qkv[bos + p, kch])
                            if cutlass.const_expr(p >= 0)
                            else cutlass.Float32(conv_state_in[cs_idx, kch, p + (W - 1)])
                        )
                        acc_k = acc_k + xk * r_w4[m]
                    sq = acc_q * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc_q, fastmath=fast_math)))
                    sk = acc_k * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc_k, fastmath=fast_math)))
                    r_pq[c] = cutlass.Float32(cutlass.BFloat16(sq))
                    r_pk[c] = cutlass.Float32(cutlass.BFloat16(sk))

                    if cutlass.const_expr(save_conv_window):
                        if is_qk_owner and iw_idx >= 0:
                            for wv in cutlass.range_constexpr(W - 1):
                                pw = i_t - (W - 2) + wv
                                if cutlass.const_expr(pw >= 0):
                                    inter_conv_window[iw_idx, i_t, qch, wv] = cutlass.Float32(mixed_qkv[bos + pw, qch])
                                    inter_conv_window[iw_idx, i_t, kch, wv] = cutlass.Float32(mixed_qkv[bos + pw, kch])
                                else:
                                    inter_conv_window[iw_idx, i_t, qch, wv] = cutlass.Float32(
                                        conv_state_in[cs_idx, qch, pw + (W - 1)]
                                    )
                                    inter_conv_window[iw_idx, i_t, kch, wv] = cutlass.Float32(
                                        conv_state_in[cs_idx, kch, pw + (W - 1)]
                                    )

                if cutlass.const_expr(use_qk_l2norm):
                    sum_q = cutlass.Float32(0.0)
                    sum_k = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        sum_q += r_pq[c] * r_pq[c]
                        sum_k += r_pk[c] * r_pk[c]
                    for off in [16, 8, 4, 2, 1]:
                        sum_q += cute.arch.shuffle_sync_bfly(sum_q, offset=off, mask=-1, mask_and_clamp=31)
                        sum_k += cute.arch.shuffle_sync_bfly(sum_k, offset=off, mask=-1, mask_and_clamp=31)
                    inv_q = cute.rsqrt(sum_q + 1e-6, fastmath=fast_math) * scale
                    inv_k = cute.rsqrt(sum_k + 1e-6, fastmath=fast_math)
                    for c in cutlass.range_constexpr(vec_size):
                        r_pq[c] = r_pq[c] * inv_q
                        r_pk[c] = r_pk[c] * inv_k
                else:
                    for c in cutlass.range_constexpr(vec_size):
                        r_pq[c] = r_pq[c] * scale

                cute.autovec_copy(r_pk, cute.coalesce(cute.local_tile(sXK, (1, vec_size), (i_t, lane))))
                if cutlass.const_expr(two_tiles):
                    cute.autovec_copy(r_pq, cute.coalesce(cute.local_tile(sXQ, (1, vec_size), (i_t, lane))))
                else:
                    cute.autovec_copy(r_pq, cute.coalesce(cute.local_tile(sXK, (1, vec_size), (T + i_t, lane))))

                if cutlass.const_expr(write_ubuf):
                    if i_v == 0:
                        cute.autovec_copy(
                            r_pk, cute.coalesce(cute.local_tile(k_buf, (1, 1, 1, vec_size), (i_n, i_t, i_hv, lane)))
                        )

                if lane == 0:
                    a_val, b_val = _compute_scalar_alpha_beta(
                        g_in[i_n, i_t, i_hv],
                        b_in[i_n, i_t, i_hv],
                        r_exp_A,
                        r_dtb,
                        use_gate_in_kernel,
                        has_dt_bias,
                        use_lower_bound,
                        lower_bound,
                        softplus_beta,
                        softplus_threshold,
                        apply_beta_sigmoid,
                        allow_neg_eigval,
                        fast_math,
                    )
                    sAlpha[i_t] = a_val
                    sBeta[i_t] = b_val
                    if cutlass.const_expr(write_ubuf):
                        if i_v == 0:
                            g_buf[i_n, i_t, i_hv] = a_val

        # All-128-thread parallel V-Conv1d -> sV[T, tile_v] + V conv_state roll.
        rv0 = cutlass.Float32(0.0)
        rv1 = cutlass.Float32(0.0)
        rv2 = cutlass.Float32(0.0)
        if cutlass.const_expr(tile_v <= 64):
            v_local = tidx % tile_v
            v_half = tidx // tile_v
            vch = 2 * H * K + i_hv * V + v_tile_base + v_local
            cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (vch, 0))), r_w4)
            vb = cutlass.Float32(conv_bias[vch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
            for i_t in cutlass.range_constexpr(T):
                if i_t % 2 == v_half:
                    acc = vb
                    for m in cutlass.range_constexpr(W):
                        p = i_t - (W - 1) + m
                        xv = (
                            cutlass.Float32(mixed_qkv[bos + p, vch])
                            if cutlass.const_expr(p >= 0)
                            else cutlass.Float32(conv_state_in[cs_idx, vch, p + (W - 1)])
                        )
                        acc = acc + xv * r_w4[m]
                    silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                    sV[i_t, v_local] = cutlass.Float32(cutlass.BFloat16(silu))
                    if cutlass.const_expr(save_conv_window):
                        if iw_idx >= 0:
                            for wv in cutlass.range_constexpr(W - 1):
                                pw = i_t - (W - 2) + wv
                                inter_conv_window[iw_idx, i_t, vch, wv] = (
                                    cutlass.Float32(mixed_qkv[bos + pw, vch])
                                    if cutlass.const_expr(pw >= 0)
                                    else cutlass.Float32(conv_state_in[cs_idx, vch, pw + (W - 1)])
                                )
            if cutlass.const_expr(write_conv_state):
                if v_half == 0:
                    p0 = T - 3
                    p1 = T - 2
                    p2 = T - 1
                    rv0 = (
                        cutlass.Float32(mixed_qkv[bos + p0, vch])
                        if cutlass.const_expr(p0 >= 0)
                        else cutlass.Float32(conv_state_in[cs_idx, vch, p0 + 3])
                    )
                    rv1 = (
                        cutlass.Float32(mixed_qkv[bos + p1, vch])
                        if cutlass.const_expr(p1 >= 0)
                        else cutlass.Float32(conv_state_in[cs_idx, vch, p1 + 3])
                    )
                    rv2 = (
                        cutlass.Float32(mixed_qkv[bos + p2, vch])
                        if cutlass.const_expr(p2 >= 0)
                        else cutlass.Float32(conv_state_in[cs_idx, vch, p2 + 3])
                    )
        else:
            vch = 2 * H * K + i_hv * V + v_tile_base + tidx
            cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (vch, 0))), r_w4)
            vh0 = cutlass.Float32(conv_state_in[cs_idx, vch, 0])
            vh1 = cutlass.Float32(conv_state_in[cs_idx, vch, 1])
            vh2 = cutlass.Float32(conv_state_in[cs_idx, vch, 2])
            vb = cutlass.Float32(conv_bias[vch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
            for i_t in cutlass.range_constexpr(T):
                xv = cutlass.Float32(mixed_qkv[bos + i_t, vch])
                acc = vb + vh0 * r_w4[0] + vh1 * r_w4[1] + vh2 * r_w4[2] + xv * r_w4[3]
                vh0 = vh1
                vh1 = vh2
                vh2 = xv
                if cutlass.const_expr(save_conv_window):
                    if iw_idx >= 0:
                        inter_conv_window[iw_idx, i_t, vch, 0] = vh0
                        inter_conv_window[iw_idx, i_t, vch, 1] = vh1
                        inter_conv_window[iw_idx, i_t, vch, 2] = vh2
                silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                sV[i_t, tidx] = cutlass.Float32(cutlass.BFloat16(silu))
            rv0 = vh0
            rv1 = vh1
            rv2 = vh2

        cute.arch.barrier()

        if cutlass.const_expr(write_conv_state):
            if tidx < tile_v:
                vch_w = 2 * H * K + i_hv * V + v_tile_base + tidx
                conv_state_out[cs_idx, vch_w, 0] = rv0
                conv_state_out[cs_idx, vch_w, 1] = rv1
                conv_state_out[cs_idx, vch_w, 2] = rv2

        # ---- Stage 2: prefix/suffix decays, Q/K conv_state commit, batched Gram L/P ----
        if tidx == 0:
            bcum = cutlass.Float32(1.0)
            for i_t in cutlass.range_constexpr(T):
                bcum = bcum * sAlpha[i_t]
                sBcum[i_t] = bcum
            suf = cutlass.Float32(1.0)
            for tt in cutlass.range_constexpr(T):
                i_t = T - 1 - tt
                sSuf[i_t] = suf
                suf = suf * sAlpha[i_t]

        if cutlass.const_expr(write_conv_state):
            if warp == 0:
                if cutlass.const_expr(conv_state_inplace):
                    counter_idx = i_n * H + i_h
                    expected_arrivals = num_v_tiles * (HV // H)
                    if _announce_qk_read_complete(qk_arrival_counters, counter_idx, expected_arrivals, lane):
                        for c in cutlass.range_constexpr(vec_size):
                            kc = vec_size * lane + c
                            qch = q_base + kc
                            kch = k_base + kc
                            for w in cutlass.range_constexpr(W - 1):
                                conv_state_out[cs_idx, qch, w] = sRollQ[kc, w]
                                conv_state_out[cs_idx, kch, w] = sRollK[kc, w]
                        if lane == 0:
                            qk_arrival_counters[counter_idx] = Int32(0)
                else:
                    if is_qk_owner:
                        for c in cutlass.range_constexpr(vec_size):
                            kc = vec_size * lane + c
                            qch = q_base + kc
                            kch = k_base + kc
                            for w in cutlass.range_constexpr(W - 1):
                                conv_state_out[cs_idx, qch, w] = sRollQ[kc, w]
                                conv_state_out[cs_idx, kch, w] = sRollK[kc, w]

        total_pairs: cutlass.Constexpr[int] = (T * (T - 1)) // 2 + (T * (T + 1)) // 2
        max_slots: cutlass.Constexpr[int] = (total_pairs + num_warps - 1) // num_warps
        r_gdot = cute.make_rmem_tensor(cute.make_layout((max_slots,), stride=(1,)), cutlass.Float32)
        for s in cutlass.range_constexpr(max_slots):
            r_gdot[s] = cutlass.Float32(0.0)

        pair_idx = 0
        for i_t in cutlass.range_constexpr(T):
            for i_i in cutlass.range_constexpr(i_t):
                if warp == pair_idx % num_warps:
                    slot = pair_idx // num_warps
                    dot_kk = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        dot_kk += sXK[i_t, vec_size * lane + c] * sXK[i_i, vec_size * lane + c]
                    r_gdot[slot] = dot_kk
                pair_idx += 1
        for i_t in cutlass.range_constexpr(T):
            for i_i in cutlass.range_constexpr(i_t + 1):
                if warp == pair_idx % num_warps:
                    slot = pair_idx // num_warps
                    dot_qk = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        qv = (
                            sXQ[i_t, vec_size * lane + c]
                            if cutlass.const_expr(two_tiles)
                            else sXK[T + i_t, vec_size * lane + c]
                        )
                        dot_qk += qv * sXK[i_i, vec_size * lane + c]
                    r_gdot[slot] = dot_qk
                pair_idx += 1

        for off in [16, 8, 4, 2, 1]:
            for s in cutlass.range_constexpr(max_slots):
                r_gdot[s] = r_gdot[s] + cute.arch.shuffle_sync_bfly(r_gdot[s], offset=off, mask=-1, mask_and_clamp=31)

        if lane == 0:
            pair_idx = 0
            for i_t in cutlass.range_constexpr(T):
                for i_i in cutlass.range_constexpr(i_t):
                    if warp == pair_idx % num_warps:
                        ratio = cutlass.Float32(1.0)
                        for j in cutlass.range_constexpr(i_t - i_i):
                            ratio = ratio * sAlpha[i_i + 1 + j]
                        sL[i_t, i_i] = sBeta[i_t] * ratio * r_gdot[pair_idx // num_warps]
                    pair_idx += 1
            for i_t in cutlass.range_constexpr(T):
                for i_i in cutlass.range_constexpr(i_t + 1):
                    if warp == pair_idx % num_warps:
                        ratio = cutlass.Float32(1.0)
                        for j in cutlass.range_constexpr(i_t - i_i):
                            ratio = ratio * sAlpha[i_i + 1 + j]
                        sP[i_t, i_i] = ratio * r_gdot[pair_idx // num_warps]
                    pair_idx += 1

        cute.arch.barrier()

        # ---- Stage 3: Zero-Bank-Conflict XOR-Swizzled LDG.128 + Hopper TF32 Tensor Core ----
        # 8 threads load 32 contiguous floats (128B full cacheline) per row × 4 rows = 512B/LDG.128!
        # XOR-swizzled sA[4, 16, 32] guarantees 0 STS.128 bank conflicts AND 0 LDS bank conflicts.
        row_sub = lane // 8
        chunk8 = lane % 8
        swz0 = chunk8 ^ row_sub
        swz1 = chunk8 ^ (row_sub + 4)
        gid = lane // 4
        tid = lane % 4
        k_slabs: cutlass.Constexpr[int] = K // 32

        r_p0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        r_p1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        r_p2 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        r_p3 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        r_io0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), h0_source.element_type)
        r_io1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), h0_source.element_type)
        r_io2 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), h0_source.element_type)
        r_io3 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), h0_source.element_type)

        for m_tile in cutlass.range_constexpr(num_m_tiles):
            v_local_base = m_tile * 64 + warp * 16
            v_warp_base = v_tile_base + v_local_base

            # Prolog: issue 4 full-cacheline LDG.128s for k_slab = 0.
            h0_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + row_sub, chunk8))
            h1_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + 4 + row_sub, chunk8))
            h2_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + 8 + row_sub, chunk8))
            h3_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + 12 + row_sub, chunk8))
            if cutlass.const_expr(state_is_fp32):
                cute.autovec_copy(h0_i, r_p0)
                cute.autovec_copy(h1_i, r_p1)
                cute.autovec_copy(h2_i, r_p2)
                cute.autovec_copy(h3_i, r_p3)
            else:
                cute.autovec_copy(h0_i, r_io0)
                cute.autovec_copy(h1_i, r_io1)
                cute.autovec_copy(h2_i, r_io2)
                cute.autovec_copy(h3_i, r_io3)

            ck0 = cutlass.Float32(0.0)
            ck1 = cutlass.Float32(0.0)
            ck2 = cutlass.Float32(0.0)
            ck3 = cutlass.Float32(0.0)
            cq0 = cutlass.Float32(0.0)
            cq1 = cutlass.Float32(0.0)
            cq2 = cutlass.Float32(0.0)
            cq3 = cutlass.Float32(0.0)

            for k_slab in cutlass.range(k_slabs, unroll=1):
                if cutlass.const_expr(not state_is_fp32):
                    for c in cutlass.range_constexpr(4):
                        r_p0[c] = cutlass.Float32(r_io0[c])
                        r_p1[c] = cutlass.Float32(r_io1[c])
                        r_p2[c] = cutlass.Float32(r_io2[c])
                        r_p3[c] = cutlass.Float32(r_io3[c])

                # 4 zero-bank-conflict STS.128 stores into XOR-swizzled sA[warp, 16, 32]!
                cute.autovec_copy(r_p0, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, row_sub, swz0))))
                cute.autovec_copy(r_p1, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, 4 + row_sub, swz1))))
                cute.autovec_copy(r_p2, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, 8 + row_sub, swz0))))
                cute.autovec_copy(r_p3, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, 12 + row_sub, swz1))))
                cute.arch.sync_warp()

                # Overlap k_slab + 1 DRAM prefetch with all 4 TF32 MMA steps below!
                if k_slab + 1 < k_slabs:
                    kc_nxt = (k_slab + 1) * 8 + chunk8
                    h0_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + row_sub, kc_nxt))
                    h1_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + 4 + row_sub, kc_nxt))
                    h2_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + 8 + row_sub, kc_nxt))
                    h3_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_warp_base + 12 + row_sub, kc_nxt))
                    if cutlass.const_expr(state_is_fp32):
                        cute.autovec_copy(h0_n, r_p0)
                        cute.autovec_copy(h1_n, r_p1)
                        cute.autovec_copy(h2_n, r_p2)
                        cute.autovec_copy(h3_n, r_p3)
                    else:
                        cute.autovec_copy(h0_n, r_io0)
                        cute.autovec_copy(h1_n, r_io1)
                        cute.autovec_copy(h2_n, r_io2)
                        cute.autovec_copy(h3_n, r_io3)

                k_base = k_slab * 32
                for k_sub in cutlass.range_constexpr(4):
                    c0 = (2 * k_sub) ^ gid
                    c1 = (2 * k_sub + 1) ^ gid
                    a0 = sA[warp, gid, c0 * 4 + tid]
                    a1 = sA[warp, gid + 8, c0 * 4 + tid]
                    a2 = sA[warp, gid, c1 * 4 + tid]
                    a3 = sA[warp, gid + 8, c1 * 4 + tid]
                    k_col = k_base + k_sub * 8
                    b0 = sXK[gid, k_col + tid]
                    b1 = sXK[gid, k_col + tid + 4]
                    ck0, ck1, ck2, ck3 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, ck0, ck1, ck2, ck3)
                    if cutlass.const_expr(two_tiles):
                        bq0 = sXQ[gid, k_col + tid]
                        bq1 = sXQ[gid, k_col + tid + 4]
                        cq0, cq1, cq2, cq3 = mma_m16n8k8_tf32(a0, a1, a2, a3, bq0, bq1, cq0, cq1, cq2, cq3)

                cute.arch.sync_warp()

            # Publish per-warp 16×8 MMA results to sDK (and sDQ for T > 4).
            sDK[warp, gid, 2 * tid] = ck0
            sDK[warp, gid, 2 * tid + 1] = ck1
            sDK[warp, gid + 8, 2 * tid] = ck2
            sDK[warp, gid + 8, 2 * tid + 1] = ck3
            if cutlass.const_expr(two_tiles):
                sDQ[warp, gid, 2 * tid] = cq0
                sDQ[warp, gid, 2 * tid + 1] = cq1
                sDQ[warp, gid + 8, 2 * tid] = cq2
                sDQ[warp, gid + 8, 2 * tid + 1] = cq3
            cute.arch.sync_warp()

            # Per-row forward-sub u_t & o_t: 16 threads/warp = 64 threads/CTA (100% coalesced writes!).
            if lane < 16:
                vl_out = v_local_base + lane
                vg_out = v_tile_base + vl_out
                for i_t in cutlass.range_constexpr(T):
                    sk_val = sDK[warp, lane, i_t]
                    sq_val = sDQ[warp, lane, i_t] if cutlass.const_expr(two_tiles) else sDK[warp, lane, T + i_t]
                    u_val = sBeta[i_t] * (sV[i_t, vl_out] - sBcum[i_t] * sk_val)
                    for i_i in cutlass.range_constexpr(i_t):
                        u_val = u_val - sL[i_t, i_i] * sV[i_i, vl_out]
                    sV[i_t, vl_out] = u_val

                    o_val = sBcum[i_t] * sq_val
                    for i_i in cutlass.range_constexpr(i_t):
                        o_val = o_val + sP[i_t, i_i] * sV[i_i, vl_out]
                    o_val = o_val + sP[i_t, i_t] * u_val

                    o[(i_n, i_t, i_hv, vg_out)] = cutlass.BFloat16(o_val)
                    if cutlass.const_expr(write_ubuf):
                        d_buf[(i_n, i_t, i_hv, vg_out)] = u_val
                if cutlass.const_expr(not disable_state_update):
                    for i_t in cutlass.range_constexpr(T):
                        sV[i_t, vl_out] = sV[i_t, vl_out] * sSuf[i_t]

            # Optional committed FP32 state writeback: 2-row ILP LDG.128 -> FMA -> STG.128 (0 warp shuffles!).
            if cutlass.const_expr(not disable_state_update):
                cute.arch.sync_warp()
                r_wb0 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
                r_wb1 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
                r_wio0 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
                r_wio1 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
                r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
                b_last = sBcum[T - 1]
                for r2 in cutlass.range(8, unroll=1):
                    vl0 = v_local_base + 2 * r2
                    vl1 = vl0 + 1
                    vg0 = v_tile_base + vl0
                    vg1 = vg0 + 1
                    ht0 = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, vg0, lane))
                    ht1 = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, vg1, lane))
                    if cutlass.const_expr(state_is_fp32):
                        cute.autovec_copy(ht0, r_wb0)
                        cute.autovec_copy(ht1, r_wb1)
                    else:
                        cute.autovec_copy(ht0, r_wio0)
                        cute.autovec_copy(ht1, r_wio1)
                        for c in cutlass.range_constexpr(vec_size):
                            r_wb0[c] = cutlass.Float32(r_wio0[c])
                            r_wb1[c] = cutlass.Float32(r_wio1[c])
                    for c in cutlass.range_constexpr(vec_size):
                        r_wb0[c] = r_wb0[c] * b_last
                        r_wb1[c] = r_wb1[c] * b_last
                    for i_t in cutlass.range_constexpr(T):
                        cute.autovec_copy(cute.coalesce(cute.local_tile(sXK, (1, vec_size), (i_t, lane))), r_k)
                        us0 = sV[i_t, vl0]
                        us1 = sV[i_t, vl1]
                        for c in cutlass.range_constexpr(vec_size):
                            r_wb0[c] = r_wb0[c] + us0 * r_k[c]
                            r_wb1[c] = r_wb1[c] + us1 * r_k[c]
                    if cutlass.const_expr(state_is_fp32):
                        cute.autovec_copy(r_wb0, ht0)
                        cute.autovec_copy(r_wb1, ht1)
                    else:
                        for c in cutlass.range_constexpr(vec_size):
                            r_wio0[c] = h0_source.element_type(r_wb0[c])
                            r_wio1[c] = h0_source.element_type(r_wb1[c])
                        cute.autovec_copy(r_wio0, ht0)
                        cute.autovec_copy(r_wio1, ht1)
                cute.arch.sync_warp()
            elif cutlass.const_expr(num_m_tiles > 1):
                cute.arch.sync_warp()
    else:
        if tidx < tile_v:
            for i_t in cutlass.range_constexpr(T):
                o[(i_n, i_t, i_hv, v_tile_base + tidx)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_conv_mtp_kvbuffer_tc(
    mixed_qkv: cute.Tensor,
    conv_weight: cute.Tensor,
    conv_bias: cute.Tensor,
    conv_state_in: cute.Tensor,
    conv_state_out: cute.Tensor,
    conv_state_indices: cute.Tensor,
    qk_arrival_counters: cute.Tensor,
    inter_conv_window: cute.Tensor,
    inter_state_indices: cute.Tensor,
    h0_source: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    d_buf: cute.Tensor,
    k_buf: cute.Tensor,
    g_buf: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    write_conv_state: cutlass.Constexpr[bool],
    conv_state_inplace: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
    write_ubuf: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_size = n_indices * HV * num_v_tiles
    smem_bytes = (
        (2 if T > 4 else 1) * 4 * 8 * (K + 4)
        + 4 * T * (tile_v + 4)
        + 4 * 4 * T
        + 2 * 4 * T * (T + 1)
        + 2 * 4 * K * (W - 1)
        + 4 * 4 * 16 * 32
        + (2 if T > 4 else 1) * 4 * 4 * 16 * 9
        + 512
    )
    gdn_conv_mtp_kvbuffer_tc_kernel(
        mixed_qkv,
        conv_weight,
        conv_bias,
        conv_state_in,
        conv_state_out,
        conv_state_indices,
        qk_arrival_counters,
        inter_conv_window,
        inter_state_indices,
        h0_source,
        A_log,
        g_in,
        dt_bias,
        b_in,
        o,
        h0_indices,
        d_buf,
        k_buf,
        g_buf,
        vec_size,
        num_v_tiles,
        tile_v,
        softplus_beta,
        softplus_threshold,
        scale,
        HV,
        T,
        H,
        K,
        V,
        W,
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        write_conv_state,
        conv_state_inplace,
        save_conv_window,
        write_ubuf,
        has_bias,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


@cute.kernel
def gdn_flush_kvbuffer_kernel(
    h0_source: cute.Tensor,  # [slots, HV, V, K] fp32/bf16/fp16
    d_buf: cute.Tensor,  # [N, T, HV, V] fp32
    k_buf: cute.Tensor,  # [N, T, HV, K] fp32
    g_buf: cute.Tensor,  # [N, T, HV] fp32 (scalar alpha_t)
    h0_indices: cute.Tensor,  # [N] int32
    m_buf: cute.Tensor,  # [N] int32 (accept_len in [0, T])
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """High-occupancy 4-warp (128-thread) overflow-safe GDN KVBuffer flush kernel.

    Broadcasts ``k_buf`` via SMEM ``sK[T, K]`` once per CTA and streams ``ilp_rows``
    (<=4) state rows per warp (~40 regs/thr, >65% occupancy, 0 spills, 100% coalesced).
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    rows_per_warp: cutlass.Constexpr[int] = tile_v // num_warps
    num_chunks: cutlass.Constexpr[int] = rows_per_warp // ilp_rows

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV

    pool_size = h0_source.layout.shape[0]
    cache_idx = h0_indices[i_n]
    m_raw = m_buf[i_n]
    m_n = Int32(T) if m_raw > T else m_raw

    smem = smem_allocator()
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 4, 1)), 16)
    sSuf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T + 1,), stride=(1,)), 16)

    if cache_idx >= 0 and cache_idx < pool_size and m_n > 0:
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        for i_t in cutlass.range_constexpr(T):
            if i_t < m_n and (i_t % num_warps == warp):
                k_tile = cute.local_tile(k_buf, (1, 1, 1, vec_size), (i_n, i_t, i_hv, lane))
                cute.autovec_copy(k_tile, r_k)
                cute.autovec_copy(r_k, cute.coalesce(cute.local_tile(sK, (1, vec_size), (i_t, lane))))
        if tidx == 0:
            suf = cutlass.Float32(1.0)
            for tt in cutlass.range_constexpr(T):
                i_i = T - 1 - tt
                if i_i < m_n:
                    sSuf[i_i] = suf
                    suf = suf * cutlass.Float32(g_buf[i_n, i_i, i_hv])
            sSuf[T] = suf
        cute.arch.barrier()

        r_suf_all = sSuf[T]
        r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        v_warp_base = i_v * tile_v + warp * rows_per_warp

        for chunk in cutlass.range_constexpr(num_chunks):
            v_base = v_warp_base + chunk * ilp_rows
            for r in cutlass.range_constexpr(ilp_rows):
                h_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                if cutlass.const_expr(state_is_fp32):
                    cute.autovec_copy(h_tile, cute.slice_(r_h, (r, None)))
                else:
                    cute.autovec_copy(h_tile, r_h_io)
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[r, c] = cutlass.Float32(r_h_io[c])
                for c in cutlass.range_constexpr(vec_size):
                    r_h[r, c] = r_h[r, c] * r_suf_all

            for i_i in cutlass.range(m_n, unroll=1):
                cute.autovec_copy(cute.coalesce(cute.local_tile(sK, (1, vec_size), (i_i, lane))), r_k)
                suf_i = sSuf[i_i]
                for r in cutlass.range_constexpr(ilp_rows):
                    uval = cutlass.Float32(d_buf[i_n, i_i, i_hv, v_base + r]) * suf_i
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[r, c] = r_h[r, c] + uval * r_k[c]

            for r in cutlass.range_constexpr(ilp_rows):
                h_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                if cutlass.const_expr(state_is_fp32):
                    cute.autovec_copy(cute.slice_(r_h, (r, None)), h_tile)
                else:
                    for c in cutlass.range_constexpr(vec_size):
                        r_h_io[c] = h0_source.element_type(r_h[r, c])
                    cute.autovec_copy(r_h_io, h_tile)


@cute.jit
def _run_gdn_flush_kvbuffer(
    h0_source: cute.Tensor,
    d_buf: cute.Tensor,
    k_buf: cute.Tensor,
    g_buf: cute.Tensor,
    h0_indices: cute.Tensor,
    m_buf: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_size = n_indices * HV * num_v_tiles
    smem_bytes = 4 * T * (K + 4) + 4 * (T + 1) + 128
    gdn_flush_kvbuffer_kernel(
        h0_source,
        d_buf,
        k_buf,
        g_buf,
        h0_indices,
        m_buf,
        vec_size,
        num_v_tiles,
        tile_v,
        ilp_rows,
        HV,
        T,
        K,
        V,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


@cute.kernel
def gdn_flush_kvbuffer_all_layers_kernel(
    h0_source: cute.Tensor,  # [L, slots, HV, V, K] fp32/bf16/fp16
    d_buf: cute.Tensor,  # [L, N, T, HV, V] fp32
    k_buf: cute.Tensor,  # [L, N, T, HV, K] fp32
    g_buf: cute.Tensor,  # [L, N, T, HV] fp32
    h0_indices: cute.Tensor,  # [N] int32
    m_buf: cute.Tensor,  # [N] int32
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """High-occupancy 4-warp 2D-grid (x=N*HV*num_v_tiles, y=num_layers) multi-layer flush."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    rows_per_warp: cutlass.Constexpr[int] = tile_v // num_warps
    num_chunks: cutlass.Constexpr[int] = rows_per_warp // ilp_rows

    bx, i_l, _ = cute.arch.block_idx()
    i_v = bx % num_v_tiles
    tmp = bx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV

    pool_size = h0_source.layout.shape[1]
    cache_idx = h0_indices[i_n]
    m_raw = m_buf[i_n]
    m_n = Int32(T) if m_raw > T else m_raw

    smem = smem_allocator()
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 4, 1)), 16)
    sSuf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T + 1,), stride=(1,)), 16)

    if cache_idx >= 0 and cache_idx < pool_size and m_n > 0:
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        for i_t in cutlass.range_constexpr(T):
            if i_t < m_n and (i_t % num_warps == warp):
                k_tile = cute.coalesce(cute.local_tile(k_buf, (1, 1, 1, 1, vec_size), (i_l, i_n, i_t, i_hv, lane)))
                cute.autovec_copy(k_tile, r_k)
                cute.autovec_copy(r_k, cute.coalesce(cute.local_tile(sK, (1, vec_size), (i_t, lane))))
        if tidx == 0:
            suf = cutlass.Float32(1.0)
            for tt in cutlass.range_constexpr(T):
                i_i = T - 1 - tt
                if i_i < m_n:
                    sSuf[i_i] = suf
                    suf = suf * cutlass.Float32(g_buf[i_l, i_n, i_i, i_hv])
            sSuf[T] = suf
        cute.arch.barrier()

        r_suf_all = sSuf[T]
        r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        v_warp_base = i_v * tile_v + warp * rows_per_warp

        for chunk in cutlass.range_constexpr(num_chunks):
            v_base = v_warp_base + chunk * ilp_rows
            for r in cutlass.range_constexpr(ilp_rows):
                h_tile = cute.coalesce(
                    cute.local_tile(h0_source, (1, 1, 1, 1, vec_size), (i_l, cache_idx, i_hv, v_base + r, lane))
                )
                if cutlass.const_expr(state_is_fp32):
                    cute.autovec_copy(h_tile, cute.slice_(r_h, (r, None)))
                else:
                    cute.autovec_copy(h_tile, r_h_io)
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[r, c] = cutlass.Float32(r_h_io[c])
                for c in cutlass.range_constexpr(vec_size):
                    r_h[r, c] = r_h[r, c] * r_suf_all

            for i_i in cutlass.range(m_n, unroll=1):
                cute.autovec_copy(cute.coalesce(cute.local_tile(sK, (1, vec_size), (i_i, lane))), r_k)
                suf_i = sSuf[i_i]
                for r in cutlass.range_constexpr(ilp_rows):
                    uval = cutlass.Float32(d_buf[i_l, i_n, i_i, i_hv, v_base + r]) * suf_i
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[r, c] = r_h[r, c] + uval * r_k[c]

            for r in cutlass.range_constexpr(ilp_rows):
                h_tile = cute.coalesce(
                    cute.local_tile(h0_source, (1, 1, 1, 1, vec_size), (i_l, cache_idx, i_hv, v_base + r, lane))
                )
                if cutlass.const_expr(state_is_fp32):
                    cute.autovec_copy(cute.slice_(r_h, (r, None)), h_tile)
                else:
                    for c in cutlass.range_constexpr(vec_size):
                        r_h_io[c] = h0_source.element_type(r_h[r, c])
                    cute.autovec_copy(r_h_io, h_tile)


@cute.jit
def _run_gdn_flush_kvbuffer_all_layers(
    h0_source: cute.Tensor,
    d_buf: cute.Tensor,
    k_buf: cute.Tensor,
    g_buf: cute.Tensor,
    h0_indices: cute.Tensor,
    m_buf: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    num_layers = h0_source.layout.shape[0]
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_x = n_indices * HV * num_v_tiles
    smem_bytes = 4 * T * (K + 4) + 4 * (T + 1) + 128
    gdn_flush_kvbuffer_all_layers_kernel(
        h0_source,
        d_buf,
        k_buf,
        g_buf,
        h0_indices,
        m_buf,
        vec_size,
        num_v_tiles,
        tile_v,
        ilp_rows,
        HV,
        T,
        K,
        V,
        state_is_fp32,
    ).launch(grid=(grid_x, num_layers, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


def gdn_conv_decode_mtp_kvbuffer(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor | None,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    intermediate_conv_window: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    conv_state_out: torch.Tensor | None = None,
    disable_conv_state_update: bool = False,
    disable_state_update: bool = True,
    d_buffer: torch.Tensor | None = None,
    k_buffer: torch.Tensor | None = None,
    g_buffer: torch.Tensor | None = None,
    scale: float | None = None,
    T: int = 1,
    num_q_heads: int,
    num_v_heads: int,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    use_qk_l2norm_in_kernel: bool = True,
    apply_beta_sigmoid: bool | None = None,
    allow_neg_eigval: bool = False,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float | None = None,
    bvw: int = -1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Short-Conv1d (k=4) + GDN MTP KVBuffer verify (scalar-decay compact triplet)."""
    validate_cuda_tensor(mixed_qkv, "mixed_qkv")
    validate_cuda_tensor(conv_weight, "conv_weight")
    validate_cuda_tensor(conv_state, "conv_state")
    H, HV, K, V = int(num_q_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    validate_head_geometry(H, HV, K, V)

    if T <= 0 or T > 8:
        raise ValueError(f"gdn_conv_decode_mtp_kvbuffer requires 1<=T<=8, got T={T}")
    seq_len, D = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    if seq_len % T != 0 or D != 2 * H * K + HV * V:
        raise ValueError(f"mixed_qkv shape {(seq_len, D)} incompatible with T={T}, H={H}, HV={HV}, K={K}, V={V}")
    N = seq_len // T
    if mixed_qkv.dtype != torch.bfloat16:
        mixed_qkv = mixed_qkv.to(dtype=torch.bfloat16)
    dyn_mixed_stride = not mixed_qkv.is_contiguous()
    if dyn_mixed_stride and (mixed_qkv.stride(-1) != 1 or mixed_qkv.data_ptr() % 16 != 0):
        mixed_qkv = mixed_qkv.contiguous()
        dyn_mixed_stride = False

    if conv_weight.dtype != torch.float32:
        conv_weight = conv_weight.to(dtype=torch.float32)
    conv_weight = conv_weight if conv_weight.is_contiguous() else conv_weight.contiguous()

    if conv_state.ndim != 3 or tuple(conv_state.shape[1:]) != (D, WCONV - 1) or conv_state.dtype != torch.float32:
        raise ValueError(f"conv_state must be float32 [lines, {D}, {WCONV - 1}]")
    if not conv_state.is_contiguous():
        raise ValueError("conv_state must be contiguous")
    lines = int(conv_state.shape[0])

    write_conv_state = not disable_conv_state_update
    if conv_state_out is not None:
        if disable_conv_state_update:
            raise ValueError("Cannot pass conv_state_out when disable_conv_state_update=True")
        conv_state_inplace = conv_state_out.data_ptr() == conv_state.data_ptr()
        conv_out_t = conv_state_out
    else:
        conv_state_inplace = True
        conv_out_t = conv_state

    has_bias = conv_bias is not None
    conv_bias_t = (
        (
            conv_bias.to(torch.float32).contiguous()
            if (conv_bias.dtype != torch.float32 or not conv_bias.is_contiguous())
            else conv_bias
        )
        if has_bias
        else get_zero_1d(D, mixed_qkv.device)
    )

    use_gate_in_kernel = A_log is not None
    if use_gate_in_kernel:
        raw_g = a if a is not None else g
        A_log_t = normalize_head_vector(A_log, hv=HV, name="A_log", device=mixed_qkv.device)
        has_dt_bias = dt_bias is not None
        dt_bias_t = (
            normalize_head_vector(dt_bias, hv=HV, name="dt_bias", device=mixed_qkv.device)
            if has_dt_bias
            else get_zero_1d(HV, mixed_qkv.device)
        )
    else:
        raw_g = g if g is not None else a
        A_log_t = get_zero_1d(HV, mixed_qkv.device)
        has_dt_bias = False
        dt_bias_t = get_zero_1d(HV, mixed_qkv.device)
    g_t = normalize_scalar_gate_tensor(raw_g, n=N, t=T, hv=HV, name="g/a", device=mixed_qkv.device)

    if b is not None and beta is not None:
        raise ValueError("Supply either precomputed `beta` or logit `b`, not both")
    raw_b = b if b is not None else beta
    do_beta_sigmoid = (b is not None) if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
    b_t = normalize_scalar_gate_tensor(raw_b, n=N, t=T, hv=HV, name="beta/b", device=mixed_qkv.device)

    h0_source, slots = normalize_state_source(ssm_states, hv=HV, k=K, v=V, device=mixed_qkv.device)
    conv_idx = normalize_state_indices(conv_state_indices, n=N, pool_size=lines, device=mixed_qkv.device)
    cache_idx = normalize_state_indices(cache_indices, n=N, pool_size=slots, device=mixed_qkv.device)

    supplied = (d_buffer is not None, k_buffer is not None, g_buffer is not None)
    if any(supplied) and not all(supplied):
        raise ValueError("d_buffer, k_buffer, and g_buffer must be supplied together")
    write_ubuf = all(supplied)
    if write_ubuf:
        if (
            tuple(d_buffer.shape) != (N, T, HV, V)
            or tuple(k_buffer.shape) != (N, T, HV, K)
            or tuple(g_buffer.shape) != (N, T, HV)
        ):
            raise ValueError(
                f"KVBuffer shapes must be d={(N, T, HV, V)}, k={(N, T, HV, K)}, g={(N, T, HV)}; "
                f"got {tuple(d_buffer.shape)}, {tuple(k_buffer.shape)}, {tuple(g_buffer.shape)}"
            )
        if not (d_buffer.dtype == torch.float32 and k_buffer.dtype == torch.float32 and g_buffer.dtype == torch.float32):
            raise TypeError("d_buffer, k_buffer, g_buffer must be float32")
        if not (d_buffer.is_contiguous() and k_buffer.is_contiguous() and g_buffer.is_contiguous()):
            raise ValueError("d_buffer, k_buffer, g_buffer must be contiguous")
        d_t, k_t, gb_t = d_buffer, k_buffer, g_buffer
    else:
        d_t = get_dummy_tensor((1, 1, 1, 1), mixed_qkv.device, torch.float32)
        k_t = get_dummy_tensor((1, 1, 1, 1), mixed_qkv.device, torch.float32)
        gb_t = get_dummy_tensor((1, 1, 1), mixed_qkv.device, torch.float32)

    save_conv_window = intermediate_conv_window is not None
    if save_conv_window:
        inter_cw_t = intermediate_conv_window
        inter_idx = normalize_state_indices(
            intermediate_state_indices, n=N, pool_size=int(intermediate_conv_window.shape[0]), device=mixed_qkv.device
        )
    else:
        inter_cw_t = get_dummy_tensor((1, 1, 1, 1), mixed_qkv.device, torch.float32)
        inter_idx = conv_idx

    o = prepare_output_tensor(mixed_qkv, out, (N, T, HV, V), dtype=torch.bfloat16)
    scale_val = float(K**-0.5) if scale is None else float(scale)

    if bvw > 0:
        tile_v = 4 * bvw
    else:
        wu = N * HV
        if wu <= 64:
            tile_v = 16
        elif wu < 192:
            tile_v = 32
        elif wu >= 1536 and T >= 2 and V >= 128:
            tile_v = 128
        else:
            tile_v = 64
    tile_v = min(tile_v, V, 128)
    while tile_v > 8 and V % tile_v != 0:
        tile_v //= 2
    if tile_v < 8 or V % tile_v != 0 or tile_v % 4 != 0:
        raise ValueError(f"tile_v={tile_v} invalid for V={V}")

    # Dispatch T>=2, tile_v in (64, 128) (when V%tile_v==0 & bvw<=0) to Hopper TF32 Tensor Core kernel!
    use_tc = (bvw <= 0) and (T >= 2) and (tile_v in (64, 128)) and (V % tile_v == 0)
    use_lb = lower_bound is not None
    lb_val = 0.0 if lower_bound is None else float(lower_bound)

    if use_tc:
        tc_key = (
            T,
            H,
            HV,
            K,
            V,
            D,
            tile_v,
            h0_source.dtype,
            g_t.dtype,
            b_t.dtype,
            scale_val,
            bool(use_qk_l2norm_in_kernel),
            use_gate_in_kernel,
            has_dt_bias,
            do_beta_sigmoid,
            bool(allow_neg_eigval),
            bool(disable_state_update),
            write_conv_state,
            conv_state_inplace,
            save_conv_window,
            write_ubuf,
            has_bias,
            float(softplus_beta),
            float(softplus_threshold),
            use_lb,
            lb_val,
            dyn_mixed_stride,
        )
        compiled = _compiled_kvb_tc_kernels.get(tc_key)
        if compiled is None:
            dev = mixed_qkv.device
            vec_size = K // 32
            mn, mp = 2, 2
            m_qkv = torch.zeros(mn * T, D, dtype=torch.bfloat16, device=dev)
            m_cw = torch.zeros(D, WCONV, dtype=torch.float32, device=dev)
            m_cb = torch.zeros(D, dtype=torch.float32, device=dev)
            m_cs = torch.zeros(mp, D, WCONV - 1, dtype=torch.float32, device=dev)
            m_idx = torch.zeros(mn, dtype=torch.int32, device=dev)
            m_cnt = torch.zeros(mn * H, dtype=torch.int32, device=dev)
            m_icw = (
                torch.zeros(mp, T, D, WCONV - 1, dtype=torch.float32, device=dev)
                if save_conv_window
                else torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev)
            )
            m_st = torch.zeros(mp, HV, V, K, dtype=h0_source.dtype, device=dev)
            m_al = torch.zeros(HV, dtype=torch.float32, device=dev)
            m_g = torch.zeros(mn, T, HV, dtype=g_t.dtype, device=dev)
            m_b = torch.zeros(mn, T, HV, dtype=b_t.dtype, device=dev)
            m_o = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
            m_db = (
                torch.zeros(mn, T, HV, V, dtype=torch.float32, device=dev)
                if write_ubuf
                else torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev)
            )
            m_kb = (
                torch.zeros(mn, T, HV, K, dtype=torch.float32, device=dev)
                if write_ubuf
                else torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev)
            )
            m_gb = (
                torch.zeros(mn, T, HV, dtype=torch.float32, device=dev)
                if write_ubuf
                else torch.empty(1, 1, 1, dtype=torch.float32, device=dev)
            )

            mixed_t = dl_dyn_leading(m_qkv, leading_dim=1) if dyn_mixed_stride else dl_compact_dyn0(m_qkv)
            stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
            compiled = cute.compile(
                _run_gdn_conv_mtp_kvbuffer_tc,
                mixed_t,
                dl_static(m_cw),
                dl_static(m_cb),
                dl_compact_dyn0(m_cs),
                dl_compact_dyn0(m_cs),
                dl_dyn_1d(m_idx),
                dl_dyn_1d(m_cnt),
                dl_compact_dyn0(m_icw) if save_conv_window else dl_static(m_icw),
                dl_dyn_1d(m_idx),
                dl_compact_dyn0(m_st),
                dl_static(m_al),
                dl_compact_dyn0(m_g),
                dl_static(m_al),
                dl_compact_dyn0(m_b),
                dl_compact_dyn0(m_o),
                dl_dyn_1d(m_idx),
                dl_compact_dyn0(m_db) if write_ubuf else dl_static(m_db),
                dl_compact_dyn0(m_kb) if write_ubuf else dl_static(m_kb),
                dl_compact_dyn0(m_gb) if write_ubuf else dl_static(m_gb),
                vec_size=vec_size,
                tile_v=tile_v,
                softplus_beta=float(softplus_beta),
                softplus_threshold=float(softplus_threshold),
                scale=scale_val,
                HV=HV,
                T=T,
                H=H,
                K=K,
                V=V,
                W=WCONV,
                use_qk_l2norm=bool(use_qk_l2norm_in_kernel),
                use_gate_in_kernel=use_gate_in_kernel,
                has_dt_bias=has_dt_bias,
                apply_beta_sigmoid=do_beta_sigmoid,
                allow_neg_eigval=bool(allow_neg_eigval),
                disable_state_update=bool(disable_state_update),
                write_conv_state=write_conv_state,
                conv_state_inplace=conv_state_inplace,
                save_conv_window=save_conv_window,
                write_ubuf=write_ubuf,
                has_bias=has_bias,
                fast_math=True,
                use_lower_bound=use_lb,
                lower_bound=lb_val,
                state_is_fp32=h0_source.dtype == torch.float32,
                stream=stream,
                options="--enable-tvm-ffi --opt-level 3",
            )
            _compiled_kvb_tc_kernels[tc_key] = compiled

        qk_counters = (
            get_qk_arrival_counters(mixed_qkv.device, N, H)
            if (write_conv_state and conv_state_inplace)
            else get_zero_1d(1, mixed_qkv.device, torch.int32)
        )
        compiled(
            mixed_qkv,
            conv_weight,
            conv_bias_t,
            conv_state,
            conv_out_t,
            conv_idx,
            qk_counters,
            inter_cw_t,
            inter_idx,
            h0_source,
            A_log_t,
            g_t,
            dt_bias_t,
            b_t,
            o,
            cache_idx,
            d_t,
            k_t,
            gb_t,
            get_cached_stream(mixed_qkv.device),
        )
        return o

    rows_per_warp = tile_v // 4
    # With u_t stored in-place in sV, ilp_rows=4 uses only 16 state regs -> <=64 regs/thr!
    if rows_per_warp % 4 == 0:
        ilp_rows = 4
    elif rows_per_warp % 2 == 0:
        ilp_rows = 2
    else:
        ilp_rows = 1

    key = (
        T,
        H,
        HV,
        K,
        V,
        D,
        ilp_rows,
        tile_v,
        h0_source.dtype,
        g_t.dtype,
        b_t.dtype,
        scale_val,
        bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel,
        has_dt_bias,
        do_beta_sigmoid,
        bool(allow_neg_eigval),
        bool(disable_state_update),
        write_conv_state,
        conv_state_inplace,
        save_conv_window,
        write_ubuf,
        has_bias,
        float(softplus_beta),
        float(softplus_threshold),
        use_lb,
        lb_val,
        dyn_mixed_stride,
    )
    compiled = _compiled_kvb_verify_kernels.get(key)
    if compiled is None:
        dev = mixed_qkv.device
        vec_size = K // 32
        mn, mp = 2, 2
        m_qkv = torch.zeros(mn * T, D, dtype=torch.bfloat16, device=dev)
        m_cw = torch.zeros(D, WCONV, dtype=torch.float32, device=dev)
        m_cb = torch.zeros(D, dtype=torch.float32, device=dev)
        m_cs = torch.zeros(mp, D, WCONV - 1, dtype=torch.float32, device=dev)
        m_idx = torch.zeros(mn, dtype=torch.int32, device=dev)
        m_cnt = torch.zeros(mn * H, dtype=torch.int32, device=dev)
        m_icw = (
            torch.zeros(mp, T, D, WCONV - 1, dtype=torch.float32, device=dev)
            if save_conv_window
            else torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev)
        )
        m_st = torch.zeros(mp, HV, V, K, dtype=h0_source.dtype, device=dev)
        m_al = torch.zeros(HV, dtype=torch.float32, device=dev)
        m_g = torch.zeros(mn, T, HV, dtype=g_t.dtype, device=dev)
        m_b = torch.zeros(mn, T, HV, dtype=b_t.dtype, device=dev)
        m_o = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
        m_db = (
            torch.zeros(mn, T, HV, V, dtype=torch.float32, device=dev)
            if write_ubuf
            else torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev)
        )
        m_kb = (
            torch.zeros(mn, T, HV, K, dtype=torch.float32, device=dev)
            if write_ubuf
            else torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev)
        )
        m_gb = (
            torch.zeros(mn, T, HV, dtype=torch.float32, device=dev)
            if write_ubuf
            else torch.empty(1, 1, 1, dtype=torch.float32, device=dev)
        )

        mixed_t = dl_dyn_leading(m_qkv, leading_dim=1) if dyn_mixed_stride else dl_compact_dyn0(m_qkv)
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        compiled = cute.compile(
            _run_gdn_conv_mtp_kvbuffer,
            mixed_t,
            dl_static(m_cw),
            dl_static(m_cb),
            dl_compact_dyn0(m_cs),
            dl_compact_dyn0(m_cs),
            dl_dyn_1d(m_idx),
            dl_dyn_1d(m_cnt),
            dl_compact_dyn0(m_icw) if save_conv_window else dl_static(m_icw),
            dl_dyn_1d(m_idx),
            dl_compact_dyn0(m_st),
            dl_static(m_al),
            dl_compact_dyn0(m_g),
            dl_static(m_al),
            dl_compact_dyn0(m_b),
            dl_compact_dyn0(m_o),
            dl_dyn_1d(m_idx),
            dl_compact_dyn0(m_db) if write_ubuf else dl_static(m_db),
            dl_compact_dyn0(m_kb) if write_ubuf else dl_static(m_kb),
            dl_compact_dyn0(m_gb) if write_ubuf else dl_static(m_gb),
            vec_size=vec_size,
            ilp_rows=ilp_rows,
            tile_v=tile_v,
            softplus_beta=float(softplus_beta),
            softplus_threshold=float(softplus_threshold),
            scale=scale_val,
            HV=HV,
            T=T,
            H=H,
            K=K,
            V=V,
            W=WCONV,
            use_qk_l2norm=bool(use_qk_l2norm_in_kernel),
            use_gate_in_kernel=use_gate_in_kernel,
            has_dt_bias=has_dt_bias,
            apply_beta_sigmoid=do_beta_sigmoid,
            allow_neg_eigval=bool(allow_neg_eigval),
            disable_state_update=bool(disable_state_update),
            write_conv_state=write_conv_state,
            conv_state_inplace=conv_state_inplace,
            save_conv_window=save_conv_window,
            write_ubuf=write_ubuf,
            has_bias=has_bias,
            fast_math=True,
            use_lower_bound=use_lb,
            lower_bound=lb_val,
            state_is_fp32=h0_source.dtype == torch.float32,
            stream=stream,
            options="--enable-tvm-ffi --opt-level 3",
        )
        _compiled_kvb_verify_kernels[key] = compiled

    qk_counters = (
        get_qk_arrival_counters(mixed_qkv.device, N, H)
        if (write_conv_state and conv_state_inplace)
        else get_zero_1d(1, mixed_qkv.device, torch.int32)
    )
    compiled(
        mixed_qkv,
        conv_weight,
        conv_bias_t,
        conv_state,
        conv_out_t,
        conv_idx,
        qk_counters,
        inter_cw_t,
        inter_idx,
        h0_source,
        A_log_t,
        g_t,
        dt_bias_t,
        b_t,
        o,
        cache_idx,
        d_t,
        k_t,
        gb_t,
        get_cached_stream(mixed_qkv.device),
    )
    return o


def gdn_flush_kvbuffer(
    initial_state_source: torch.Tensor,  # [slots, HV, V, K]
    initial_state_indices: torch.Tensor | None,
    d_buffer: torch.Tensor,  # [N, T, HV, V] fp32
    k_buffer: torch.Tensor,  # [N, T, HV, K] fp32
    g_buffer: torch.Tensor,  # [N, T, HV] fp32 (scalar alpha_t)
    accept_len: int | torch.Tensor,
    *,
    bv: int = -1,
) -> torch.Tensor:
    """Flush accepted speculative tokens into paged GDN ``[slots, HV, V, K]`` state pool."""
    N, T, HV, V = d_buffer.shape
    K = int(k_buffer.shape[3])
    validate_head_geometry(HV, HV, K, V)
    if tuple(k_buffer.shape) != (N, T, HV, K) or tuple(g_buffer.shape) != (N, T, HV):
        raise ValueError("KVBuffer triplet shape mismatch")
    h0_source, pool_size = normalize_state_source(initial_state_source, hv=HV, k=K, v=V, device=d_buffer.device)
    indices = normalize_state_indices(initial_state_indices, n=N, pool_size=pool_size, device=d_buffer.device)
    if isinstance(accept_len, torch.Tensor):
        m_buf = accept_len.to(device=d_buffer.device, dtype=torch.int32).contiguous()
    else:
        m = int(accept_len)
        if not (0 <= m <= T):
            raise ValueError(f"accept_len must be in [0, {T}], got {m}")
        m_buf = get_const_int32_vector(N, m, d_buffer.device)

    if bv <= 0:
        wu = N * HV
        tile_v = 16 if wu <= 64 else (32 if wu <= 256 else 64)
        tile_v = min(tile_v, V)
        while tile_v > 8 and V % tile_v != 0:
            tile_v //= 2
    else:
        tile_v = bv
    rows_per_warp = tile_v // 4
    ilp_rows = 4 if rows_per_warp % 4 == 0 else (2 if rows_per_warp % 2 == 0 else 1)
    key = (T, HV, K, V, tile_v, ilp_rows, h0_source.dtype)
    compiled = _compiled_flush_kernels.get(key)
    if compiled is None:
        dev = d_buffer.device
        mn, mp = 2, 2
        m_st = torch.zeros(mp, HV, V, K, dtype=h0_source.dtype, device=dev)
        m_d = torch.zeros(mn, T, HV, V, dtype=torch.float32, device=dev)
        m_k = torch.zeros(mn, T, HV, K, dtype=torch.float32, device=dev)
        m_g = torch.zeros(mn, T, HV, dtype=torch.float32, device=dev)
        m_i = torch.zeros(mn, dtype=torch.int32, device=dev)
        compiled = cute.compile(
            _run_gdn_flush_kvbuffer,
            dl_compact_dyn0(m_st),
            dl_compact_dyn0(m_d),
            dl_compact_dyn0(m_k),
            dl_compact_dyn0(m_g),
            dl_dyn_1d(m_i),
            dl_dyn_1d(m_i),
            vec_size=K // 32,
            tile_v=tile_v,
            ilp_rows=ilp_rows,
            HV=HV,
            T=T,
            K=K,
            V=V,
            state_is_fp32=h0_source.dtype == torch.float32,
            stream=cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _compiled_flush_kernels[key] = compiled

    compiled(h0_source, d_buffer, k_buffer, g_buffer, indices, m_buf, get_cached_stream(d_buffer.device))
    return initial_state_source


def gdn_flush_kvbuffer_all_layers(
    state_pool: torch.Tensor,  # [L, slots, HV, V, K]
    state_indices: torch.Tensor,  # [N]
    d_buffer: torch.Tensor,  # [L, N, T, HV, V] fp32
    k_buffer: torch.Tensor,  # [L, N, T, HV, K] fp32
    g_buffer: torch.Tensor,  # [L, N, T, HV] fp32
    accept_len: int | torch.Tensor,
    *,
    bv: int = -1,
) -> torch.Tensor:
    """Single-launch multi-layer GDN KVBuffer flush across all linear layers."""
    if state_pool.ndim != 5 or not state_pool.is_contiguous():
        raise ValueError("state_pool must be contiguous 5D [L, slots, HV, V, K]")
    L, pool_size, HV, V, K = state_pool.shape
    N, T = int(d_buffer.shape[1]), int(d_buffer.shape[2])
    validate_head_geometry(HV, HV, K, V)
    indices = normalize_state_indices(state_indices, n=N, pool_size=pool_size, device=state_pool.device)
    if isinstance(accept_len, torch.Tensor):
        m_buf = accept_len.to(device=state_pool.device, dtype=torch.int32).contiguous()
    else:
        m = int(accept_len)
        if not (0 <= m <= T):
            raise ValueError(f"accept_len must be in [0, {T}], got {m}")
        m_buf = get_const_int32_vector(N, m, state_pool.device)

    if bv <= 0:
        wu = L * N * HV
        tile_v = 16 if wu <= 64 else (32 if wu <= 256 else 64)
        tile_v = min(tile_v, V)
        while tile_v > 8 and V % tile_v != 0:
            tile_v //= 2
    else:
        tile_v = bv
    rows_per_warp = tile_v // 4
    ilp_rows = 4 if rows_per_warp % 4 == 0 else (2 if rows_per_warp % 2 == 0 else 1)
    key = (T, HV, K, V, tile_v, ilp_rows, state_pool.dtype)
    compiled = _compiled_flush_ml_kernels.get(key)
    if compiled is None:
        dev = state_pool.device
        ml, mn, mp = 2, 2, 2
        m_st = torch.zeros(ml, mp, HV, V, K, dtype=state_pool.dtype, device=dev)
        m_d = torch.zeros(ml, mn, T, HV, V, dtype=torch.float32, device=dev)
        m_k = torch.zeros(ml, mn, T, HV, K, dtype=torch.float32, device=dev)
        m_g = torch.zeros(ml, mn, T, HV, dtype=torch.float32, device=dev)
        m_i = torch.zeros(mn, dtype=torch.int32, device=dev)
        compiled = cute.compile(
            _run_gdn_flush_kvbuffer_all_layers,
            dl_dyn_leading(m_st, leading_dim=4),
            dl_dyn_leading(m_d, leading_dim=4),
            dl_dyn_leading(m_k, leading_dim=4),
            dl_dyn_leading(m_g, leading_dim=3),
            dl_dyn_1d(m_i),
            dl_dyn_1d(m_i),
            vec_size=K // 32,
            tile_v=tile_v,
            ilp_rows=ilp_rows,
            HV=HV,
            T=T,
            K=K,
            V=V,
            state_is_fp32=state_pool.dtype == torch.float32,
            stream=cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _compiled_flush_ml_kernels[key] = compiled

    compiled(state_pool, d_buffer, k_buffer, g_buffer, indices, m_buf, get_cached_stream(state_pool.device))
    return state_pool
