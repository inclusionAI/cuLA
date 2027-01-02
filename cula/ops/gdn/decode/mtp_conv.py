# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 CuTe DSL Fused Short-Conv1d (W=4) + GDN MTP Verify / Decode.

Fuses depthwise causal conv1d (width 4, SiLU) + optional Q/K L2Norm directly
into the scalar-decay GDN MTP recurrence over packed ``mixed_qkv`` without
splitting or transposing Q/K/V.

Two SM90 variants + auto-dispatch (both 0-Spill, CUDA Graph safe):
  - ``small_batch``: 2-warp decoupled producer/consumer (conv overlaps recurrence)
    for tiny batches (N*HV <= 128).
  - ``large_batch``: 4-warp (128-thread) 3-phase streamed-ILP kernel (~60 regs/thr,
    50%+ occupancy on Hopper SM90):
      * Phase 1: warps 0..min(T,4)-1 compute Q/K conv1d + SiLU + L2Norm + scalar
        alpha/beta in parallel into SMEM; all conv temporaries die before Phase 3.
      * Phase 2: threads ``tidx < tile_v`` cooperatively compute V conv1d into
        SMEM ``sV[T, tile_v]`` and roll V ``conv_state`` (zero V-conv shuffles!).
      * Phase 3: all 4 warps stream ``rows_per_warp`` in ``ilp_rows`` (2 or 4)
        chunks with <= 16 state registers per thread and double-accumulator FMAs.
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
    get_dummy_tensor,
    get_qk_arrival_counters,
    get_zero_1d,
    normalize_head_vector,
    normalize_scalar_gate_tensor,
    normalize_state_indices,
    normalize_state_source,
    prepare_output_tensor,
    smem_allocator,
    validate_cuda_tensor,
    validate_head_geometry,
)
from cula.ops.gdn.decode.recurrent import _compute_scalar_alpha_beta

logger = logging.getLogger(__name__)

NWARP_SMALL = 2
NWARP_WS = 4

_compiled_small_kernels: dict[tuple, object] = {}
_compiled_large_kernels: dict[tuple, object] = {}


@cute.jit
def _announce_qk_read_complete(qk_arrival_counters, counter_idx, expected_arrivals, lane):
    """Return a warp-uniform flag identifying the last CTA in a shared q/k group."""
    cute.arch.sync_warp()
    arrival = Int32(0)
    if lane == 0:
        counter_ptr = qk_arrival_counters.iterator + counter_idx
        arrival = cute.arch.atomic_add(counter_ptr, Int32(1), sem="acq_rel", scope="gpu")
    arrival = cute.arch.shuffle_sync(arrival, 0, mask=-1, mask_and_clamp=31)
    cute.arch.sync_warp()
    return arrival == expected_arrivals - 1


@cute.kernel
def gdn_conv_verify_small_batch_kernel(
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
    intermediate_states: cute.Tensor,  # [N, T, HV, V, K] fp32
    h0_indices: cute.Tensor,  # [N] int32
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    BV: cutlass.Constexpr[int],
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
    cache_intermediate_states: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    weights_in_smem: cutlass.Constexpr[bool],
    state_is_fp32: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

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
    v_base = 2 * H * K + i_hv * V + i_v * BV

    smem = smem_allocator()
    sQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2, K), stride=(K, 1)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2, K), stride=(K, 1)), 16)
    sV = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2, BV), stride=(BV, 1)), 16)
    if cutlass.const_expr(weights_in_smem):
        sWq = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32, vec_size, W), stride=(vec_size * W + 1, W, 1)), 16)
        sWk = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32, vec_size, W), stride=(vec_size * W + 1, W, 1)), 16)

    valid = (cache_idx >= 0) and (cache_idx < pool_size) and (cs_idx >= 0) and (cs_idx < conv_lines)
    if valid:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        r_qhist = cute.make_rmem_tensor(cute.make_layout((vec_size, W - 1), stride=(W - 1, 1)), cutlass.Float32)
        r_khist = cute.make_rmem_tensor(cute.make_layout((vec_size, W - 1), stride=(W - 1, 1)), cutlass.Float32)
        r_qw = cute.make_rmem_tensor(cute.make_layout((vec_size, W), stride=(W, 1)), cutlass.Float32)
        r_kw = cute.make_rmem_tensor(cute.make_layout((vec_size, W), stride=(W, 1)), cutlass.Float32)
        r_qb = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_kb = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_pq = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_pk = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_vhist = cute.make_rmem_tensor(cute.make_layout((W - 1,), stride=(1,)), cutlass.Float32)
        r_vw = cute.make_rmem_tensor(cute.make_layout((W,), stride=(1,)), cutlass.Float32)
        r_vb = cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.Float32)
        r_xq = [cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16) for _ in range(2)]
        r_xk = [cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16) for _ in range(2)]
        r_xv = [cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.BFloat16) for _ in range(2)]

        if warp == 0:
            cute.autovec_copy(
                cute.coalesce(cute.local_tile(conv_state_in, (1, vec_size, W - 1), (cs_idx, q_base // vec_size + lane, 0))),
                r_qhist,
            )
            cute.autovec_copy(
                cute.coalesce(cute.local_tile(conv_state_in, (1, vec_size, W - 1), (cs_idx, k_base // vec_size + lane, 0))),
                r_khist,
            )
            cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (vec_size, W), (q_base // vec_size + lane, 0))), r_qw)
            cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (vec_size, W), (k_base // vec_size + lane, 0))), r_kw)
            if cutlass.const_expr(weights_in_smem):
                for c in cutlass.range_constexpr(vec_size):
                    for w in cutlass.range_constexpr(W):
                        sWq[(lane, c, w)] = r_qw[c, w]
                        sWk[(lane, c, w)] = r_kw[c, w]
            if cutlass.const_expr(has_bias):
                cute.autovec_copy(cute.local_tile(conv_bias, (vec_size,), (q_base // vec_size + lane,)), r_qb)
                cute.autovec_copy(cute.local_tile(conv_bias, (vec_size,), (k_base // vec_size + lane,)), r_kb)
            else:
                for c in cutlass.range_constexpr(vec_size):
                    r_qb[c] = cutlass.Float32(0.0)
                    r_kb[c] = cutlass.Float32(0.0)
            if lane < BV:
                vch = v_base + lane
                cute.autovec_copy(cute.local_tile(conv_state_in, (1, 1, W - 1), (cs_idx, vch, 0)), r_vhist)
                cute.autovec_copy(cute.local_tile(conv_weight, (1, W), (vch, 0)), r_vw)
                r_vb[0] = cutlass.Float32(conv_bias[vch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)

            cute.autovec_copy(cute.local_tile(mixed_qkv, (1, vec_size), (i_n * T, q_base // vec_size + lane)), r_xq[0])
            cute.autovec_copy(cute.local_tile(mixed_qkv, (1, vec_size), (i_n * T, k_base // vec_size + lane)), r_xk[0])
            if lane < BV:
                cute.autovec_copy(cute.coalesce(cute.local_tile(mixed_qkv, (1, 1), (i_n * T, v_base + lane))), r_xv[0])

        r_h = cute.make_rmem_tensor(cute.make_layout((BV * vec_size,), stride=(1,)), cutlass.Float32)
        r_h4 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_v = cute.make_rmem_tensor(cute.make_layout((BV,), stride=(1,)), cutlass.Float32)
        r_red = cute.make_rmem_tensor(cute.make_layout((BV,), stride=(1,)), cutlass.Float32)
        r_gbf = [cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.Float32) for _ in range(2)]
        r_bbf = [cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.Float32) for _ in range(2)]
        r_alphabf = [cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.Float32) for _ in range(2)]
        r_betabf = [cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.Float32) for _ in range(2)]

        if warp == 1:
            r_gbf[0][0] = cutlass.Float32(g_in[i_n, 0, i_hv])
            r_bbf[0][0] = cutlass.Float32(b_in[i_n, 0, i_hv])
            for vv in cutlass.range_constexpr(BV):
                h_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, i_v * BV + vv, lane))
                if cutlass.const_expr(state_is_fp32):
                    cute.autovec_copy(h_tile, r_h4)
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[vv * vec_size + c] = r_h4[c]
                else:
                    cute.autovec_copy(h_tile, r_h_io)
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[vv * vec_size + c] = cutlass.Float32(r_h_io[c])

        if warp == 0:
            for i_t in cutlass.range_constexpr(T):
                ps = i_t % 2
                if cutlass.const_expr(i_t >= 2):
                    cute.arch.barrier(barrier_id=3 + ps, number_of_threads=64)
                if cutlass.const_expr(i_t + 1 < T):
                    nps = (i_t + 1) % 2
                    rown = i_n * T + i_t + 1
                    cute.autovec_copy(cute.local_tile(mixed_qkv, (1, vec_size), (rown, q_base // vec_size + lane)), r_xq[nps])
                    cute.autovec_copy(cute.local_tile(mixed_qkv, (1, vec_size), (rown, k_base // vec_size + lane)), r_xk[nps])
                    if lane < BV:
                        cute.autovec_copy(cute.coalesce(cute.local_tile(mixed_qkv, (1, 1), (rown, v_base + lane))), r_xv[nps])

                for c in cutlass.range_constexpr(vec_size):
                    qch = q_base + vec_size * lane + c
                    xq = cutlass.Float32(r_xq[ps][c])
                    acc = r_qb[c]
                    if cutlass.const_expr(weights_in_smem):
                        acc = (
                            acc
                            + r_qhist[c, 0] * sWq[(lane, c, 0)]
                            + r_qhist[c, 1] * sWq[(lane, c, 1)]
                            + r_qhist[c, 2] * sWq[(lane, c, 2)]
                            + xq * sWq[(lane, c, 3)]
                        )
                    else:
                        acc = (
                            acc
                            + r_qhist[c, 0] * r_qw[c, 0]
                            + r_qhist[c, 1] * r_qw[c, 1]
                            + r_qhist[c, 2] * r_qw[c, 2]
                            + xq * r_qw[c, 3]
                        )
                    r_qhist[c, 0] = r_qhist[c, 1]
                    r_qhist[c, 1] = r_qhist[c, 2]
                    r_qhist[c, 2] = xq
                    if cutlass.const_expr(save_conv_window):
                        if is_qk_owner and iw_idx >= 0:
                            inter_conv_window[iw_idx, i_t, qch, 0] = r_qhist[c, 0]
                            inter_conv_window[iw_idx, i_t, qch, 1] = r_qhist[c, 1]
                            inter_conv_window[iw_idx, i_t, qch, 2] = r_qhist[c, 2]
                    silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                    r_pq[c] = cutlass.Float32(cutlass.BFloat16(silu))

                for c in cutlass.range_constexpr(vec_size):
                    kch = k_base + vec_size * lane + c
                    xk = cutlass.Float32(r_xk[ps][c])
                    acc = r_kb[c]
                    if cutlass.const_expr(weights_in_smem):
                        acc = (
                            acc
                            + r_khist[c, 0] * sWk[(lane, c, 0)]
                            + r_khist[c, 1] * sWk[(lane, c, 1)]
                            + r_khist[c, 2] * sWk[(lane, c, 2)]
                            + xk * sWk[(lane, c, 3)]
                        )
                    else:
                        acc = (
                            acc
                            + r_khist[c, 0] * r_kw[c, 0]
                            + r_khist[c, 1] * r_kw[c, 1]
                            + r_khist[c, 2] * r_kw[c, 2]
                            + xk * r_kw[c, 3]
                        )
                    r_khist[c, 0] = r_khist[c, 1]
                    r_khist[c, 1] = r_khist[c, 2]
                    r_khist[c, 2] = xk
                    if cutlass.const_expr(save_conv_window):
                        if is_qk_owner and iw_idx >= 0:
                            inter_conv_window[iw_idx, i_t, kch, 0] = r_khist[c, 0]
                            inter_conv_window[iw_idx, i_t, kch, 1] = r_khist[c, 1]
                            inter_conv_window[iw_idx, i_t, kch, 2] = r_khist[c, 2]
                    silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                    r_pk[c] = cutlass.Float32(cutlass.BFloat16(silu))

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

                for c in cutlass.range_constexpr(vec_size):
                    sQ[(ps, vec_size * lane + c)] = r_pq[c]
                    sK[(ps, vec_size * lane + c)] = r_pk[c]

                if lane < BV:
                    vch = v_base + lane
                    xv = cutlass.Float32(r_xv[ps][0])
                    acc = r_vb[0] + r_vhist[0] * r_vw[0] + r_vhist[1] * r_vw[1] + r_vhist[2] * r_vw[2] + xv * r_vw[3]
                    r_vhist[0] = r_vhist[1]
                    r_vhist[1] = r_vhist[2]
                    r_vhist[2] = xv
                    if cutlass.const_expr(save_conv_window):
                        if iw_idx >= 0:
                            inter_conv_window[iw_idx, i_t, vch, 0] = r_vhist[0]
                            inter_conv_window[iw_idx, i_t, vch, 1] = r_vhist[1]
                            inter_conv_window[iw_idx, i_t, vch, 2] = r_vhist[2]
                    silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                    sV[(ps, lane)] = cutlass.Float32(cutlass.BFloat16(silu))

                cute.arch.barrier_arrive(barrier_id=1 + ps, number_of_threads=64)

            if cutlass.const_expr(write_conv_state):
                if cutlass.const_expr(conv_state_inplace):
                    counter_idx = i_n * H + i_h
                    expected_arrivals = num_v_tiles * (HV // H)
                    if _announce_qk_read_complete(qk_arrival_counters, counter_idx, expected_arrivals, lane):
                        cute.autovec_copy(
                            r_qhist,
                            cute.coalesce(
                                cute.local_tile(conv_state_out, (1, vec_size, W - 1), (cs_idx, q_base // vec_size + lane, 0))
                            ),
                        )
                        cute.autovec_copy(
                            r_khist,
                            cute.coalesce(
                                cute.local_tile(conv_state_out, (1, vec_size, W - 1), (cs_idx, k_base // vec_size + lane, 0))
                            ),
                        )
                        if lane == 0:
                            qk_arrival_counters[counter_idx] = Int32(0)
                else:
                    if is_qk_owner:
                        cute.autovec_copy(
                            r_qhist,
                            cute.coalesce(
                                cute.local_tile(conv_state_out, (1, vec_size, W - 1), (cs_idx, q_base // vec_size + lane, 0))
                            ),
                        )
                        cute.autovec_copy(
                            r_khist,
                            cute.coalesce(
                                cute.local_tile(conv_state_out, (1, vec_size, W - 1), (cs_idx, k_base // vec_size + lane, 0))
                            ),
                        )
                if lane < BV:
                    vch = v_base + lane
                    cute.autovec_copy(r_vhist, cute.local_tile(conv_state_out, (1, 1, W - 1), (cs_idx, vch, 0)))

        if warp == 1:
            for i_t in cutlass.range_constexpr(T + 1):
                ct = i_t - 1
                cslot = ct % 2
                if cutlass.const_expr(i_t >= 1):
                    cute.arch.barrier(barrier_id=1 + cslot, number_of_threads=64)
                    cute.autovec_copy(cute.coalesce(cute.local_tile(sQ, (1, vec_size), (cslot, lane))), r_q)
                    cute.autovec_copy(cute.coalesce(cute.local_tile(sK, (1, vec_size), (cslot, lane))), r_k)
                    for vv in cutlass.range_constexpr(BV):
                        r_v[vv] = sV[(cslot, vv)]
                    cute.arch.barrier_arrive(barrier_id=3 + cslot, number_of_threads=64)

                if cutlass.const_expr(i_t < T):
                    gslot = i_t % 2
                    if cutlass.const_expr(i_t + 1 < T):
                        r_gbf[(i_t + 1) % 2][0] = cutlass.Float32(g_in[i_n, i_t + 1, i_hv])
                        r_bbf[(i_t + 1) % 2][0] = cutlass.Float32(b_in[i_n, i_t + 1, i_hv])
                    a_val, b_val = _compute_scalar_alpha_beta(
                        r_gbf[gslot][0],
                        r_bbf[gslot][0],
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
                    r_alphabf[gslot][0] = a_val
                    r_betabf[gslot][0] = b_val

                if cutlass.const_expr(i_t >= 1):
                    r_alpha = r_alphabf[cslot][0]
                    r_beta = r_betabf[cslot][0]
                    for vv in cutlass.range_constexpr(BV):
                        sv = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(vec_size):
                            h_dec = r_h[vv * vec_size + c] * r_alpha
                            r_h[vv * vec_size + c] = h_dec
                            sv += h_dec * r_k[c]
                        r_red[vv] = sv
                    for off in [16, 8, 4, 2, 1]:
                        for vv in cutlass.range_constexpr(BV):
                            r_red[vv] = r_red[vv] + cute.arch.shuffle_sync_bfly(
                                r_red[vv], offset=off, mask=-1, mask_and_clamp=31
                            )
                    for vv in cutlass.range_constexpr(BV):
                        v_new = (r_v[vv] - r_red[vv]) * r_beta
                        ovv = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(vec_size):
                            h_new = r_h[vv * vec_size + c] + r_k[c] * v_new
                            r_h[vv * vec_size + c] = h_new
                            ovv += h_new * r_q[c]
                        r_red[vv] = ovv
                    for off in [16, 8, 4, 2, 1]:
                        for vv in cutlass.range_constexpr(BV):
                            r_red[vv] = r_red[vv] + cute.arch.shuffle_sync_bfly(
                                r_red[vv], offset=off, mask=-1, mask_and_clamp=31
                            )
                    ov_out = cutlass.Float32(0.0)
                    for vv in cutlass.range_constexpr(BV):
                        if lane == vv:
                            ov_out = r_red[vv]
                    if lane < BV:
                        o[(i_n, ct, i_hv, i_v * BV + lane)] = cutlass.BFloat16(ov_out)
                    if cutlass.const_expr(cache_intermediate_states):
                        for vv in cutlass.range_constexpr(BV):
                            for c in cutlass.range_constexpr(vec_size):
                                r_h4[c] = r_h[vv * vec_size + c]
                            inter_tile = cute.local_tile(
                                intermediate_states, (1, 1, 1, 1, vec_size), (i_n, ct, i_hv, i_v * BV + vv, lane)
                            )
                            cute.autovec_copy(r_h4, cute.coalesce(inter_tile))

            if cutlass.const_expr(not disable_state_update):
                for vv in cutlass.range_constexpr(BV):
                    h_out = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, i_v * BV + vv, lane))
                    if cutlass.const_expr(state_is_fp32):
                        for c in cutlass.range_constexpr(vec_size):
                            r_h4[c] = r_h[vv * vec_size + c]
                        cute.autovec_copy(r_h4, h_out)
                    else:
                        for c in cutlass.range_constexpr(vec_size):
                            r_h_io[c] = h0_source.element_type(r_h[vv * vec_size + c])
                        cute.autovec_copy(r_h_io, h_out)
    else:
        if warp == 0 and lane < BV:
            for i_t in cutlass.range_constexpr(T):
                o[(i_n, i_t, i_hv, i_v * BV + lane)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_conv_small_batch(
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
    intermediate_states: cute.Tensor,
    h0_indices: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    BV: cutlass.Constexpr[int],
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
    cache_intermediate_states: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    weights_in_smem: cutlass.Constexpr[bool],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // BV
    grid_size = n_indices * HV * num_v_tiles
    smem_bytes = (2 * (2 * K) + 2 * BV) * 4 + 128
    if cutlass.const_expr(weights_in_smem):
        smem_bytes = smem_bytes + 2 * 32 * (vec_size * W + 1) * 4

    gdn_conv_verify_small_batch_kernel(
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
        intermediate_states,
        h0_indices,
        vec_size,
        num_v_tiles,
        BV,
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
        cache_intermediate_states,
        save_conv_window,
        has_bias,
        fast_math,
        use_lower_bound,
        lower_bound,
        weights_in_smem,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[NWARP_SMALL * 32, 1, 1], smem=smem_bytes, stream=stream)


@cute.kernel
def gdn_conv_verify_large_batch_kernel(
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
    intermediate_states: cute.Tensor,
    h0_indices: cute.Tensor,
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
    cache_intermediate_states: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """High-occupancy 4-warp (128-thread) 3-phase streamed-ILP fused Conv1d + GDN kernel.

    Designed from NCU profiling to stay around ~60-68 regs/thread (>50% occupancy,
    0 local spills) by separating Q/K conv, cooperative V conv -> sV, and
    streamed ilp_rows=4 (only 16 state regs/thread!) GDN recurrence.
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    rows_per_warp: cutlass.Constexpr[int] = tile_v // NWARP_WS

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
    sKQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    # Tiny SMEM staging for rolled Q/K conv_state (used only by warp 0/1 at Phase 1/2).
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

        # ---- Phase 1 & 2: Parallel Conv1d + SiLU + L2Norm + scalar alpha/beta ----
        r_pq = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_pk = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_w4 = cute.make_rmem_tensor(cute.make_layout((W,), stride=(1,)), cutlass.Float32)
        rv0 = cutlass.Float32(0.0)
        rv1 = cutlass.Float32(0.0)
        rv2 = cutlass.Float32(0.0)

        if cutlass.const_expr(T == 1):
            # Full 4-warp parallel split at T=1:
            #   Warp 0: Q-conv + L2Norm + sRollQ + scalar alpha/beta
            #   Warp 1: K-conv + L2Norm + sRollK
            #   Warps 2-3 (64 threads): V-conv -> sV[0, :] + V conv_state roll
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
                    sq = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        sq += r_pq[c] * r_pq[c]
                    for off in [16, 8, 4, 2, 1]:
                        sq += cute.arch.shuffle_sync_bfly(sq, offset=off, mask=-1, mask_and_clamp=31)
                    inv_q = cute.rsqrt(sq + 1e-6, fastmath=fast_math) * scale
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
                    sk = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        sk += r_pk[c] * r_pk[c]
                    for off in [16, 8, 4, 2, 1]:
                        sk += cute.arch.shuffle_sync_bfly(sk, offset=off, mask=-1, mask_and_clamp=31)
                    inv_k = cute.rsqrt(sk + 1e-6, fastmath=fast_math)
                    for c in cutlass.range_constexpr(vec_size):
                        r_pk[c] = r_pk[c] * inv_k
                cute.autovec_copy(r_pk, cute.coalesce(cute.local_tile(sK, (1, vec_size), (0, lane))))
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
            # Stage rolled Q/K conv_state into SMEM before any CTA can overwrite conv_state_in.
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
                if i_t % NWARP_WS == warp:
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
                        sq = cutlass.Float32(0.0)
                        sk = cutlass.Float32(0.0)
                        kq = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(vec_size):
                            sq += r_pq[c] * r_pq[c]
                            sk += r_pk[c] * r_pk[c]
                            kq += r_pk[c] * r_pq[c]
                        for off in [16, 8, 4, 2, 1]:
                            sq += cute.arch.shuffle_sync_bfly(sq, offset=off, mask=-1, mask_and_clamp=31)
                            sk += cute.arch.shuffle_sync_bfly(sk, offset=off, mask=-1, mask_and_clamp=31)
                            kq += cute.arch.shuffle_sync_bfly(kq, offset=off, mask=-1, mask_and_clamp=31)
                        inv_q = cute.rsqrt(sq + 1e-6, fastmath=fast_math) * scale
                        inv_k = cute.rsqrt(sk + 1e-6, fastmath=fast_math)
                        for c in cutlass.range_constexpr(vec_size):
                            r_pq[c] = r_pq[c] * inv_q
                            r_pk[c] = r_pk[c] * inv_k
                        kq_scaled = kq * (inv_k * inv_q)
                    else:
                        kq_scaled = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(vec_size):
                            r_pq[c] = r_pq[c] * scale
                            kq_scaled += r_pk[c] * r_pq[c]
                        for off in [16, 8, 4, 2, 1]:
                            kq_scaled += cute.arch.shuffle_sync_bfly(kq_scaled, offset=off, mask=-1, mask_and_clamp=31)

                    cute.autovec_copy(r_pq, cute.coalesce(cute.local_tile(sQ, (1, vec_size), (i_t, lane))))
                    cute.autovec_copy(r_pk, cute.coalesce(cute.local_tile(sK, (1, vec_size), (i_t, lane))))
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
                        sKQ[i_t] = kq_scaled

            # Parallel FIR V-Conv1d -> sV[T, tile_v] + register-staged V conv_state roll.
            # When tile_v <= 64, use 2 threads per V-channel (all 128 threads active!).
            # Rolled values are staged in registers and written AFTER barrier() so v_half=0
            # never overwrites in-place conv_state_in while v_half=1 is still reading it.
            if cutlass.const_expr(tile_v <= 64):
                if tidx < 2 * tile_v:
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

        # Barrier guarantees all warps in this CTA have finished reading Q/K/V conv_state_in
        # AND published sQ, sK, sV, sAlpha, sBeta, sKQ (T>1), sRollQ, sRollK.
        cute.arch.barrier()

        # Commit register-staged V conv_state for the 2-thread-per-channel T>1 path (WAR-free).
        if cutlass.const_expr(T > 1 and tile_v <= 64 and write_conv_state):
            if tidx < tile_v:
                vch_w = 2 * H * K + i_hv * V + v_tile_base + tidx
                conv_state_out[cs_idx, vch_w, 0] = rv0
                conv_state_out[cs_idx, vch_w, 1] = rv1
                conv_state_out[cs_idx, vch_w, 2] = rv2

        # Commit rolled Q/K conv_state from sRollQ/sRollK (last-arrival atomic if in-place).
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

        # ---- Phase 3: Streamed ilp_rows GDN Recurrence ----
        # T==1 uses single-butterfly identity (52 regs, 73.5% DRAM); T>1 uses low-reg
        # r_red-only 2-pass recurrence (no r_sq[4] live array) to stay <=64 regs / 50% occ!
        num_chunks: cutlass.Constexpr[int] = rows_per_warp // ilp_rows
        r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_sk = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)

        if cutlass.const_expr(T == 1):
            r_sq = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)
            r_kq_t0 = cutlass.Float32(0.0)
            cute.autovec_copy(cute.local_tile(sQ, (1, vec_size), (0, lane)), r_q)
            cute.autovec_copy(cute.local_tile(sK, (1, vec_size), (0, lane)), r_k)
            for c in cutlass.range_constexpr(vec_size):
                r_kq_t0 += r_k[c] * r_q[c]
            for off in [16, 8, 4, 2, 1]:
                r_kq_t0 += cute.arch.shuffle_sync_bfly(r_kq_t0, offset=off, mask=-1, mask_and_clamp=31)
            r_alpha = sAlpha[0]
            r_beta = sBeta[0]
            need_h_upd: cutlass.Constexpr[bool] = (not disable_state_update) or cache_intermediate_states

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

                for r in cutlass.range_constexpr(ilp_rows):
                    sk0 = cutlass.Float32(0.0)
                    sk1 = cutlass.Float32(0.0)
                    sq0 = cutlass.Float32(0.0)
                    sq1 = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(0, vec_size, 2):
                        h0 = r_h[r, c]
                        h1 = r_h[r, c + 1]
                        sk0 += h0 * r_k[c]
                        sk1 += h1 * r_k[c + 1]
                        sq0 += h0 * r_q[c]
                        sq1 += h1 * r_q[c + 1]
                        if cutlass.const_expr(need_h_upd):
                            r_h[r, c] = h0 * r_alpha
                            r_h[r, c + 1] = h1 * r_alpha
                    r_sk[r] = sk0 + sk1
                    r_sq[r] = sq0 + sq1

                for off in [16, 8, 4, 2, 1]:
                    for r in cutlass.range_constexpr(ilp_rows):
                        r_sk[r] = r_sk[r] + cute.arch.shuffle_sync_bfly(r_sk[r], offset=off, mask=-1, mask_and_clamp=31)
                        r_sq[r] = r_sq[r] + cute.arch.shuffle_sync_bfly(r_sq[r], offset=off, mask=-1, mask_and_clamp=31)

                ov_out = cutlass.Float32(0.0)
                for r in cutlass.range_constexpr(ilp_rows):
                    v_new = (sV[0, v_local_base + r] - r_alpha * r_sk[r]) * r_beta
                    o_val = r_alpha * r_sq[r] + v_new * r_kq_t0
                    if lane == r:
                        ov_out = o_val
                    if cutlass.const_expr(need_h_upd):
                        for c in cutlass.range_constexpr(vec_size):
                            r_h[r, c] = r_h[r, c] + r_k[c] * v_new

                if lane < ilp_rows:
                    o[(i_n, 0, i_hv, v_base + lane)] = cutlass.BFloat16(ov_out)

                if cutlass.const_expr(cache_intermediate_states):
                    for r in cutlass.range_constexpr(ilp_rows):
                        inter_tile = cute.local_tile(
                            intermediate_states, (1, 1, 1, 1, vec_size), (i_n, 0, i_hv, v_base + r, lane)
                        )
                        cute.autovec_copy(cute.slice_(r_h, (r, None)), cute.coalesce(inter_tile))

                if cutlass.const_expr(not disable_state_update):
                    for r in cutlass.range_constexpr(ilp_rows):
                        h_out = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                        if cutlass.const_expr(state_is_fp32):
                            cute.autovec_copy(cute.slice_(r_h, (r, None)), h_out)
                        else:
                            for c in cutlass.range_constexpr(vec_size):
                                r_h_io[c] = h0_source.element_type(r_h[r, c])
                            cute.autovec_copy(r_h_io, h_out)
        else:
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

                for i_t in cutlass.range(T, unroll=1):
                    cute.autovec_copy(cute.local_tile(sK, (1, vec_size), (i_t, lane)), r_k)
                    r_alpha = sAlpha[i_t]
                    r_beta = sBeta[i_t]

                    for r in cutlass.range_constexpr(ilp_rows):
                        acc0 = cutlass.Float32(0.0)
                        acc1 = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(0, vec_size, 2):
                            h0 = r_h[r, c]
                            h1 = r_h[r, c + 1]
                            acc0 += h0 * r_k[c]
                            acc1 += h1 * r_k[c + 1]
                            r_h[r, c] = h0 * r_alpha
                            r_h[r, c + 1] = h1 * r_alpha
                        r_sk[r] = acc0 + acc1

                    for off in [16, 8, 4, 2, 1]:
                        for r in cutlass.range_constexpr(ilp_rows):
                            r_sk[r] = r_sk[r] + cute.arch.shuffle_sync_bfly(r_sk[r], offset=off, mask=-1, mask_and_clamp=31)

                    cute.autovec_copy(cute.local_tile(sQ, (1, vec_size), (i_t, lane)), r_q)
                    for r in cutlass.range_constexpr(ilp_rows):
                        v_new = (sV[i_t, v_local_base + r] - r_alpha * r_sk[r]) * r_beta
                        o0 = cutlass.Float32(0.0)
                        o1 = cutlass.Float32(0.0)
                        for c in cutlass.range_constexpr(0, vec_size, 2):
                            h0 = r_h[r, c] + r_k[c] * v_new
                            h1 = r_h[r, c + 1] + r_k[c + 1] * v_new
                            r_h[r, c] = h0
                            r_h[r, c + 1] = h1
                            o0 += h0 * r_q[c]
                            o1 += h1 * r_q[c + 1]
                        r_sk[r] = o0 + o1

                    for off in [16, 8, 4, 2, 1]:
                        for r in cutlass.range_constexpr(ilp_rows):
                            r_sk[r] = r_sk[r] + cute.arch.shuffle_sync_bfly(r_sk[r], offset=off, mask=-1, mask_and_clamp=31)

                    ov_out = cutlass.Float32(0.0)
                    for r in cutlass.range_constexpr(ilp_rows):
                        if lane == r:
                            ov_out = r_sk[r]
                    if lane < ilp_rows:
                        o[(i_n, i_t, i_hv, v_base + lane)] = cutlass.BFloat16(ov_out)

                    if cutlass.const_expr(cache_intermediate_states):
                        for r in cutlass.range_constexpr(ilp_rows):
                            inter_tile = cute.local_tile(
                                intermediate_states, (1, 1, 1, 1, vec_size), (i_n, i_t, i_hv, v_base + r, lane)
                            )
                            cute.autovec_copy(cute.slice_(r_h, (r, None)), cute.coalesce(inter_tile))

                if cutlass.const_expr(not disable_state_update):
                    for r in cutlass.range_constexpr(ilp_rows):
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
def _run_gdn_conv_large_batch(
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
    intermediate_states: cute.Tensor,
    h0_indices: cute.Tensor,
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
    cache_intermediate_states: cutlass.Constexpr[bool],
    save_conv_window: cutlass.Constexpr[bool],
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
    smem_bytes = 2 * 4 * T * (K + 8) + 4 * T * (tile_v + 4) + 3 * 4 * T + 2 * 4 * K * (W - 1) + 256

    gdn_conv_verify_large_batch_kernel(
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
        intermediate_states,
        h0_indices,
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
        cache_intermediate_states,
        save_conv_window,
        has_bias,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[NWARP_WS * 32, 1, 1], smem=smem_bytes, stream=stream)


def _get_compiled_conv_kernel(
    *,
    variant: str,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    D: int,
    bv_or_ilp: int,
    tile_v: int,
    state_dtype: torch.dtype,
    g_dtype: torch.dtype,
    b_dtype: torch.dtype,
    scale: float,
    use_qk_l2norm: bool,
    use_gate_in_kernel: bool,
    has_dt_bias: bool,
    apply_beta_sigmoid: bool,
    allow_neg_eigval: bool,
    disable_state_update: bool,
    write_conv_state: bool,
    conv_state_inplace: bool,
    cache_intermediate_states: bool,
    save_conv_window: bool,
    has_bias: bool,
    softplus_beta: float,
    softplus_threshold: float,
    use_lower_bound: bool,
    lower_bound: float,
    weights_in_smem: bool,
    dyn_mixed_stride: bool,
    opt_level: int = 3,
    fast_math: bool = True,
):
    cache = _compiled_small_kernels if variant == "small_batch" else _compiled_large_kernels
    key = (
        T,
        H,
        HV,
        K,
        V,
        D,
        bv_or_ilp,
        tile_v,
        state_dtype,
        g_dtype,
        b_dtype,
        scale,
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        write_conv_state,
        conv_state_inplace,
        cache_intermediate_states,
        save_conv_window,
        has_bias,
        softplus_beta,
        softplus_threshold,
        use_lower_bound,
        lower_bound,
        weights_in_smem,
        dyn_mixed_stride,
        opt_level,
        fast_math,
    )
    compiled = cache.get(key)
    if compiled is not None:
        return compiled

    dev = "cuda"
    vec_size = K // 32
    mock_n = 2
    mock_pool = 2
    mixed_qkv = torch.zeros(mock_n * T, D, dtype=torch.bfloat16, device=dev)
    conv_weight = torch.zeros(D, WCONV, dtype=torch.float32, device=dev)
    conv_bias = torch.zeros(D, dtype=torch.float32, device=dev)
    conv_state_in = torch.zeros(mock_pool, D, WCONV - 1, dtype=torch.float32, device=dev)
    conv_state_out = torch.zeros(mock_pool, D, WCONV - 1, dtype=torch.float32, device=dev)
    conv_state_indices = torch.zeros(mock_n, dtype=torch.int32, device=dev)
    qk_arrival_counters = torch.zeros(mock_n * H, dtype=torch.int32, device=dev)
    if save_conv_window:
        inter_conv_window = torch.zeros(mock_pool, T, D, WCONV - 1, dtype=torch.float32, device=dev)
        inter_cw_t = dl_compact_dyn0(inter_conv_window)
    else:
        inter_conv_window = torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev)
        inter_cw_t = dl_static(inter_conv_window)
    inter_state_indices = torch.zeros(mock_n, dtype=torch.int32, device=dev)
    h0_source = torch.zeros(mock_pool, HV, V, K, dtype=state_dtype, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    g_in = torch.zeros(mock_n, T, HV, dtype=g_dtype, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.float32, device=dev)
    b_in = torch.zeros(mock_n, T, HV, dtype=b_dtype, device=dev)
    o = torch.zeros(mock_n, T, HV, V, dtype=torch.bfloat16, device=dev)
    if cache_intermediate_states:
        inter_states = torch.zeros(mock_n, T, HV, V, K, dtype=torch.float32, device=dev)
        inter_st_t = dl_compact_dyn0(inter_states)
    else:
        inter_states = torch.empty(1, 1, 1, 1, 1, dtype=torch.float32, device=dev)
        inter_st_t = dl_static(inter_states)
    h0_indices = torch.zeros(mock_n, dtype=torch.int32, device=dev)

    mixed_t = dl_dyn_leading(mixed_qkv, leading_dim=1) if dyn_mixed_stride else dl_compact_dyn0(mixed_qkv)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    if variant == "small_batch":
        compiled = cute.compile(
            _run_gdn_conv_small_batch,
            mixed_t,
            dl_static(conv_weight),
            dl_static(conv_bias),
            dl_compact_dyn0(conv_state_in),
            dl_compact_dyn0(conv_state_out),
            dl_dyn_1d(conv_state_indices),
            dl_dyn_1d(qk_arrival_counters),
            inter_cw_t,
            dl_dyn_1d(inter_state_indices),
            dl_compact_dyn0(h0_source),
            dl_static(A_log),
            dl_compact_dyn0(g_in),
            dl_static(dt_bias),
            dl_compact_dyn0(b_in),
            dl_compact_dyn0(o),
            inter_st_t,
            dl_dyn_1d(h0_indices),
            vec_size=vec_size,
            BV=bv_or_ilp,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            scale=scale,
            HV=HV,
            T=T,
            H=H,
            K=K,
            V=V,
            W=WCONV,
            use_qk_l2norm=use_qk_l2norm,
            use_gate_in_kernel=use_gate_in_kernel,
            has_dt_bias=has_dt_bias,
            apply_beta_sigmoid=apply_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            disable_state_update=disable_state_update,
            write_conv_state=write_conv_state,
            conv_state_inplace=conv_state_inplace,
            cache_intermediate_states=cache_intermediate_states,
            save_conv_window=save_conv_window,
            has_bias=has_bias,
            fast_math=fast_math,
            use_lower_bound=use_lower_bound,
            lower_bound=lower_bound,
            weights_in_smem=weights_in_smem,
            state_is_fp32=state_dtype == torch.float32,
            stream=stream,
            options=f"--enable-tvm-ffi --opt-level {opt_level}",
        )
    else:
        compiled = cute.compile(
            _run_gdn_conv_large_batch,
            mixed_t,
            dl_static(conv_weight),
            dl_static(conv_bias),
            dl_compact_dyn0(conv_state_in),
            dl_compact_dyn0(conv_state_out),
            dl_dyn_1d(conv_state_indices),
            dl_dyn_1d(qk_arrival_counters),
            inter_cw_t,
            dl_dyn_1d(inter_state_indices),
            dl_compact_dyn0(h0_source),
            dl_static(A_log),
            dl_compact_dyn0(g_in),
            dl_static(dt_bias),
            dl_compact_dyn0(b_in),
            dl_compact_dyn0(o),
            inter_st_t,
            dl_dyn_1d(h0_indices),
            vec_size=vec_size,
            ilp_rows=bv_or_ilp,
            tile_v=tile_v,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            scale=scale,
            HV=HV,
            T=T,
            H=H,
            K=K,
            V=V,
            W=WCONV,
            use_qk_l2norm=use_qk_l2norm,
            use_gate_in_kernel=use_gate_in_kernel,
            has_dt_bias=has_dt_bias,
            apply_beta_sigmoid=apply_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            disable_state_update=disable_state_update,
            write_conv_state=write_conv_state,
            conv_state_inplace=conv_state_inplace,
            cache_intermediate_states=cache_intermediate_states,
            save_conv_window=save_conv_window,
            has_bias=has_bias,
            fast_math=fast_math,
            use_lower_bound=use_lower_bound,
            lower_bound=lower_bound,
            state_is_fp32=state_dtype == torch.float32,
            stream=stream,
            options=f"--enable-tvm-ffi --opt-level {opt_level}",
        )
    cache[key] = compiled
    return compiled


def gdn_conv_decode_mtp_verify(
    mixed_qkv: torch.Tensor,  # [N*T, D] bf16
    conv_weight: torch.Tensor,  # [D, 4] fp32
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,  # [lines, D, 3] fp32
    conv_state_indices: torch.Tensor | None,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    ssm_states: torch.Tensor,  # [slots, HV, V, K] fp32/bf16/fp16
    cache_indices: torch.Tensor | None = None,
    intermediate_conv_window: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    intermediate_states_buffer: torch.Tensor | None = None,
    conv_state_out: torch.Tensor | None = None,
    disable_conv_state_update: bool = False,
    disable_state_update: bool = True,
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
    variant: str = "auto",
    bv: int = -1,
    bvw: int = -1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Short-Conv1d (k=4, SiLU) + L2Norm + SM90 GDN MTP verify/decode."""
    validate_cuda_tensor(mixed_qkv, "mixed_qkv")
    validate_cuda_tensor(conv_weight, "conv_weight")
    validate_cuda_tensor(conv_state, "conv_state")
    H, HV, K, V = int(num_q_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    validate_head_geometry(H, HV, K, V)

    if T <= 0 or T > 8:
        raise ValueError(f"T must be in 1..8, got {T}")
    if mixed_qkv.ndim != 2:
        raise ValueError(f"mixed_qkv must be 2D [N*T, D], got {tuple(mixed_qkv.shape)}")
    seq_len, D = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    if seq_len % T != 0:
        raise ValueError(f"mixed_qkv rows {seq_len} must be divisible by T={T}")
    expected_d = 2 * H * K + HV * V
    if expected_d != D:
        raise ValueError(f"mixed_qkv dim {D} != 2*H*K + HV*V = {expected_d}")
    N = seq_len // T
    if mixed_qkv.dtype != torch.bfloat16:
        mixed_qkv = mixed_qkv.to(dtype=torch.bfloat16)
    dyn_mixed_stride = not mixed_qkv.is_contiguous()
    if dyn_mixed_stride and (mixed_qkv.stride(-1) != 1 or mixed_qkv.data_ptr() % 16 != 0):
        mixed_qkv = mixed_qkv.contiguous()
        dyn_mixed_stride = False

    if tuple(conv_weight.shape) != (D, WCONV):
        raise ValueError(f"conv_weight shape must be {(D, WCONV)}, got {tuple(conv_weight.shape)}")
    if conv_weight.dtype != torch.float32:
        conv_weight = conv_weight.to(dtype=torch.float32)
    conv_weight = conv_weight if conv_weight.is_contiguous() else conv_weight.contiguous()

    if conv_state.ndim != 3 or tuple(conv_state.shape[1:]) != (D, WCONV - 1):
        raise ValueError(f"conv_state shape must be [lines, {D}, {WCONV - 1}], got {tuple(conv_state.shape)}")
    if conv_state.dtype != torch.float32:
        raise TypeError(f"conv_state must be float32, got {conv_state.dtype}")
    if not conv_state.is_contiguous():
        raise ValueError("conv_state must be contiguous")
    lines = int(conv_state.shape[0])

    write_conv_state = not disable_conv_state_update
    if conv_state_out is not None:
        if disable_conv_state_update:
            raise ValueError("Cannot pass conv_state_out when disable_conv_state_update=True")
        if tuple(conv_state_out.shape) != tuple(conv_state.shape) or conv_state_out.dtype != torch.float32:
            raise ValueError("conv_state_out must match conv_state shape and float32 dtype")
        if not conv_state_out.is_contiguous():
            raise ValueError("conv_state_out must be contiguous")
        conv_state_inplace = conv_state_out.data_ptr() == conv_state.data_ptr()
        conv_out_t = conv_state_out
    else:
        conv_state_inplace = True
        conv_out_t = conv_state

    has_bias = conv_bias is not None
    if has_bias:
        if conv_bias.shape != (D,):
            raise ValueError(f"conv_bias shape must be ({D},), got {tuple(conv_bias.shape)}")
        conv_bias_t = conv_bias.to(dtype=torch.float32) if conv_bias.dtype != torch.float32 else conv_bias
        conv_bias_t = conv_bias_t if conv_bias_t.is_contiguous() else conv_bias_t.contiguous()
    else:
        conv_bias_t = get_zero_1d(D, mixed_qkv.device)

    use_gate_in_kernel = A_log is not None
    if use_gate_in_kernel:
        raw_g = a if a is not None else g
        if raw_g is None:
            raise ValueError("Provide `a` (or `g`) when A_log is supplied")
        A_log_t = normalize_head_vector(A_log, hv=HV, name="A_log", device=mixed_qkv.device)
        has_dt_bias = dt_bias is not None
        dt_bias_t = (
            normalize_head_vector(dt_bias, hv=HV, name="dt_bias", device=mixed_qkv.device)
            if has_dt_bias
            else get_zero_1d(HV, mixed_qkv.device)
        )
    else:
        raw_g = g if g is not None else a
        if raw_g is None:
            raise ValueError("Provide precomputed log-decay `g` or fused `A_log` + `a`")
        A_log_t = get_zero_1d(HV, mixed_qkv.device)
        has_dt_bias = False
        dt_bias_t = get_zero_1d(HV, mixed_qkv.device)
    g_t = normalize_scalar_gate_tensor(raw_g, n=N, t=T, hv=HV, name="g/a", device=mixed_qkv.device)

    if b is not None and beta is not None:
        raise ValueError("Supply either precomputed `beta` or logit `b`, not both")
    if b is not None:
        raw_b = b
        do_beta_sigmoid = True if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
    elif beta is not None:
        raw_b = beta
        do_beta_sigmoid = False if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
    else:
        raise ValueError("Provide either `beta` or logit `b`")
    b_t = normalize_scalar_gate_tensor(raw_b, n=N, t=T, hv=HV, name="beta/b", device=mixed_qkv.device)

    h0_source, slots = normalize_state_source(ssm_states, hv=HV, k=K, v=V, device=mixed_qkv.device)
    conv_idx = normalize_state_indices(conv_state_indices, n=N, pool_size=lines, device=mixed_qkv.device)
    cache_idx = normalize_state_indices(cache_indices, n=N, pool_size=slots, device=mixed_qkv.device)

    save_conv_window = intermediate_conv_window is not None
    if save_conv_window:
        if intermediate_conv_window.dtype != torch.float32 or not intermediate_conv_window.is_contiguous():
            raise ValueError("intermediate_conv_window must be contiguous float32")
        if tuple(intermediate_conv_window.shape[1:]) != (T, D, WCONV - 1):
            raise ValueError(
                f"intermediate_conv_window trailing shape must be {(T, D, WCONV - 1)}, "
                f"got {tuple(intermediate_conv_window.shape)}"
            )
        inter_cw_t = intermediate_conv_window
        inter_idx = normalize_state_indices(
            intermediate_state_indices,
            n=N,
            pool_size=int(intermediate_conv_window.shape[0]),
            device=mixed_qkv.device,
        )
    else:
        inter_cw_t = get_dummy_tensor((1, 1, 1, 1), mixed_qkv.device, torch.float32)
        inter_idx = conv_idx

    cache_inter = intermediate_states_buffer is not None
    if cache_inter:
        if intermediate_states_buffer.dtype != torch.float32 or not intermediate_states_buffer.is_contiguous():
            raise ValueError("intermediate_states_buffer must be contiguous float32")
        if tuple(intermediate_states_buffer.shape) != (N, T, HV, V, K):
            raise ValueError(
                f"intermediate_states_buffer shape must be {(N, T, HV, V, K)}, got {tuple(intermediate_states_buffer.shape)}"
            )
        inter_st_t = intermediate_states_buffer
    else:
        inter_st_t = get_dummy_tensor((1, 1, 1, 1, 1), mixed_qkv.device, torch.float32)

    o = prepare_output_tensor(mixed_qkv, out, (N, T, HV, V), dtype=torch.bfloat16)
    scale_val = float(K**-0.5) if scale is None else float(scale)
    if scale_val <= 0:
        raise ValueError(f"scale must be positive, got {scale_val}")

    work_units = N * HV
    if variant == "auto":
        # For large/medium MTP (T>=2, wu>=192, V%64==0) without intermediate state snapshots,
        # route directly to Hopper SM90 XOR-swizzled WY Tensor-Core kernel (1.18x-1.27x faster!).
        if T >= 2 and work_units >= 192 and V % 64 == 0 and bvw <= 0 and bv <= 0 and not cache_inter:
            from cula.ops.gdn.decode.mtp_kvbuffer import gdn_conv_decode_mtp_kvbuffer

            return gdn_conv_decode_mtp_kvbuffer(
                mixed_qkv,
                conv_weight,
                conv_bias,
                conv_state,
                conv_state_indices,
                g=g,
                beta=beta,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                intermediate_conv_window=intermediate_conv_window,
                intermediate_state_indices=intermediate_state_indices,
                conv_state_out=conv_state_out,
                disable_conv_state_update=disable_conv_state_update,
                disable_state_update=disable_state_update,
                d_buffer=None,
                k_buffer=None,
                g_buffer=None,
                scale=scale,
                T=T,
                num_q_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                apply_beta_sigmoid=apply_beta_sigmoid,
                allow_neg_eigval=allow_neg_eigval,
                softplus_beta=softplus_beta,
                softplus_threshold=softplus_threshold,
                lower_bound=lower_bound,
                out=o,
            )
        # 4-warp 3-phase streamed large_batch has ~54 regs/thr (>50% occupancy) and
        # wins from N*HV >= 128 (or any T>=8); small_batch 2-warp pipeline excels at tiny N=1..2.
        if work_units >= 128 or (T >= 8 and work_units >= 32):
            variant = "large_batch"
        else:
            variant = "small_batch"

    if variant == "large_batch":
        if bvw > 0:
            tile_v = NWARP_WS * bvw
        else:
            if work_units <= 64:
                tile_v = 16
            elif work_units <= 256:
                tile_v = 32
            elif work_units >= 1536 and T >= 2 and V >= 128:
                tile_v = 128
            else:
                tile_v = 64
        tile_v = min(tile_v, V, 128)
        while tile_v > 8 and V % tile_v != 0:
            tile_v //= 2
        if tile_v < 8 or V % tile_v != 0 or tile_v % NWARP_WS != 0:
            raise ValueError(f"large_batch requires V divisible by tile_v={tile_v} (multiple of 4), got V={V}")
        rows_per_warp = tile_v // NWARP_WS
        ilp_rows = 4 if rows_per_warp % 4 == 0 else (2 if rows_per_warp % 2 == 0 else 1)
        bv_or_ilp = ilp_rows
        wis = False
    elif variant == "small_batch":
        if bv <= 0:
            if work_units <= 32 and V % 8 == 0:
                bv = 8
            elif V % 16 == 0:
                bv = 16
            elif V % 8 == 0:
                bv = 8
            else:
                bv = 32
        if not (1 <= bv <= 32) or V % bv != 0:
            raise ValueError(f"small_batch requires 1<=bv<=32 and V%bv==0; got V={V}, bv={bv}")
        bv_or_ilp = bv
        tile_v = bv
        wis = (work_units >= 256) and (bv >= 16)
    else:
        raise ValueError(f"Unknown variant {variant!r}; expected 'auto', 'small_batch', or 'large_batch'")

    qk_counters = (
        get_qk_arrival_counters(mixed_qkv.device, N, H)
        if (write_conv_state and conv_state_inplace)
        else get_zero_1d(1, mixed_qkv.device, torch.int32)
    )
    use_lb = lower_bound is not None
    lb_val = 0.0 if lower_bound is None else float(lower_bound)

    compiled = _get_compiled_conv_kernel(
        variant=variant,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        D=D,
        bv_or_ilp=bv_or_ilp,
        tile_v=tile_v,
        state_dtype=h0_source.dtype,
        g_dtype=g_t.dtype,
        b_dtype=b_t.dtype,
        scale=scale_val,
        use_qk_l2norm=bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel=use_gate_in_kernel,
        has_dt_bias=has_dt_bias,
        apply_beta_sigmoid=do_beta_sigmoid,
        allow_neg_eigval=bool(allow_neg_eigval),
        disable_state_update=bool(disable_state_update),
        write_conv_state=write_conv_state,
        conv_state_inplace=conv_state_inplace,
        cache_intermediate_states=cache_inter,
        save_conv_window=save_conv_window,
        has_bias=has_bias,
        softplus_beta=float(softplus_beta),
        softplus_threshold=float(softplus_threshold),
        use_lower_bound=use_lb,
        lower_bound=lb_val,
        weights_in_smem=wis,
        dyn_mixed_stride=dyn_mixed_stride,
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
        inter_st_t,
        cache_idx,
        get_cached_stream(mixed_qkv.device),
    )
    return o
