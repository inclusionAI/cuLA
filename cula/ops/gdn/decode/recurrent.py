# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 CuTe DSL Gated DeltaNet (GDN) Single-Token, Packed, and MTP Decode.

Implements scalar-decay Gated DeltaNet recurrence on paged ``[pool_size, HV, V, K]``
(``vk``) or ``[pool_size, HV, K, V]`` (``kv``) state pools with native arbitrary
GVA (including non-power-of-two 3:1 GVA ``H=16, HV=48`` and TP=2/4/8 slices
``HV=24/12/6`` — zero ``repeat_interleave``).

Per-token recurrence in FP32 registers (decay-first, matching FLA ``gated_delta_rule``):
    alpha_t = exp(g_t)                              # per-head SCALAR decay!
    S      <- alpha_t * S                           # scalar multiply on [V, K]
    s       = S @ k_norm                            # warp butterfly reduce over K
    v_new   = beta_t * (v_t - s)                    # delta rule
    S      <- S + outer(v_new, k_norm)              # rank-1 update
    o_t     = S @ (q_norm * scale)                  # warp butterfly reduce over K

Three SM90 kernels + auto-dispatch (all 0-Spill, high-occupancy):
  1. ``gdn_decode_t1_fast_kernel`` (4 warps = 128 threads/CTA, 0 SMEM, 0 CTA barriers):
     Streams ``ilp_rows=4`` (or 2) V-rows per warp in <=56 regs/thread -> 60-85%+
     occupancy on Hopper SM90 (breaking the 32-CTA/SM 50% cap of 1-warp CTAs!).
     Saturates H20 HBM3 bandwidth across N=1..256.
  2. ``gdn_mtp_recurrent_vk_kernel`` (1 warp = 32 threads/CTA, 0 SMEM):
     Register-resident state for ultra-small batch MTP (N*HV <= 192), ``BV <= 16``.
  3. ``gdn_mtp_recurrent_ws_kernel`` (4 warps = 128 threads/CTA, parallel token prep):
     All 4 warps compute q/k L2Norm + scalar alpha/beta in parallel across T tokens
     (1 token/warp at T=4) while overlapping state DRAM prefetch, then stream
     ``ilp_rows=4`` V-rows with <=60 regs/thread and optional coalesced SMEM output.
"""

from __future__ import annotations

import logging

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from cula.ops.gdn.decode.common import (
    canonicalize_state_layout,
    dl_compact_dyn0,
    dl_dyn_1d,
    dl_dyn_leading,
    dl_static,
    get_cached_stream,
    get_dummy_tensor,
    get_num_sms,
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

logger = logging.getLogger(__name__)

_compiled_t1_kernels: dict[tuple, object] = {}
_compiled_vk_kernels: dict[tuple, object] = {}
_compiled_ws_kernels: dict[tuple, object] = {}
_compiled_wytc_kernels: dict[tuple, object] = {}
_compiled_kv_kernels: dict[tuple, object] = {}

_WS_TILE_V_CHOICES = (8, 16, 32, 64)
_WS_WORK_UNIT_THRESHOLD = 192


@cute.jit
def _compute_scalar_alpha_beta_with_g(
    g_raw,
    b_raw,
    r_exp_A,
    r_dt_bias,
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
):
    """Compute scalar decay ``alpha = exp(g_log)``, update gate ``beta``, and ``g_log``."""
    g_val = cutlass.Float32(g_raw)
    if cutlass.const_expr(use_gate_in_kernel):
        x = g_val
        if cutlass.const_expr(has_dt_bias):
            x = x + r_dt_bias
        if cutlass.const_expr(use_lower_bound):
            sig = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-r_exp_A * x, fastmath=fast_math))
            g_log = lower_bound * sig
        else:
            beta_x = softplus_beta * x
            sp_x = x
            if beta_x <= softplus_threshold:
                sp_x = (cutlass.Float32(1.0) / softplus_beta) * cute.log(
                    cutlass.Float32(1.0) + cute.exp(beta_x, fastmath=fast_math),
                    fastmath=fast_math,
                )
            g_log = -r_exp_A * sp_x
        alpha = cute.exp(g_log, fastmath=fast_math)
    else:
        g_log = g_val
        alpha = cute.exp(g_log, fastmath=fast_math)

    beta = cutlass.Float32(b_raw)
    if cutlass.const_expr(apply_beta_sigmoid):
        beta = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-beta, fastmath=fast_math))
        if cutlass.const_expr(allow_neg_eigval):
            beta = beta * cutlass.Float32(2.0)

    return alpha, beta, g_log


@cute.jit
def _compute_scalar_alpha_beta(
    g_raw,
    b_raw,
    r_exp_A,
    r_dt_bias,
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
):
    """Compute scalar decay ``alpha = exp(g)`` and scalar update gate ``beta``."""
    alpha, beta, _ = _compute_scalar_alpha_beta_with_g(
        g_raw,
        b_raw,
        r_exp_A,
        r_dt_bias,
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
    return alpha, beta


@cute.kernel
def gdn_decode_t1_fast_kernel(
    h0_source: cute.Tensor,  # [pool_size, HV, V, K] fp32 / bf16 / fp16
    A_log: cute.Tensor,  # [HV] fp32
    g_in: cute.Tensor,  # [N, 1, HV] fp32/bf16
    dt_bias: cute.Tensor,  # [HV] fp32
    q: cute.Tensor,  # [N, 1, H, K] bf16
    k: cute.Tensor,  # [N, 1, H, K] bf16
    v: cute.Tensor,  # [N, 1, HV, V] bf16
    b_in: cute.Tensor,  # [N, 1, HV] fp32/bf16
    o: cute.Tensor,  # [N, 1, HV, V] bf16
    h0_indices: cute.Tensor,  # [N] int32
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """High-occupancy multi-warp (0-SMEM, 0-barrier) SM90 single-token GDN decode.

    Each warp streams ``rows_per_warp`` V-rows in ``ilp_rows`` (2 or 4) chunks so
    register count stays <= 56 regs/thread -> 62.5% - 100% occupancy on Hopper SM90.
    Zero CTA barriers; q/k (512B) hit L1 across warps; state rows use 128-bit float4.
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    rows_per_warp: cutlass.Constexpr[int] = tile_v // num_warps
    num_chunks: cutlass.Constexpr[int] = rows_per_warp // ilp_rows

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    cache_idx = h0_indices[i_n]
    v_warp_base = i_v * tile_v + warp_idx * rows_per_warp

    if cache_idx >= 0 and cache_idx < pool_size:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_qbf = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)
        r_kbf = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)
        r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        r_vbf = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.BFloat16)
        r_red = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)

        # Prefetch first chunk of state rows right away to hide DRAM latency behind q/k L2Norm.
        for r in cutlass.range_constexpr(ilp_rows):
            h_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_warp_base + r, lane))
            if cutlass.const_expr(state_is_fp32):
                cute.autovec_copy(h_tile, cute.slice_(r_h, (r, None)))
            else:
                cute.autovec_copy(h_tile, r_h_io)
                for c in cutlass.range_constexpr(vec_size):
                    r_h[r, c] = cutlass.Float32(r_h_io[c])

        # Load q, k (L1-resident across warps) + L2Norm + k·q + scalar alpha/beta.
        cute.autovec_copy(cute.local_tile(q, (1, 1, 1, vec_size), (i_n, 0, i_h, lane)), r_qbf)
        cute.autovec_copy(cute.local_tile(k, (1, 1, 1, vec_size), (i_n, 0, i_h, lane)), r_kbf)
        for c in cutlass.range_constexpr(vec_size):
            r_q[c] = cutlass.Float32(r_qbf[c])
            r_k[c] = cutlass.Float32(r_kbf[c])

        if cutlass.const_expr(use_qk_l2norm):
            sq = cutlass.Float32(0.0)
            sk = cutlass.Float32(0.0)
            kq = cutlass.Float32(0.0)
            for c in cutlass.range_constexpr(vec_size):
                sq += r_q[c] * r_q[c]
                sk += r_k[c] * r_k[c]
                kq += r_k[c] * r_q[c]
            for off in [16, 8, 4, 2, 1]:
                sq += cute.arch.shuffle_sync_bfly(sq, offset=off, mask=-1, mask_and_clamp=31)
                sk += cute.arch.shuffle_sync_bfly(sk, offset=off, mask=-1, mask_and_clamp=31)
                kq += cute.arch.shuffle_sync_bfly(kq, offset=off, mask=-1, mask_and_clamp=31)
            inv_q = cute.rsqrt(sq + 1e-6, fastmath=fast_math) * scale
            inv_k = cute.rsqrt(sk + 1e-6, fastmath=fast_math)
            for c in cutlass.range_constexpr(vec_size):
                r_q[c] = r_q[c] * inv_q
                r_k[c] = r_k[c] * inv_k
            r_kq = kq * (inv_k * inv_q)
        else:
            kq = cutlass.Float32(0.0)
            for c in cutlass.range_constexpr(vec_size):
                r_q[c] = r_q[c] * scale
                kq += r_k[c] * r_q[c]
            for off in [16, 8, 4, 2, 1]:
                kq += cute.arch.shuffle_sync_bfly(kq, offset=off, mask=-1, mask_and_clamp=31)
            r_kq = kq

        r_alpha, r_beta = _compute_scalar_alpha_beta(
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

        # Stream V-row chunks of size ilp_rows with single-butterfly algebraic identity:
        #   o = alpha*(S@q) + v_new*(k·q), cutting warp-shuffle depth in HALF!
        r_sq = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)
        for chunk in cutlass.range_constexpr(num_chunks):
            v_base = v_warp_base + chunk * ilp_rows
            if cutlass.const_expr(chunk > 0):
                for r in cutlass.range_constexpr(ilp_rows):
                    h_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                    if cutlass.const_expr(state_is_fp32):
                        cute.autovec_copy(h_tile, cute.slice_(r_h, (r, None)))
                    else:
                        cute.autovec_copy(h_tile, r_h_io)
                        for c in cutlass.range_constexpr(vec_size):
                            r_h[r, c] = cutlass.Float32(r_h_io[c])

            for r in cutlass.range_constexpr(ilp_rows):
                r_vbf[r] = v[i_n, 0, i_hv, v_base + r]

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
                    if cutlass.const_expr(not disable_state_update):
                        r_h[r, c] = h0 * r_alpha
                        r_h[r, c + 1] = h1 * r_alpha
                r_red[r] = sk0 + sk1
                r_sq[r] = sq0 + sq1

            for off in [16, 8, 4, 2, 1]:
                for r in cutlass.range_constexpr(ilp_rows):
                    r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(r_red[r], offset=off, mask=-1, mask_and_clamp=31)
                    r_sq[r] = r_sq[r] + cute.arch.shuffle_sync_bfly(r_sq[r], offset=off, mask=-1, mask_and_clamp=31)

            ov_out = cutlass.Float32(0.0)
            for r in cutlass.range_constexpr(ilp_rows):
                v_new = (cutlass.Float32(r_vbf[r]) - r_alpha * r_red[r]) * r_beta
                o_val = r_alpha * r_sq[r] + v_new * r_kq
                if lane == r:
                    ov_out = o_val
                if cutlass.const_expr(not disable_state_update):
                    for c in cutlass.range_constexpr(vec_size):
                        r_h[r, c] = r_h[r, c] + r_k[c] * v_new

            if lane < ilp_rows:
                o[(i_n, 0, i_hv, v_base + lane)] = cutlass.BFloat16(ov_out)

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
        if lane < rows_per_warp:
            o[(i_n, 0, i_hv, v_warp_base + lane)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_decode_t1_fast(
    h0_source: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_size = n_indices * HV * num_v_tiles
    gdn_decode_t1_fast_kernel(
        h0_source,
        A_log,
        g_in,
        dt_bias,
        q,
        k,
        v,
        b_in,
        o,
        h0_indices,
        vec_size,
        num_v_tiles,
        tile_v,
        ilp_rows,
        num_warps,
        softplus_beta,
        softplus_threshold,
        scale,
        HV,
        H,
        K,
        V,
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(
        grid=(grid_size, 1, 1),
        block=[num_warps * 32, 1, 1],
        smem=0,
        stream=stream,
    )


@cute.kernel
def gdn_mtp_recurrent_vk_kernel(
    h0_source: cute.Tensor,  # [pool_size, HV, V, K] fp32 / bf16 / fp16
    A_log: cute.Tensor,  # [HV] fp32
    g_in: cute.Tensor,  # [N, T, HV] fp32/bf16
    dt_bias: cute.Tensor,  # [HV] fp32
    q: cute.Tensor,  # [N, T, H, K] bf16
    k: cute.Tensor,  # [N, T, H, K] bf16
    v: cute.Tensor,  # [N, T, HV, V] bf16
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
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    cache_intermediate_states: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """Single-warp (32-thread), zero-SMEM register-resident SM90 GDN decode/MTP kernel."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    cache_idx = h0_indices[i_n]
    v_tile_base = i_v * BV

    if cache_idx >= 0 and cache_idx < pool_size:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        r_h = cute.make_rmem_tensor(cute.make_layout((BV * vec_size,), stride=(1,)), cutlass.Float32)
        r_h4 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_red = cute.make_rmem_tensor(cute.make_layout((BV,), stride=(1,)), cutlass.Float32)

        r_qbf = [cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16) for _ in range(2)]
        r_kbf = [cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16) for _ in range(2)]
        r_vbf = [cute.make_rmem_tensor(cute.make_layout((BV,), stride=(1,)), cutlass.BFloat16) for _ in range(2)]
        r_gbuf = [cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.Float32) for _ in range(2)]
        r_bbuf = [cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), cutlass.Float32) for _ in range(2)]

        for vv in cutlass.range_constexpr(BV):
            v_global = v_tile_base + vv
            h_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_global, lane))
            if cutlass.const_expr(state_is_fp32):
                cute.autovec_copy(h_tile, r_h4)
                for c in cutlass.range_constexpr(vec_size):
                    r_h[vv * vec_size + c] = r_h4[c]
            else:
                cute.autovec_copy(h_tile, r_h_io)
                for c in cutlass.range_constexpr(vec_size):
                    r_h[vv * vec_size + c] = cutlass.Float32(r_h_io[c])

        cute.autovec_copy(cute.local_tile(q, (1, 1, 1, vec_size), (i_n, 0, i_h, lane)), r_qbf[0])
        cute.autovec_copy(cute.local_tile(k, (1, 1, 1, vec_size), (i_n, 0, i_h, lane)), r_kbf[0])
        cute.autovec_copy(cute.local_tile(v, (1, 1, 1, BV), (i_n, 0, i_hv, i_v)), r_vbf[0])
        r_gbuf[0][0] = cutlass.Float32(g_in[i_n, 0, i_hv])
        r_bbuf[0][0] = cutlass.Float32(b_in[i_n, 0, i_hv])

        for i_t in cutlass.range_constexpr(T):
            cur = i_t % 2
            if cutlass.const_expr(i_t + 1 < T):
                nxt = (i_t + 1) % 2
                cute.autovec_copy(cute.local_tile(q, (1, 1, 1, vec_size), (i_n, i_t + 1, i_h, lane)), r_qbf[nxt])
                cute.autovec_copy(cute.local_tile(k, (1, 1, 1, vec_size), (i_n, i_t + 1, i_h, lane)), r_kbf[nxt])
                cute.autovec_copy(cute.local_tile(v, (1, 1, 1, BV), (i_n, i_t + 1, i_hv, i_v)), r_vbf[nxt])
                r_gbuf[nxt][0] = cutlass.Float32(g_in[i_n, i_t + 1, i_hv])
                r_bbuf[nxt][0] = cutlass.Float32(b_in[i_n, i_t + 1, i_hv])

            for c in cutlass.range_constexpr(vec_size):
                r_q[c] = cutlass.Float32(r_qbf[cur][c])
                r_k[c] = cutlass.Float32(r_kbf[cur][c])

            if cutlass.const_expr(use_qk_l2norm):
                sum_q = cutlass.Float32(0.0)
                sum_k = cutlass.Float32(0.0)
                for c in cutlass.range_constexpr(vec_size):
                    sum_q += r_q[c] * r_q[c]
                    sum_k += r_k[c] * r_k[c]
                for off in [16, 8, 4, 2, 1]:
                    sum_q += cute.arch.shuffle_sync_bfly(sum_q, offset=off, mask=-1, mask_and_clamp=31)
                    sum_k += cute.arch.shuffle_sync_bfly(sum_k, offset=off, mask=-1, mask_and_clamp=31)
                inv_q = cute.rsqrt(sum_q + 1e-6, fastmath=fast_math) * scale
                inv_k = cute.rsqrt(sum_k + 1e-6, fastmath=fast_math)
                for c in cutlass.range_constexpr(vec_size):
                    r_q[c] = r_q[c] * inv_q
                    r_k[c] = r_k[c] * inv_k
            else:
                for c in cutlass.range_constexpr(vec_size):
                    r_q[c] = r_q[c] * scale

            r_alpha, r_beta = _compute_scalar_alpha_beta(
                r_gbuf[cur][0],
                r_bbuf[cur][0],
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

            for vv in cutlass.range_constexpr(BV):
                sv = cutlass.Float32(0.0)
                for c in cutlass.range_constexpr(vec_size):
                    h_dec = r_h[vv * vec_size + c] * r_alpha
                    r_h[vv * vec_size + c] = h_dec
                    sv += h_dec * r_k[c]
                r_red[vv] = sv
            for off in [16, 8, 4, 2, 1]:
                for vv in cutlass.range_constexpr(BV):
                    r_red[vv] = r_red[vv] + cute.arch.shuffle_sync_bfly(r_red[vv], offset=off, mask=-1, mask_and_clamp=31)

            for vv in cutlass.range_constexpr(BV):
                v_new = (cutlass.Float32(r_vbf[cur][vv]) - r_red[vv]) * r_beta
                ovv = cutlass.Float32(0.0)
                for c in cutlass.range_constexpr(vec_size):
                    h_new = r_h[vv * vec_size + c] + r_k[c] * v_new
                    r_h[vv * vec_size + c] = h_new
                    ovv += h_new * r_q[c]
                r_red[vv] = ovv
            for off in [16, 8, 4, 2, 1]:
                for vv in cutlass.range_constexpr(BV):
                    r_red[vv] = r_red[vv] + cute.arch.shuffle_sync_bfly(r_red[vv], offset=off, mask=-1, mask_and_clamp=31)

            ov_out = cutlass.Float32(0.0)
            for vv in cutlass.range_constexpr(BV):
                if lane == vv:
                    ov_out = r_red[vv]
            if lane < BV:
                o[(i_n, i_t, i_hv, v_tile_base + lane)] = cutlass.BFloat16(ov_out)

            if cutlass.const_expr(cache_intermediate_states):
                for vv in cutlass.range_constexpr(BV):
                    for c in cutlass.range_constexpr(vec_size):
                        r_h4[c] = r_h[vv * vec_size + c]
                    inter_tile = cute.local_tile(
                        intermediate_states,
                        (1, 1, 1, 1, vec_size),
                        (i_n, i_t, i_hv, v_tile_base + vv, lane),
                    )
                    cute.autovec_copy(r_h4, cute.coalesce(inter_tile))

        if cutlass.const_expr(not disable_state_update):
            for vv in cutlass.range_constexpr(BV):
                v_global = v_tile_base + vv
                h_out = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_global, lane))
                if cutlass.const_expr(state_is_fp32):
                    for c in cutlass.range_constexpr(vec_size):
                        r_h4[c] = r_h[vv * vec_size + c]
                    cute.autovec_copy(r_h4, h_out)
                else:
                    for c in cutlass.range_constexpr(vec_size):
                        r_h_io[c] = h0_source.element_type(r_h[vv * vec_size + c])
                    cute.autovec_copy(r_h_io, h_out)
    else:
        if lane < BV:
            for i_t in cutlass.range_constexpr(T):
                o[(i_n, i_t, i_hv, v_tile_base + lane)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_mtp_recurrent_vk(
    h0_source: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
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
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    cache_intermediate_states: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // BV
    grid_size = n_indices * HV * num_v_tiles

    gdn_mtp_recurrent_vk_kernel(
        h0_source,
        A_log,
        g_in,
        dt_bias,
        q,
        k,
        v,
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
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        cache_intermediate_states,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(
        grid=(grid_size, 1, 1),
        block=[32, 1, 1],
        smem=0,
        stream=stream,
    )


@cute.kernel
def gdn_mtp_recurrent_ws_kernel(
    h0_source: cute.Tensor,  # [pool_size, HV, V, K] fp32 / bf16 / fp16
    intermediate_states: cute.Tensor,  # [N, T, HV, V, K] fp32
    u_states: cute.Tensor,  # [u_slots, T, HV, V] fp32 (when cache_u_tuples)
    k_states: cute.Tensor,  # [u_slots, T, HV, K] fp32 (when cache_u_tuples)
    g_states: cute.Tensor,  # [u_slots, T, HV] fp32 (when cache_u_tuples)
    inter_indices: cute.Tensor,  # [N] int32 (when cache_u_tuples)
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    ilp_rows: cutlass.Constexpr[int],
    use_smem_v: cutlass.Constexpr[bool],
    cache_intermediate_states: cutlass.Constexpr[bool],
    cache_u_tuples: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """4-warp (128-thread) parallel-token-prep SM90 GDN MTP kernel.

    All 4 warps issue their first state-row prefetch immediately, then compute
    q/k L2Norm + scalar alpha/beta in parallel across tokens (i_t % 4 == warp_idx),
    eliminating the serial Warp-0 barrier stall observed in NCU baseline profiling.
    When ``cache_u_tuples`` is enabled, writes lossless FP32 ``(u, k, g)`` tuples
    for rank-1 replay (64x smaller VRAM than full ``[N, T, HV, V, K]`` snapshots).
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_groups: cutlass.Constexpr[int] = 4

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    cache_idx = h0_indices[i_n]
    u_pool_size = u_states.layout.shape[0]
    u_idx = i_n
    if cutlass.const_expr(cache_u_tuples):
        u_idx = inter_indices[i_n]

    smem = smem_allocator()
    sQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 8, 1)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 8, 1)), 16)
    sAlpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,)), 16)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,)), 16)
    if cutlass.const_expr(use_smem_v):
        sVdata = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, tile_v), stride=(tile_v, 1)), 16)
        sOutput = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((T, tile_v), stride=(tile_v, 1)), 16)

    if cache_idx >= 0 and cache_idx < pool_size:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        k_start = lane * vec_size
        rows_per_group: cutlass.Constexpr[int] = tile_v // num_groups

        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        r_q_bf16 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)
        r_k_bf16 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)

        # Phase 1a: ALL 4 warps prefetch their first ilp_rows of state so DRAM
        # latency overlaps with the parallel q/k L2Norm below.
        v_pf_base = i_v * tile_v + warp_idx * rows_per_group
        for r in cutlass.range_constexpr(ilp_rows):
            pf_tile = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_pf_base + r, lane))
            if cutlass.const_expr(state_is_fp32):
                cute.autovec_copy(pf_tile, cute.slice_(r_h, (r, None)))
            else:
                cute.autovec_copy(pf_tile, r_h_io)
                for c in cutlass.range_constexpr(vec_size):
                    r_h[r, c] = cutlass.Float32(r_h_io[c])

        # Phase 1b: Parallel token prep across all 4 warps (i_t % 4 == warp_idx).
        for i_t in cutlass.range_constexpr(T):
            if i_t % num_groups == warp_idx:
                cute.autovec_copy(cute.local_tile(q, (1, 1, 1, vec_size), (i_n, i_t, i_h, lane)), r_q_bf16)
                cute.autovec_copy(cute.local_tile(k, (1, 1, 1, vec_size), (i_n, i_t, i_h, lane)), r_k_bf16)
                for c in cutlass.range_constexpr(vec_size):
                    r_q[c] = cutlass.Float32(r_q_bf16[c])
                    r_k[c] = cutlass.Float32(r_k_bf16[c])

                if cutlass.const_expr(use_qk_l2norm):
                    sum_q = cutlass.Float32(0.0)
                    sum_k = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        sum_q += r_q[c] * r_q[c]
                        sum_k += r_k[c] * r_k[c]
                    for off in [16, 8, 4, 2, 1]:
                        sum_q += cute.arch.shuffle_sync_bfly(sum_q, offset=off, mask=-1, mask_and_clamp=31)
                        sum_k += cute.arch.shuffle_sync_bfly(sum_k, offset=off, mask=-1, mask_and_clamp=31)
                    inv_q = cute.rsqrt(sum_q + 1e-6, fastmath=fast_math) * scale
                    inv_k = cute.rsqrt(sum_k + 1e-6, fastmath=fast_math)
                    for c in cutlass.range_constexpr(vec_size):
                        r_q[c] = r_q[c] * inv_q
                        r_k[c] = r_k[c] * inv_k
                else:
                    for c in cutlass.range_constexpr(vec_size):
                        r_q[c] = r_q[c] * scale

                for c in cutlass.range_constexpr(vec_size):
                    sQ[(i_t, k_start + c)] = r_q[c]
                    sK[(i_t, k_start + c)] = r_k[c]

                if cutlass.const_expr(cache_u_tuples):
                    if i_v == 0 and u_idx >= 0 and u_idx < u_pool_size:
                        k_out_tile = cute.local_tile(k_states, (1, 1, 1, vec_size), (u_idx, i_t, i_hv, lane))
                        cute.autovec_copy(r_k, cute.coalesce(k_out_tile))

                if lane == 0:
                    alpha_t, beta_t, g_log_t = _compute_scalar_alpha_beta_with_g(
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
                    sAlpha[i_t] = alpha_t
                    sBeta[i_t] = beta_t
                    if cutlass.const_expr(cache_u_tuples):
                        if i_v == 0 and u_idx >= 0 and u_idx < u_pool_size:
                            g_states[(u_idx, i_t, i_hv)] = g_log_t

            if cutlass.const_expr(use_smem_v):
                if tidx < tile_v:
                    sVdata[(i_t, tidx)] = cutlass.Float32(v[i_n, i_t, i_hv, i_v * tile_v + tidx])

        cute.arch.barrier()

        # Phase 2: All 4 warps run low-register (<=56 regs -> 56% occ) ILP-batched recurrence.
        # Pass 1 computes S@k independently of h*=alpha (zero MUL->FMA stall), and Pass 2
        # loads sQ only after sK is consumed so live register pressure stays minimal.
        num_chunks: cutlass.Constexpr[int] = rows_per_group // ilp_rows
        r_red = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)

        for chunk in cutlass.range_constexpr(num_chunks):
            v_base = i_v * tile_v + warp_idx * rows_per_group + chunk * ilp_rows

            if cutlass.const_expr(chunk > 0):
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
                    r_red[r] = acc0 + acc1

                for off in [16, 8, 4, 2, 1]:
                    for r in cutlass.range_constexpr(ilp_rows):
                        r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(r_red[r], offset=off, mask=-1, mask_and_clamp=31)

                cute.autovec_copy(cute.local_tile(sQ, (1, vec_size), (i_t, lane)), r_q)
                u_out = cutlass.Float32(0.0)
                for r in cutlass.range_constexpr(ilp_rows):
                    if cutlass.const_expr(use_smem_v):
                        rv = sVdata[(i_t, v_base - i_v * tile_v + r)]
                    else:
                        rv = cutlass.Float32(v[i_n, i_t, i_hv, v_base + r])
                    v_new = (rv - r_alpha * r_red[r]) * r_beta
                    if cutlass.const_expr(cache_u_tuples):
                        if lane == r:
                            u_out = v_new
                    o0 = cutlass.Float32(0.0)
                    o1 = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(0, vec_size, 2):
                        h0 = r_h[r, c] + r_k[c] * v_new
                        h1 = r_h[r, c + 1] + r_k[c + 1] * v_new
                        r_h[r, c] = h0
                        r_h[r, c + 1] = h1
                        o0 += h0 * r_q[c]
                        o1 += h1 * r_q[c + 1]
                    r_red[r] = o0 + o1

                if cutlass.const_expr(cache_u_tuples):
                    if u_idx >= 0 and u_idx < u_pool_size and lane < ilp_rows:
                        u_states[(u_idx, i_t, i_hv, v_base + lane)] = u_out

                for off in [16, 8, 4, 2, 1]:
                    for r in cutlass.range_constexpr(ilp_rows):
                        r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(r_red[r], offset=off, mask=-1, mask_and_clamp=31)

                if cutlass.const_expr(use_smem_v):
                    if lane == 0:
                        for r in cutlass.range_constexpr(ilp_rows):
                            sOutput[(i_t, v_base - i_v * tile_v + r)] = cutlass.BFloat16(r_red[r])
                else:
                    ov_out = cutlass.Float32(0.0)
                    for r in cutlass.range_constexpr(ilp_rows):
                        if lane == r:
                            ov_out = r_red[r]
                    if lane < ilp_rows:
                        o[(i_n, i_t, i_hv, v_base + lane)] = cutlass.BFloat16(ov_out)

                if cutlass.const_expr(cache_intermediate_states):
                    for r in cutlass.range_constexpr(ilp_rows):
                        inter_tile = cute.local_tile(
                            intermediate_states,
                            (1, 1, 1, 1, vec_size),
                            (i_n, i_t, i_hv, v_base + r, lane),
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

        if cutlass.const_expr(use_smem_v):
            cute.arch.barrier()
            v_tile_base = i_v * tile_v
            for i_t in cutlass.range_constexpr(T):
                if tidx < tile_v:
                    o[(i_n, i_t, i_hv, v_tile_base + tidx)] = sOutput[(i_t, tidx)]
    else:
        v_tile_base = i_v * tile_v
        if tidx < tile_v:
            for i_t in cutlass.range_constexpr(T):
                o[(i_n, i_t, i_hv, v_tile_base + tidx)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_mtp_recurrent_ws(
    h0_source: cute.Tensor,
    intermediate_states: cute.Tensor,
    u_states: cute.Tensor,
    k_states: cute.Tensor,
    g_states: cute.Tensor,
    inter_indices: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    vec_size: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    ilp_rows: cutlass.Constexpr[int],
    use_smem_v: cutlass.Constexpr[bool],
    cache_intermediate_states: cutlass.Constexpr[bool],
    cache_u_tuples: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_size = n_indices * HV * num_v_tiles

    smem_bytes = 2 * 4 * T * (K + 8) + 2 * 4 * T + 128
    if cutlass.const_expr(use_smem_v):
        smem_bytes += (4 + 2) * T * tile_v + 64

    gdn_mtp_recurrent_ws_kernel(
        h0_source,
        intermediate_states,
        u_states,
        k_states,
        g_states,
        inter_indices,
        vec_size,
        num_v_tiles,
        tile_v,
        A_log,
        g_in,
        dt_bias,
        q,
        k,
        v,
        b_in,
        o,
        h0_indices,
        softplus_beta,
        softplus_threshold,
        scale,
        HV,
        T,
        H,
        K,
        V,
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        ilp_rows,
        use_smem_v,
        cache_intermediate_states,
        cache_u_tuples,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(
        grid=(grid_size, 1, 1),
        block=[128, 1, 1],
        smem=smem_bytes,
        stream=stream,
    )


@cute.kernel
def gdn_mtp_recurrent_kv_kernel(
    h0_source: cute.Tensor,  # [pool_size, HV, K, V] fp32 / bf16 / fp16 (V-contiguous!)
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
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
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
):
    """High-occupancy 4-warp Split-K native ``kv`` (``[pool_size, HV, K, V]``) GDN kernel.

    Each CTA has 4 warps (128 threads) owning ``BV = 32`` contiguous V columns and
    splitting ``K`` across the 4 warps (``BK = K // 4 = 32`` for K=128):
      - Statically indexed ``r_h[BK]`` (32 regs) -> ZERO local spills, ~52 regs/thr, >56% occ;
      - 100% coalesced 128B loads/stores along V across 32 lanes;
      - ZERO warp shuffles inside the T-step recurrence (pure sequential FMA + 4-float SMEM sum).
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    BK: cutlass.Constexpr[int] = K // num_warps

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    cache_idx = h0_indices[i_n]
    v_col = i_v * BV + lane
    k_warp_base = warp_idx * BK

    smem = smem_allocator()
    sQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 4, 1)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 4, 1)), 16)
    sAlpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sRedHK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 32), stride=(33, 1)), 16)
    sRedHQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 32), stride=(33, 1)), 16)

    if cache_idx >= 0 and cache_idx < pool_size:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        # Load BK (=32 for K=128) state rows into statically-indexed FP32 registers (0 spill!).
        r_h = cute.make_rmem_tensor(cute.make_layout((BK,), stride=(1,)), cutlass.Float32)
        if v_col < V:
            for kk in cutlass.range_constexpr(BK):
                r_h[kk] = cutlass.Float32(h0_source[cache_idx, i_hv, k_warp_base + kk, v_col])

        # Parallel token prep across all 4 warps (i_t % 4 == warp_idx).
        k_chunks: cutlass.Constexpr[int] = K // 32
        for i_t in cutlass.range_constexpr(T):
            if i_t % num_warps == warp_idx:
                sum_q = cutlass.Float32(0.0)
                sum_k = cutlass.Float32(0.0)
                for kc in cutlass.range_constexpr(k_chunks):
                    k_idx = kc * 32 + lane
                    qv = cutlass.Float32(q[i_n, i_t, i_h, k_idx])
                    kv = cutlass.Float32(k[i_n, i_t, i_h, k_idx])
                    sQ[i_t, k_idx] = qv
                    sK[i_t, k_idx] = kv
                    sum_q += qv * qv
                    sum_k += kv * kv
                if cutlass.const_expr(use_qk_l2norm):
                    for off in [16, 8, 4, 2, 1]:
                        sum_q += cute.arch.shuffle_sync_bfly(sum_q, offset=off, mask=-1, mask_and_clamp=31)
                        sum_k += cute.arch.shuffle_sync_bfly(sum_k, offset=off, mask=-1, mask_and_clamp=31)
                    inv_q = cute.rsqrt(sum_q + 1e-6, fastmath=fast_math) * scale
                    inv_k = cute.rsqrt(sum_k + 1e-6, fastmath=fast_math)
                    for kc in cutlass.range_constexpr(k_chunks):
                        k_idx = kc * 32 + lane
                        sQ[i_t, k_idx] = sQ[i_t, k_idx] * inv_q
                        sK[i_t, k_idx] = sK[i_t, k_idx] * inv_k
                else:
                    for kc in cutlass.range_constexpr(k_chunks):
                        k_idx = kc * 32 + lane
                        sQ[i_t, k_idx] = sQ[i_t, k_idx] * scale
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

        cute.arch.barrier()

        # Phase 2: ZERO-SHUFFLE split-K recurrence (32 static FMAs + 2-barrier double-buffered SMEM reduce).
        for i_t in cutlass.range(T, unroll=1):
            r_alpha = sAlpha[i_t]
            r_beta = sBeta[i_t]
            part_hk = cutlass.Float32(0.0)
            if v_col < V:
                for kk in cutlass.range_constexpr(BK):
                    h_dec = r_h[kk] * r_alpha
                    r_h[kk] = h_dec
                    part_hk += h_dec * sK[i_t, k_warp_base + kk]
            sRedHK[warp_idx, lane] = part_hk
            cute.arch.barrier()

            part_hq = cutlass.Float32(0.0)
            if v_col < V:
                dot_hk = sRedHK[0, lane] + sRedHK[1, lane] + sRedHK[2, lane] + sRedHK[3, lane]
                v_new = (cutlass.Float32(v[i_n, i_t, i_hv, v_col]) - dot_hk) * r_beta
                for kk in cutlass.range_constexpr(BK):
                    h_new = r_h[kk] + sK[i_t, k_warp_base + kk] * v_new
                    r_h[kk] = h_new
                    part_hq += h_new * sQ[i_t, k_warp_base + kk]
            sRedHQ[warp_idx, lane] = part_hq
            cute.arch.barrier()

            if warp_idx == 0 and v_col < V:
                dot_hq = sRedHQ[0, lane] + sRedHQ[1, lane] + sRedHQ[2, lane] + sRedHQ[3, lane]
                o[i_n, i_t, i_hv, v_col] = cutlass.BFloat16(dot_hq)

        if cutlass.const_expr(not disable_state_update):
            if v_col < V:
                for kk in cutlass.range_constexpr(BK):
                    h0_source[cache_idx, i_hv, k_warp_base + kk, v_col] = h0_source.element_type(r_h[kk])
    else:
        if warp_idx == 0 and v_col < V:
            for i_t in cutlass.range_constexpr(T):
                o[i_n, i_t, i_hv, v_col] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_mtp_recurrent_kv(
    h0_source: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    BV: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = (V + BV - 1) // BV
    grid_size = n_indices * HV * num_v_tiles
    smem_bytes = 2 * 4 * T * (K + 4) + 2 * 4 * T + 2 * 4 * 4 * 33 + 128
    gdn_mtp_recurrent_kv_kernel(
        h0_source,
        A_log,
        g_in,
        dt_bias,
        q,
        k,
        v,
        b_in,
        o,
        h0_indices,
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
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        fast_math,
        use_lower_bound,
        lower_bound,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


def _select_t1_fast_config(work_units: int, v_dim: int, num_sms: int) -> tuple[int, int, int]:
    """Select (tile_v, ilp_rows, num_warps) for high-occupancy 0-SMEM T=1 decode."""
    # Goal: >= 8 warps/SM even at N=1, and >= 48-64 warps/SM with coarse V-tiles at large N.
    if work_units <= 64:
        tile_v, ilp_rows, num_warps = 16, 2, 4
    elif work_units <= 256:
        tile_v, ilp_rows, num_warps = 32, 4, 4
    else:
        tile_v, ilp_rows, num_warps = 64, 4, 4

    tile_v = min(tile_v, v_dim)
    while tile_v > 8 and v_dim % tile_v != 0:
        tile_v //= 2
    if tile_v < 16:
        num_warps = 2
        ilp_rows = 2
    elif (tile_v // num_warps) % ilp_rows != 0:
        ilp_rows = 2
    return tile_v, ilp_rows, num_warps


def _select_vk_bv(work_units: int, v_dim: int, num_sms: int, t: int = 1) -> int:
    """Select BV in {8, 16} for 1-warp small-batch MTP (capped at 16 to avoid 232-reg cliff)."""
    if v_dim % 8 == 0 and work_units * (v_dim // 16) < num_sms * 12:
        return 8
    if v_dim % 16 == 0:
        return 16
    return 8


def _select_ws_config(n: int, hv: int, v_dim: int, t: int) -> tuple[int, int, bool]:
    work_units = n * hv
    if work_units <= 64:
        tile_v, ilp_rows, use_smem_v = 16, 2, False
    elif work_units <= 1024:
        tile_v, ilp_rows, use_smem_v = 32, 4, False
    else:
        tile_v, ilp_rows, use_smem_v = 64, 4, True

    tile_v = min(tile_v, v_dim)
    while tile_v > _WS_TILE_V_CHOICES[0] and v_dim % tile_v != 0:
        tile_v //= 2
    if ilp_rows == 4 and tile_v % 16 != 0:
        ilp_rows = 2
    return tile_v, ilp_rows, use_smem_v


def _get_compiled_t1_kernel(
    *,
    H: int,
    HV: int,
    K: int,
    V: int,
    tile_v: int,
    ilp_rows: int,
    num_warps: int,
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
    softplus_beta: float,
    softplus_threshold: float,
    use_lower_bound: bool,
    lower_bound: float,
    dyn_stride: bool,
    opt_level: int = 3,
    fast_math: bool = True,
):
    key = (
        H,
        HV,
        K,
        V,
        tile_v,
        ilp_rows,
        num_warps,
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
        softplus_beta,
        softplus_threshold,
        use_lower_bound,
        lower_bound,
        dyn_stride,
        opt_level,
        fast_math,
    )
    compiled = _compiled_t1_kernels.get(key)
    if compiled is not None:
        return compiled

    dev = "cuda"
    vec_size = K // 32
    mn, mp = 2, 2
    q = torch.zeros(mn, 1, H, K, dtype=torch.bfloat16, device=dev)
    k = torch.zeros(mn, 1, H, K, dtype=torch.bfloat16, device=dev)
    v = torch.zeros(mn, 1, HV, V, dtype=torch.bfloat16, device=dev)
    g_in = torch.zeros(mn, 1, HV, dtype=g_dtype, device=dev)
    b_in = torch.zeros(mn, 1, HV, dtype=b_dtype, device=dev)
    o = torch.zeros(mn, 1, HV, V, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.float32, device=dev)
    h0_source = torch.zeros(mp, HV, V, K, dtype=state_dtype, device=dev)
    h0_indices = torch.zeros(mn, dtype=torch.int32, device=dev)

    if dyn_stride:
        q_t = dl_dyn_leading(q, leading_dim=3)
        k_t = dl_dyn_leading(k, leading_dim=3)
        v_t = dl_dyn_leading(v, leading_dim=3)
    else:
        q_t = dl_compact_dyn0(q)
        k_t = dl_compact_dyn0(k)
        v_t = dl_compact_dyn0(v)

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        _run_gdn_decode_t1_fast,
        dl_compact_dyn0(h0_source),
        dl_static(A_log),
        dl_compact_dyn0(g_in),
        dl_static(dt_bias),
        q_t,
        k_t,
        v_t,
        dl_compact_dyn0(b_in),
        dl_compact_dyn0(o),
        dl_dyn_1d(h0_indices),
        vec_size=vec_size,
        tile_v=tile_v,
        ilp_rows=ilp_rows,
        num_warps=num_warps,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        scale=scale,
        HV=HV,
        H=H,
        K=K,
        V=V,
        use_qk_l2norm=use_qk_l2norm,
        use_gate_in_kernel=use_gate_in_kernel,
        has_dt_bias=has_dt_bias,
        apply_beta_sigmoid=apply_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        disable_state_update=disable_state_update,
        fast_math=fast_math,
        use_lower_bound=use_lower_bound,
        lower_bound=lower_bound,
        state_is_fp32=state_dtype == torch.float32,
        stream=stream,
        options=f"--enable-tvm-ffi --opt-level {opt_level}",
    )
    _compiled_t1_kernels[key] = compiled
    return compiled


def _get_compiled_vk_kernel(
    *,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    BV: int,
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
    cache_intermediate_states: bool,
    softplus_beta: float,
    softplus_threshold: float,
    use_lower_bound: bool,
    lower_bound: float,
    dyn_stride: bool,
    opt_level: int = 3,
    fast_math: bool = True,
):
    key = (
        T,
        H,
        HV,
        K,
        V,
        BV,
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
        cache_intermediate_states,
        softplus_beta,
        softplus_threshold,
        use_lower_bound,
        lower_bound,
        dyn_stride,
        opt_level,
        fast_math,
    )
    compiled = _compiled_vk_kernels.get(key)
    if compiled is not None:
        return compiled

    dev = "cuda"
    vec_size = K // 32
    mock_n = 2
    mock_pool = 2
    q = torch.zeros(mock_n, T, H, K, dtype=torch.bfloat16, device=dev)
    k = torch.zeros(mock_n, T, H, K, dtype=torch.bfloat16, device=dev)
    v = torch.zeros(mock_n, T, HV, V, dtype=torch.bfloat16, device=dev)
    g_in = torch.zeros(mock_n, T, HV, dtype=g_dtype, device=dev)
    b_in = torch.zeros(mock_n, T, HV, dtype=b_dtype, device=dev)
    o = torch.zeros(mock_n, T, HV, V, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.float32, device=dev)
    h0_source = torch.zeros(mock_pool, HV, V, K, dtype=state_dtype, device=dev)
    h0_indices = torch.zeros(mock_n, dtype=torch.int32, device=dev)
    if cache_intermediate_states:
        inter = torch.zeros(mock_n, T, HV, V, K, dtype=torch.float32, device=dev)
        inter_t = dl_compact_dyn0(inter)
    else:
        inter = torch.empty(1, 1, 1, 1, 1, dtype=torch.float32, device=dev)
        inter_t = dl_static(inter)

    if dyn_stride:
        q_t = dl_dyn_leading(q, leading_dim=3)
        k_t = dl_dyn_leading(k, leading_dim=3)
        v_t = dl_dyn_leading(v, leading_dim=3)
    else:
        q_t = dl_compact_dyn0(q)
        k_t = dl_compact_dyn0(k)
        v_t = dl_compact_dyn0(v)

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        _run_gdn_mtp_recurrent_vk,
        dl_compact_dyn0(h0_source),
        dl_static(A_log),
        dl_compact_dyn0(g_in),
        dl_static(dt_bias),
        q_t,
        k_t,
        v_t,
        dl_compact_dyn0(b_in),
        dl_compact_dyn0(o),
        inter_t,
        dl_dyn_1d(h0_indices),
        vec_size=vec_size,
        BV=BV,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        scale=scale,
        HV=HV,
        T=T,
        H=H,
        K=K,
        V=V,
        use_qk_l2norm=use_qk_l2norm,
        use_gate_in_kernel=use_gate_in_kernel,
        has_dt_bias=has_dt_bias,
        apply_beta_sigmoid=apply_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        disable_state_update=disable_state_update,
        cache_intermediate_states=cache_intermediate_states,
        fast_math=fast_math,
        use_lower_bound=use_lower_bound,
        lower_bound=lower_bound,
        state_is_fp32=state_dtype == torch.float32,
        stream=stream,
        options=f"--enable-tvm-ffi --opt-level {opt_level}",
    )
    _compiled_vk_kernels[key] = compiled
    return compiled


def _get_compiled_ws_kernel(
    *,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    tile_v: int,
    ilp_rows: int,
    use_smem_v: bool,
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
    cache_intermediate_states: bool,
    cache_u_tuples: bool,
    softplus_beta: float,
    softplus_threshold: float,
    use_lower_bound: bool,
    lower_bound: float,
    dyn_stride: bool,
    opt_level: int = 3,
    fast_math: bool = True,
):
    key = (
        T,
        H,
        HV,
        K,
        V,
        tile_v,
        ilp_rows,
        use_smem_v,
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
        cache_intermediate_states,
        cache_u_tuples,
        softplus_beta,
        softplus_threshold,
        use_lower_bound,
        lower_bound,
        dyn_stride,
        opt_level,
        fast_math,
    )
    compiled = _compiled_ws_kernels.get(key)
    if compiled is not None:
        return compiled

    dev = "cuda"
    vec_size = K // 32
    mock_n = 2
    mock_pool = 2
    q = torch.zeros(mock_n, T, H, K, dtype=torch.bfloat16, device=dev)
    k = torch.zeros(mock_n, T, H, K, dtype=torch.bfloat16, device=dev)
    v = torch.zeros(mock_n, T, HV, V, dtype=torch.bfloat16, device=dev)
    g_in = torch.zeros(mock_n, T, HV, dtype=g_dtype, device=dev)
    b_in = torch.zeros(mock_n, T, HV, dtype=b_dtype, device=dev)
    o = torch.zeros(mock_n, T, HV, V, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.float32, device=dev)
    h0_source = torch.zeros(mock_pool, HV, V, K, dtype=state_dtype, device=dev)
    h0_indices = torch.zeros(mock_n, dtype=torch.int32, device=dev)
    if cache_intermediate_states:
        inter = torch.zeros(mock_n, T, HV, V, K, dtype=torch.float32, device=dev)
        inter_t = dl_compact_dyn0(inter)
    else:
        inter = torch.empty(1, 1, 1, 1, 1, dtype=torch.float32, device=dev)
        inter_t = dl_static(inter)

    if cache_u_tuples:
        u_buf = torch.zeros(mock_pool, T, HV, V, dtype=torch.float32, device=dev)
        k_buf = torch.zeros(mock_pool, T, HV, K, dtype=torch.float32, device=dev)
        g_buf = torch.zeros(mock_pool, T, HV, dtype=torch.float32, device=dev)
        u_t = dl_compact_dyn0(u_buf)
        k_t_buf = dl_compact_dyn0(k_buf)
        g_t_buf = dl_compact_dyn0(g_buf)
        inter_idx_t = dl_dyn_1d(torch.zeros(mock_n, dtype=torch.int32, device=dev))
    else:
        u_t = dl_static(torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev))
        k_t_buf = dl_static(torch.empty(1, 1, 1, 1, dtype=torch.float32, device=dev))
        g_t_buf = dl_static(torch.empty(1, 1, 1, dtype=torch.float32, device=dev))
        inter_idx_t = dl_static(torch.empty(1, dtype=torch.int32, device=dev))

    if dyn_stride:
        q_t = dl_dyn_leading(q, leading_dim=3)
        k_t = dl_dyn_leading(k, leading_dim=3)
        v_t = dl_dyn_leading(v, leading_dim=3)
    else:
        q_t = dl_compact_dyn0(q)
        k_t = dl_compact_dyn0(k)
        v_t = dl_compact_dyn0(v)

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        _run_gdn_mtp_recurrent_ws,
        dl_compact_dyn0(h0_source),
        inter_t,
        u_t,
        k_t_buf,
        g_t_buf,
        inter_idx_t,
        dl_static(A_log),
        dl_compact_dyn0(g_in),
        dl_static(dt_bias),
        q_t,
        k_t,
        v_t,
        dl_compact_dyn0(b_in),
        dl_compact_dyn0(o),
        dl_dyn_1d(h0_indices),
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        scale=scale,
        HV=HV,
        T=T,
        H=H,
        K=K,
        V=V,
        tile_v=tile_v,
        vec_size=vec_size,
        use_qk_l2norm=use_qk_l2norm,
        use_gate_in_kernel=use_gate_in_kernel,
        has_dt_bias=has_dt_bias,
        apply_beta_sigmoid=apply_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        disable_state_update=disable_state_update,
        ilp_rows=ilp_rows,
        use_smem_v=use_smem_v,
        cache_intermediate_states=cache_intermediate_states,
        cache_u_tuples=cache_u_tuples,
        fast_math=fast_math,
        use_lower_bound=use_lower_bound,
        lower_bound=lower_bound,
        state_is_fp32=state_dtype == torch.float32,
        stream=stream,
        options=f"--enable-tvm-ffi --opt-level {opt_level}",
    )
    _compiled_ws_kernels[key] = compiled
    return compiled


def _get_compiled_kv_kernel(
    *,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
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
    softplus_beta: float,
    softplus_threshold: float,
    use_lower_bound: bool,
    lower_bound: float,
    dyn_stride: bool,
    opt_level: int = 3,
    fast_math: bool = True,
):
    key = (
        T,
        H,
        HV,
        K,
        V,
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
        softplus_beta,
        softplus_threshold,
        use_lower_bound,
        lower_bound,
        dyn_stride,
        opt_level,
        fast_math,
    )
    compiled = _compiled_kv_kernels.get(key)
    if compiled is not None:
        return compiled
    dev = "cuda"
    mn, mp = 2, 2
    q = torch.zeros(mn, T, H, K, dtype=torch.bfloat16, device=dev)
    k = torch.zeros(mn, T, H, K, dtype=torch.bfloat16, device=dev)
    v = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
    g_in = torch.zeros(mn, T, HV, dtype=g_dtype, device=dev)
    b_in = torch.zeros(mn, T, HV, dtype=b_dtype, device=dev)
    o = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.float32, device=dev)
    h0_source = torch.zeros(mp, HV, K, V, dtype=state_dtype, device=dev)
    h0_indices = torch.zeros(mn, dtype=torch.int32, device=dev)
    q_t = dl_dyn_leading(q, leading_dim=3) if dyn_stride else dl_compact_dyn0(q)
    k_t = dl_dyn_leading(k, leading_dim=3) if dyn_stride else dl_compact_dyn0(k)
    v_t = dl_dyn_leading(v, leading_dim=3) if dyn_stride else dl_compact_dyn0(v)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        _run_gdn_mtp_recurrent_kv,
        dl_compact_dyn0(h0_source),
        dl_static(A_log),
        dl_compact_dyn0(g_in),
        dl_static(dt_bias),
        q_t,
        k_t,
        v_t,
        dl_compact_dyn0(b_in),
        dl_compact_dyn0(o),
        dl_dyn_1d(h0_indices),
        BV=32,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        scale=scale,
        HV=HV,
        T=T,
        H=H,
        K=K,
        V=V,
        use_qk_l2norm=use_qk_l2norm,
        use_gate_in_kernel=use_gate_in_kernel,
        has_dt_bias=has_dt_bias,
        apply_beta_sigmoid=apply_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        disable_state_update=disable_state_update,
        fast_math=fast_math,
        use_lower_bound=use_lower_bound,
        lower_bound=lower_bound,
        stream=stream,
        options=f"--enable-tvm-ffi --opt-level {opt_level}",
    )
    _compiled_kv_kernels[key] = compiled
    return compiled


def _prepare_common_inputs(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor | None,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor | None,
    scale: float | None,
    apply_beta_sigmoid: bool | None,
    out: torch.Tensor | None,
    state_layout: str,
    intermediate_states_buffer: torch.Tensor | None,
    allow_kv: bool = False,
):
    dev = q.device
    if dev.type != "cuda" or k.device != dev or v.device != dev:
        validate_cuda_tensor(q, "q")
        validate_cuda_tensor(k, "k")
        validate_cuda_tensor(v, "v")
    qs = q.shape
    vs = v.shape
    if len(qs) != 4 or len(vs) != 4 or k.shape != qs:
        raise ValueError(
            f"q, k, v must be 4D [N, T, H/HV, K/V] with matching q/k; got {tuple(qs)}, {tuple(k.shape)}, {tuple(vs)}"
        )
    N, T, H, K = qs
    if vs[0] != N or vs[1] != T:
        raise ValueError(f"v leading dims {(vs[0], vs[1])} must match {(N, T)}")
    HV, V = vs[2], vs[3]
    validate_head_geometry(H, HV, K, V)

    if q.dtype is not torch.bfloat16:
        q = q.to(dtype=torch.bfloat16)
    if k.dtype is not torch.bfloat16:
        k = k.to(dtype=torch.bfloat16)
    if v.dtype is not torch.bfloat16:
        v = v.to(dtype=torch.bfloat16)

    dyn_stride = not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
    if dyn_stride:
        if (
            q.stride(-1) != 1
            or k.stride(-1) != 1
            or v.stride(-1) != 1
            or (q.data_ptr() % 16 != 0)
            or (k.data_ptr() % 16 != 0)
            or (v.data_ptr() % 16 != 0)
        ):
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
            dyn_stride = False

    use_gate_in_kernel = A_log is not None
    if use_gate_in_kernel:
        raw_g = a if a is not None else g
        if raw_g is None:
            raise ValueError("Provide `a` (or `g` pre-gate logit) when A_log is supplied")
        A_log_t = normalize_head_vector(A_log, hv=HV, name="A_log", device=dev)
        has_dt_bias = dt_bias is not None
        dt_bias_t = normalize_head_vector(dt_bias, hv=HV, name="dt_bias", device=dev) if has_dt_bias else get_zero_1d(HV, dev)
    else:
        raw_g = g if g is not None else a
        if raw_g is None:
            raise ValueError("Provide precomputed log-decay `g` (or fused `A_log` + `a`)")
        A_log_t = get_zero_1d(HV, dev)
        has_dt_bias = False
        dt_bias_t = A_log_t
    g_t = normalize_scalar_gate_tensor(raw_g, n=N, t=T, hv=HV, name="g/a", device=dev)

    if b is not None:
        if beta is not None:
            raise ValueError("Supply either precomputed `beta` or logit `b`, not both")
        raw_b = b
        do_beta_sigmoid = True if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
    elif beta is not None:
        raw_b = beta
        do_beta_sigmoid = False if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
    else:
        raise ValueError("Provide either `beta` or logit `b`")
    b_t = normalize_scalar_gate_tensor(raw_b, n=N, t=T, hv=HV, name="beta/b", device=dev)

    layout = "vk" if state_layout == "vk" else canonicalize_state_layout(state_layout)
    h0_source, pool_size = normalize_state_source(
        initial_state_source,
        hv=HV,
        k=K,
        v=V,
        device=dev,
        state_layout=layout,
        allow_kv=allow_kv,
    )
    h0_indices = normalize_state_indices(initial_state_indices, n=N, pool_size=pool_size, device=dev)
    o = prepare_output_tensor(q, out, (N, T, HV, V), dtype=torch.bfloat16)

    cache_inter = intermediate_states_buffer is not None
    if cache_inter:
        if layout != "vk":
            raise NotImplementedError("intermediate_states_buffer requires state_layout='vk'")
        if intermediate_states_buffer.dtype is not torch.float32:
            raise TypeError(f"intermediate_states_buffer must be float32, got {intermediate_states_buffer.dtype}")
        if intermediate_states_buffer.shape != (N, T, HV, V, K):
            raise ValueError(
                f"intermediate_states_buffer shape must be {(N, T, HV, V, K)}, got {tuple(intermediate_states_buffer.shape)}"
            )
        if not intermediate_states_buffer.is_contiguous():
            raise ValueError("intermediate_states_buffer must be contiguous")
        inter_t = intermediate_states_buffer
    else:
        inter_t = get_dummy_tensor((1, 1, 1, 1, 1), dev, torch.float32)

    scale_val = (0.08838834764831845 if K == 128 else 0.125) if scale is None else float(scale)
    if scale_val <= 0:
        raise ValueError(f"scale must be positive, got {scale_val}")

    return (
        N,
        T,
        H,
        HV,
        K,
        V,
        layout,
        q,
        k,
        v,
        g_t,
        b_t,
        A_log_t,
        dt_bias_t,
        h0_source,
        h0_indices,
        o,
        inter_t,
        scale_val,
        use_gate_in_kernel,
        has_dt_bias,
        do_beta_sigmoid,
        cache_inter,
        dyn_stride,
    )


def gdn_decode_mtp_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    apply_beta_sigmoid: bool | None = None,
    allow_neg_eigval: bool = False,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float | None = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    state_layout: str = "vk",
    bv: int = -1,
    fast_math: bool = True,
    opt_level: int = 3,
) -> torch.Tensor:
    """Register-resident SM90 GDN recurrent decode/MTP (vk and native kv layouts)."""
    (
        N,
        T,
        H,
        HV,
        K,
        V,
        layout,
        q,
        k,
        v,
        g_t,
        b_t,
        A_log_t,
        dt_bias_t,
        h0_source,
        h0_indices,
        o,
        inter_t,
        scale_val,
        use_gate_in_kernel,
        has_dt_bias,
        do_beta_sigmoid,
        cache_inter,
        dyn_stride,
    ) = _prepare_common_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        scale=scale,
        apply_beta_sigmoid=apply_beta_sigmoid,
        out=out,
        state_layout=state_layout,
        intermediate_states_buffer=intermediate_states_buffer,
        allow_kv=True,
    )

    use_lb = lower_bound is not None
    lb_val = 0.0 if lower_bound is None else float(lower_bound)

    if layout == "kv":
        compiled = _get_compiled_kv_kernel(
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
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
            softplus_beta=float(softplus_beta),
            softplus_threshold=float(softplus_threshold),
            use_lower_bound=use_lb,
            lower_bound=lb_val,
            dyn_stride=dyn_stride,
            opt_level=opt_level,
            fast_math=fast_math,
        )
        compiled(h0_source, A_log_t, g_t, dt_bias_t, q, k, v, b_t, o, h0_indices, get_cached_stream(q.device))
        return o

    # For T=1 without intermediate snapshot and default bv, use high-occupancy 4-warp 0-SMEM kernel.
    if T == 1 and not cache_inter and bv <= 0:
        tile_v, ilp_rows, num_warps = _select_t1_fast_config(N * HV, V, get_num_sms(q.device))
        t1_key = (
            H,
            HV,
            K,
            V,
            tile_v,
            ilp_rows,
            num_warps,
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
            float(softplus_beta),
            float(softplus_threshold),
            use_lb,
            lb_val,
            dyn_stride,
            opt_level,
            fast_math,
        )
        compiled = _compiled_t1_kernels.get(t1_key)
        if compiled is None:
            compiled = _get_compiled_t1_kernel(
                H=H,
                HV=HV,
                K=K,
                V=V,
                tile_v=tile_v,
                ilp_rows=ilp_rows,
                num_warps=num_warps,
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
                softplus_beta=float(softplus_beta),
                softplus_threshold=float(softplus_threshold),
                use_lower_bound=use_lb,
                lower_bound=lb_val,
                dyn_stride=dyn_stride,
                opt_level=opt_level,
                fast_math=fast_math,
            )
        compiled(h0_source, A_log_t, g_t, dt_bias_t, q, k, v, b_t, o, h0_indices, get_cached_stream(q.device))
        return o

    if bv <= 0:
        bv = _select_vk_bv(N * HV, V, get_num_sms(q.device), T)
    if bv not in (8, 16, 32) or V % bv != 0:
        raise ValueError(f"bv must be in (8, 16, 32) and divide V={V}, got bv={bv}")

    vk_key = (
        T,
        H,
        HV,
        K,
        V,
        bv,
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
        cache_inter,
        float(softplus_beta),
        float(softplus_threshold),
        use_lb,
        lb_val,
        dyn_stride,
        opt_level,
        fast_math,
    )
    compiled = _compiled_vk_kernels.get(vk_key)
    if compiled is None:
        compiled = _get_compiled_vk_kernel(
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BV=bv,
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
            cache_intermediate_states=cache_inter,
            softplus_beta=float(softplus_beta),
            softplus_threshold=float(softplus_threshold),
            use_lower_bound=use_lb,
            lower_bound=lb_val,
            dyn_stride=dyn_stride,
            opt_level=opt_level,
            fast_math=fast_math,
        )
    compiled(h0_source, A_log_t, g_t, dt_bias_t, q, k, v, b_t, o, inter_t, h0_indices, get_cached_stream(q.device))
    return o


def gdn_decode_mtp_recurrent_ws(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    apply_beta_sigmoid: bool | None = None,
    allow_neg_eigval: bool = False,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float | None = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: torch.Tensor | None = None,
    u_states_buffer: torch.Tensor | None = None,
    k_states_buffer: torch.Tensor | None = None,
    g_states_buffer: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    state_layout: str = "vk",
    tile_v: int = -1,
    ilp_rows: int = -1,
    use_smem_v: bool | None = None,
    fast_math: bool = True,
    opt_level: int = 3,
) -> torch.Tensor:
    """4-warp parallel-token-prep SM90 GDN MTP decode (with optional lossless (u, k, g) tuple cache)."""
    (
        N,
        T,
        H,
        HV,
        K,
        V,
        _layout,
        q,
        k,
        v,
        g_t,
        b_t,
        A_log_t,
        dt_bias_t,
        h0_source,
        h0_indices,
        o,
        inter_t,
        scale_val,
        use_gate_in_kernel,
        has_dt_bias,
        do_beta_sigmoid,
        cache_inter,
        dyn_stride,
    ) = _prepare_common_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        scale=scale,
        apply_beta_sigmoid=apply_beta_sigmoid,
        out=out,
        state_layout=state_layout,
        intermediate_states_buffer=intermediate_states_buffer,
        allow_kv=False,
    )

    tuple_present = (
        u_states_buffer is not None,
        k_states_buffer is not None,
        g_states_buffer is not None,
    )
    cache_u_tuples = any(tuple_present)
    if cache_u_tuples:
        if not all(tuple_present):
            raise ValueError("u_states_buffer, k_states_buffer, and g_states_buffer must all be provided together")
        if cache_inter:
            raise ValueError("Cannot enable both intermediate_states_buffer and lossless (u, k, g) tuple buffers")
        u_slots = u_states_buffer.shape[0]
        if (
            u_states_buffer.dtype is not torch.float32
            or k_states_buffer.dtype is not torch.float32
            or g_states_buffer.dtype is not torch.float32
        ):
            raise TypeError("u_states_buffer, k_states_buffer, and g_states_buffer must be float32")
        if (
            u_states_buffer.shape != (u_slots, T, HV, V)
            or k_states_buffer.shape != (u_slots, T, HV, K)
            or g_states_buffer.shape != (u_slots, T, HV)
        ):
            raise ValueError(
                f"Expected tuple buffers {(u_slots, T, HV, V)} / {(u_slots, T, HV, K)} / {(u_slots, T, HV)}, "
                f"got {tuple(u_states_buffer.shape)} / {tuple(k_states_buffer.shape)} / {tuple(g_states_buffer.shape)}"
            )
        if not (u_states_buffer.is_contiguous() and k_states_buffer.is_contiguous() and g_states_buffer.is_contiguous()):
            raise ValueError("u_states_buffer, k_states_buffer, and g_states_buffer must be contiguous")
        if u_states_buffer.device != q.device or k_states_buffer.device != q.device or g_states_buffer.device != q.device:
            raise ValueError("u/k/g tuple buffers must reside on the same CUDA device as q")
        u_t = u_states_buffer
        k_t_buf = k_states_buffer
        g_t_buf = g_states_buffer
        if intermediate_state_indices is None:
            inter_idx_t = torch.arange(N, dtype=torch.int32, device=q.device)
        else:
            if intermediate_state_indices.ndim != 1 or intermediate_state_indices.shape[0] < N:
                raise ValueError(
                    f"intermediate_state_indices must be 1D with length >= {N}, got {tuple(intermediate_state_indices.shape)}"
                )
            inter_idx_t = intermediate_state_indices[:N]
            if inter_idx_t.dtype is not torch.int32:
                inter_idx_t = inter_idx_t.to(torch.int32)
            inter_idx_t = inter_idx_t.contiguous()
    else:
        u_t = get_dummy_tensor((1, 1, 1, 1), q.device, torch.float32)
        k_t_buf = get_dummy_tensor((1, 1, 1, 1), q.device, torch.float32)
        g_t_buf = get_dummy_tensor((1, 1, 1), q.device, torch.float32)
        inter_idx_t = get_dummy_tensor((1,), q.device, torch.int32)

    auto_tv, auto_ilp, auto_smem_v = _select_ws_config(N, HV, V, T)
    tv = auto_tv if tile_v <= 0 else tile_v
    ilp = auto_ilp if ilp_rows <= 0 else ilp_rows
    smem_v = auto_smem_v if use_smem_v is None else bool(use_smem_v)

    if tv not in _WS_TILE_V_CHOICES or V % tv != 0:
        raise ValueError(f"tile_v must be in {_WS_TILE_V_CHOICES} and divide V={V}, got {tv}")
    if ilp not in (2, 4) or (tv // 4) % ilp != 0:
        raise ValueError(f"ilp_rows={ilp} must divide tile_v//4={tv // 4}")

    use_lb = lower_bound is not None
    lb_val = 0.0 if lower_bound is None else float(lower_bound)

    ws_key = (
        T,
        H,
        HV,
        K,
        V,
        tv,
        ilp,
        smem_v,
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
        cache_inter,
        cache_u_tuples,
        float(softplus_beta),
        float(softplus_threshold),
        use_lb,
        lb_val,
        dyn_stride,
        opt_level,
        fast_math,
    )
    compiled = _compiled_ws_kernels.get(ws_key)
    if compiled is None:
        compiled = _get_compiled_ws_kernel(
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            tile_v=tv,
            ilp_rows=ilp,
            use_smem_v=smem_v,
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
            cache_intermediate_states=cache_inter,
            cache_u_tuples=cache_u_tuples,
            softplus_beta=float(softplus_beta),
            softplus_threshold=float(softplus_threshold),
            use_lower_bound=use_lb,
            lower_bound=lb_val,
            dyn_stride=dyn_stride,
            opt_level=opt_level,
            fast_math=fast_math,
        )
    compiled(
        h0_source,
        inter_t,
        u_t,
        k_t_buf,
        g_t_buf,
        inter_idx_t,
        A_log_t,
        g_t,
        dt_bias_t,
        q,
        k,
        v,
        b_t,
        o,
        h0_indices,
        get_cached_stream(q.device),
    )
    return o


@cute.kernel
def gdn_mtp_wy_tc_kernel(
    h0_source: cute.Tensor,  # [pool_size, HV, V, K] fp32 / bf16 / fp16
    A_log: cute.Tensor,  # [HV] fp32
    g_in: cute.Tensor,  # [N, T, HV] fp32 / bf16
    dt_bias: cute.Tensor,  # [HV] fp32
    q: cute.Tensor,  # [N, T, H, K] bf16
    k: cute.Tensor,  # [N, T, H, K] bf16
    v: cute.Tensor,  # [N, T, HV, V] bf16
    b_in: cute.Tensor,  # [N, T, HV] fp32 / bf16
    o: cute.Tensor,  # [N, T, HV, V] bf16
    h0_indices: cute.Tensor,  # [N] int32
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
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """Hopper SM90 XOR-Swizzled LDG.128 + TF32 Tensor-Core WY GDN MTP kernel (T=2..8).

    Eliminates per-token scalar FMA + warp-butterfly bottlenecks via:
      1. Zero-bank-conflict XOR-swizzled ``sA[4, 16, 32]`` + 128B full-cacheline ``LDG.128``;
      2. Single-pass TF32 ``mma.sync.m16n8k8`` computing ``S0 @ [K_T, Q_T]`` (0 warp shuffles);
      3. Exact WY forward-sub for ``u_t`` & ``o_t``;
      4. Full-FP32 ``LDG.128 -> FMA -> STG.128`` rank-T state update (0 TF32 state drift).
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
    cache_idx = h0_indices[i_n]
    v_tile_base = i_v * tile_v

    smem = smem_allocator()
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
    sA = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 32), stride=(16 * 32, 32, 1)), 16)
    sDK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 8), stride=(16 * 9, 9, 1)), 16)
    if cutlass.const_expr(two_tiles):
        sDQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 8), stride=(16 * 9, 9, 1)), 16)

    if cache_idx >= 0 and cache_idx < pool_size:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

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

        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_qbf = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)
        r_kbf = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)

        for i_t in cutlass.range_constexpr(T):
            if i_t % num_warps == warp:
                cute.autovec_copy(cute.local_tile(q, (1, 1, 1, vec_size), (i_n, i_t, i_h, lane)), r_qbf)
                cute.autovec_copy(cute.local_tile(k, (1, 1, 1, vec_size), (i_n, i_t, i_h, lane)), r_kbf)
                for c in cutlass.range_constexpr(vec_size):
                    r_q[c] = cutlass.Float32(r_qbf[c])
                    r_k[c] = cutlass.Float32(r_kbf[c])
                if cutlass.const_expr(use_qk_l2norm):
                    sq = cutlass.Float32(0.0)
                    sk = cutlass.Float32(0.0)
                    for c in cutlass.range_constexpr(vec_size):
                        sq += r_q[c] * r_q[c]
                        sk += r_k[c] * r_k[c]
                    for off in [16, 8, 4, 2, 1]:
                        sq += cute.arch.shuffle_sync_bfly(sq, offset=off, mask=-1, mask_and_clamp=31)
                        sk += cute.arch.shuffle_sync_bfly(sk, offset=off, mask=-1, mask_and_clamp=31)
                    inv_q = cute.rsqrt(sq + 1e-6, fastmath=fast_math) * scale
                    inv_k = cute.rsqrt(sk + 1e-6, fastmath=fast_math)
                    for c in cutlass.range_constexpr(vec_size):
                        r_q[c] = r_q[c] * inv_q
                        r_k[c] = r_k[c] * inv_k
                else:
                    for c in cutlass.range_constexpr(vec_size):
                        r_q[c] = r_q[c] * scale
                cute.autovec_copy(r_k, cute.coalesce(cute.local_tile(sXK, (1, vec_size), (i_t, lane))))
                if cutlass.const_expr(two_tiles):
                    cute.autovec_copy(r_q, cute.coalesce(cute.local_tile(sXQ, (1, vec_size), (i_t, lane))))
                else:
                    cute.autovec_copy(r_q, cute.coalesce(cute.local_tile(sXK, (1, vec_size), (T + i_t, lane))))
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

            if tidx < tile_v:
                sV[i_t, tidx] = cutlass.Float32(v[i_n, i_t, i_hv, v_tile_base + tidx])

        cute.arch.barrier()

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
                cute.autovec_copy(r_p0, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, row_sub, swz0))))
                cute.autovec_copy(r_p1, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, 4 + row_sub, swz1))))
                cute.autovec_copy(r_p2, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, 8 + row_sub, swz0))))
                cute.autovec_copy(r_p3, cute.coalesce(cute.local_tile(sA, (1, 1, 4), (warp, 12 + row_sub, swz1))))
                cute.arch.sync_warp()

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
                if cutlass.const_expr(not disable_state_update):
                    for i_t in cutlass.range_constexpr(T):
                        sV[i_t, vl_out] = sV[i_t, vl_out] * sSuf[i_t]

            if cutlass.const_expr(not disable_state_update):
                cute.arch.sync_warp()
                r_wb0 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
                r_wb1 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
                r_wio0 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
                r_wio1 = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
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
def _run_gdn_mtp_wy_tc(
    h0_source: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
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
    use_qk_l2norm: cutlass.Constexpr[bool],
    use_gate_in_kernel: cutlass.Constexpr[bool],
    has_dt_bias: cutlass.Constexpr[bool],
    apply_beta_sigmoid: cutlass.Constexpr[bool],
    allow_neg_eigval: cutlass.Constexpr[bool],
    disable_state_update: cutlass.Constexpr[bool],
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
        + 4 * 4 * 16 * 32
        + (2 if T > 4 else 1) * 4 * 4 * 16 * 9
        + 512
    )
    gdn_mtp_wy_tc_kernel(
        h0_source,
        A_log,
        g_in,
        dt_bias,
        q,
        k,
        v,
        b_in,
        o,
        h0_indices,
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
        use_qk_l2norm,
        use_gate_in_kernel,
        has_dt_bias,
        apply_beta_sigmoid,
        allow_neg_eigval,
        disable_state_update,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


def _gdn_decode_mtp_wytc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    g: torch.Tensor | None,
    beta: torch.Tensor | None,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor | None,
    scale: float | None,
    use_qk_l2norm_in_kernel: bool,
    apply_beta_sigmoid: bool | None,
    allow_neg_eigval: bool,
    softplus_beta: float,
    softplus_threshold: float,
    lower_bound: float | None,
    disable_state_update: bool,
    out: torch.Tensor | None,
) -> torch.Tensor:
    (
        N,
        T,
        H,
        HV,
        K,
        V,
        _layout,
        q,
        k,
        v,
        g_t,
        b_t,
        A_log_t,
        dt_bias_t,
        h0_source,
        h0_indices,
        o,
        _inter_t,
        scale_val,
        use_gate_in_kernel,
        has_dt_bias,
        do_beta_sigmoid,
        _cache_inter,
        dyn_stride,
    ) = _prepare_common_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        scale=scale,
        apply_beta_sigmoid=apply_beta_sigmoid,
        out=out,
        state_layout="vk",
        intermediate_states_buffer=None,
        allow_kv=False,
    )
    wu = N * HV
    tile_v = 128 if (wu >= 1536 and V >= 128 and V % 128 == 0) else 64
    use_lb = lower_bound is not None
    lb_val = 0.0 if lower_bound is None else float(lower_bound)
    key = (
        T,
        H,
        HV,
        K,
        V,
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
        float(softplus_beta),
        float(softplus_threshold),
        use_lb,
        lb_val,
        dyn_stride,
    )
    compiled = _compiled_wytc_kernels.get(key)
    if compiled is None:
        dev = q.device
        mn, mp = 2, 2
        m_q = torch.zeros(mn, T, H, K, dtype=torch.bfloat16, device=dev)
        m_v = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
        m_g = torch.zeros(mn, T, HV, dtype=g_t.dtype, device=dev)
        m_b = torch.zeros(mn, T, HV, dtype=b_t.dtype, device=dev)
        m_o = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
        m_al = torch.zeros(HV, dtype=torch.float32, device=dev)
        m_st = torch.zeros(mp, HV, V, K, dtype=h0_source.dtype, device=dev)
        m_idx = torch.zeros(mn, dtype=torch.int32, device=dev)
        qt = dl_dyn_leading(m_q, leading_dim=3) if dyn_stride else dl_compact_dyn0(m_q)
        vt = dl_dyn_leading(m_v, leading_dim=3) if dyn_stride else dl_compact_dyn0(m_v)
        compiled = cute.compile(
            _run_gdn_mtp_wy_tc,
            dl_compact_dyn0(m_st),
            dl_static(m_al),
            dl_compact_dyn0(m_g),
            dl_static(m_al),
            qt,
            qt,
            vt,
            dl_compact_dyn0(m_b),
            dl_compact_dyn0(m_o),
            dl_dyn_1d(m_idx),
            vec_size=K // 32,
            tile_v=tile_v,
            softplus_beta=float(softplus_beta),
            softplus_threshold=float(softplus_threshold),
            scale=scale_val,
            HV=HV,
            T=T,
            H=H,
            K=K,
            V=V,
            use_qk_l2norm=bool(use_qk_l2norm_in_kernel),
            use_gate_in_kernel=use_gate_in_kernel,
            has_dt_bias=has_dt_bias,
            apply_beta_sigmoid=do_beta_sigmoid,
            allow_neg_eigval=bool(allow_neg_eigval),
            disable_state_update=bool(disable_state_update),
            fast_math=True,
            use_lower_bound=use_lb,
            lower_bound=lb_val,
            state_is_fp32=h0_source.dtype == torch.float32,
            stream=cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _compiled_wytc_kernels[key] = compiled
    compiled(h0_source, A_log_t, g_t, dt_bias_t, q, k, v, b_t, o, h0_indices, get_cached_stream(q.device))
    return o


def gdn_decode_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    apply_beta_sigmoid: bool | None = None,
    allow_neg_eigval: bool = False,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float | None = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: torch.Tensor | None = None,
    u_states_buffer: torch.Tensor | None = None,
    k_states_buffer: torch.Tensor | None = None,
    g_states_buffer: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    state_layout: str = "vk",
) -> torch.Tensor:
    """Auto-dispatched SM90 GDN MTP verify/decode (T=1..8, arbitrary GVA, vk/kv).

    Supports both full-state intermediate snapshots (``intermediate_states_buffer``)
    and lossless low-rank ``(u, k, g)`` tuple caching (``u_states_buffer``,
    ``k_states_buffer``, ``g_states_buffer`` with optional ``intermediate_state_indices``)
    for 64x smaller verification memory footprint (``h <- exp(g) * h + outer(u, k)``).
    """
    if u_states_buffer is not None or k_states_buffer is not None or g_states_buffer is not None:
        return gdn_decode_mtp_recurrent_ws(
            q,
            k,
            v,
            g=g,
            beta=beta,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            apply_beta_sigmoid=apply_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            lower_bound=lower_bound,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=intermediate_states_buffer,
            u_states_buffer=u_states_buffer,
            k_states_buffer=k_states_buffer,
            g_states_buffer=g_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            out=out,
            state_layout=state_layout,
        )

    # Ultra-fast metadata-only Eager hot-path for standard contiguous 4D vk T>=2 launches.
    if (
        state_layout == "vk"
        and A_log is None
        and b is None
        and g is not None
        and beta is not None
        and initial_state_indices is not None
        and intermediate_states_buffer is None
        and out is not None
        and q.ndim == 4
        and q.shape[1] >= 2
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and v.dtype is torch.bfloat16
        and out.dtype is torch.bfloat16
        and initial_state_indices.dtype is torch.int32
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and g.is_contiguous()
        and beta.is_contiguous()
        and initial_state_source.is_contiguous()
        and initial_state_indices.is_contiguous()
        and out.is_contiguous()
    ):
        dev = q.device
        qs = q.shape
        vs = v.shape
        N, T_in, H, K = qs
        HV, V = vs[2], vs[3]
        gdt = g.dtype
        bdt = beta.dtype
        if (
            dev.type == "cuda"
            and k.shape == qs
            and vs[0] == N
            and vs[1] == T_in
            and g.shape == (N, T_in, HV)
            and beta.shape == (N, T_in, HV)
            and initial_state_source.ndim == 4
            and initial_state_source.shape[1] == HV
            and initial_state_source.shape[2] == V
            and initial_state_source.shape[3] == K
            and initial_state_indices.shape == (N,)
            and out.shape == (N, T_in, HV, V)
            and (gdt is torch.float32 or gdt is torch.bfloat16)
            and (bdt is torch.float32 or bdt is torch.bfloat16)
            and k.device == dev
            and v.device == dev
            and g.device == dev
            and beta.device == dev
            and initial_state_source.device == dev
            and initial_state_indices.device == dev
            and out.device == dev
            and (g.data_ptr() & 15) == 0
            and (beta.data_ptr() & 15) == 0
            and (initial_state_source.data_ptr() & 15) == 0
        ):
            scale_val = (0.08838834764831845 if K == 128 else 0.125) if scale is None else float(scale)
            use_lb = lower_bound is not None
            lb_val = 0.0 if lower_bound is None else float(lower_bound)
            do_bsig = False if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
            wu = N * HV
            if wu >= _WS_WORK_UNIT_THRESHOLD and T_in <= 8 and (V & 63) == 0:
                tile_v = 128 if (wu >= 1536 and V >= 128 and V % 128 == 0) else 64
                compiled = _compiled_wytc_kernels.get(
                    (
                        T_in,
                        H,
                        HV,
                        K,
                        V,
                        tile_v,
                        initial_state_source.dtype,
                        gdt,
                        bdt,
                        scale_val,
                        bool(use_qk_l2norm_in_kernel),
                        False,
                        False,
                        do_bsig,
                        bool(allow_neg_eigval),
                        bool(disable_state_update),
                        float(softplus_beta),
                        float(softplus_threshold),
                        use_lb,
                        lb_val,
                        False,
                    )
                )
                if compiled is not None:
                    z_hv = get_zero_1d(HV, dev)
                    compiled(
                        initial_state_source,
                        z_hv,
                        g,
                        z_hv,
                        q,
                        k,
                        v,
                        beta,
                        out,
                        initial_state_indices,
                        get_cached_stream(dev),
                    )
                    return out
            elif wu < _WS_WORK_UNIT_THRESHOLD:
                bv = _select_vk_bv(wu, V, get_num_sms(dev), T_in)
                compiled = _compiled_vk_kernels.get(
                    (
                        T_in,
                        H,
                        HV,
                        K,
                        V,
                        bv,
                        initial_state_source.dtype,
                        gdt,
                        bdt,
                        scale_val,
                        bool(use_qk_l2norm_in_kernel),
                        False,
                        False,
                        do_bsig,
                        bool(allow_neg_eigval),
                        bool(disable_state_update),
                        False,
                        float(softplus_beta),
                        float(softplus_threshold),
                        use_lb,
                        lb_val,
                        False,
                        3,
                        True,
                    )
                )
                if compiled is not None:
                    z_hv = get_zero_1d(HV, dev)
                    compiled(
                        initial_state_source,
                        z_hv,
                        g,
                        z_hv,
                        q,
                        k,
                        v,
                        beta,
                        out,
                        get_dummy_tensor((1, 1, 1, 1, 1), dev, torch.float32),
                        initial_state_indices,
                        get_cached_stream(dev),
                    )
                    return out

    if state_layout == "vk":
        t_dim = q.shape[1]
        wu = q.shape[0] * v.shape[2]
        if t_dim >= 2 and wu >= _WS_WORK_UNIT_THRESHOLD:
            if t_dim <= 8 and intermediate_states_buffer is None and (v.shape[3] & 63) == 0:
                return _gdn_decode_mtp_wytc(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    initial_state_source=initial_state_source,
                    initial_state_indices=initial_state_indices,
                    scale=scale,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    apply_beta_sigmoid=apply_beta_sigmoid,
                    allow_neg_eigval=allow_neg_eigval,
                    softplus_beta=softplus_beta,
                    softplus_threshold=softplus_threshold,
                    lower_bound=lower_bound,
                    disable_state_update=disable_state_update,
                    out=out,
                )
            return gdn_decode_mtp_recurrent_ws(
                q,
                k,
                v,
                g=g,
                beta=beta,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                initial_state_source=initial_state_source,
                initial_state_indices=initial_state_indices,
                scale=scale,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                apply_beta_sigmoid=apply_beta_sigmoid,
                allow_neg_eigval=allow_neg_eigval,
                softplus_beta=softplus_beta,
                softplus_threshold=softplus_threshold,
                lower_bound=lower_bound,
                disable_state_update=disable_state_update,
                intermediate_states_buffer=intermediate_states_buffer,
                out=out,
                state_layout="vk",
            )
        return gdn_decode_mtp_recurrent(
            q,
            k,
            v,
            g=g,
            beta=beta,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            apply_beta_sigmoid=apply_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            lower_bound=lower_bound,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=intermediate_states_buffer,
            out=out,
            state_layout="vk",
        )
    layout = canonicalize_state_layout(state_layout)
    if layout == "vk" and q.shape[1] >= 2 and q.shape[0] * v.shape[2] >= _WS_WORK_UNIT_THRESHOLD:
        return gdn_decode_mtp_recurrent_ws(
            q,
            k,
            v,
            g=g,
            beta=beta,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            apply_beta_sigmoid=apply_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            lower_bound=lower_bound,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=intermediate_states_buffer,
            out=out,
            state_layout=layout,
        )
    return gdn_decode_mtp_recurrent(
        q,
        k,
        v,
        g=g,
        beta=beta,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=apply_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        lower_bound=lower_bound,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        out=out,
        state_layout=layout,
    )


def gdn_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    apply_beta_sigmoid: bool | None = None,
    allow_neg_eigval: bool = False,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float | None = None,
    disable_state_update: bool = False,
    out: torch.Tensor | None = None,
    state_layout: str = "vk",
) -> torch.Tensor:
    """Single-token (T=1) SM90 GDN decode on paged ``[pool_size, HV, V, K]`` or ``[pool_size, HV, K, V]``."""
    # Ultra-fast metadata-only Eager hot-path for standard contiguous 4D vk T=1 launches
    # (bypasses multi-layer tuple/helper hops when cubin is already cached -> <8us Eager N=1!).
    if (
        state_layout == "vk"
        and A_log is None
        and b is None
        and g is not None
        and beta is not None
        and initial_state_indices is not None
        and out is not None
        and q.ndim == 4
        and q.shape[1] == 1
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and v.dtype is torch.bfloat16
        and out.dtype is torch.bfloat16
        and initial_state_indices.dtype is torch.int32
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and g.is_contiguous()
        and beta.is_contiguous()
        and initial_state_source.is_contiguous()
        and initial_state_indices.is_contiguous()
        and out.is_contiguous()
    ):
        dev = q.device
        qs = q.shape
        vs = v.shape
        N, _, H, K = qs
        HV, V = vs[2], vs[3]
        gdt = g.dtype
        bdt = beta.dtype
        if (
            dev.type == "cuda"
            and k.shape == qs
            and vs[0] == N
            and vs[1] == 1
            and g.shape == (N, 1, HV)
            and beta.shape == (N, 1, HV)
            and initial_state_source.ndim == 4
            and initial_state_source.shape[1] == HV
            and initial_state_source.shape[2] == V
            and initial_state_source.shape[3] == K
            and initial_state_indices.shape == (N,)
            and out.shape == (N, 1, HV, V)
            and (gdt is torch.float32 or gdt is torch.bfloat16)
            and (bdt is torch.float32 or bdt is torch.bfloat16)
            and k.device == dev
            and v.device == dev
            and g.device == dev
            and beta.device == dev
            and initial_state_source.device == dev
            and initial_state_indices.device == dev
            and out.device == dev
            and (g.data_ptr() & 15) == 0
            and (beta.data_ptr() & 15) == 0
            and (initial_state_source.data_ptr() & 15) == 0
        ):
            tile_v, ilp_rows, num_warps = _select_t1_fast_config(N * HV, V, get_num_sms(dev))
            scale_val = (0.08838834764831845 if K == 128 else 0.125) if scale is None else float(scale)
            use_lb = lower_bound is not None
            lb_val = 0.0 if lower_bound is None else float(lower_bound)
            do_bsig = False if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
            compiled = _compiled_t1_kernels.get(
                (
                    H,
                    HV,
                    K,
                    V,
                    tile_v,
                    ilp_rows,
                    num_warps,
                    initial_state_source.dtype,
                    gdt,
                    bdt,
                    scale_val,
                    bool(use_qk_l2norm_in_kernel),
                    False,
                    False,
                    do_bsig,
                    bool(allow_neg_eigval),
                    bool(disable_state_update),
                    float(softplus_beta),
                    float(softplus_threshold),
                    use_lb,
                    lb_val,
                    False,
                    3,
                    True,
                )
            )
            if compiled is not None:
                z_hv = get_zero_1d(HV, dev)
                compiled(
                    initial_state_source,
                    z_hv,
                    g,
                    z_hv,
                    q,
                    k,
                    v,
                    beta,
                    out,
                    initial_state_indices,
                    get_cached_stream(dev),
                )
                return out

    squeeze_t = False
    if q.ndim == 3 and k.ndim == 3 and v.ndim == 3:
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
        squeeze_t = True
        if out is not None and out.ndim == 3:
            out = out.unsqueeze(1)
    elif q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"gdn_decode expects T=1 input [N, 1, H, K] or [N, H, K], got {tuple(q.shape)}")

    o = gdn_decode_mtp_recurrent(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=apply_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        lower_bound=lower_bound,
        disable_state_update=disable_state_update,
        out=out,
        state_layout=state_layout,
    )
    return o.squeeze(1) if squeeze_t else o


def gdn_packed_decode(
    mixed_qkv: torch.Tensor,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    state: torch.Tensor,
    state_indices: torch.Tensor | None = None,
    T: int = 1,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    apply_beta_sigmoid: bool | None = None,
    allow_neg_eigval: bool = False,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float | None = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    state_layout: str = "vk",
) -> torch.Tensor:
    """Zero-copy packed-QKV GDN decode / MTP."""
    if state.ndim != 4:
        raise ValueError(f"state must be 4D, got {tuple(state.shape)}")
    layout = canonicalize_state_layout(state_layout)
    if layout == "kv":
        _, HV, K, V = state.shape
    else:
        _, HV, V, K = state.shape
    if mixed_qkv.ndim != 2:
        raise ValueError(f"mixed_qkv must be 2D [N*T, qkv_dim], got {tuple(mixed_qkv.shape)}")
    if T <= 0 or mixed_qkv.shape[0] % T != 0:
        raise ValueError(f"mixed_qkv rows {mixed_qkv.shape[0]} must be divisible by T={T}")
    N = mixed_qkv.shape[0] // T
    qkv_dim = int(mixed_qkv.shape[1])
    qk_total = qkv_dim - HV * V
    if qk_total <= 0 or qk_total % (2 * K) != 0:
        raise ValueError(f"Cannot infer H from mixed_qkv dim={qkv_dim} with HV={HV}, V={V}, K={K}")
    H = qk_total // (2 * K)
    validate_head_geometry(H, HV, K, V)

    q_view = mixed_qkv.narrow(1, 0, H * K).view(N, T, H, K)
    k_view = mixed_qkv.narrow(1, H * K, H * K).view(N, T, H, K)
    v_view = mixed_qkv.narrow(1, 2 * H * K, HV * V).view(N, T, HV, V)

    return gdn_decode_mtp(
        q=q_view,
        k=k_view,
        v=v_view,
        g=g,
        beta=beta,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=state,
        initial_state_indices=state_indices,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=apply_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        lower_bound=lower_bound,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        out=out,
        state_layout=layout,
    )


def warmup_sm90_gdn(
    *,
    H: int = 16,
    HV: int = 48,
    K: int = 128,
    V: int = 128,
    mtp_steps: tuple[int, ...] = (1, 4),
    state_dtype: torch.dtype = torch.float32,
    use_gate_in_kernel: bool = True,
    lower_bound: float | None = None,
    include_conv: bool = False,
    include_serving: bool = False,
    device: str | torch.device = "cuda",
) -> dict[str, int]:
    """Pre-compile all SM90 GDN decode/MTP (and optional conv/serving) tiers at engine startup."""
    dev = torch.device(device)
    scale = float(K**-0.5)
    sample_ns = sorted(
        {
            1,
            max(1, (64 // HV) + 1),
            max(1, (_WS_WORK_UNIT_THRESHOLD + HV - 1) // HV),
            max(1, (256 // HV) + 1),
            max(1, (1024 // HV) + 1),
            max(1, (1536 // HV) + 1),
        }
    )
    for t in mtp_steps:
        for sample_n in sample_ns:
            q = torch.zeros(sample_n, t, H, K, dtype=torch.bfloat16, device=dev)
            k = torch.zeros(sample_n, t, H, K, dtype=torch.bfloat16, device=dev)
            v = torch.zeros(sample_n, t, HV, V, dtype=torch.bfloat16, device=dev)
            st = torch.zeros(sample_n, HV, V, K, dtype=state_dtype, device=dev)
            idx = torch.arange(sample_n, dtype=torch.int32, device=dev)
            if use_gate_in_kernel:
                a = torch.zeros(sample_n, t, HV, dtype=torch.bfloat16, device=dev)
                b = torch.zeros(sample_n, t, HV, dtype=torch.bfloat16, device=dev)
                A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
                dt_bias = torch.zeros(HV, dtype=torch.float32, device=dev)
                gdn_decode_mtp(
                    q,
                    k,
                    v,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    initial_state_source=st,
                    initial_state_indices=idx,
                    scale=scale,
                    lower_bound=lower_bound,
                )
            else:
                g = torch.zeros(sample_n, t, HV, dtype=torch.float32, device=dev)
                beta = torch.zeros(sample_n, t, HV, dtype=torch.float32, device=dev)
                gdn_decode_mtp(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    initial_state_source=st,
                    initial_state_indices=idx,
                    scale=scale,
                )
    if include_conv or include_serving:
        from cula.ops.gdn.decode.mtp_conv import gdn_conv_decode_mtp_verify
        from cula.ops.gdn.decode.mtp_kvbuffer import gdn_conv_decode_mtp_kvbuffer
        from cula.ops.gdn.decode.serving import (
            gdn_conv_decode_mtp_gated_norm,
            gdn_flush_kvbuffer_and_conv,
            gdn_varlen_decode_mtp,
        )

        D = 2 * H * K + HV * V
        cw = torch.zeros(D, 4, dtype=torch.float32, device=dev)
        cb = torch.zeros(D, dtype=torch.float32, device=dev)
        nw = torch.ones(V, dtype=torch.float32, device=dev)
        for t in mtp_steps:
            for sample_n in (1, max(1, (192 + HV - 1) // HV), max(1, (1536 + HV - 1) // HV)):
                qkv = torch.zeros(sample_n * t, D, dtype=torch.bfloat16, device=dev)
                cs = torch.zeros(sample_n, D, 3, dtype=torch.float32, device=dev)
                st = torch.zeros(sample_n, HV, V, K, dtype=state_dtype, device=dev)
                idx = torch.arange(sample_n, dtype=torch.int32, device=dev)
                g = torch.zeros(sample_n, t, HV, dtype=torch.float32, device=dev)
                beta = torch.zeros(sample_n, t, HV, dtype=torch.float32, device=dev)
                if include_conv:
                    gdn_conv_decode_mtp_verify(
                        qkv,
                        cw,
                        cb,
                        cs,
                        idx,
                        g=g,
                        beta=beta,
                        ssm_states=st,
                        cache_indices=idx,
                        disable_conv_state_update=False,
                        disable_state_update=False,
                        T=t,
                        num_q_heads=H,
                        num_v_heads=HV,
                        head_k_dim=K,
                        head_v_dim=V,
                    )
                    if t >= 2:
                        db = torch.zeros(sample_n, t, HV, V, dtype=torch.float32, device=dev)
                        kb = torch.zeros(sample_n, t, HV, K, dtype=torch.float32, device=dev)
                        gb = torch.zeros(sample_n, t, HV, dtype=torch.float32, device=dev)
                        gdn_conv_decode_mtp_kvbuffer(
                            qkv,
                            cw,
                            cb,
                            cs,
                            idx,
                            g=g,
                            beta=beta,
                            ssm_states=st,
                            cache_indices=idx,
                            d_buffer=db,
                            k_buffer=kb,
                            g_buffer=gb,
                            disable_conv_state_update=True,
                            disable_state_update=True,
                            T=t,
                            num_q_heads=H,
                            num_v_heads=HV,
                            head_k_dim=K,
                            head_v_dim=V,
                        )
                if include_serving:
                    z = torch.zeros(sample_n, t, HV, V, dtype=torch.bfloat16, device=dev)
                    gdn_conv_decode_mtp_gated_norm(
                        qkv,
                        cw,
                        cb,
                        cs,
                        idx,
                        z=z,
                        norm_weight=nw,
                        g=g,
                        beta=beta,
                        ssm_states=st,
                        cache_indices=idx,
                        disable_conv_state_update=False,
                        disable_state_update=False,
                        T=t,
                        num_q_heads=H,
                        num_v_heads=HV,
                        head_k_dim=K,
                        head_v_dim=V,
                    )
                    if t >= 2:
                        db = torch.zeros(sample_n, t, HV, V, dtype=torch.float32, device=dev)
                        kb = torch.zeros(sample_n, t, HV, K, dtype=torch.float32, device=dev)
                        gb = torch.zeros(sample_n, t, HV, dtype=torch.float32, device=dev)
                        icw = torch.zeros(sample_n, t, D, 3, dtype=torch.float32, device=dev)
                        acc = torch.ones(sample_n, dtype=torch.int32, device=dev)
                        gdn_flush_kvbuffer_and_conv(
                            st,
                            idx,
                            db,
                            kb,
                            gb,
                            acc,
                            conv_state=cs,
                            conv_state_indices=idx,
                            intermediate_conv_window=icw,
                            intermediate_state_indices=idx,
                            num_q_heads=H,
                        )
        if include_serving:
            for sample_n in (1, max(1, (256 // HV) + 1)):
                cu = torch.arange(0, sample_n + 1, dtype=torch.int32, device=dev)
                gdn_varlen_decode_mtp(
                    torch.zeros(sample_n, H, K, dtype=torch.bfloat16, device=dev),
                    torch.zeros(sample_n, H, K, dtype=torch.bfloat16, device=dev),
                    torch.zeros(sample_n, HV, V, dtype=torch.bfloat16, device=dev),
                    cu,
                    g=torch.zeros(sample_n, HV, dtype=torch.float32, device=dev),
                    beta=torch.zeros(sample_n, HV, dtype=torch.float32, device=dev),
                    initial_state_source=torch.zeros(sample_n, HV, V, K, dtype=state_dtype, device=dev),
                )
    torch.cuda.synchronize(dev)
    return {
        "t1_kernels": len(_compiled_t1_kernels),
        "vk_kernels": len(_compiled_vk_kernels),
        "ws_kernels": len(_compiled_ws_kernels),
        "wytc_kernels": len(_compiled_wytc_kernels),
        "kv_kernels": len(_compiled_kv_kernels),
    }
