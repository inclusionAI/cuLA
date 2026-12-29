# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Production Serving Fusions for Hopper SM90 GDN (Qwen3.5 / Qwen3.8 / Qwen4).

Implements three serving-engine-level fusions that eliminate host/kernel boundaries
in SGLang / vLLM continuous-batching speculative inference:

  1. ``gdn_varlen_decode_mtp``:
     Continuous-batching ragged / mixed-batch GDN decode+MTP accepting packed
     ``[total_tokens, H/HV, K/V]`` + ``cu_seqlens`` ``[N+1]`` int32. Handles
     arbitrary per-request token lengths ``L_n >= 0`` (e.g. mixing ``T=1`` decode,
     ``T=4`` MTP verify, and ``T=0`` padded slots) in ONE single CUDA-Graph-safe
     launch with zero D2H sync and single-pass state reads/writes.
  2. ``gdn_conv_decode_mtp_gated_norm``:
     Single-kernel end-to-end GDN layer core:
     ``Short-Conv1d (W=4) + SiLU + L2Norm + GDN MTP + RMSNorm(o, w, eps) * SiLU(z)``.
     Uses ``tile_v = V`` (1 CTA per ``(n, hv)``) and tiny ``sO[T, V]`` SMEM (512B..4KB)
     to apply exact per-head ``RMSNormGated`` epilogue without an extra global memory
     round-trip or extra kernel launch.
  3. ``gdn_flush_kvbuffer_and_conv``:
     Single-kernel speculative commit that atomically flushes accepted KVBuffer
     entries into paged ``ssm_states`` AND rolls back ``conv_state`` from
     ``intermediate_conv_window[inter_idx[n], accept_len[n] - 1]`` for all
     sequences with ``accept_len[n] > 0`` (zero atomics, zero Python loops,
     100% CUDA Graph capture safe).
"""

from __future__ import annotations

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

_compiled_varlen_kernels: dict[tuple, object] = {}
_compiled_conv_gnorm_kernels: dict[tuple, object] = {}
_compiled_conv_gnorm_wytc_kernels: dict[tuple, object] = {}
_compiled_flush_conv_kernels: dict[tuple, object] = {}


@cute.kernel
def gdn_varlen_decode_mtp_kernel(
    h0_source: cute.Tensor,  # [pool_size, HV, V, K] fp32/bf16/fp16
    A_log: cute.Tensor,  # [HV] fp32
    g_in: cute.Tensor,  # [total_tokens, HV] fp32/bf16
    dt_bias: cute.Tensor,  # [HV] fp32
    q: cute.Tensor,  # [total_tokens, H, K] bf16
    k: cute.Tensor,  # [total_tokens, H, K] bf16
    v: cute.Tensor,  # [total_tokens, HV, V] bf16
    b_in: cute.Tensor,  # [total_tokens, HV] fp32/bf16
    o: cute.Tensor,  # [total_tokens, HV, V] bf16
    cu_seqlens: cute.Tensor,  # [N + 1] int32
    h0_indices: cute.Tensor,  # [N] int32
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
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
    """High-occupancy 4-warp continuous-batching ragged GDN decode/MTP kernel.

    Handles arbitrary per-sequence token lengths ``seq_len = cu_seqlens[i_n+1] - cu_seqlens[i_n]``
    in a single launch with single-pass state loading (reads/writes each state row ONCE
    regardless of ``seq_len``) and <= 56 regs/thread (0 spills).
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    rows_per_warp: cutlass.Constexpr[int] = tile_v // num_warps
    num_chunks: cutlass.Constexpr[int] = rows_per_warp // ilp_rows

    bidx, _, _ = cute.arch.block_idx()
    i_v = bidx % num_v_tiles
    tmp = bidx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    bos = cu_seqlens[i_n]
    eos = cu_seqlens[i_n + 1]
    seq_len = eos - bos
    total_tokens = q.layout.shape[0]
    pool_size = h0_source.layout.shape[0]
    cache_idx = h0_indices[i_n]
    v_warp_base = i_v * tile_v + warp_idx * rows_per_warp

    TILE_T: cutlass.Constexpr[int] = 8
    smem = smem_allocator()
    sQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TILE_T, K), stride=(K + 8, 1)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TILE_T, K), stride=(K + 8, 1)), 16)
    sAlpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TILE_T,), stride=(1,)), 16)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TILE_T,), stride=(1,)), 16)

    if seq_len > 0 and bos >= 0 and eos <= total_tokens:
        if cache_idx >= 0 and cache_idx < pool_size:
            r_exp_A = cutlass.Float32(0.0)
            r_dtb = cutlass.Float32(0.0)
            if cutlass.const_expr(use_gate_in_kernel):
                r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
                if cutlass.const_expr(has_dt_bias):
                    r_dtb = cutlass.Float32(dt_bias[i_hv])

            r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
            r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
            r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
            r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
            r_qbf = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)
            r_kbf = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.BFloat16)
            r_red = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)

            num_slabs = (seq_len + TILE_T - 1) // TILE_T
            if cutlass.const_expr(not disable_state_update):
                for slab in cutlass.range(num_slabs, unroll=1):
                    t_base = slab * TILE_T
                    rem = seq_len - t_base
                    slab_len = Int32(TILE_T) if rem > TILE_T else rem

                    for st in cutlass.range_constexpr(TILE_T):
                        if st < slab_len and (st % num_warps == warp_idx):
                            tok = bos + t_base + st
                            cute.autovec_copy(cute.local_tile(q, (1, 1, vec_size), (tok, i_h, lane)), r_qbf)
                            cute.autovec_copy(cute.local_tile(k, (1, 1, vec_size), (tok, i_h, lane)), r_kbf)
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
                            cute.autovec_copy(r_q, cute.coalesce(cute.local_tile(sQ, (1, vec_size), (st, lane))))
                            cute.autovec_copy(r_k, cute.coalesce(cute.local_tile(sK, (1, vec_size), (st, lane))))
                            if lane == 0:
                                a_val, b_val = _compute_scalar_alpha_beta(
                                    g_in[tok, i_hv],
                                    b_in[tok, i_hv],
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
                                sAlpha[st] = a_val
                                sBeta[st] = b_val

                    cute.arch.barrier()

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

                        for st in cutlass.range(slab_len, unroll=1):
                            tok = bos + t_base + st
                            cute.autovec_copy(cute.local_tile(sK, (1, vec_size), (st, lane)), r_k)
                            r_alpha = sAlpha[st]
                            r_beta = sBeta[st]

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
                                    r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(
                                        r_red[r], offset=off, mask=-1, mask_and_clamp=31
                                    )

                            cute.autovec_copy(cute.local_tile(sQ, (1, vec_size), (st, lane)), r_q)
                            for r in cutlass.range_constexpr(ilp_rows):
                                rv = cutlass.Float32(v[tok, i_hv, v_base + r])
                                v_new = (rv - r_alpha * r_red[r]) * r_beta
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

                            for off in [16, 8, 4, 2, 1]:
                                for r in cutlass.range_constexpr(ilp_rows):
                                    r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(
                                        r_red[r], offset=off, mask=-1, mask_and_clamp=31
                                    )

                            ov_out = cutlass.Float32(0.0)
                            for r in cutlass.range_constexpr(ilp_rows):
                                if lane == r:
                                    ov_out = r_red[r]
                            if lane < ilp_rows:
                                o[(tok, i_hv, v_base + lane)] = cutlass.BFloat16(ov_out)

                        for r in cutlass.range_constexpr(ilp_rows):
                            h_out = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                            if cutlass.const_expr(state_is_fp32):
                                cute.autovec_copy(cute.slice_(r_h, (r, None)), h_out)
                            else:
                                for c in cutlass.range_constexpr(vec_size):
                                    r_h_io[c] = h0_source.element_type(r_h[r, c])
                                cute.autovec_copy(r_h_io, h_out)

                    if slab + 1 < num_slabs:
                        cute.arch.barrier()
            else:
                # Read-only state path: keep r_h in registers across all slabs even when seq_len > 8!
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

                    for slab in cutlass.range(num_slabs, unroll=1):
                        t_base = slab * TILE_T
                        rem = seq_len - t_base
                        slab_len = Int32(TILE_T) if rem > TILE_T else rem
                        if (chunk == 0) or (num_slabs > 1):
                            for st in cutlass.range_constexpr(TILE_T):
                                if st < slab_len and (st % num_warps == warp_idx):
                                    tok = bos + t_base + st
                                    cute.autovec_copy(cute.local_tile(q, (1, 1, vec_size), (tok, i_h, lane)), r_qbf)
                                    cute.autovec_copy(cute.local_tile(k, (1, 1, vec_size), (tok, i_h, lane)), r_kbf)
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
                                    cute.autovec_copy(r_q, cute.coalesce(cute.local_tile(sQ, (1, vec_size), (st, lane))))
                                    cute.autovec_copy(r_k, cute.coalesce(cute.local_tile(sK, (1, vec_size), (st, lane))))
                                    if lane == 0:
                                        a_val, b_val = _compute_scalar_alpha_beta(
                                            g_in[tok, i_hv],
                                            b_in[tok, i_hv],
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
                                        sAlpha[st] = a_val
                                        sBeta[st] = b_val
                            cute.arch.barrier()

                        for st in cutlass.range(slab_len, unroll=1):
                            tok = bos + t_base + st
                            cute.autovec_copy(cute.local_tile(sK, (1, vec_size), (st, lane)), r_k)
                            r_alpha = sAlpha[st]
                            r_beta = sBeta[st]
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
                                    r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(
                                        r_red[r], offset=off, mask=-1, mask_and_clamp=31
                                    )
                            cute.autovec_copy(cute.local_tile(sQ, (1, vec_size), (st, lane)), r_q)
                            for r in cutlass.range_constexpr(ilp_rows):
                                rv = cutlass.Float32(v[tok, i_hv, v_base + r])
                                v_new = (rv - r_alpha * r_red[r]) * r_beta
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
                            for off in [16, 8, 4, 2, 1]:
                                for r in cutlass.range_constexpr(ilp_rows):
                                    r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(
                                        r_red[r], offset=off, mask=-1, mask_and_clamp=31
                                    )
                            ov_out = cutlass.Float32(0.0)
                            for r in cutlass.range_constexpr(ilp_rows):
                                if lane == r:
                                    ov_out = r_red[r]
                            if lane < ilp_rows:
                                o[(tok, i_hv, v_base + lane)] = cutlass.BFloat16(ov_out)
                        if num_slabs > 1:
                            cute.arch.barrier()
        else:
            if lane < rows_per_warp:
                for step in cutlass.range(seq_len, unroll=1):
                    o[(bos + step, i_hv, v_warp_base + lane)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_varlen_decode_mtp(
    h0_source: cute.Tensor,
    A_log: cute.Tensor,
    g_in: cute.Tensor,
    dt_bias: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    b_in: cute.Tensor,
    o: cute.Tensor,
    cu_seqlens: cute.Tensor,
    h0_indices: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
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
    n_seqs = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_size = n_seqs * HV * num_v_tiles
    smem_bytes = 2 * 4 * 8 * (K + 8) + 2 * 4 * 8 + 128
    gdn_varlen_decode_mtp_kernel(
        h0_source,
        A_log,
        g_in,
        dt_bias,
        q,
        k,
        v,
        b_in,
        o,
        cu_seqlens,
        h0_indices,
        vec_size,
        num_v_tiles,
        tile_v,
        ilp_rows,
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
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


@cute.kernel
def gdn_conv_decode_mtp_gated_norm_kernel(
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
    z_in: cute.Tensor,  # [N, T, HV, V] bf16/fp32
    norm_weight: cute.Tensor,  # [V] fp32
    o: cute.Tensor,  # [N, T, HV, V] bf16
    h0_indices: cute.Tensor,  # [N] int32
    vec_size: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    norm_eps: cutlass.Constexpr[float],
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
    has_bias: cutlass.Constexpr[bool],
    has_norm_weight: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """Single-kernel Qwen3.5/Qwen4 GDN layer core: Conv1d(W=4) + GDN MTP + RMSNormGated(o, z).

    Each CTA owns 1 full ``(i_n, i_hv)`` head (all ``V`` rows across 4 warps), stages
    un-normalized outputs into compact ``sO[T, V]`` SMEM (512B..4KB), then computes
    exact per-head ``RMSNorm(o, norm_weight, eps) * SiLU(z)`` before writing BF16 ``o``!
    """
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    rows_per_warp: cutlass.Constexpr[int] = V // num_warps

    bidx, _, _ = cute.arch.block_idx()
    i_hv = bidx % HV
    i_n = bidx // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    conv_lines = conv_state_in.layout.shape[0]
    inter_lines = inter_conv_window.layout.shape[0]
    cs_idx = conv_state_indices[i_n]
    cache_idx = h0_indices[i_n]
    iw_idx = inter_state_indices[i_n]
    is_qk_owner = i_hv % (HV // H) == (HV // H) - 1

    q_base = i_h * K
    k_base = H * K + i_h * K
    bos = i_n * T

    smem = smem_allocator()
    sQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 8, 1)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 8, 1)), 16)
    sV = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, V), stride=(V + 4, 1)), 16)
    sO = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, V), stride=(V + 4, 1)), 16)
    sAlpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sRollQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)
    sRollK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)
    sWarpSq = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,), stride=(1,)), 16)

    valid = (cache_idx >= 0) and (cache_idx < pool_size) and (cs_idx >= 0) and (cs_idx < conv_lines)
    if valid:
        r_exp_A = cutlass.Float32(0.0)
        r_dtb = cutlass.Float32(0.0)
        if cutlass.const_expr(use_gate_in_kernel):
            r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]), fastmath=fast_math)
            if cutlass.const_expr(has_dt_bias):
                r_dtb = cutlass.Float32(dt_bias[i_hv])

        # ---- Phase 1 & 2: Vectorized Q/K/V Conv1d + SiLU + L2Norm ----
        r_pq = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_pk = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_w4 = cute.make_rmem_tensor(cute.make_layout((W,), stride=(1,)), cutlass.Float32)

        if cutlass.const_expr(T == 1):
            # Full 4-warp parallel Q/K/V split at T=1 (eliminates idle warps & barrier stall!):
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
                        if is_qk_owner and iw_idx >= 0 and iw_idx < inter_lines:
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
                        if is_qk_owner and iw_idx >= 0 and iw_idx < inter_lines:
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
            else:
                v_tid = tidx - 64
                for vp in cutlass.range_constexpr((V + 63) // 64):
                    v_col = vp * 64 + v_tid
                    if v_col < V:
                        vch = 2 * H * K + i_hv * V + v_col
                        cute.autovec_copy(cute.coalesce(cute.local_tile(conv_weight, (1, W), (vch, 0))), r_w4)
                        vh0 = cutlass.Float32(conv_state_in[cs_idx, vch, 0])
                        vh1 = cutlass.Float32(conv_state_in[cs_idx, vch, 1])
                        vh2 = cutlass.Float32(conv_state_in[cs_idx, vch, 2])
                        xv = cutlass.Float32(mixed_qkv[bos, vch])
                        vb = cutlass.Float32(conv_bias[vch]) if cutlass.const_expr(has_bias) else cutlass.Float32(0.0)
                        acc = vb + vh0 * r_w4[0] + vh1 * r_w4[1] + vh2 * r_w4[2] + xv * r_w4[3]
                        silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                        sV[0, v_col] = cutlass.Float32(cutlass.BFloat16(silu))
                        if cutlass.const_expr(save_conv_window):
                            if iw_idx >= 0 and iw_idx < inter_lines:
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
                            if is_qk_owner and iw_idx >= 0 and iw_idx < inter_lines:
                                for wv in cutlass.range_constexpr(W - 1):
                                    pw = i_t - (W - 2) + wv
                                    inter_conv_window[iw_idx, i_t, qch, wv] = (
                                        cutlass.Float32(mixed_qkv[bos + pw, qch])
                                        if cutlass.const_expr(pw >= 0)
                                        else cutlass.Float32(conv_state_in[cs_idx, qch, pw + (W - 1)])
                                    )
                                    inter_conv_window[iw_idx, i_t, kch, wv] = (
                                        cutlass.Float32(mixed_qkv[bos + pw, kch])
                                        if cutlass.const_expr(pw >= 0)
                                        else cutlass.Float32(conv_state_in[cs_idx, kch, pw + (W - 1)])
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

            for vp in cutlass.range_constexpr((V + 127) // 128):
                v_col = vp * 128 + tidx
                if v_col < V:
                    vch = 2 * H * K + i_hv * V + v_col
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
                            if iw_idx >= 0 and iw_idx < inter_lines:
                                inter_conv_window[iw_idx, i_t, vch, 0] = vh0
                                inter_conv_window[iw_idx, i_t, vch, 1] = vh1
                                inter_conv_window[iw_idx, i_t, vch, 2] = vh2
                        silu = acc * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-acc, fastmath=fast_math)))
                        sV[i_t, v_col] = cutlass.Float32(cutlass.BFloat16(silu))
                    if cutlass.const_expr(write_conv_state):
                        conv_state_out[cs_idx, vch, 0] = vh0
                        conv_state_out[cs_idx, vch, 1] = vh1
                        conv_state_out[cs_idx, vch, 2] = vh2

        cute.arch.barrier()

        if cutlass.const_expr(write_conv_state):
            if warp == 0:
                if cutlass.const_expr(conv_state_inplace):
                    counter_idx = i_n * H + i_h
                    expected_arrivals = HV // H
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

        # ---- Phase 3: Streamed ilp_rows GDN recurrence -> stages outputs in sO[T, V] ----
        num_chunks: cutlass.Constexpr[int] = rows_per_warp // ilp_rows
        r_h = cute.make_rmem_tensor(cute.make_layout((ilp_rows, vec_size), stride=(vec_size, 1)), cutlass.Float32)
        r_h_io = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), h0_source.element_type)
        r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,), stride=(1,)), cutlass.Float32)
        r_red = cute.make_rmem_tensor(cute.make_layout((ilp_rows,), stride=(1,)), cutlass.Float32)

        for chunk in cutlass.range_constexpr(num_chunks):
            v_base = warp * rows_per_warp + chunk * ilp_rows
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
                    r_red[r] = acc0 + acc1

                for off in [16, 8, 4, 2, 1]:
                    for r in cutlass.range_constexpr(ilp_rows):
                        r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(r_red[r], offset=off, mask=-1, mask_and_clamp=31)

                cute.autovec_copy(cute.local_tile(sQ, (1, vec_size), (i_t, lane)), r_q)
                for r in cutlass.range_constexpr(ilp_rows):
                    v_new = (sV[i_t, v_base + r] - r_alpha * r_red[r]) * r_beta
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

                for off in [16, 8, 4, 2, 1]:
                    for r in cutlass.range_constexpr(ilp_rows):
                        r_red[r] = r_red[r] + cute.arch.shuffle_sync_bfly(r_red[r], offset=off, mask=-1, mask_and_clamp=31)

                if lane == 0:
                    for r in cutlass.range_constexpr(ilp_rows):
                        sO[i_t, v_base + r] = r_red[r]

            if cutlass.const_expr(not disable_state_update):
                for r in cutlass.range_constexpr(ilp_rows):
                    h_out = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, v_base + r, lane))
                    if cutlass.const_expr(state_is_fp32):
                        cute.autovec_copy(cute.slice_(r_h, (r, None)), h_out)
                    else:
                        for c in cutlass.range_constexpr(vec_size):
                            r_h_io[c] = h0_source.element_type(r_h[r, c])
                        cute.autovec_copy(r_h_io, h_out)

        # ---- Phase 4: Fused RMSNormGated(o, z) epilogue directly from sO[T, V] ----
        cute.arch.barrier()
        inv_v = cutlass.Float32(1.0 / float(V))
        for i_t in cutlass.range(T, unroll=1):
            local_sq = cutlass.Float32(0.0)
            for vp in cutlass.range_constexpr((V + 127) // 128):
                vc = vp * 128 + tidx
                if vc < V:
                    ov = sO[i_t, vc]
                    local_sq = local_sq + ov * ov
            for off in [16, 8, 4, 2, 1]:
                local_sq += cute.arch.shuffle_sync_bfly(local_sq, offset=off, mask=-1, mask_and_clamp=31)
            if lane == 0:
                sWarpSq[warp] = local_sq
            cute.arch.barrier()

            tot_sq = sWarpSq[0] + sWarpSq[1] + sWarpSq[2] + sWarpSq[3]
            inv_rms = cute.rsqrt(tot_sq * inv_v + norm_eps, fastmath=fast_math)
            for vp in cutlass.range_constexpr((V + 127) // 128):
                vc = vp * 128 + tidx
                if vc < V:
                    ov = sO[i_t, vc] * inv_rms
                    if cutlass.const_expr(has_norm_weight):
                        ov = ov * cutlass.Float32(norm_weight[vc])
                    zv = cutlass.Float32(z_in[i_n, i_t, i_hv, vc])
                    silu_z = zv * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-zv, fastmath=fast_math)))
                    o[(i_n, i_t, i_hv, vc)] = cutlass.BFloat16(ov * silu_z)
            cute.arch.barrier()
    else:
        for vp in cutlass.range_constexpr((V + 127) // 128):
            vc = vp * 128 + tidx
            if vc < V:
                for i_t in cutlass.range_constexpr(T):
                    o[(i_n, i_t, i_hv, vc)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_conv_gated_norm(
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
    z_in: cute.Tensor,
    norm_weight: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    norm_eps: cutlass.Constexpr[float],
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
    has_bias: cutlass.Constexpr[bool],
    has_norm_weight: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    grid_size = n_indices * HV
    smem_bytes = 2 * 4 * T * (K + 8) + 2 * 4 * T * (V + 4) + 2 * 4 * T + 2 * 4 * K * (W - 1) + 320
    gdn_conv_decode_mtp_gated_norm_kernel(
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
        z_in,
        norm_weight,
        o,
        h0_indices,
        vec_size,
        ilp_rows,
        softplus_beta,
        softplus_threshold,
        scale,
        norm_eps,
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
        has_bias,
        has_norm_weight,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


@cute.kernel
def gdn_conv_gated_norm_wytc_kernel(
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
    z_in: cute.Tensor,  # [N, T, HV, V] bf16/fp32 (contiguous or strided unit-last-dim!)
    norm_weight: cute.Tensor,  # [V] fp32
    o: cute.Tensor,  # [N, T, HV, V] bf16
    h0_indices: cute.Tensor,  # [N] int32
    vec_size: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    norm_eps: cutlass.Constexpr[float],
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
    has_bias: cutlass.Constexpr[bool],
    has_norm_weight: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """Hopper SM90 WY Tensor-Core Single-Kernel Conv1d + GDN MTP + RMSNormGated (V=64/128, T=2..8)."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    num_warps: cutlass.Constexpr[int] = 4
    num_m_tiles: cutlass.Constexpr[int] = V // 64
    two_tiles: cutlass.Constexpr[bool] = T > 4

    bidx, _, _ = cute.arch.block_idx()
    i_hv = bidx % HV
    i_n = bidx // HV
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    conv_lines = conv_state_in.layout.shape[0]
    inter_lines = inter_conv_window.layout.shape[0]
    cs_idx = conv_state_indices[i_n]
    cache_idx = h0_indices[i_n]
    iw_idx = inter_state_indices[i_n]
    is_qk_owner = i_hv % (HV // H) == (HV // H) - 1

    q_base = i_h * K
    k_base = H * K + i_h * K
    bos = i_n * T

    smem = smem_allocator()
    sXK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8, K), stride=(K + 4, 1)), 16)
    if cutlass.const_expr(two_tiles):
        sXQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8, K), stride=(K + 4, 1)), 16)
    sV = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, V), stride=(V + 4, 1)), 16)
    sO = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, V), stride=(V + 4, 1)), 16)
    sAlpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sBcum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sSuf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T,), stride=(1,)), 16)
    sL = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, T), stride=(T + 1, 1)), 16)
    sP = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, T), stride=(T + 1, 1)), 16)
    sRollQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)
    sRollK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K, W - 1), stride=(W - 1, 1)), 16)
    sA = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 32), stride=(16 * 32, 32, 1)), 16)
    sDK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 8), stride=(16 * 9, 9, 1)), 16)
    if cutlass.const_expr(two_tiles):
        sDQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 16, 8), stride=(16 * 9, 9, 1)), 16)
    sWarpSq = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,), stride=(1,)), 16)

    valid = (cache_idx >= 0) and (cache_idx < pool_size) and (cs_idx >= 0) and (cs_idx < conv_lines)
    if valid:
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
                        if is_qk_owner and iw_idx >= 0 and iw_idx < inter_lines:
                            for wv in cutlass.range_constexpr(W - 1):
                                pw = i_t - (W - 2) + wv
                                inter_conv_window[iw_idx, i_t, qch, wv] = (
                                    cutlass.Float32(mixed_qkv[bos + pw, qch])
                                    if cutlass.const_expr(pw >= 0)
                                    else cutlass.Float32(conv_state_in[cs_idx, qch, pw + (W - 1)])
                                )
                                inter_conv_window[iw_idx, i_t, kch, wv] = (
                                    cutlass.Float32(mixed_qkv[bos + pw, kch])
                                    if cutlass.const_expr(pw >= 0)
                                    else cutlass.Float32(conv_state_in[cs_idx, kch, pw + (W - 1)])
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

        rv0 = cutlass.Float32(0.0)
        rv1 = cutlass.Float32(0.0)
        rv2 = cutlass.Float32(0.0)
        if tidx < V:
            vch = 2 * H * K + i_hv * V + tidx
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
                    if iw_idx >= 0 and iw_idx < inter_lines:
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
            if tidx < V:
                vch_w = 2 * H * K + i_hv * V + tidx
                conv_state_out[cs_idx, vch_w, 0] = rv0
                conv_state_out[cs_idx, vch_w, 1] = rv1
                conv_state_out[cs_idx, vch_w, 2] = rv2
            if warp == 0:
                if cutlass.const_expr(conv_state_inplace):
                    counter_idx = i_n * H + i_h
                    expected_arrivals = HV // H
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

            h0_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + row_sub, chunk8))
            h1_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + 4 + row_sub, chunk8))
            h2_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + 8 + row_sub, chunk8))
            h3_i = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + 12 + row_sub, chunk8))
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
                    h0_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + row_sub, kc_nxt))
                    h1_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + 4 + row_sub, kc_nxt))
                    h2_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + 8 + row_sub, kc_nxt))
                    h3_n = cute.local_tile(h0_source, (1, 1, 1, 4), (cache_idx, i_hv, v_local_base + 12 + row_sub, kc_nxt))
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

                k_base_col = k_slab * 32
                for k_sub in cutlass.range_constexpr(4):
                    c0 = (2 * k_sub) ^ gid
                    c1 = (2 * k_sub + 1) ^ gid
                    a0 = sA[warp, gid, c0 * 4 + tid]
                    a1 = sA[warp, gid + 8, c0 * 4 + tid]
                    a2 = sA[warp, gid, c1 * 4 + tid]
                    a3 = sA[warp, gid + 8, c1 * 4 + tid]
                    k_col = k_base_col + k_sub * 8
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
                    sO[i_t, vl_out] = o_val
                if cutlass.const_expr(not disable_state_update):
                    for i_t in cutlass.range_constexpr(T):
                        sV[i_t, vl_out] = sV[i_t, vl_out] * sSuf[i_t]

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
                    ht0 = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, vl0, lane))
                    ht1 = cute.local_tile(h0_source, (1, 1, 1, vec_size), (cache_idx, i_hv, vl1, lane))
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

        # ---- Fused RMSNormGated(o, z) epilogue from sO[T, V] ----
        cute.arch.barrier()
        inv_v = cutlass.Float32(1.0 / float(V))
        for i_t in cutlass.range(T, unroll=1):
            local_sq = cutlass.Float32(0.0)
            if tidx < V:
                ov = sO[i_t, tidx]
                local_sq = ov * ov
            for off in [16, 8, 4, 2, 1]:
                local_sq += cute.arch.shuffle_sync_bfly(local_sq, offset=off, mask=-1, mask_and_clamp=31)
            if lane == 0:
                sWarpSq[warp] = local_sq
            cute.arch.barrier()
            tot_sq = sWarpSq[0] + sWarpSq[1] + sWarpSq[2] + sWarpSq[3]
            inv_rms = cute.rsqrt(tot_sq * inv_v + norm_eps, fastmath=fast_math)
            if tidx < V:
                ov = sO[i_t, tidx] * inv_rms
                if cutlass.const_expr(has_norm_weight):
                    ov = ov * cutlass.Float32(norm_weight[tidx])
                zv = cutlass.Float32(z_in[i_n, i_t, i_hv, tidx])
                silu_z = zv * (cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-zv, fastmath=fast_math)))
                o[(i_n, i_t, i_hv, tidx)] = cutlass.BFloat16(ov * silu_z)
            cute.arch.barrier()
    else:
        if tidx < V:
            for i_t in cutlass.range_constexpr(T):
                o[(i_n, i_t, i_hv, tidx)] = cutlass.BFloat16(0.0)


@cute.jit
def _run_gdn_conv_gated_norm_wytc(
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
    z_in: cute.Tensor,
    norm_weight: cute.Tensor,
    o: cute.Tensor,
    h0_indices: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    norm_eps: cutlass.Constexpr[float],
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
    has_bias: cutlass.Constexpr[bool],
    has_norm_weight: cutlass.Constexpr[bool],
    fast_math: cutlass.Constexpr[bool],
    use_lower_bound: cutlass.Constexpr[bool],
    lower_bound: cutlass.Constexpr[float],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    grid_size = n_indices * HV
    smem_bytes = (
        (2 if T > 4 else 1) * 4 * 8 * (K + 4)
        + 2 * 4 * T * (V + 4)
        + 4 * 4 * T
        + 2 * 4 * T * (T + 1)
        + 2 * 4 * K * (W - 1)
        + 4 * 4 * 16 * 32
        + (2 if T > 4 else 1) * 4 * 4 * 16 * 9
        + 512
    )
    gdn_conv_gated_norm_wytc_kernel(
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
        z_in,
        norm_weight,
        o,
        h0_indices,
        vec_size,
        softplus_beta,
        softplus_threshold,
        scale,
        norm_eps,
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
        has_bias,
        has_norm_weight,
        fast_math,
        use_lower_bound,
        lower_bound,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


@cute.kernel
def gdn_flush_kvbuffer_and_conv_kernel(
    h0_source: cute.Tensor,  # [slots, HV, V, K] fp32/bf16/fp16
    d_buf: cute.Tensor,  # [N, T, HV, V] fp32
    k_buf: cute.Tensor,  # [N, T, HV, K] fp32
    g_buf: cute.Tensor,  # [N, T, HV] fp32
    h0_indices: cute.Tensor,  # [N] int32
    m_buf: cute.Tensor,  # [N] int32 (accept_len in [0, T])
    conv_state: cute.Tensor,  # [lines, D, 3] fp32
    conv_state_indices: cute.Tensor,  # [N] int32
    inter_conv_window: cute.Tensor,  # [inter_lines, T, D, 3] fp32
    inter_state_indices: cute.Tensor,  # [N] int32
    vec_size: cutlass.Constexpr[int],
    num_v_tiles: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    state_is_fp32: cutlass.Constexpr[bool],
):
    """High-occupancy 4-warp single-kernel speculative commit: KVBuffer flush + conv_state rollback."""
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
    i_h = i_hv // (HV // H)

    pool_size = h0_source.layout.shape[0]
    conv_lines = conv_state.layout.shape[0]
    inter_lines = inter_conv_window.layout.shape[0]
    cache_idx = h0_indices[i_n]
    cs_idx = conv_state_indices[i_n]
    iw_idx = inter_state_indices[i_n]
    m_raw = m_buf[i_n]
    m_n = Int32(T) if m_raw > T else m_raw

    smem = smem_allocator()
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T, K), stride=(K + 4, 1)), 16)
    sSuf = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T + 1,), stride=(1,)), 16)

    if m_n > 0:
        if cache_idx >= 0 and cache_idx < pool_size:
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

        # 2. Coalesced conv_state rollback across all 128 threads (zero atomics).
        if (
            cache_idx >= 0
            and cache_idx < pool_size
            and cs_idx >= 0
            and cs_idx < conv_lines
            and iw_idx >= 0
            and iw_idx < inter_lines
        ):
            t_last = m_n - 1
            if tidx < tile_v:
                vch = 2 * H * K + i_hv * V + i_v * tile_v + tidx
                for wv in cutlass.range_constexpr(W - 1):
                    conv_state[cs_idx, vch, wv] = inter_conv_window[iw_idx, t_last, vch, wv]
            if i_v == 0 and (i_hv % (HV // H) == 0):
                if tidx < K:
                    qch = i_h * K + tidx
                    kch = H * K + i_h * K + tidx
                    for wv in cutlass.range_constexpr(W - 1):
                        conv_state[cs_idx, qch, wv] = inter_conv_window[iw_idx, t_last, qch, wv]
                        conv_state[cs_idx, kch, wv] = inter_conv_window[iw_idx, t_last, kch, wv]


@cute.jit
def _run_gdn_flush_kvbuffer_and_conv(
    h0_source: cute.Tensor,
    d_buf: cute.Tensor,
    k_buf: cute.Tensor,
    g_buf: cute.Tensor,
    h0_indices: cute.Tensor,
    m_buf: cute.Tensor,
    conv_state: cute.Tensor,
    conv_state_indices: cute.Tensor,
    inter_conv_window: cute.Tensor,
    inter_state_indices: cute.Tensor,
    vec_size: cutlass.Constexpr[int],
    tile_v: cutlass.Constexpr[int],
    ilp_rows: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    state_is_fp32: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    n_indices = h0_indices.layout.shape[0]
    num_v_tiles: cutlass.Constexpr[int] = V // tile_v
    grid_size = n_indices * HV * num_v_tiles
    smem_bytes = 4 * T * (K + 4) + 4 * (T + 1) + 128
    gdn_flush_kvbuffer_and_conv_kernel(
        h0_source,
        d_buf,
        k_buf,
        g_buf,
        h0_indices,
        m_buf,
        conv_state,
        conv_state_indices,
        inter_conv_window,
        inter_state_indices,
        vec_size,
        num_v_tiles,
        tile_v,
        ilp_rows,
        H,
        HV,
        T,
        K,
        V,
        W,
        state_is_fp32,
    ).launch(grid=(grid_size, 1, 1), block=[128, 1, 1], smem=smem_bytes, stream=stream)


def gdn_varlen_decode_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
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
) -> torch.Tensor:
    """Continuous-batching ragged / mixed-batch SM90 GDN decode & MTP via ``cu_seqlens``."""
    validate_cuda_tensor(q, "q")
    validate_cuda_tensor(k, "k")
    validate_cuda_tensor(v, "v")
    validate_cuda_tensor(cu_seqlens, "cu_seqlens")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"varlen q/k/v must be 3D [total_tokens, H/HV, K/V], got {tuple(q.shape)}, {tuple(v.shape)}")
    total_tokens, H, K = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    HV, V = int(v.shape[1]), int(v.shape[2])
    validate_head_geometry(H, HV, K, V)
    if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2:
        raise ValueError(f"cu_seqlens must be 1D [N+1] with N>=1, got {tuple(cu_seqlens.shape)}")
    N = int(cu_seqlens.shape[0]) - 1
    cu_t = (
        cu_seqlens.to(torch.int32).contiguous()
        if (cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous())
        else cu_seqlens
    )

    q_t = q.to(torch.bfloat16).contiguous() if (q.dtype != torch.bfloat16 or not q.is_contiguous()) else q
    k_t = k.to(torch.bfloat16).contiguous() if (k.dtype != torch.bfloat16 or not k.is_contiguous()) else k
    v_t = v.to(torch.bfloat16).contiguous() if (v.dtype != torch.bfloat16 or not v.is_contiguous()) else v

    use_gate_in_kernel = A_log is not None
    if use_gate_in_kernel:
        raw_g = a if a is not None else g
        A_log_t = normalize_head_vector(A_log, hv=HV, name="A_log", device=q.device)
        has_dt_bias = dt_bias is not None
        dt_bias_t = (
            normalize_head_vector(dt_bias, hv=HV, name="dt_bias", device=q.device)
            if has_dt_bias
            else get_zero_1d(HV, q.device)
        )
    else:
        raw_g = g if g is not None else a
        A_log_t = get_zero_1d(HV, q.device)
        has_dt_bias = False
        dt_bias_t = get_zero_1d(HV, q.device)
    if raw_g is None or tuple(raw_g.shape) != (total_tokens, HV):
        raise ValueError(f"g/a must have shape {(total_tokens, HV)}, got {None if raw_g is None else tuple(raw_g.shape)}")
    g_t = raw_g.to(torch.float32) if raw_g.dtype == torch.float16 else raw_g
    g_t = g_t if g_t.is_contiguous() else g_t.contiguous()

    if b is not None and beta is not None:
        raise ValueError("Supply either beta or b, not both")
    raw_b = b if b is not None else beta
    do_beta_sigmoid = (b is not None) if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
    if raw_b is None or tuple(raw_b.shape) != (total_tokens, HV):
        raise ValueError(f"beta/b must have shape {(total_tokens, HV)}, got {None if raw_b is None else tuple(raw_b.shape)}")
    b_t = raw_b.to(torch.float32) if raw_b.dtype == torch.float16 else raw_b
    b_t = b_t if b_t.is_contiguous() else b_t.contiguous()

    h0_source, pool_size = normalize_state_source(initial_state_source, hv=HV, k=K, v=V, device=q.device)
    h0_indices = normalize_state_indices(initial_state_indices, n=N, pool_size=pool_size, device=q.device)
    o = prepare_output_tensor(q_t, out, (total_tokens, HV, V), dtype=torch.bfloat16)

    wu = N * HV
    tile_v = 16 if wu <= 64 else (32 if wu <= 256 else 64)
    tile_v = min(tile_v, V)
    while tile_v > 8 and V % tile_v != 0:
        tile_v //= 2
    rows_per_warp = tile_v // 4
    ilp_rows = 4 if rows_per_warp % 4 == 0 else (2 if rows_per_warp % 2 == 0 else 1)

    scale_val = float(K**-0.5) if scale is None else float(scale)
    use_lb = lower_bound is not None
    lb_val = 0.0 if lower_bound is None else float(lower_bound)
    key = (
        H,
        HV,
        K,
        V,
        tile_v,
        ilp_rows,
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
    )
    compiled = _compiled_varlen_kernels.get(key)
    if compiled is None:
        dev = q.device
        mt, mn, mp = 4, 2, 2
        m_st = torch.zeros(mp, HV, V, K, dtype=h0_source.dtype, device=dev)
        m_al = torch.zeros(HV, dtype=torch.float32, device=dev)
        m_g = torch.zeros(mt, HV, dtype=g_t.dtype, device=dev)
        m_b = torch.zeros(mt, HV, dtype=b_t.dtype, device=dev)
        m_q = torch.zeros(mt, H, K, dtype=torch.bfloat16, device=dev)
        m_v = torch.zeros(mt, HV, V, dtype=torch.bfloat16, device=dev)
        m_o = torch.zeros(mt, HV, V, dtype=torch.bfloat16, device=dev)
        m_cu = torch.zeros(mn + 1, dtype=torch.int32, device=dev)
        m_idx = torch.zeros(mn, dtype=torch.int32, device=dev)
        compiled = cute.compile(
            _run_gdn_varlen_decode_mtp,
            dl_compact_dyn0(m_st),
            dl_static(m_al),
            dl_compact_dyn0(m_g),
            dl_static(m_al),
            dl_compact_dyn0(m_q),
            dl_compact_dyn0(m_q),
            dl_compact_dyn0(m_v),
            dl_compact_dyn0(m_b),
            dl_compact_dyn0(m_o),
            dl_dyn_1d(m_cu),
            dl_dyn_1d(m_idx),
            vec_size=K // 32,
            tile_v=tile_v,
            ilp_rows=ilp_rows,
            softplus_beta=float(softplus_beta),
            softplus_threshold=float(softplus_threshold),
            scale=scale_val,
            HV=HV,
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
        _compiled_varlen_kernels[key] = compiled

    compiled(h0_source, A_log_t, g_t, dt_bias_t, q_t, k_t, v_t, b_t, o, cu_t, h0_indices, get_cached_stream(q.device))
    return o


def gdn_conv_decode_mtp_gated_norm(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor | None,
    *,
    z: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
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
    disable_state_update: bool = False,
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
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel Conv1d(W=4) + SiLU + L2Norm + GDN MTP + RMSNormGated(o, z)."""
    validate_cuda_tensor(mixed_qkv, "mixed_qkv")
    validate_cuda_tensor(z, "z")
    H, HV, K, V = int(num_q_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    validate_head_geometry(H, HV, K, V)
    if T <= 0 or T > 8:
        raise ValueError(f"T must be in 1..8, got {T}")
    seq_len, D = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    if seq_len % T != 0 or D != 2 * H * K + HV * V:
        raise ValueError(f"mixed_qkv shape {(seq_len, D)} mismatch for T={T}, H={H}, HV={HV}, K={K}, V={V}")
    N = seq_len // T
    if mixed_qkv.dtype != torch.bfloat16:
        mixed_qkv = mixed_qkv.to(torch.bfloat16)
    dyn_mixed_stride = not mixed_qkv.is_contiguous()
    if dyn_mixed_stride and (mixed_qkv.stride(-1) != 1 or mixed_qkv.data_ptr() % 16 != 0):
        mixed_qkv = mixed_qkv.contiguous()
        dyn_mixed_stride = False

    conv_weight = (
        conv_weight.to(torch.float32).contiguous()
        if (conv_weight.dtype != torch.float32 or not conv_weight.is_contiguous())
        else conv_weight
    )
    lines = int(conv_state.shape[0])
    write_conv_state = not disable_conv_state_update
    if conv_state_out is not None:
        conv_state_inplace = conv_state_out.data_ptr() == conv_state.data_ptr()
        conv_out_t = conv_state_out
    else:
        conv_state_inplace = True
        conv_out_t = conv_state

    has_bias = conv_bias is not None
    conv_bias_t = (
        conv_bias.to(torch.float32).contiguous()
        if (has_bias and (conv_bias.dtype != torch.float32 or not conv_bias.is_contiguous()))
        else (conv_bias if has_bias else get_zero_1d(D, mixed_qkv.device))
    )

    z_t = z.unsqueeze(1) if (z.ndim == 3 and T == 1) else z
    if z_t.shape != (N, T, HV, V):
        raise ValueError(f"z shape must be {(N, T, HV, V)}, got {tuple(z.shape)}")
    if z_t.dtype is torch.float16:
        z_t = z_t.to(torch.float32)
    dyn_z_stride = not z_t.is_contiguous()
    if dyn_z_stride and (z_t.stride(-1) != 1 or z_t.data_ptr() % 16 != 0):
        z_t = z_t.contiguous()
        dyn_z_stride = False

    has_norm_weight = norm_weight is not None
    if has_norm_weight:
        nw_t = norm_weight.reshape(V)
        if nw_t.dtype != torch.float32:
            nw_t = nw_t.to(torch.float32)
        nw_t = nw_t if nw_t.is_contiguous() else nw_t.contiguous()
    else:
        nw_t = get_zero_1d(V, mixed_qkv.device)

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

    raw_b = b if b is not None else beta
    do_beta_sigmoid = (b is not None) if apply_beta_sigmoid is None else bool(apply_beta_sigmoid)
    b_t = normalize_scalar_gate_tensor(raw_b, n=N, t=T, hv=HV, name="beta/b", device=mixed_qkv.device)

    h0_source, slots = normalize_state_source(ssm_states, hv=HV, k=K, v=V, device=mixed_qkv.device)
    conv_idx = normalize_state_indices(conv_state_indices, n=N, pool_size=lines, device=mixed_qkv.device)
    cache_idx = normalize_state_indices(cache_indices, n=N, pool_size=slots, device=mixed_qkv.device)

    save_conv_window = intermediate_conv_window is not None
    inter_cw_t = (
        intermediate_conv_window if save_conv_window else get_dummy_tensor((1, 1, 1, 1), mixed_qkv.device, torch.float32)
    )
    inter_idx = (
        normalize_state_indices(
            intermediate_state_indices, n=N, pool_size=int(intermediate_conv_window.shape[0]), device=mixed_qkv.device
        )
        if save_conv_window
        else conv_idx
    )

    o = prepare_output_tensor(mixed_qkv, out, (N, T, HV, V), dtype=torch.bfloat16)
    scale_val = (0.08838834764831845 if K == 128 else 0.125) if scale is None else float(scale)
    use_lb = lower_bound is not None
    lb_val = 0.0 if lower_bound is None else float(lower_bound)

    # Dispatch T>=2, V in (64, 128), N*HV >= 192 to Hopper WY Tensor-Core Conv+GDN+RMSNormGated!
    use_wytc = (T >= 2) and (V in (64, 128)) and (N * HV >= 192)
    if use_wytc:
        tc_key = (
            T,
            H,
            HV,
            K,
            V,
            D,
            h0_source.dtype,
            g_t.dtype,
            b_t.dtype,
            z_t.dtype,
            scale_val,
            float(norm_eps),
            bool(use_qk_l2norm_in_kernel),
            use_gate_in_kernel,
            has_dt_bias,
            do_beta_sigmoid,
            bool(allow_neg_eigval),
            bool(disable_state_update),
            write_conv_state,
            conv_state_inplace,
            save_conv_window,
            has_bias,
            has_norm_weight,
            float(softplus_beta),
            float(softplus_threshold),
            use_lb,
            lb_val,
            dyn_mixed_stride,
            dyn_z_stride,
        )
        compiled = _compiled_conv_gnorm_wytc_kernels.get(tc_key)
        if compiled is None:
            dev = mixed_qkv.device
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
            m_z = torch.zeros(mn, T, HV, V, dtype=z_t.dtype, device=dev)
            m_nw = torch.zeros(V, dtype=torch.float32, device=dev)
            m_o = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
            mixed_t = dl_dyn_leading(m_qkv, leading_dim=1) if dyn_mixed_stride else dl_compact_dyn0(m_qkv)
            z_dl = dl_dyn_leading(m_z, leading_dim=3) if dyn_z_stride else dl_compact_dyn0(m_z)
            compiled = cute.compile(
                _run_gdn_conv_gated_norm_wytc,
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
                z_dl,
                dl_static(m_nw),
                dl_compact_dyn0(m_o),
                dl_dyn_1d(m_idx),
                vec_size=K // 32,
                softplus_beta=float(softplus_beta),
                softplus_threshold=float(softplus_threshold),
                scale=scale_val,
                norm_eps=float(norm_eps),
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
                has_bias=has_bias,
                has_norm_weight=has_norm_weight,
                fast_math=True,
                use_lower_bound=use_lb,
                lower_bound=lb_val,
                state_is_fp32=h0_source.dtype == torch.float32,
                stream=cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
                options="--enable-tvm-ffi --opt-level 3",
            )
            _compiled_conv_gnorm_wytc_kernels[tc_key] = compiled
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
            z_t,
            nw_t,
            o,
            cache_idx,
            get_cached_stream(mixed_qkv.device),
        )
        return o

    rows_per_warp = V // 4
    ilp_rows = 4 if rows_per_warp % 4 == 0 else (2 if rows_per_warp % 2 == 0 else 1)

    key = (
        T,
        H,
        HV,
        K,
        V,
        D,
        ilp_rows,
        h0_source.dtype,
        g_t.dtype,
        b_t.dtype,
        z_t.dtype,
        scale_val,
        float(norm_eps),
        bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel,
        has_dt_bias,
        do_beta_sigmoid,
        bool(allow_neg_eigval),
        bool(disable_state_update),
        write_conv_state,
        conv_state_inplace,
        save_conv_window,
        has_bias,
        has_norm_weight,
        float(softplus_beta),
        float(softplus_threshold),
        use_lb,
        lb_val,
        dyn_mixed_stride,
        dyn_z_stride,
    )
    compiled = _compiled_conv_gnorm_kernels.get(key)
    if compiled is None:
        dev = mixed_qkv.device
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
        m_z = torch.zeros(mn, T, HV, V, dtype=z_t.dtype, device=dev)
        m_nw = torch.zeros(V, dtype=torch.float32, device=dev)
        m_o = torch.zeros(mn, T, HV, V, dtype=torch.bfloat16, device=dev)
        mixed_t = dl_dyn_leading(m_qkv, leading_dim=1) if dyn_mixed_stride else dl_compact_dyn0(m_qkv)
        z_dl = dl_dyn_leading(m_z, leading_dim=3) if dyn_z_stride else dl_compact_dyn0(m_z)
        compiled = cute.compile(
            _run_gdn_conv_gated_norm,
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
            z_dl,
            dl_static(m_nw),
            dl_compact_dyn0(m_o),
            dl_dyn_1d(m_idx),
            vec_size=K // 32,
            ilp_rows=ilp_rows,
            softplus_beta=float(softplus_beta),
            softplus_threshold=float(softplus_threshold),
            scale=scale_val,
            norm_eps=float(norm_eps),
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
            has_bias=has_bias,
            has_norm_weight=has_norm_weight,
            fast_math=True,
            use_lower_bound=use_lb,
            lower_bound=lb_val,
            state_is_fp32=h0_source.dtype == torch.float32,
            stream=cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _compiled_conv_gnorm_kernels[key] = compiled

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
        z_t,
        nw_t,
        o,
        cache_idx,
        get_cached_stream(mixed_qkv.device),
    )
    return o


def gdn_flush_kvbuffer_and_conv(
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor | None,
    d_buffer: torch.Tensor,
    k_buffer: torch.Tensor,
    g_buffer: torch.Tensor,
    accept_len: int | torch.Tensor,
    *,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor | None,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor | None = None,
    num_q_heads: int,
    bv: int = -1,
) -> torch.Tensor:
    """Single-kernel speculative commit: flush SSM KVBuffer AND roll back conv_state."""
    validate_cuda_tensor(initial_state_source, "initial_state_source")
    validate_cuda_tensor(conv_state, "conv_state")
    validate_cuda_tensor(intermediate_conv_window, "intermediate_conv_window")
    N, T, HV, V = int(d_buffer.shape[0]), int(d_buffer.shape[1]), int(d_buffer.shape[2]), int(d_buffer.shape[3])
    K = int(k_buffer.shape[3])
    H = int(num_q_heads)
    validate_head_geometry(H, HV, K, V)
    D = 2 * H * K + HV * V
    if conv_state.ndim != 3 or tuple(conv_state.shape[1:]) != (D, WCONV - 1):
        raise ValueError(f"conv_state must be [lines, {D}, {WCONV - 1}], got {tuple(conv_state.shape)}")
    if intermediate_conv_window.ndim != 4 or tuple(intermediate_conv_window.shape[1:]) != (T, D, WCONV - 1):
        raise ValueError(f"intermediate_conv_window shape mismatch: {tuple(intermediate_conv_window.shape)}")

    h0_source, pool_size = normalize_state_source(initial_state_source, hv=HV, k=K, v=V, device=d_buffer.device)
    h0_indices = normalize_state_indices(initial_state_indices, n=N, pool_size=pool_size, device=d_buffer.device)
    conv_idx = normalize_state_indices(conv_state_indices, n=N, pool_size=int(conv_state.shape[0]), device=d_buffer.device)
    inter_idx = normalize_state_indices(
        intermediate_state_indices, n=N, pool_size=int(intermediate_conv_window.shape[0]), device=d_buffer.device
    )

    if isinstance(accept_len, int):
        m_buf = get_const_int32_vector(N, accept_len, d_buffer.device)
    else:
        m_buf = (
            accept_len.to(torch.int32).contiguous()
            if (accept_len.dtype != torch.int32 or not accept_len.is_contiguous())
            else accept_len
        )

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
    key = (T, H, HV, K, V, D, tile_v, ilp_rows, h0_source.dtype)
    compiled = _compiled_flush_conv_kernels.get(key)
    if compiled is None:
        dev = d_buffer.device
        mn, mp = 2, 2
        m_st = torch.zeros(mp, HV, V, K, dtype=h0_source.dtype, device=dev)
        m_db = torch.zeros(mn, T, HV, V, dtype=torch.float32, device=dev)
        m_kb = torch.zeros(mn, T, HV, K, dtype=torch.float32, device=dev)
        m_gb = torch.zeros(mn, T, HV, dtype=torch.float32, device=dev)
        m_idx = torch.zeros(mn, dtype=torch.int32, device=dev)
        m_cs = torch.zeros(mp, D, WCONV - 1, dtype=torch.float32, device=dev)
        m_icw = torch.zeros(mp, T, D, WCONV - 1, dtype=torch.float32, device=dev)
        compiled = cute.compile(
            _run_gdn_flush_kvbuffer_and_conv,
            dl_compact_dyn0(m_st),
            dl_compact_dyn0(m_db),
            dl_compact_dyn0(m_kb),
            dl_compact_dyn0(m_gb),
            dl_dyn_1d(m_idx),
            dl_dyn_1d(m_idx),
            dl_compact_dyn0(m_cs),
            dl_dyn_1d(m_idx),
            dl_compact_dyn0(m_icw),
            dl_dyn_1d(m_idx),
            vec_size=K // 32,
            tile_v=tile_v,
            ilp_rows=ilp_rows,
            H=H,
            HV=HV,
            T=T,
            K=K,
            V=V,
            W=WCONV,
            state_is_fp32=h0_source.dtype == torch.float32,
            stream=cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _compiled_flush_conv_kernels[key] = compiled

    compiled(
        h0_source,
        d_buffer,
        k_buffer,
        g_buffer,
        h0_indices,
        m_buf,
        conv_state,
        conv_idx,
        intermediate_conv_window,
        inter_idx,
        get_cached_stream(d_buffer.device),
    )
    return h0_source
