# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 CuTe DSL KDA fused WY dq+kg backward kernel.

One 128-thread CTA owns one (chunk, value-head) work unit and runs the
chunkwise backward GEMMs with warp-level ``mma.sync.m16n8k16``.  All tiles are
64x64 padded row-major SMEM; no TMA/WGMMA/tcgen05 is used.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

BT = 64
BK = 64
BV = 64
HEAD_DIM = 128
THREADS_PER_CTA = 128
SMEM_STRIDE = BT + 8  # 72: 16-byte aligned padded rows
SMEM_BYTES = (
    5 * BT * SMEM_STRIDE * 2  # sA + sT0..sT3
    + 2 * BT * 64 * 4  # sG + sF32
    + 3 * 64 * 4  # sBeta, sDb, sDgk
)


@cute.jit
def _load_bf16_tile3d(
    dst,
    src,
    row_base: cutlass.Int32,
    head: cutlass.Int32,
    col_base: cutlass.Int32,
    valid_rows: cutlass.Int32,
    tidx: cutlass.Int32,
):
    for it in cutlass.range(32):
        flat = it * THREADS_PER_CTA + tidx
        r = flat // 64
        c = flat % 64
        val = cutlass.BFloat16(0.0)
        if r < valid_rows:
            val = src[row_base + r, head, col_base + c]
        dst[r, c] = val


@cute.jit
def _load_bf16_tile4d(
    dst, src, chunk: cutlass.Int32, head: cutlass.Int32, row_base: cutlass.Int32, col_base: cutlass.Int32, tidx: cutlass.Int32
):
    for it in cutlass.range(32):
        flat = it * THREADS_PER_CTA + tidx
        r = flat // 64
        c = flat % 64
        dst[r, c] = src[chunk, head, row_base + r, col_base + c]


@cute.jit
def _load_fp32_tile3d(
    dst,
    src,
    row_base: cutlass.Int32,
    head: cutlass.Int32,
    col_base: cutlass.Int32,
    valid_rows: cutlass.Int32,
    tidx: cutlass.Int32,
):
    for it in cutlass.range(32):
        flat = it * THREADS_PER_CTA + tidx
        r = flat // 64
        c = flat % 64
        val = cutlass.Float32(0.0)
        if r < valid_rows:
            val = src[row_base + r, head, col_base + c]
        dst[r, c] = val


@cute.jit
def _gemm64(mma, acc, sA, sB, tidx: cutlass.Int32):
    """acc += A @ B^T with logical A,[N,K] B stored row-major."""
    thr = mma.get_slice(tidx)
    tCrA = mma.make_fragment_A(thr.partition_A(sA))
    tCrB = mma.make_fragment_B(thr.partition_B(sB))
    uatom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16)
    tcA = cute.make_tiled_copy_A(uatom, mma)
    tcB = cute.make_tiled_copy_B(uatom, mma)
    sA_slice = tcA.get_slice(tidx)
    sB_slice = tcB.get_slice(tidx)
    tArA = sA_slice.retile(tCrA)
    tBrB = sB_slice.retile(tCrB)
    tSsA = sA_slice.partition_S(sA)
    tSsB = sB_slice.partition_S(sB)
    for kb in cutlass.range(cute.size(tCrA, mode=[2]), unroll_full=True):
        cute.copy(tcA, tSsA[None, None, kb], tArA[None, None, kb])
        cute.copy(tcB, tSsB[None, None, kb], tBrB[None, None, kb])
        cute.gemm(mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)


@cute.kernel
def _bwd_wy_kernel(
    do_in: cute.Tensor,
    h_in: cute.Tensor,
    vnew_in: cute.Tensor,
    dh_in: cute.Tensor,
    g_in: cute.Tensor,
    q_in: cute.Tensor,
    k_in: cute.Tensor,
    dq_out: cute.Tensor,
    dk_out: cute.Tensor,
    dg_out: cute.Tensor,
    dv_in: cute.Tensor,
    v_in: cute.Tensor,
    A_in: cute.Tensor,
    dA_out: cute.Tensor,
    dv2_out: cute.Tensor,
    db_out: cute.Tensor,
    beta_in: cute.Tensor,
    cu_seqlens: cute.Tensor,
    chunk_indices: cute.Tensor,
    H: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    num_seqs: cutlass.Int32,
    T_total: cutlass.Int32,
    total_nt: cutlass.Int32,
    total_units: cutlass.Int32,
    scale: cutlass.Float32,
):
    tidx, _, _ = cute.arch.thread_idx()
    work_idx, _, _ = cute.arch.block_idx()

    i_t = work_idx // HV
    head_idx = work_idx % HV
    gva_ratio = HV // H
    qk_head = head_idx // gva_ratio
    batch_idx = chunk_indices[i_t, 0]
    tile_idx = chunk_indices[i_t, 1]
    row_base = cutlass.Int32(0)
    sub_seq_len = cutlass.Int32(0)
    if batch_idx >= cutlass.Int32(0):
        if batch_idx < num_seqs:
            seq_tok_offset = cu_seqlens[batch_idx]
            seq_end = cu_seqlens[batch_idx + cutlass.Int32(1)]
            if tile_idx >= cutlass.Int32(0):
                if tile_idx <= (T_total + cutlass.Int32(BT - 1)) // cutlass.Int32(BT):
                    if seq_tok_offset >= cutlass.Int32(0):
                        if seq_end <= T_total:
                            if seq_end > seq_tok_offset:
                                cand = seq_tok_offset + tile_idx * cutlass.Int32(BT)
                                if cand >= seq_tok_offset:
                                    if cand < seq_end:
                                        row_base = cand
                                        sub_seq_len = cutlass.min(cutlass.Int32(BT), seq_end - cand)

    smem = cutlass.utils.SmemAllocator()
    bf = cutlass.BFloat16
    f32 = cutlass.Float32
    smem_bf = cute.make_layout((BT, BT), stride=(SMEM_STRIDE, 1))
    smem_f32 = cute.make_layout((BT, 64), stride=(64, 1))
    sA = smem.allocate_tensor(bf, smem_bf, 16)
    sT0 = smem.allocate_tensor(bf, smem_bf, 16)
    sT1 = smem.allocate_tensor(bf, smem_bf, 16)
    sT2 = smem.allocate_tensor(bf, smem_bf, 16)
    sT3 = smem.allocate_tensor(bf, smem_bf, 16)
    sG = smem.allocate_tensor(f32, smem_f32, 16)
    sF32 = smem.allocate_tensor(f32, smem_f32, 16)
    sBeta = smem.allocate_tensor(f32, cute.make_layout((BT,), stride=(1,)), 16)
    sDb = smem.allocate_tensor(f32, cute.make_layout((BT,), stride=(1,)), 16)
    sDgk = smem.allocate_tensor(f32, cute.make_layout((BK,), stride=(1,)), 16)

    sTtrans = cute.make_layout((64, 64), stride=(1, SMEM_STRIDE))
    sA_T = cute.make_tensor(sA.iterator, sTtrans)
    sT0_T = cute.make_tensor(sT0.iterator, sTtrans)
    sT1_T = cute.make_tensor(sT1.iterator, sTtrans)
    sT3_T = cute.make_tensor(sT3.iterator, sTtrans)

    op = warp.MmaF16BF16Op(bf, f32, (16, 8, 16))
    mma = cute.make_tiled_mma(op, cute.make_layout((4, 1, 1)), permutation_mnk=(64, 64, 16))
    thr = mma.get_slice(tidx)
    coords = thr.partition_C(cute.make_identity_tensor((64, 64)))
    acc_dA = thr.make_fragment_C(mma.partition_shape_C((64, 64)))
    acc_dq = thr.make_fragment_C(mma.partition_shape_C((64, 64)))
    acc_dw = thr.make_fragment_C(mma.partition_shape_C((64, 64)))
    acc_dk = thr.make_fragment_C(mma.partition_shape_C((64, 64)))
    acc_dA.fill(f32(0.0))

    # beta and db accumulators
    if tidx < cutlass.Int32(BT):
        if tidx < sub_seq_len:
            sBeta[tidx] = f32(beta_in[row_base + tidx, head_idx])
        else:
            sBeta[tidx] = f32(0.0)
        sDb[tidx] = f32(0.0)
    # Load A tile
    for it in cutlass.range(32):
        flat = it * cutlass.Int32(THREADS_PER_CTA) + tidx
        r = flat // cutlass.Int32(BT)
        c = flat % cutlass.Int32(BT)
        val = bf(0.0)
        if r < sub_seq_len:
            val = A_in[row_base + r, head_idx, c]
        sA[r, c] = val
    cute.arch.sync_threads()

    # ---------------- Phase 1: dv2 / db_v / dA_raw (dv @ v^T) ----------------
    for v_tile in cutlass.range(2):
        v_base = cutlass.Int32(v_tile * BV)
        _load_bf16_tile3d(sT0, dv_in, row_base, head_idx, v_base, sub_seq_len, tidx)
        _load_bf16_tile3d(sT1, v_in, row_base, head_idx, v_base, sub_seq_len, tidx)
        cute.arch.sync_threads()
        # dv2_raw = A @ dv
        acc_dq.fill(f32(0.0))
        _gemm64(mma, acc_dq, sA_T, sT0_T, tidx)
        # store dv2_out = dv2_raw * beta; stage dv2_raw * v for db_v
        for item in cutlass.range_constexpr(cute.size(acc_dq)):
            r = coords[item][0]
            c = coords[item][1]
            beta_r = sBeta[r]
            if r < sub_seq_len:
                dv2_out[row_base + r, head_idx, v_base + c] = bf(acc_dq[item] * beta_r)
            sF32[r, c] = acc_dq[item] * f32(sT1[r, c])
        cute.arch.sync_threads()
        if tidx < cutlass.Int32(BT):
            row_sum = f32(0.0)
            for j in cutlass.range_constexpr(BT):
                row_sum = row_sum + sF32[tidx, j]
            sDb[tidx] = sDb[tidx] + row_sum
        # dA_raw += dv @ v^T (accumulated over v tiles)
        _gemm64(mma, acc_dA, sT0, sT1, tidx)
        cute.arch.sync_threads()

    # ---------------- Phase 2: per k tile (BK=64) ----------------
    for k_tile in cutlass.range(2):
        k_base = cutlass.Int32(k_tile * BK)
        acc_dq.fill(f32(0.0))
        acc_dw.fill(f32(0.0))
        acc_dk.fill(f32(0.0))
        if tidx < cutlass.Int32(BK):
            sDgk[tidx] = f32(0.0)
        cute.arch.sync_threads()

        for v_tile in cutlass.range(2):
            v_base = cutlass.Int32(v_tile * BV)
            _load_bf16_tile4d(sT0, h_in, i_t, head_idx, k_base, v_base, tidx)
            _load_bf16_tile3d(sT1, do_in, row_base, head_idx, v_base, sub_seq_len, tidx)
            cute.arch.sync_threads()
            # dq += do @ h^T
            _gemm64(mma, acc_dq, sT1, sT0, tidx)
            cute.arch.sync_threads()
            # dw += dv @ h^T
            _load_bf16_tile3d(sT1, dv_in, row_base, head_idx, v_base, sub_seq_len, tidx)
            cute.arch.sync_threads()
            _gemm64(mma, acc_dw, sT1, sT0, tidx)
            cute.arch.sync_threads()
            # dk += v_new @ dh^T; h * dh column sum for dgk
            _load_bf16_tile3d(sT1, vnew_in, row_base, head_idx, v_base, sub_seq_len, tidx)
            _load_bf16_tile4d(sT2, dh_in, i_t, head_idx, k_base, v_base, tidx)
            cute.arch.sync_threads()
            _gemm64(mma, acc_dk, sT1, sT2, tidx)
            if tidx < cutlass.Int32(BK):
                col_sum = f32(0.0)
                for j in cutlass.range_constexpr(BV):
                    col_sum = col_sum + f32(sT0[tidx, j]) * f32(sT2[tidx, j])
                sDgk[tidx] = sDgk[tidx] + col_sum
            cute.arch.sync_threads()

        # Load q, k, g for this k tile
        _load_bf16_tile3d(sT0, q_in, row_base, qk_head, k_base, sub_seq_len, tidx)
        _load_bf16_tile3d(sT1, k_in, row_base, qk_head, k_base, sub_seq_len, tidx)
        _load_fp32_tile3d(sG, g_in, row_base, head_idx, k_base, sub_seq_len, tidx)
        cute.arch.sync_threads()

        # Gate dq, stage kg, and write dq
        for item in cutlass.range_constexpr(cute.size(acc_dq)):
            r = coords[item][0]
            c = coords[item][1]
            g_val = sG[r, c]
            exp_g = cute.math.exp2(g_val)
            dq_val = acc_dq[item] * exp_g * scale
            if r < sub_seq_len:
                dq_out[row_base + r, head_idx, k_base + c] = dq_val
            q_val = f32(sT0[r, c])
            acc_dq[item] = q_val * dq_val  # dg_part1
            k_val = f32(sT1[r, c])
            sT2[r, c] = bf(k_val * exp_g)
        # -dw bf16 for dA and dkgb
        for item in cutlass.range_constexpr(cute.size(acc_dw)):
            r = coords[item][0]
            c = coords[item][1]
            sT3[r, c] = bf(-acc_dw[item])
        cute.arch.sync_threads()

        # dA += dw @ kg^T (use bf16 kg in sT2 and bf16 dw in sT3)
        _gemm64(mma, acc_dA, sT3, sT2, tidx)
        # dkgb = A @ dw -> reuse acc_dw
        acc_dw.fill(f32(0.0))
        _gemm64(mma, acc_dw, sA_T, sT3_T, tidx)
        cute.arch.sync_threads()

        # dk_pre *= exp2(gn - g); write kdk = k * dk_pre for dgk reduction
        gn_row = cutlass.max(sub_seq_len - cutlass.Int32(1), cutlass.Int32(0))
        for item in cutlass.range_constexpr(cute.size(acc_dk)):
            r = coords[item][0]
            c = coords[item][1]
            factor = f32(0.0)
            if r < sub_seq_len:
                gn = sG[gn_row, c]
                factor = cute.math.exp2(gn - sG[r, c])
            dk_pre = acc_dk[item] * factor
            acc_dk[item] = dk_pre
            sF32[r, c] = f32(sT1[r, c]) * dk_pre
        cute.arch.sync_threads()

        # dgk = exp2(gn) * sum_v(h*dh) + sum_t(kdk)
        if tidx < cutlass.Int32(BK):
            kdk_sum = f32(0.0)
            for j in cutlass.range_constexpr(BT):
                kdk_sum = kdk_sum + sF32[j, tidx]
            sDgk[tidx] = cute.math.exp2(sG[gn_row, tidx]) * sDgk[tidx] + kdk_sum
        cute.arch.sync_threads()

        # db_k = sum_k dkgb * kg (kg fp32 recomputed from k and g)
        for item in cutlass.range_constexpr(cute.size(acc_dw)):
            r = coords[item][0]
            c = coords[item][1]
            exp_g = cute.math.exp2(sG[r, c])
            kg_f = f32(sT1[r, c]) * exp_g
            sF32[r, c] = acc_dw[item] * kg_f
        cute.arch.sync_threads()
        if tidx < cutlass.Int32(BT):
            row_sum = f32(0.0)
            for j in cutlass.range_constexpr(BK):
                row_sum = row_sum + sF32[tidx, j]
            sDb[tidx] = sDb[tidx] + row_sum
        cute.arch.sync_threads()

        # Final dk and dg
        for item in cutlass.range_constexpr(cute.size(acc_dk)):
            r = coords[item][0]
            c = coords[item][1]
            g_val = sG[r, c]
            exp_g = cute.math.exp2(g_val)
            beta_r = sBeta[r]
            kg_f = f32(sT1[r, c]) * exp_g
            dk_pre = acc_dk[item]
            dkgb = acc_dw[item]
            kdk = f32(sT1[r, c]) * dk_pre
            dg_val = acc_dq[item] - kdk + kg_f * dkgb * beta_r
            if r == gn_row:
                dg_val = dg_val + sDgk[c]
            dk_val = dk_pre + dkgb * exp_g * beta_r
            if r < sub_seq_len:
                dk_out[row_base + r, head_idx, k_base + c] = dk_val
                dg_out[row_base + r, head_idx, k_base + c] = dg_val
        cute.arch.sync_threads()

    # ---------------- Phase 3: dA post-processing ----------------
    # M = lower_tri_strict(dA_raw * beta[col]) in bf16
    for item in cutlass.range_constexpr(cute.size(acc_dA)):
        r = coords[item][0]
        c = coords[item][1]
        val = f32(0.0)
        if r < sub_seq_len:
            if c < sub_seq_len:
                if r > c:
                    val = acc_dA[item] * sBeta[c]
        sT0[r, c] = bf(val)
    cute.arch.sync_threads()
    # temp = M @ A
    acc_dq.fill(f32(0.0))
    _gemm64(mma, acc_dq, sT0, sA, tidx)
    for item in cutlass.range_constexpr(cute.size(acc_dq)):
        r = coords[item][0]
        c = coords[item][1]
        sT1[r, c] = bf(acc_dq[item])
    cute.arch.sync_threads()
    # dA_final = -lower_tri_strict(A @ temp)
    acc_dw.fill(f32(0.0))
    _gemm64(mma, acc_dw, sA_T, sT1_T, tidx)
    for item in cutlass.range_constexpr(cute.size(acc_dw)):
        r = coords[item][0]
        c = coords[item][1]
        val = f32(0.0)
        if r < sub_seq_len:
            if c < sub_seq_len:
                if r > c:
                    val = -acc_dw[item]
        if r < sub_seq_len:
            dA_out[row_base + r, head_idx, c] = val

    if tidx < cutlass.Int32(BT):
        if tidx < sub_seq_len:
            db_out[row_base + tidx, head_idx] = sDb[tidx]
    return


@cute.jit
def _bwd_wy_launch(
    do_in: cute.Tensor,
    h_in: cute.Tensor,
    vnew_in: cute.Tensor,
    dh_in: cute.Tensor,
    g_in: cute.Tensor,
    q_in: cute.Tensor,
    k_in: cute.Tensor,
    dq_out: cute.Tensor,
    dk_out: cute.Tensor,
    dg_out: cute.Tensor,
    dv_in: cute.Tensor,
    v_in: cute.Tensor,
    A_in: cute.Tensor,
    dA_out: cute.Tensor,
    dv2_out: cute.Tensor,
    db_out: cute.Tensor,
    beta_in: cute.Tensor,
    cu_seqlens: cute.Tensor,
    chunk_indices: cute.Tensor,
    H: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    num_seqs: cutlass.Int32,
    T_total: cutlass.Int32,
    total_nt: cutlass.Int32,
    total_units: cutlass.Int32,
    scale: cutlass.Float32,
    stream: cuda_drv.CUstream,
):
    _bwd_wy_kernel(
        do_in,
        h_in,
        vnew_in,
        dh_in,
        g_in,
        q_in,
        k_in,
        dq_out,
        dk_out,
        dg_out,
        dv_in,
        v_in,
        A_in,
        dA_out,
        dv2_out,
        db_out,
        beta_in,
        cu_seqlens,
        chunk_indices,
        H,
        HV,
        K,
        V,
        num_seqs,
        T_total,
        total_nt,
        total_units,
        scale,
    ).launch(grid=(total_units, 1, 1), block=[THREADS_PER_CTA, 1, 1], smem=SMEM_BYTES, stream=stream)


_bwd_wy_cache: dict = {}
_torch_to_cutlass_dtype = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}
_cu_stream_cache: dict[int, cuda_drv.CUstream] = {}
_warm_compiled_cache: dict = {}


def _get_current_custream(device: torch.device | None = None) -> cuda_drv.CUstream:
    ptr = int(torch.cuda.current_stream(device).cuda_stream)
    cached = _cu_stream_cache.get(ptr)
    if cached is None:
        if len(_cu_stream_cache) >= 64:
            _cu_stream_cache.pop(next(iter(_cu_stream_cache)))
        cached = cuda_drv.CUstream(ptr)
        _cu_stream_cache[ptr] = cached
    return cached


def _validated_cu_seqlens(cu_seqlens: torch.Tensor, total_t: int) -> list[int]:
    cu_values = cu_seqlens.detach().to("cpu").tolist()
    if cu_values[0] != 0:
        raise ValueError(f"cu_seqlens must start at 0, got {cu_values[0]}")
    if cu_values[-1] != total_t:
        raise ValueError(f"cu_seqlens[-1] must equal T_total={total_t}, got {cu_values[-1]}")
    if any(b < a for a, b in zip(cu_values, cu_values[1:])):
        raise ValueError("cu_seqlens must be non-decreasing")
    return cu_values


def _build_packed_chunk_indices(cu_values: list[int], chunk_size: int, device: torch.device) -> torch.Tensor:
    """Build a private canonical chunk map; never reads the shared metadata cache."""
    rows = [
        (batch, tile)
        for batch, (start, end) in enumerate(zip(cu_values, cu_values[1:]))
        for tile in range((end - start + chunk_size - 1) // chunk_size)
    ]
    if not rows:
        raise ValueError("chunk_indices must contain at least one chunk")
    return torch.tensor(rows, dtype=torch.int32, device=device).contiguous()


def _validate_chunk_map(
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    total_t: int,
    chunk_size: int,
) -> None:
    """Validate packed chunk metadata and ensure every chunk token row is covered."""
    cu_values = _validated_cu_seqlens(cu_seqlens, total_t)
    seq_lens = [b - a for a, b in zip(cu_values, cu_values[1:])]
    tiles_per_seq = [(length + chunk_size - 1) // chunk_size for length in seq_lens]
    expected_chunks = sum(tiles_per_seq)
    total_nt = int(chunk_indices.shape[0])
    if total_nt != expected_chunks:
        raise ValueError(f"chunk_indices must cover every sequence chunk: expected {expected_chunks}, got {total_nt}")
    ci_cpu = chunk_indices.detach().to("cpu")
    batch = ci_cpu[:, 0].to(torch.int64)
    tile = ci_cpu[:, 1].to(torch.int64)
    num_seqs = len(seq_lens)
    if torch.any(batch < 0) or torch.any(batch >= num_seqs):
        raise ValueError(f"chunk_indices batch ids must be in [0, {num_seqs})")
    limits = torch.tensor(tiles_per_seq, dtype=torch.int64, device="cpu")
    if torch.any(tile < 0) or torch.any(tile >= limits[batch]):
        raise ValueError("chunk_indices tile ids must be within each sequence's chunk range")
    if torch.unique(torch.stack((batch, tile), dim=1), dim=0).shape[0] != total_nt:
        raise ValueError("chunk_indices must not contain duplicate (batch, tile) entries")
    expected_rows = [
        (b, t)
        for b, (start, end) in enumerate(zip(cu_values, cu_values[1:]))
        for t in range((end - start + chunk_size - 1) // chunk_size)
    ]
    if list(zip(batch.tolist(), tile.tolist())) != expected_rows:
        raise ValueError("chunk_indices must be in canonical (batch, tile) order")


_UNIFORM_METADATA_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _build_uniform_metadata(B: int, T: int, chunk_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build private fixed-length metadata; never aliases public metadata caches."""
    cu = torch.arange(0, (B + 1) * T, step=T, dtype=torch.int32, device=device)
    nt = (T + chunk_size - 1) // chunk_size
    batch = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(nt)
    tile = torch.arange(nt, dtype=torch.int32, device=device).repeat(B)
    ci = torch.stack((batch, tile), dim=1).contiguous()
    return cu, ci


def _get_uniform_metadata(B: int, T: int, chunk_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.is_inference_mode_enabled():
        return _build_uniform_metadata(B, T, chunk_size, device)
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    key = (B, T, chunk_size, device, stream_ptr)
    cached = _UNIFORM_METADATA_CACHE.get(key)
    if cached is not None:
        return cached
    metadata = _build_uniform_metadata(B, T, chunk_size, device)
    if len(_UNIFORM_METADATA_CACHE) >= 64:
        _UNIFORM_METADATA_CACHE.pop(next(iter(_UNIFORM_METADATA_CACHE)))
    _UNIFORM_METADATA_CACHE[key] = metadata
    return metadata


def _get_compiled_bwd_wy(H: int, HV: int, K: int, V: int, beta_dtype: torch.dtype, device: torch.device):
    key = (H, HV, K, V, beta_dtype, device.index if device.index is not None else 0)
    cached = _bwd_wy_cache.get(key)
    if cached is not None:
        return cached
    with torch.cuda.device(device):
        sym_b = cute.sym_int()
        sym_nt = cute.sym_int()
        sym_cu = cute.sym_int()
        sym_ci = cute.sym_int()
        bf = cutlass.BFloat16
        f32 = cutlass.Float32
        do_fake = make_fake_compact_tensor(bf, (sym_b, HV, V), stride_order=(2, 1, 0), assumed_align=16)
        h_fake = make_fake_compact_tensor(bf, (sym_nt, HV, K, V), stride_order=(3, 2, 1, 0), assumed_align=16)
        vnew_fake = make_fake_compact_tensor(bf, (sym_b, HV, V), stride_order=(2, 1, 0), assumed_align=16)
        dh_fake = make_fake_compact_tensor(bf, (sym_nt, HV, K, V), stride_order=(3, 2, 1, 0), assumed_align=16)
        g_fake = make_fake_compact_tensor(f32, (sym_b, HV, K), stride_order=(2, 1, 0), assumed_align=16)
        q_fake = make_fake_compact_tensor(bf, (sym_b, H, K), stride_order=(2, 1, 0), assumed_align=16)
        k_fake = make_fake_compact_tensor(bf, (sym_b, H, K), stride_order=(2, 1, 0), assumed_align=16)
        dq_fake = make_fake_compact_tensor(f32, (sym_b, HV, K), stride_order=(2, 1, 0), assumed_align=16)
        dk_fake = make_fake_compact_tensor(f32, (sym_b, HV, K), stride_order=(2, 1, 0), assumed_align=16)
        dg_fake = make_fake_compact_tensor(f32, (sym_b, HV, K), stride_order=(2, 1, 0), assumed_align=16)
        dv_fake = make_fake_compact_tensor(bf, (sym_b, HV, V), stride_order=(2, 1, 0), assumed_align=16)
        v_fake = make_fake_compact_tensor(bf, (sym_b, HV, V), stride_order=(2, 1, 0), assumed_align=16)
        A_fake = make_fake_compact_tensor(bf, (sym_b, HV, BT), stride_order=(2, 1, 0), assumed_align=16)
        dA_fake = make_fake_compact_tensor(f32, (sym_b, HV, BT), stride_order=(2, 1, 0), assumed_align=16)
        dv2_fake = make_fake_compact_tensor(bf, (sym_b, HV, V), stride_order=(2, 1, 0), assumed_align=16)
        db_fake = make_fake_compact_tensor(f32, (sym_b, HV), stride_order=(1, 0), assumed_align=16)
        beta_fake = make_fake_compact_tensor(
            _torch_to_cutlass_dtype[beta_dtype], (sym_b, HV), stride_order=(1, 0), assumed_align=16
        )
        cu_fake = make_fake_compact_tensor(cutlass.Int32, (sym_cu,), assumed_align=4)
        ci_fake = make_fake_compact_tensor(cutlass.Int32, (sym_ci, 2), stride_order=(1, 0), assumed_align=4)
        stream_fake = make_fake_stream()
        compiled_fn = cute.compile(
            _bwd_wy_launch,
            do_fake,
            h_fake,
            vnew_fake,
            dh_fake,
            g_fake,
            q_fake,
            k_fake,
            dq_fake,
            dk_fake,
            dg_fake,
            dv_fake,
            v_fake,
            A_fake,
            dA_fake,
            dv2_fake,
            db_fake,
            beta_fake,
            cu_fake,
            ci_fake,
            H,
            HV,
            K,
            V,
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Float32(1.0),
            stream_fake,
            options="--enable-tvm-ffi --opt-level=3",
        )
    _bwd_wy_cache[key] = compiled_fn
    return compiled_fn


def _check_state_extent(total_nt: int, HV: int, K: int, V: int) -> None:
    state_elements = total_nt * HV * K * V
    if state_elements >= 2**31:
        raise ValueError(
            f"SM80 bwd_wy_dqkg requires fewer than 2**31 intermediate h/dH state elements per device, "
            f"got {state_elements} ({total_nt} chunks * {HV} heads * {K} * {V})"
        )


def chunk_kda_bwd_wy_dqkg_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM80 fused WY dq+kg KDA backward wrapper (FLA-compatible)."""
    if chunk_size != 64:
        raise ValueError(f"SM80 bwd_wy_dqkg requires chunk_size=64, got {chunk_size}")
    if not isinstance(q, torch.Tensor) or q.ndim != 4:
        raise ValueError("q must be a rank-4 tensor [B,T,H,K]")
    B, T, H, K = q.shape
    if H <= 0 or K != HEAD_DIM:
        raise ValueError(f"SM80 bwd_wy_dqkg requires H>0 and K={HEAD_DIM}, got H={H}, K={K}")
    if not isinstance(v, torch.Tensor) or v.ndim != 4:
        raise ValueError("v must be a rank-4 tensor [B,T,HV,V]")
    if v.shape[0] != B or v.shape[1] != T:
        raise ValueError(f"v batch/token shape must be ({B},{T}), got {tuple(v.shape[:2])}")
    HV, V = v.shape[2], v.shape[3]
    if HV < H or HV % H != 0:
        raise ValueError(f"HV ({HV}) must be >= H ({H}) and divisible by H")
    if V != HEAD_DIM:
        raise ValueError(f"SM80 bwd_wy_dqkg requires V={HEAD_DIM}, got V={V}")
    if B <= 0 or T <= 0:
        raise ValueError(f"B and T must be positive, got B={B}, T={T}")
    T_total = B * T
    device = q.device
    if not device.type == "cuda":
        raise ValueError("SM80 bwd_wy_dqkg requires CUDA tensors")
    if scale is None:
        scale = K**-0.5
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("scale must be a finite number")
    if not math.isfinite(float(scale)):
        raise ValueError("scale must be finite")
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SM80 bwd_wy_dqkg does not support CUDA graph capture: chunk-map validation runs on the host")

    expected = {
        "q": (q, (B, T, H, K), torch.bfloat16),
        "k": (k, (B, T, H, K), torch.bfloat16),
        "v": (v, (B, T, HV, V), torch.bfloat16),
        "v_new": (v_new, (B, T, HV, V), torch.bfloat16),
        "g": (g, (B, T, HV, K), torch.float32),
        "beta": (beta, (B, T, HV), None),
        "A": (A, (B, T, HV, BT), torch.bfloat16),
        "do": (do, (B, T, HV, V), torch.bfloat16),
        "dv": (dv, (B, T, HV, V), torch.bfloat16),
    }
    for name, (tensor, shape, dtype) in expected.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} shape must be {shape}, got {tuple(tensor.shape)}")
        if dtype is not None and tensor.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
        if tensor.device != device or not tensor.is_cuda:
            raise ValueError(f"{name} must be on {device}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if beta.dtype not in _torch_to_cutlass_dtype or beta.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"beta must be float32 or bfloat16, got {beta.dtype}")
    for name, tensor in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("v_new", v_new),
        ("g", g),
        ("beta", beta),
        ("A", A),
        ("do", do),
        ("dv", dv),
    ):
        if tensor.data_ptr() % 16 != 0:
            raise ValueError(f"{name} data pointer must be 16-byte aligned")

    cu_seqlens_generated = cu_seqlens is None
    chunk_indices_generated = chunk_indices is None
    uniform_chunk_indices = None
    if cu_seqlens_generated:
        cu_seqlens, uniform_chunk_indices = _get_uniform_metadata(B, T, chunk_size, device)
    if not isinstance(cu_seqlens, torch.Tensor):
        raise TypeError("cu_seqlens must be a tensor")
    if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2 or cu_seqlens.dtype != torch.int32:
        raise ValueError("cu_seqlens must be a rank-1 int32 tensor with at least 2 entries")
    if cu_seqlens.device != device or not cu_seqlens.is_contiguous() or cu_seqlens.data_ptr() % 4 != 0:
        raise ValueError("cu_seqlens must be contiguous on the input device")
    if chunk_indices_generated:
        if cu_seqlens_generated:
            chunk_indices = uniform_chunk_indices
        else:
            cu_values = _validated_cu_seqlens(cu_seqlens, T_total)
            chunk_indices = _build_packed_chunk_indices(cu_values, chunk_size, device)
    if not isinstance(chunk_indices, torch.Tensor):
        raise TypeError("chunk_indices must be a tensor")
    if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2 or chunk_indices.dtype != torch.int32:
        raise ValueError("chunk_indices must be int32 shape [NT, 2]")
    if chunk_indices.device != device or not chunk_indices.is_contiguous() or chunk_indices.data_ptr() % 4 != 0:
        raise ValueError("chunk_indices must be contiguous on the input device")
    total_nt = int(chunk_indices.shape[0])
    if total_nt <= 0:
        raise ValueError("chunk_indices must contain at least one chunk")
    _check_state_extent(total_nt, HV, K, V)
    for name, tensor in (("h", h), ("dh", dh)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.ndim != 5 or tuple(tensor.shape[2:]) != (HV, K, V):
            raise ValueError(f"{name} must have shape [B,NT,{HV},{K},{V}], got {tuple(tensor.shape)}")
        if tensor.dtype != torch.bfloat16 or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous bfloat16 on {device}")
        if tensor.data_ptr() % 16 != 0:
            raise ValueError(f"{name} data pointer must be 16-byte aligned")
        if tensor.shape[0] != B or tensor.shape[1] * B != total_nt:
            raise ValueError(f"{name} shape must have B*NT == {total_nt}, got B={tensor.shape[0]}, NT={tensor.shape[1]}")

    total_units = total_nt * HV
    if total_units > (1 << 31) - 1:
        raise ValueError(f"SM80 bwd_wy_dqkg work units exceed grid.x limit: {total_units}")

    with torch.cuda.device(device):
        if not (cu_seqlens_generated and chunk_indices_generated):
            _validate_chunk_map(cu_seqlens, chunk_indices, T_total, chunk_size)
        dq = torch.empty(1, T_total, HV, K, dtype=torch.float32, device=device)
        dk = torch.empty(1, T_total, HV, K, dtype=torch.float32, device=device)
        dv2 = torch.empty(1, T_total, HV, V, dtype=torch.bfloat16, device=device)
        db = torch.empty(1, T_total, HV, dtype=torch.float32, device=device)
        dg = torch.empty(1, T_total, HV, K, dtype=torch.float32, device=device)
        dA = torch.empty(1, T_total, HV, BT, dtype=torch.float32, device=device)

        compiled = _get_compiled_bwd_wy(H, HV, K, V, beta.dtype, device)
        compiled(
            do.view(T_total, HV, V),
            h.view(total_nt, HV, K, V),
            v_new.view(T_total, HV, V),
            dh.view(total_nt, HV, K, V),
            g.view(T_total, HV, K),
            q.view(T_total, H, K),
            k.view(T_total, H, K),
            dq.view(T_total, HV, K),
            dk.view(T_total, HV, K),
            dg.view(T_total, HV, K),
            dv.view(T_total, HV, V),
            v.view(T_total, HV, V),
            A.view(T_total, HV, BT),
            dA.view(T_total, HV, BT),
            dv2.view(T_total, HV, V),
            db.view(T_total, HV),
            beta.view(T_total, HV),
            cu_seqlens,
            chunk_indices,
            cu_seqlens.shape[0] - 1,
            T_total,
            total_nt,
            total_units,
            cutlass.Float32(float(scale)),
            _get_current_custream(device),
        )

    dq = dq.reshape(B, T, HV, K)
    dk = dk.reshape(B, T, HV, K)
    dv2 = dv2.reshape(B, T, HV, V)
    db = db.reshape(B, T, HV)
    dg = dg.reshape(B, T, HV, K)
    dA = dA.reshape(B, T, HV, BT)
    return dq, dk, dv2, db, dg, dA


__all__ = ["chunk_kda_bwd_wy_dqkg_fused"]
