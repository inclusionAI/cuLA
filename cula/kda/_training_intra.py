# Copyright 2025-2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""SM80/SM90/SM100 modular chunk KDA intra-chunk wrapper and helpers."""

import os

import torch
import triton
import triton.language as tl

from cula._vendor.fla.ops.kda.chunk_intra import chunk_kda_bwd_intra as chunk_kda_bwd_intra_triton
from cula._vendor.fla.ops.kda.chunk_intra import chunk_kda_fwd_intra as chunk_kda_fwd_intra_triton
from cula._vendor.fla.ops.utils import prepare_chunk_indices
from cula._vendor.fla.ops.utils.op import exp2, gather
from cula._vendor.fla.utils import IS_GATHER_SUPPORTED
from cula.utils import get_device_sm_version, prepare_uniform_cu_seqlens

_BWD_INTRA_BACKEND_ENV = "CULA_KDA_BWD_INTRA_BACKEND"


def _normalize_bwd_intra_backend() -> str:
    backend = os.getenv(_BWD_INTRA_BACKEND_ENV, "cutedsl").strip().lower()
    backend = {"cute": "cutedsl", "cute_dsl": "cutedsl"}.get(backend, backend)
    if backend not in {"cutedsl", "triton"}:
        raise ValueError(f"Unsupported {_BWD_INTRA_BACKEND_ENV}={backend!r}. Expected one of: cutedsl, triton.")
    return backend


def _prepare_bwd_intra_varlen_metadata(
    batch_size: int,
    seqlen: int,
    device: torch.device,
    cu_seqlens: torch.IntTensor | None,
    chunk_indices: torch.IntTensor | None,
    chunk_size: int,
) -> tuple[torch.IntTensor, torch.IntTensor]:
    if cu_seqlens is None:
        cu_seqlens = prepare_uniform_cu_seqlens(batch_size, seqlen, device, torch.int32)
    elif cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)

    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    elif chunk_indices.dtype != torch.int32:
        chunk_indices = chunk_indices.to(torch.int32)
    return cu_seqlens, chunk_indices


def _is_bwd_intra_cutedsl_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    chunk_size: int,
    safe_gate: bool,
) -> bool:
    major, minor = get_device_sm_version(q.device)
    return (
        (major, minor) in ((9, 0), (10, 0), (10, 3))
        and safe_gate
        and chunk_size == 64
        and q.shape[-1] == 128
        and g.shape[2] == q.shape[2]
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and dAqk.dtype == torch.float32
        and dAkk.dtype == torch.float32
        and dq.dtype == torch.float32
        and dk.dtype == torch.float32
        and db.dtype == torch.float32
        and dg.dtype == torch.float32
    )


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["B", "T"])
def chunk_kda_bwd_kernel_intra(
    q,
    k,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dq2,
    dk,
    dk2,
    dg,
    dg2,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    i_kc, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    i_k, i_i = i_kc // NC, i_kc % NC

    all = B * T
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos
    bos = bos.to(tl.int64)

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv

    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    dg2 += (bos * HV + i_hv) * K
    db += (i_k * all + bos) * HV + i_hv

    p_g = tl.make_block_ptr(g, (T, K), (HV * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)

    p_b = tl.make_block_ptr(beta, (T,), (HV,), (i_ti,), (BC,), (0,))
    b_b = tl.load(p_b, boundary_check=(0,))

    b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)
    if i_i > 0:
        p_gn = g + i_ti.to(tl.int64) * HV * K + o_k
        # [BK,]
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(0, i_i):
            p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_gk = tl.make_block_ptr(g, (T, K), (HV * K, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_dAqk = tl.make_block_ptr(dAqk, (T, BT), (HV * BT, 1), (i_ti, i_j * BC), (BC, BC), (1, 0))
            p_dAkk = tl.make_block_ptr(dAkk, (T, BT), (HV * BT, 1), (i_ti, i_j * BC), (BC, BC), (1, 0))
            # [BC, BK]
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_gk = tl.load(p_gk, boundary_check=(0, 1))
            b_kg = b_k * exp2(b_gn - b_gk)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, boundary_check=(0, 1))
            b_dAkk = tl.load(p_dAkk, boundary_check=(0, 1))
            # [BC, BK]
            b_dq2 += tl.dot(b_dAqk, b_kg)
            b_dk2 += tl.dot(b_dAkk, b_kg)
        b_gqn = exp2(b_g - b_gn)
        b_dq2 *= b_gqn
        b_dk2 *= b_gqn

    o_i = tl.arange(0, BC)
    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i).to(tl.int64) * HV * BT + i_i * BC
    p_kj = k + i_ti.to(tl.int64) * H * K + o_k
    p_gkj = g + i_ti.to(tl.int64) * HV * K + o_k

    p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_k = tl.load(p_k, boundary_check=(0, 1))

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.full([1, BK], min(BC // 2, T - i_ti - 1), dtype=tl.int16), axis=0)
        else:
            p_gn = g + (i_ti + min(BC // 2, T - i_ti - 1)).to(tl.int64) * HV * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0)[None, :]

        p_dAqk = tl.make_block_ptr(dAqk, (T, BT), (HV * BT, 1), (i_ti, i_i * BC), (BC, BC), (1, 0))
        p_dAkk = tl.make_block_ptr(dAkk, (T, BT), (HV * BT, 1), (i_ti, i_i * BC), (BC, BC), (1, 0))
        b_dAqk_diag_qk = tl.load(p_dAqk, boundary_check=(0, 1)).to(tl.float32)
        b_dAkk_diag_qk = tl.load(p_dAkk, boundary_check=(0, 1)).to(tl.float32)

        m_i_diag_qk = (o_i[:, None] >= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_qk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_qk = tl.where(m_i_diag_qk, b_dAqk_diag_qk, 0.0)
        b_dAkk_diag_qk = tl.where(m_i_diag_qk, b_dAkk_diag_qk, 0.0)
        b_g_diag_qk = tl.where(m_j_diag_qk, b_g - b_gn, 0.0)
        exp_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(b_g_diag_qk), 0.0)
        exp_neg_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(-b_g_diag_qk), 0.0)

        b_k_exp_diag_qk = b_k * exp_neg_b_g_diag_qk
        b_dq2 += tl.dot(b_dAqk_diag_qk, b_k_exp_diag_qk) * exp_b_g_diag_qk
        b_dk2 += tl.dot(b_dAkk_diag_qk, b_k_exp_diag_qk) * exp_b_g_diag_qk
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            # [BC]
            b_dAqk = tl.load(dAqk + o_dA + j, mask=m_dA, other=0)
            b_dAkk = tl.load(dAkk + o_dA + j, mask=m_dA, other=0)
            # [BK]
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            # [BC, BK]
            m_i = o_i[:, None] >= j
            # [BC, BK]
            b_gqk = exp2(b_g - b_gkj[None, :])
            b_dq2 += tl.where(m_i, b_dAqk[:, None] * b_kj[None, :] * b_gqk, 0.0)
            b_dk2 += tl.where(m_i, b_dAkk[:, None] * b_kj[None, :] * b_gqk, 0.0)

            p_kj += H * K
            p_gkj += HV * K

    b_db = tl.sum(b_dk2 * b_k, 1)
    b_dk2 *= b_b[:, None]

    p_dq = tl.make_block_ptr(dq, (T, K), (HV * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    p_dq2 = tl.make_block_ptr(dq2, (T, K), (HV * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    p_db = tl.make_block_ptr(db, (T,), (HV,), (i_ti,), (BC,), (0,))

    b_dg2 = b_q * b_dq2
    b_dq2 = b_dq2 + tl.load(p_dq, boundary_check=(0, 1))
    tl.store(p_dq2, b_dq2.to(p_dq2.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), boundary_check=(0,))

    tl.debug_barrier()
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        p_gn = g + (min(i_ti + BC, T) - 1).to(tl.int64) * HV * K + o_k
        # [BK,]
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_gk = tl.make_block_ptr(g, (T, K), (HV * K, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_b = tl.make_block_ptr(beta, (T,), (HV,), (i_t * BT + i_j * BC,), (BC,), (0,))
            p_dAqk = tl.make_block_ptr(dAqk, (BT, T), (1, HV * BT), (i_i * BC, i_t * BT + i_j * BC), (BC, BC), (0, 1))
            p_dAkk = tl.make_block_ptr(dAkk, (BT, T), (1, HV * BT), (i_i * BC, i_t * BT + i_j * BC), (BC, BC), (0, 1))
            # [BC]
            b_b = tl.load(p_b, boundary_check=(0,))
            # [BC, BK]
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_kb = tl.load(p_k, boundary_check=(0, 1)) * b_b[:, None]
            b_gk = tl.load(p_gk, boundary_check=(0, 1)).to(tl.float32)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, boundary_check=(0, 1))
            b_dAkk = tl.load(p_dAkk, boundary_check=(0, 1))

            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            # [BC, BK]
            b_gkn = exp2(b_gk - b_gn)
            b_qg = b_q * tl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kb * tl.where(m_j[:, None], b_gkn, 0)
            # [BC, BK]
            # (SY 09/17) important to not use bf16 here to have a good precision.
            b_dkt += tl.dot(b_dAqk, b_qg)
            b_dkt += tl.dot(b_dAkk, b_kbg)
        b_dkt *= exp2(b_gn - b_g)
    o_dA = i_ti.to(tl.int64) * HV * BT + i_i * BC + o_i
    p_qj = q + i_ti.to(tl.int64) * H * K + o_k
    p_kj = k + i_ti.to(tl.int64) * H * K + o_k
    p_gkj = g + i_ti.to(tl.int64) * HV * K + o_k
    p_bj = beta + i_ti.to(tl.int64) * HV

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.full([1, BK], min(BC // 2, T - i_ti - 1), dtype=tl.int16), axis=0)
        else:
            p_gn = g + (i_ti + min(BC // 2, T - i_ti - 1)).to(tl.int64) * HV * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        p_b = tl.make_block_ptr(beta, (T,), (HV,), (i_ti,), (BC,), (0,))
        b_b = tl.load(p_b, boundary_check=(0,))

        p_dAqk = tl.make_block_ptr(dAqk, (BT, T), (1, HV * BT), (i_i * BC, i_ti), (BC, BC), (0, 1))
        p_dAkk = tl.make_block_ptr(dAkk, (BT, T), (1, HV * BT), (i_i * BC, i_ti), (BC, BC), (0, 1))
        b_dAqk_diag_kk = tl.load(p_dAqk, boundary_check=(0, 1)).to(tl.float32)
        b_dAkk_diag_kk = tl.load(p_dAkk, boundary_check=(0, 1)).to(tl.float32)

        m_i_diag_kk = (o_i[:, None] <= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_kk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_kk = tl.where(m_i_diag_kk, b_dAqk_diag_kk, 0.0)
        b_dAkk_diag_kk = tl.where(m_i_diag_kk, b_dAkk_diag_kk, 0.0)
        # ensure numerical stability
        b_g_diag_kk = tl.where(m_j_diag_kk, b_g - b_gn, 0.0)
        exp_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(b_g_diag_kk), 0.0)
        exp_neg_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(-b_g_diag_kk), 0.0)

        b_q_exp = b_q * exp_b_g_diag_kk
        b_kb_exp = b_k * b_b[:, None] * exp_b_g_diag_kk

        b_dkt += tl.dot(b_dAqk_diag_kk, b_q_exp) * exp_neg_b_g_diag_kk
        b_dkt += tl.dot(b_dAkk_diag_kk, b_kb_exp) * exp_neg_b_g_diag_kk
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            # [BC,]
            b_dAqk = tl.load(dAqk + o_dA + j * HV * BT)
            b_dAkk = tl.load(dAkk + o_dA + j * HV * BT)
            # [BK,]
            b_qj = tl.load(p_qj, mask=m_k, other=0).to(tl.float32)
            b_kbj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32) * tl.load(p_bj)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            # [BC, BK]
            m_i = o_i[:, None] <= j
            b_gkq = exp2(b_gkj[None, :] - b_g)
            b_dkt += tl.where(m_i, b_dAqk[:, None] * b_qj[None, :] * b_gkq, 0.0)
            b_dkt += tl.where(m_i, b_dAkk[:, None] * b_kbj[None, :] * b_gkq, 0.0)

            p_qj += H * K
            p_kj += H * K
            p_gkj += HV * K
            p_bj += HV
    p_dk = tl.make_block_ptr(dk, (T, K), (HV * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    p_dk2 = tl.make_block_ptr(dk2, (T, K), (HV * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    p_dg = tl.make_block_ptr(dg, (T, K), (HV * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))
    p_dg2 = tl.make_block_ptr(dg2, (T, K), (HV * K, 1), (i_ti, i_k * BK), (BC, BK), (1, 0))

    b_dg2 += (b_dk2 - b_dkt) * b_k + tl.load(p_dg, boundary_check=(0, 1))
    b_dk2 += tl.load(p_dk, boundary_check=(0, 1))
    b_dk2 += b_dkt

    tl.store(p_dk2, b_dk2.to(p_dk2.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dg2, b_dg2.to(p_dg2.dtype.element_ty), boundary_check=(0, 1))


def chunk_kda_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.IntTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.IntTensor | None = None,
    safe_gate: bool = False,
    disable_recompute: bool = False,
    use_tf32_inverse: bool = True,
    unified_gref: bool = False,  # Set True for ~5% extra perf (slightly lower precision)
):
    if not safe_gate:
        raise ValueError("chunk_kda training requires safe_gate=True")
    major, minor = get_device_sm_version(q.device)
    if major == 8 or (major == 9 and minor == 0):
        return chunk_kda_fwd_intra_triton(
            q=q,
            k=k,
            v=v,
            gk=gk,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            disable_recompute=disable_recompute,
        )
    from cula.kda.chunk_intra import chunk_kda_fwd_intra as sm100_intra

    return sm100_intra(
        q=q,
        k=k,
        v=v,
        gk=gk,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute,
        use_tf32_inverse=use_tf32_inverse,
        unified_gref=unified_gref,
    )


def _chunk_kda_bwd_intra_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.IntTensor | None = None,
    chunk_indices: torch.IntTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
):
    major, minor = get_device_sm_version(q.device)
    if major == 8 or (major == 9 and minor == 0):
        return chunk_kda_bwd_intra_triton(
            q=q,
            k=k,
            g=g,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
        )
    if not (major == 10 and minor in (0, 3)):
        raise RuntimeError(
            f"Unsupported CUDA compute capability sm_{major}{minor}. "
            "Only sm80 (Ampere), sm90a (Hopper) and Blackwell (SM100/SM103) are supported."
        )
    B, T, H, K, HV = *k.shape, g.shape[2]
    BT = chunk_size
    BC = min(16, BT)
    BK = min(32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    dq2 = torch.empty_like(dq)
    dk2 = torch.empty_like(dk)
    db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
    dg2 = torch.empty_like(dg, dtype=torch.float)
    grid = (NK * NC, NT, B * HV)
    chunk_kda_bwd_kernel_intra[grid](
        q=q,
        k=k,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dq2=dq2,
        dk=dk,
        dk2=dk2,
        dg=dg,
        dg2=dg2,
        db=db2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        SAFE_GATE=safe_gate,
        USE_GATHER=IS_GATHER_SUPPORTED,
        num_warps=4,
        num_stages=2,
    )
    dq = dq2
    dk = dk2
    db = db2.sum(0).add_(db)
    dg = dg2

    return dq, dk, db, dg


def _chunk_kda_bwd_intra_cutedsl(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.IntTensor | None = None,
    chunk_indices: torch.IntTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
):
    if not _is_bwd_intra_cutedsl_supported(q, k, g, dAqk, dAkk, dq, dk, db, dg, chunk_size, safe_gate):
        return _chunk_kda_bwd_intra_triton(
            q=q,
            k=k,
            g=g,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
        )
    if beta.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"beta must be bfloat16 or float32 for CuTeDSL bwd intra, got {beta.dtype}")

    batch_size, seqlen, heads, dim = q.shape
    cu_seqlens, chunk_indices = _prepare_bwd_intra_varlen_metadata(
        batch_size,
        seqlen,
        q.device,
        cu_seqlens,
        chunk_indices,
        chunk_size,
    )

    dq_out = torch.empty_like(dq, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    dk_out = torch.empty_like(dk, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    db_out = torch.empty_like(db, dtype=torch.float, memory_format=torch.contiguous_format)
    dg_out = torch.empty_like(dg, dtype=torch.float, memory_format=torch.contiguous_format)

    q = q.contiguous()
    k = k.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    dAqk = dAqk.contiguous()
    dAkk = dAkk.contiguous()
    dq = dq.contiguous()
    dk = dk.contiguous()
    db = db.contiguous()
    dg = dg.contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    chunk_indices = chunk_indices.contiguous()

    if batch_size != 1:
        q = q.reshape(1, batch_size * seqlen, heads, dim)
        k = k.reshape(1, batch_size * seqlen, heads, dim)
        g = g.reshape(1, batch_size * seqlen, heads, dim)
        beta = beta.reshape(1, batch_size * seqlen, heads)
        dAqk = dAqk.reshape(1, batch_size * seqlen, heads, -1)
        dAkk = dAkk.reshape(1, batch_size * seqlen, heads, -1)
        dq = dq.reshape(1, batch_size * seqlen, heads, dim)
        dk = dk.reshape(1, batch_size * seqlen, heads, dim)
        db = db.reshape(1, batch_size * seqlen, heads)
        dg = dg.reshape(1, batch_size * seqlen, heads, dim)
        dq_out = dq_out.reshape(1, batch_size * seqlen, heads, dim)
        dk_out = dk_out.reshape(1, batch_size * seqlen, heads, dim)
        db_out = db_out.reshape(1, batch_size * seqlen, heads)
        dg_out = dg_out.reshape(1, batch_size * seqlen, heads, dim)

    major, minor = get_device_sm_version(q.device)
    if (major, minor) == (9, 0):
        from cula.ops.kda.sm90.bwd_intra import kda_bwd_intra_mma

        kda_bwd_intra_mma(
            q,
            k,
            g,
            beta,
            dAqk,
            dAkk,
            dq,
            dk,
            db,
            dg,
            cu_seqlens,
            chunk_indices,
            dq_out,
            dk_out,
            db_out,
            dg_out,
            chunk_size,
        )
    else:
        from cutlass.cute.typing import Int32

        from cula.ops.kda.sm100.bwd_intra import compile_kda_bwd_intra

        chunk_indices_flat = chunk_indices.reshape(-1).contiguous()
        num_chunks = chunk_indices_flat.shape[0] // 2
        num_tiles = num_chunks * heads
        tile_counter = torch.zeros(1, dtype=torch.int32, device=q.device)

        compiled_fn = compile_kda_bwd_intra(
            heads,
            K=dim,
            BT=chunk_size,
            beta_dtype=beta.dtype,
            device=q.device,
        )
        with torch.cuda.device(q.device):
            compiled_fn(
                q,
                k,
                g,
                dAqk,
                dAkk,
                dq,
                dk,
                dg,
                db,
                beta,
                dq_out,
                dk_out,
                dg_out,
                db_out,
                tile_counter,
                cu_seqlens,
                chunk_indices_flat,
                (Int32(batch_size * seqlen), Int32(heads), Int32(dim)),
                Int32(num_tiles),
            )

    if batch_size != 1:
        dq_out = dq_out.reshape(batch_size, seqlen, heads, dim)
        dk_out = dk_out.reshape(batch_size, seqlen, heads, dim)
        db_out = db_out.reshape(batch_size, seqlen, heads)
        dg_out = dg_out.reshape(batch_size, seqlen, heads, dim)

    return dq_out, dk_out, db_out, dg_out


def chunk_kda_bwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.IntTensor | None = None,
    chunk_indices: torch.IntTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
):
    major, _ = get_device_sm_version(q.device)
    if major == 8:
        implementation = _chunk_kda_bwd_intra_triton
    else:
        implementation = (
            _chunk_kda_bwd_intra_cutedsl if _normalize_bwd_intra_backend() == "cutedsl" else _chunk_kda_bwd_intra_triton
        )
    return implementation(
        q,
        k,
        g,
        beta,
        dAqk,
        dAkk,
        dq,
        dk,
        db,
        dg,
        cu_seqlens,
        chunk_indices,
        chunk_size,
        safe_gate,
    )
