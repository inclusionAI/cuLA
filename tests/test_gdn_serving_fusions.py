#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SM90 GDN production serving fusions.

Covers:
  1. ``gdn_varlen_decode_mtp``: continuous-batching mixed-length batches via ``cu_seqlens``
     (including ``L=0``, ``L=1``, ``L=4``, ``L=8`` in one launch), 3:1 GVA ``H=16->HV=48``,
     fused softplus + ``lower_bound``, sentinel ``-1``, and CUDA Graph capture/replay.
  2. ``gdn_conv_decode_mtp_gated_norm``: single-kernel ``Short-Conv1d(W=4) + SiLU + L2Norm
     + GDN MTP + RMSNorm(o, w, eps) * SiLU(z)`` for ``T=1, 4``, with and without
     ``norm_weight``, in-place & out-of-place ``conv_state``, ``intermediate_conv_window``,
     and CUDA Graph replay.
  3. ``gdn_flush_kvbuffer_and_conv``: single-kernel speculative commit fusing KVBuffer
     SSM flush and ``conv_state`` rollback across heterogeneous ``accept_len = [0,1,2,4]``,
     plus end-to-end multi-round speculative equivalence and CUDA Graph replay.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.ops.gdn.decode import (
    gdn_conv_decode_mtp_gated_norm,
    gdn_conv_decode_mtp_kvbuffer,
    gdn_conv_decode_mtp_verify,
    gdn_decode_mtp,
    gdn_flush_kvbuffer,
    gdn_flush_kvbuffer_and_conv,
    gdn_varlen_decode_mtp,
)

W = 4


def _ref_rmsnorm_gated(o: torch.Tensor, z: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    of = o.float()
    zf = z.float()
    inv_rms = torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = of * inv_rms
    if weight is not None:
        y = y * weight.float()
    return (y * F.silu(zf)).to(torch.bfloat16)


@pytest.mark.parametrize("H,HV", [(4, 12), (16, 48)])
@pytest.mark.parametrize("use_fused_gate", [False, True])
def test_gdn_varlen_decode_mtp_mixed_lengths_and_sentinel(H, HV, use_fused_gate):
    """Single launch handles mixed per-request lengths [1, 4, 0, 3, 8, 2] + sentinel=-1."""
    torch.manual_seed(1100 + HV + int(use_fused_gate))
    dev = "cuda"
    K, V = 128, 128
    lens = [1, 4, 0, 3, 8, 2]
    N = len(lens)
    cu = [0]
    for ln in lens:
        cu.append(cu[-1] + ln)
    total = cu[-1]
    cu_t = torch.tensor(cu, device=dev, dtype=torch.int32)

    q = (torch.randn(total, H, K, device=dev) * 0.5).to(torch.bfloat16)
    k = (torch.randn(total, H, K, device=dev) * 0.5).to(torch.bfloat16)
    v = (torch.randn(total, HV, V, device=dev) * 0.5).to(torch.bfloat16)
    pool = N + 4
    st_varlen = torch.randn(pool, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    st_ref = st_varlen.clone()
    # Last request uses sentinel -1 to verify zero output and non-mutation!
    idx = torch.tensor([7, 2, 5, 0, 4, -1], device=dev, dtype=torch.int32)

    if use_fused_gate:
        a = torch.randn(total, HV, device=dev, dtype=torch.bfloat16) * 0.5
        b = torch.randn(total, HV, device=dev, dtype=torch.bfloat16) * 0.5
        A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.2
        dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.2
        o_varlen = gdn_varlen_decode_mtp(
            q,
            k,
            v,
            cu_t,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_source=st_varlen,
            initial_state_indices=idx,
            lower_bound=-4.0,
        )
    else:
        g = -torch.rand(total, HV, device=dev, dtype=torch.float32) * 0.5
        beta = torch.rand(total, HV, device=dev, dtype=torch.float32) * 0.6
        o_varlen = gdn_varlen_decode_mtp(
            q,
            k,
            v,
            cu_t,
            g=g,
            beta=beta,
            initial_state_source=st_varlen,
            initial_state_indices=idx,
        )

    # Compare every sequence slice against per-request gdn_decode_mtp.
    for n, ln in enumerate(lens):
        bos, eos = cu[n], cu[n + 1]
        if ln == 0:
            continue
        if int(idx[n]) < 0:
            assert (o_varlen[bos:eos] == 0).all()
            continue
        req_idx = idx[n : n + 1]
        if use_fused_gate:
            o_n = gdn_decode_mtp(
                q[bos:eos].unsqueeze(0),
                k[bos:eos].unsqueeze(0),
                v[bos:eos].unsqueeze(0),
                a=a[bos:eos].unsqueeze(0),
                b=b[bos:eos].unsqueeze(0),
                A_log=A_log,
                dt_bias=dt_bias,
                initial_state_source=st_ref,
                initial_state_indices=req_idx,
                lower_bound=-4.0,
            )[0]
        else:
            o_n = gdn_decode_mtp(
                q[bos:eos].unsqueeze(0),
                k[bos:eos].unsqueeze(0),
                v[bos:eos].unsqueeze(0),
                g=g[bos:eos].unsqueeze(0),
                beta=beta[bos:eos].unsqueeze(0),
                initial_state_source=st_ref,
                initial_state_indices=req_idx,
            )[0]
        torch.testing.assert_close(o_varlen[bos:eos].float(), o_n.float(), atol=1e-2, rtol=1e-2)

    torch.testing.assert_close(st_varlen, st_ref, atol=1e-3, rtol=1e-3)


def test_gdn_varlen_decode_mtp_cuda_graph():
    """CUDA Graph capture and replay for gdn_varlen_decode_mtp."""
    torch.manual_seed(1200)
    dev = "cuda"
    H, HV, K, V = 8, 24, 128, 128
    cu_t = torch.tensor([0, 1, 5, 5, 9], device=dev, dtype=torch.int32)
    total = int(cu_t[-1])
    N = len(cu_t) - 1
    q = torch.randn(total, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(total, H, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(total, HV, V, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(total, HV, device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand(total, HV, device=dev, dtype=torch.float32) * 0.5
    st0 = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    idx = torch.arange(N, device=dev, dtype=torch.int32)

    st_eager = st0.clone()
    o_eager = gdn_varlen_decode_mtp(q, k, v, cu_t, g=g, beta=beta, initial_state_source=st_eager, initial_state_indices=idx)
    torch.cuda.synchronize()

    st_graph = st0.clone()
    o_graph = torch.empty_like(o_eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gdn_varlen_decode_mtp(
            q, k, v, cu_t, g=g, beta=beta, initial_state_source=st_graph, initial_state_indices=idx, out=o_graph
        )
    st_graph.copy_(st0)
    o_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_graph, o_eager)
    assert torch.equal(st_graph, st_eager)


@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("H,HV", [(4, 12), (16, 48)])
@pytest.mark.parametrize("with_norm_weight", [True, False])
def test_gdn_conv_decode_mtp_gated_norm_exact_match(T, H, HV, with_norm_weight):
    """Fused Conv1d + GDN MTP + RMSNormGated matches 2-step verify + FP32 RMSNormGated."""
    torch.manual_seed(2100 + T * 100 + HV + int(with_norm_weight))
    dev = "cuda"
    N, K, V = 4, 128, 128
    D = 2 * H * K + HV * V
    mixed_qkv = (torch.randn(N * T, D, device=dev) * 0.4).to(torch.bfloat16)
    cw = torch.randn(D, W, device=dev, dtype=torch.float32) * 0.25
    cb = torch.randn(D, device=dev, dtype=torch.float32) * 0.1
    cs0 = torch.randn(N, D, W - 1, device=dev, dtype=torch.float32) * 0.2
    g = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.6
    z = (torch.randn(N, T, HV, V, device=dev) * 0.8).to(torch.bfloat16)
    nw = (torch.randn(V, device=dev, dtype=torch.float32) * 0.2 + 1.0) if with_norm_weight else None
    st0 = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    idx = torch.arange(N, device=dev, dtype=torch.int32)

    cs_ref, st_ref = cs0.clone(), st0.clone()
    icw_ref = torch.empty(N, T, D, W - 1, device=dev, dtype=torch.float32)
    o_mid = gdn_conv_decode_mtp_verify(
        mixed_qkv,
        cw,
        cb,
        cs_ref,
        idx,
        g=g,
        beta=beta,
        ssm_states=st_ref,
        cache_indices=idx,
        intermediate_conv_window=icw_ref,
        intermediate_state_indices=idx,
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    o_ref = _ref_rmsnorm_gated(o_mid, z, nw, eps=1e-6)

    cs_act, st_act = cs0.clone(), st0.clone()
    icw_act = torch.empty_like(icw_ref)
    o_act = gdn_conv_decode_mtp_gated_norm(
        mixed_qkv,
        cw,
        cb,
        cs_act,
        idx,
        z=z,
        norm_weight=nw,
        norm_eps=1e-6,
        g=g,
        beta=beta,
        ssm_states=st_act,
        cache_indices=idx,
        intermediate_conv_window=icw_act,
        intermediate_state_indices=idx,
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    assert torch.equal(cs_act, cs_ref)
    assert torch.equal(icw_act, icw_ref)
    torch.testing.assert_close(st_act, st_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(o_act.float(), o_ref.float(), atol=2.5e-2, rtol=2e-2)


def test_gdn_conv_decode_mtp_gated_norm_cuda_graph():
    """CUDA Graph capture and replay for gdn_conv_decode_mtp_gated_norm (T=4, 3:1 GVA)."""
    torch.manual_seed(2200)
    dev = "cuda"
    N, T, H, HV, K, V = 8, 4, 8, 24, 128, 128
    D = 2 * H * K + HV * V
    mixed_qkv = (torch.randn(N * T, D, device=dev) * 0.4).to(torch.bfloat16)
    cw = torch.randn(D, W, device=dev, dtype=torch.float32) * 0.2
    cb = torch.randn(D, device=dev, dtype=torch.float32) * 0.1
    cs0 = torch.randn(N, D, W - 1, device=dev, dtype=torch.float32) * 0.2
    g = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    z = (torch.randn(N, T, HV, V, device=dev) * 0.7).to(torch.bfloat16)
    nw = torch.randn(V, device=dev, dtype=torch.float32) * 0.2 + 1.0
    st0 = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    idx = torch.arange(N, device=dev, dtype=torch.int32)

    cs_e, st_e = cs0.clone(), st0.clone()
    o_e = gdn_conv_decode_mtp_gated_norm(
        mixed_qkv,
        cw,
        cb,
        cs_e,
        idx,
        z=z,
        norm_weight=nw,
        g=g,
        beta=beta,
        ssm_states=st_e,
        cache_indices=idx,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    torch.cuda.synchronize()

    cs_g, st_g = cs0.clone(), st0.clone()
    o_g = torch.empty_like(o_e)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gdn_conv_decode_mtp_gated_norm(
            mixed_qkv,
            cw,
            cb,
            cs_g,
            idx,
            z=z,
            norm_weight=nw,
            g=g,
            beta=beta,
            ssm_states=st_g,
            cache_indices=idx,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out=o_g,
        )
    cs_g.copy_(cs0)
    st_g.copy_(st0)
    o_g.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_g, o_e)
    assert torch.equal(cs_g, cs_e)
    assert torch.equal(st_g, st_e)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_flush_kvbuffer_and_conv_lifecycle_and_graph(state_dtype):
    """Single-kernel speculative commit matches 2-step flush + conv_state rollback and captures in CUDA Graph."""
    torch.manual_seed(3100 + (0 if state_dtype == torch.float32 else 1))
    dev = "cuda"
    N, T, H, HV, K, V = 4, 4, 4, 12, 128, 128
    D = 2 * H * K + HV * V
    pool = 8
    accept_list = [0, 1, 2, 4]
    accept_t = torch.tensor(accept_list, device=dev, dtype=torch.int32)
    sidx = torch.tensor([6, 1, 4, 2], device=dev, dtype=torch.int32)
    cidx = torch.tensor([5, 0, 7, 3], device=dev, dtype=torch.int32)

    cw = torch.randn(D, W, device=dev, dtype=torch.float32) * 0.25
    cb = torch.randn(D, device=dev, dtype=torch.float32) * 0.1
    cs0 = torch.randn(pool, D, W - 1, device=dev, dtype=torch.float32) * 0.2
    st0 = torch.randn(pool, HV, V, K, device=dev, dtype=state_dtype) * 0.05
    qkv1 = (torch.randn(N * T, D, device=dev) * 0.4).to(torch.bfloat16)
    g1 = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    b1 = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.6

    d_buf = torch.empty(N, T, HV, V, device=dev, dtype=torch.float32)
    k_buf = torch.empty(N, T, HV, K, device=dev, dtype=torch.float32)
    g_buf = torch.empty(N, T, HV, device=dev, dtype=torch.float32)
    inter_cw = torch.empty(N, T, D, W - 1, device=dev, dtype=torch.float32)
    inter_idx = torch.arange(N, device=dev, dtype=torch.int32)

    gdn_conv_decode_mtp_kvbuffer(
        qkv1,
        cw,
        cb,
        cs0,
        cidx,
        g=g1,
        beta=b1,
        ssm_states=st0,
        cache_indices=sidx,
        intermediate_conv_window=inter_cw,
        intermediate_state_indices=inter_idx,
        disable_conv_state_update=True,
        disable_state_update=True,
        d_buffer=d_buf,
        k_buffer=k_buf,
        g_buffer=g_buf,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )

    # 2-step reference commit
    st_ref, cs_ref = st0.clone(), cs0.clone()
    gdn_flush_kvbuffer(st_ref, sidx, d_buf, k_buf, g_buf, accept_t)
    for n, m in enumerate(accept_list):
        if m > 0:
            cs_ref[cidx[n]].copy_(inter_cw[n, m - 1])

    # Single-kernel fused commit
    st_fused, cs_fused = st0.clone(), cs0.clone()
    gdn_flush_kvbuffer_and_conv(
        st_fused,
        sidx,
        d_buf,
        k_buf,
        g_buf,
        accept_t,
        conv_state=cs_fused,
        conv_state_indices=cidx,
        intermediate_conv_window=inter_cw,
        intermediate_state_indices=inter_idx,
        num_q_heads=H,
    )
    assert torch.equal(cs_fused, cs_ref)
    torch.testing.assert_close(st_fused, st_ref, atol=1e-4, rtol=1e-4)

    # CUDA Graph replay check
    st_g, cs_g = st0.clone(), cs0.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gdn_flush_kvbuffer_and_conv(
            st_g,
            sidx,
            d_buf,
            k_buf,
            g_buf,
            accept_t,
            conv_state=cs_g,
            conv_state_indices=cidx,
            intermediate_conv_window=inter_cw,
            intermediate_state_indices=inter_idx,
            num_q_heads=H,
        )
    st_g.copy_(st0)
    cs_g.copy_(cs0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cs_g, cs_fused)
    assert torch.equal(st_g, st_fused)


def test_gdn_varlen_decode_mtp_long_readonly_multislab():
    """seq_len=12 (> 8 slab size) with disable_state_update=True stays exact & read-only."""
    torch.manual_seed(4100)
    dev = "cuda"
    H, HV, K, V = 4, 12, 128, 128
    lens = [1, 12, 0, 5]
    cu = [0]
    for ln in lens:
        cu.append(cu[-1] + ln)
    cu_t = torch.tensor(cu, device=dev, dtype=torch.int32)
    tot = cu[-1]
    q = (torch.randn(tot, H, K, device=dev) * 0.4).to(torch.bfloat16)
    k = (torch.randn(tot, H, K, device=dev) * 0.4).to(torch.bfloat16)
    v = (torch.randn(tot, HV, V, device=dev) * 0.4).to(torch.bfloat16)
    g = -torch.rand(tot, HV, device=dev, dtype=torch.float32) * 0.4
    b = torch.rand(tot, HV, device=dev, dtype=torch.float32) * 0.5
    st0 = torch.randn(len(lens), HV, V, K, device=dev, dtype=torch.float32) * 0.05
    idx = torch.arange(len(lens), device=dev, dtype=torch.int32)

    st_ro = st0.clone()
    o_ro = gdn_varlen_decode_mtp(
        q, k, v, cu_t, g=g, beta=b, initial_state_source=st_ro, initial_state_indices=idx, disable_state_update=True
    )
    assert torch.equal(st_ro, st0), "disable_state_update=True must not mutate state"

    st_rw = st0.clone()
    o_rw = gdn_varlen_decode_mtp(
        q, k, v, cu_t, g=g, beta=b, initial_state_source=st_rw, initial_state_indices=idx, disable_state_update=False
    )
    torch.testing.assert_close(o_ro.float(), o_rw.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("T", [1, 4])
def test_gdn_conv_decode_mtp_gated_norm_strided_qkvz(T):
    """Zero-copy non-contiguous mixed_qkv and z views from fused qkvz projection (incl. WY-TC)."""
    torch.manual_seed(4200 + T)
    dev = "cuda"
    N, H, HV, K, V = 8, 16, 48, 128, 128  # N*HV=384 >= 192 triggers WY-TC at T=4!
    D = 2 * H * K + HV * V
    D_z = HV * V
    # Single fused [N*T, D + D_z] projection matrix (non-contiguous slices for both qkv & z!)
    qkvz = (torch.randn(N * T, D + D_z, device=dev) * 0.4).to(torch.bfloat16)
    qkv_view = qkvz[:, :D]
    z_view = qkvz[:, D:].view(N, T, HV, V)
    assert not qkv_view.is_contiguous() and not z_view.is_contiguous()

    cw = torch.randn(D, W, device=dev, dtype=torch.float32) * 0.2
    cb = torch.randn(D, device=dev, dtype=torch.float32) * 0.1
    cs0 = torch.randn(N, D, W - 1, device=dev, dtype=torch.float32) * 0.1
    g = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.4
    b = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    nw = torch.randn(V, device=dev, dtype=torch.float32) * 0.2 + 1.0
    st0 = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    idx = torch.arange(N, device=dev, dtype=torch.int32)

    cs_c, st_c = cs0.clone(), st0.clone()
    o_contig = gdn_conv_decode_mtp_gated_norm(
        qkv_view.contiguous(),
        cw,
        cb,
        cs_c,
        idx,
        z=z_view.contiguous(),
        norm_weight=nw,
        g=g,
        beta=b,
        ssm_states=st_c,
        cache_indices=idx,
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    cs_s, st_s = cs0.clone(), st0.clone()
    o_strided = gdn_conv_decode_mtp_gated_norm(
        qkv_view,
        cw,
        cb,
        cs_s,
        idx,
        z=z_view,
        norm_weight=nw,
        g=g,
        beta=b,
        ssm_states=st_s,
        cache_indices=idx,
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    assert torch.equal(cs_s, cs_c)
    torch.testing.assert_close(o_strided.float(), o_contig.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(st_s, st_c, atol=1e-4, rtol=1e-4)


def test_gdn_flush_kvbuffer_and_conv_sentinel_skips_conv_rollback():
    """Padded lane with SSM cache_idx=-1 must skip both SSM flush and conv_state rollback."""
    torch.manual_seed(4300)
    dev = "cuda"
    N, T, H, HV, K, V = 3, 4, 4, 12, 128, 128
    D = 2 * H * K + HV * V
    st0 = torch.randn(4, HV, V, K, device=dev, dtype=torch.float32) * 0.1
    cs0 = torch.randn(4, D, W - 1, device=dev, dtype=torch.float32) * 0.2
    icw = torch.randn(4, T, D, W - 1, device=dev, dtype=torch.float32) * 0.5
    d_buf = torch.randn(N, T, HV, V, device=dev, dtype=torch.float32) * 0.1
    k_buf = torch.randn(N, T, HV, K, device=dev, dtype=torch.float32) * 0.1
    g_buf = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5 + 0.4
    accept_lens = torch.tensor([2, 3, 4], device=dev, dtype=torch.int32)
    # Lane 1 has SSM sentinel -1 while conv_state_indices[1] is a valid slot (1).
    ssm_idx = torch.tensor([0, -1, 2], device=dev, dtype=torch.int32)
    conv_idx = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    inter_idx = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)

    st = st0.clone()
    cs = cs0.clone()
    gdn_flush_kvbuffer_and_conv(
        st,
        ssm_idx,
        d_buf,
        k_buf,
        g_buf,
        accept_lens,
        conv_state=cs,
        conv_state_indices=conv_idx,
        intermediate_conv_window=icw,
        intermediate_state_indices=inter_idx,
        num_q_heads=H,
    )
    # Slot 1 (padded lane) must remain completely untouched for both SSM and conv_state.
    assert torch.equal(st[1], st0[1])
    assert torch.equal(cs[1], cs0[1])
    # Active lanes 0 and 2 must have rolled back conv_state to accept_lens - 1.
    assert torch.equal(cs[0], icw[0, 1])
    assert torch.equal(cs[2], icw[2, 3])
