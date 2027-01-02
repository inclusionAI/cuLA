#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Production-readiness contract tests for Hopper SM90 GDN decode/MTP kernels.

Covers:
  1. Long-horizon multi-step equivalence (32x T=1 == 8x T=4 == 4x T=8 == FP32 ref)
     for both recurrent and fused Short-Conv1d + GDN paths.
  2. Full speculative decoding lifecycle:
     verify(T=4, KVBuffer + intermediate_conv_window) -> partial accept m in {0,1,2,4}
     -> gdn_flush_kvbuffer + conv_state rollback -> second verify(T=4) == ground truth.
  3. Multi-layer flush (L=8) with heterogeneous per-request accept lengths.
  4. Extreme numerical boundaries (zeros, g=0, g=-50, a/b=+-50, lower_bound, K=64/128,
     V in {64, 96, 128, 256}, bf16/fp16/fp32 state pools, sentinel index=-1).
  5. Native state_layout="kv" vs "vk" parity for GDN.
  6. Multi-stream concurrency safety for in-place atomic conv_state updates.
  7. Warmup zero-recompilation contract across dynamic N and dynamic pool_size.
  8. Fresh-object PyTorch profiler audit: ZERO host syncs, ZERO D2H copies, and
     ZERO hidden FillFunctor/zero_ launches across all public GDN entry points.
  9. 100x CUDA Graph replay bitwise determinism + 1000-launch stress stability.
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
    gdn_decode,
    gdn_decode_mtp,
    gdn_flush_kvbuffer,
    gdn_flush_kvbuffer_all_layers,
    gdn_flush_kvbuffer_and_conv,
    gdn_varlen_decode_mtp,
    warmup_sm90_gdn,
)
from cula.ops.gdn.decode import recurrent as gdn_rec_mod

W = 4


def _ref_conv_gdn_seq(mixed_qkv, cw, cb, cs0, g, beta, ssm0, *, H, HV, K, V):
    """Exact FP32 sequential reference over an entire [N, L, D] token stream."""
    N, L, D = mixed_qkv.shape
    group = HV // H
    scale = K**-0.5
    cs = cs0.float().clone()
    st = ssm0.float().clone()
    out = torch.zeros(N, L, HV, V, dtype=torch.float32, device=mixed_qkv.device)
    for n in range(N):
        xfull = torch.cat([cs[n].T, mixed_qkv[n].float()], dim=0)  # [L+3, D]
        y = torch.zeros(L, D, dtype=torch.float32, device=mixed_qkv.device)
        for t in range(L):
            acc = cb.float().clone()
            for m in range(W):
                acc = acc + cw[:, m].float() * xfull[t + m]
            y[t] = F.silu(acc)
        y = y.to(torch.bfloat16).float()
        cs[n] = xfull[-(W - 1) :].T
        q = y[:, : H * K].view(L, H, K)
        k = y[:, H * K : 2 * H * K].view(L, H, K)
        v = y[:, 2 * H * K :].view(L, HV, V)
        for hv in range(HV):
            ih = hv // group
            S = st[n, hv].clone()
            for t in range(L):
                qv = q[t, ih]
                kv = k[t, ih]
                qv = qv / torch.sqrt((qv * qv).sum() + 1e-6) * scale
                kv = kv / torch.sqrt((kv * kv).sum() + 1e-6)
                S = S * torch.exp(g[n, t, hv].float())
                s_read = S @ kv
                v_new = beta[n, t, hv].float() * (v[t, hv] - s_read)
                S = S + v_new[:, None] * kv[None, :]
                out[n, t, hv] = S @ qv
            st[n, hv] = S
    return out, st, cs


def test_long_horizon_multistep_equivalence_conv_and_recurrent():
    """32x T=1 == 8x T=4 == 4x T=8 == FP32 ref over 32 consecutive tokens (3:1 GVA)."""
    torch.manual_seed(2026)
    dev = "cuda"
    N, L, H, HV, K, V = 4, 32, 4, 12, 128, 128
    D = 2 * H * K + HV * V
    mixed = (torch.randn(N, L, D, device=dev) * 0.4).to(torch.bfloat16)
    cw = torch.randn(D, W, device=dev, dtype=torch.float32) * 0.25
    cb = torch.randn(D, device=dev, dtype=torch.float32) * 0.1
    cs0 = torch.randn(N, D, W - 1, device=dev, dtype=torch.float32) * 0.2
    g = -torch.rand(N, L, HV, device=dev, dtype=torch.float32) * 0.4
    beta = torch.rand(N, L, HV, device=dev, dtype=torch.float32) * 0.6
    st0 = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    idx = torch.arange(N, device=dev, dtype=torch.int32)

    o_ref, st_ref, cs_ref = _ref_conv_gdn_seq(mixed, cw, cb, cs0, g, beta, st0, H=H, HV=HV, K=K, V=V)

    for step in (1, 4, 8):
        cs = cs0.clone()
        st = st0.clone()
        outs = []
        for pos in range(0, L, step):
            chunk_qkv = mixed[:, pos : pos + step, :].reshape(N * step, D).contiguous()
            o_chunk = gdn_conv_decode_mtp_verify(
                chunk_qkv,
                cw,
                cb,
                cs,
                idx,
                g=g[:, pos : pos + step, :].contiguous(),
                beta=beta[:, pos : pos + step, :].contiguous(),
                ssm_states=st,
                cache_indices=idx,
                disable_conv_state_update=False,
                disable_state_update=False,
                T=step,
                num_q_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
            )
            outs.append(o_chunk)
        o_all = torch.cat(outs, dim=1)
        assert torch.equal(cs, cs_ref), f"conv_state drift at step={step}"
        torch.testing.assert_close(o_all.float(), o_ref, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(st, st_ref, atol=3e-2, rtol=2e-2)


def test_full_spec_decode_lifecycle_partial_accept_rollback_continue():
    """Verify(T=4) -> heterogeneous accept [0,1,2,4] -> flush + conv restore -> Verify(T=4)."""
    torch.manual_seed(3030)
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
    cs_pool = torch.randn(pool, D, W - 1, device=dev, dtype=torch.float32) * 0.2
    st_pool = torch.randn(pool, HV, V, K, device=dev, dtype=torch.float32) * 0.05

    qkv1 = (torch.randn(N, T, D, device=dev) * 0.4).to(torch.bfloat16)
    g1 = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    b1 = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.6

    qkv2 = (torch.randn(N, T, D, device=dev) * 0.4).to(torch.bfloat16)
    g2 = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    b2 = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.6

    # Ground truth per sequence: accept_list[n] tokens from round 1 followed by T tokens from round 2.
    o2_ref = torch.zeros(N, T, HV, V, dtype=torch.float32, device=dev)
    st_ref_slots = {}
    cs_ref_slots = {}
    for n, m in enumerate(accept_list):
        seq_qkv = torch.cat([qkv1[n : n + 1, :m], qkv2[n : n + 1]], dim=1)
        seq_g = torch.cat([g1[n : n + 1, :m], g2[n : n + 1]], dim=1)
        seq_b = torch.cat([b1[n : n + 1, :m], b2[n : n + 1]], dim=1)
        o_n, st_n, cs_n = _ref_conv_gdn_seq(
            seq_qkv,
            cw,
            cb,
            cs_pool[cidx[n]].unsqueeze(0),
            seq_g,
            seq_b,
            st_pool[sidx[n]].unsqueeze(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
        )
        o2_ref[n] = o_n[0, m:]
        st_ref_slots[int(sidx[n])] = st_n[0]
        cs_ref_slots[int(cidx[n])] = cs_n[0]

    # Round 1: KVBuffer verify (state & conv_state NOT mutated yet; intermediate_conv_window saved).
    d_buf = torch.empty(N, T, HV, V, device=dev, dtype=torch.float32)
    k_buf = torch.empty(N, T, HV, K, device=dev, dtype=torch.float32)
    g_buf = torch.empty(N, T, HV, device=dev, dtype=torch.float32)
    inter_cw = torch.empty(N, T, D, W - 1, device=dev, dtype=torch.float32)
    inter_idx = torch.arange(N, device=dev, dtype=torch.int32)

    st_before = st_pool.clone()
    cs_before = cs_pool.clone()
    gdn_conv_decode_mtp_kvbuffer(
        qkv1.reshape(N * T, D).contiguous(),
        cw,
        cb,
        cs_pool,
        cidx,
        g=g1,
        beta=b1,
        ssm_states=st_pool,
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
    assert torch.equal(st_pool, st_before)
    assert torch.equal(cs_pool, cs_before)

    # Commit accepted prefix: flush KVBuffer + restore conv_state from intermediate_conv_window[:, m-1].
    gdn_flush_kvbuffer(st_pool, sidx, d_buf, k_buf, g_buf, accept_t)
    for n, m in enumerate(accept_list):
        if m > 0:
            cs_pool[cidx[n]].copy_(inter_cw[n, m - 1])

    # Round 2: continue with fused verify(T=4) committing state & conv_state.
    o2_act = gdn_conv_decode_mtp_verify(
        qkv2.reshape(N * T, D).contiguous(),
        cw,
        cb,
        cs_pool,
        cidx,
        g=g2,
        beta=b2,
        ssm_states=st_pool,
        cache_indices=sidx,
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    torch.testing.assert_close(o2_act.float(), o2_ref, atol=3e-2, rtol=2e-2)
    for slot, ref_st in st_ref_slots.items():
        torch.testing.assert_close(st_pool[slot], ref_st, atol=3e-2, rtol=2e-2)
    for slot, ref_cs in cs_ref_slots.items():
        assert torch.equal(cs_pool[slot], ref_cs)


def test_multilayer_flush_heterogeneous_accept_lengths():
    """Single-launch 8-layer flush matches per-layer gdn_flush_kvbuffer for m in {0,1,3,4}."""
    torch.manual_seed(4040)
    dev = "cuda"
    L, pool, N, T, HV, K, V = 8, 6, 4, 4, 12, 128, 128
    st_ml = torch.randn(L, pool, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    st_ref = st_ml.clone()
    d_buf = torch.randn(L, N, T, HV, V, device=dev, dtype=torch.float32) * 0.1
    k_buf = F.normalize(torch.randn(L, N, T, HV, K, device=dev, dtype=torch.float32), dim=-1)
    g_buf = torch.rand(L, N, T, HV, device=dev, dtype=torch.float32) * 0.8 + 0.1
    sidx = torch.tensor([5, 2, 0, 3], device=dev, dtype=torch.int32)
    accept = torch.tensor([0, 1, 3, 4], device=dev, dtype=torch.int32)

    gdn_flush_kvbuffer_all_layers(st_ml, sidx, d_buf, k_buf, g_buf, accept)
    for layer in range(L):
        gdn_flush_kvbuffer(st_ref[layer], sidx, d_buf[layer], k_buf[layer], g_buf[layer], accept)
    torch.testing.assert_close(st_ml, st_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("K,V", [(64, 64), (64, 96), (128, 128), (128, 256)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_geometry_dtypes_and_extreme_boundaries(K, V, state_dtype):
    """Verify K=64/128, V=64/96/128/256, fp32/bf16/fp16 pools, extreme gates, and sentinel=-1."""
    torch.manual_seed(5050 + K + V)
    dev = "cuda"
    N, T, H, HV = 4, 4, 2, 6
    q = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(N, T, HV, V, device=dev, dtype=torch.bfloat16)
    # Row 0: all zeros; Row 1: g=-50 extreme decay; Row 2: g=0 no decay; Row 3: sentinel=-1!
    q[0].zero_()
    k[0].zero_()
    v[0].zero_()
    g = torch.zeros(N, T, HV, device=dev, dtype=torch.float32)
    g[1].fill_(-50.0)
    g[2].fill_(0.0)
    beta = torch.full((N, T, HV), 0.5, device=dev, dtype=torch.float32)
    st = torch.randn(N, HV, V, K, device=dev, dtype=state_dtype) * 0.05
    st_sentinel_before = st[3].clone()
    idx = torch.tensor([0, 1, 2, -1], device=dev, dtype=torch.int32)

    o = gdn_decode_mtp(q, k, v, g=g, beta=beta, initial_state_source=st, initial_state_indices=idx)
    assert torch.isfinite(o).all() and torch.isfinite(st).all()
    assert (o[3] == 0).all(), "sentinel cache_idx=-1 must output zero"
    assert torch.equal(st[3], st_sentinel_before), "sentinel cache_idx=-1 must not mutate state"

    # Extreme fused softplus & lower_bound gate stability (a=+-50, b=+-50).
    a_ext = (
        torch.tensor([50.0, -50.0, 0.0, 50.0], device=dev, dtype=torch.bfloat16).view(N, 1, 1).expand(N, T, HV).contiguous()
    )
    b_ext = (
        torch.tensor([-50.0, 50.0, 0.0, -50.0], device=dev, dtype=torch.bfloat16).view(N, 1, 1).expand(N, T, HV).contiguous()
    )
    A_log = torch.zeros(HV, device=dev, dtype=torch.float32)
    dt_bias = torch.zeros(HV, device=dev, dtype=torch.float32)
    for lb in (None, -5.0):
        o_ext = gdn_decode_mtp(
            q,
            k,
            v,
            a=a_ext,
            b=b_ext,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_source=st.clone(),
            initial_state_indices=idx,
            lower_bound=lb,
        )
        assert torch.isfinite(o_ext).all()


@pytest.mark.parametrize("T", [1, 4])
def test_gdn_state_layout_kv_vs_vk_parity(T):
    """Native state_layout='kv' matches 'vk' for GDN (3:1 GVA H=16, HV=48)."""
    torch.manual_seed(6060 + T)
    dev = "cuda"
    N, H, HV, K, V = 4, 16, 48, 128, 128
    q = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(N, T, HV, V, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(N, T, HV, device=dev, dtype=torch.float32)
    beta = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    st_vk = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    st_kv = st_vk.transpose(-1, -2).contiguous()
    idx = torch.arange(N, device=dev, dtype=torch.int32)

    o_vk = gdn_decode_mtp(q, k, v, g=g, beta=beta, initial_state_source=st_vk, initial_state_indices=idx, state_layout="vk")
    o_kv = gdn_decode_mtp(q, k, v, g=g, beta=beta, initial_state_source=st_kv, initial_state_indices=idx, state_layout="kv")
    torch.testing.assert_close(o_kv.float(), o_vk.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(st_kv.transpose(-1, -2), st_vk, atol=2e-2, rtol=2e-2)


def test_multistream_concurrency_inplace_conv_state():
    """Two independent CUDA streams running in-place atomic conv_state stay race-free."""
    torch.manual_seed(7070)
    dev = "cuda"
    N, T, H, HV, K, V = 16, 4, 8, 24, 128, 128
    D = 2 * H * K + HV * V
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    def _make(seed):
        torch.manual_seed(seed)
        return dict(
            qkv=(torch.randn(N * T, D, device=dev) * 0.4).to(torch.bfloat16),
            cw=torch.randn(D, W, device=dev, dtype=torch.float32) * 0.2,
            cb=torch.randn(D, device=dev, dtype=torch.float32) * 0.1,
            cs=torch.randn(N, D, W - 1, device=dev, dtype=torch.float32) * 0.2,
            g=-torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5,
            b=torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5,
            st=torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05,
            idx=torch.arange(N, device=dev, dtype=torch.int32),
        )

    d1, d2 = _make(71), _make(72)
    # Sequential baseline
    cs1_ref, st1_ref = d1["cs"].clone(), d1["st"].clone()
    o1_ref = gdn_conv_decode_mtp_verify(
        d1["qkv"],
        d1["cw"],
        d1["cb"],
        cs1_ref,
        d1["idx"],
        g=d1["g"],
        beta=d1["b"],
        ssm_states=st1_ref,
        cache_indices=d1["idx"],
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    cs2_ref, st2_ref = d2["cs"].clone(), d2["st"].clone()
    o2_ref = gdn_conv_decode_mtp_verify(
        d2["qkv"],
        d2["cw"],
        d2["cb"],
        cs2_ref,
        d2["idx"],
        g=d2["g"],
        beta=d2["b"],
        ssm_states=st2_ref,
        cache_indices=d2["idx"],
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    torch.cuda.synchronize()

    # Concurrent 2-stream execution (repeat 10x to expose any counter collision).
    for _ in range(10):
        cs1, st1 = d1["cs"].clone(), d1["st"].clone()
        cs2, st2 = d2["cs"].clone(), d2["st"].clone()
        torch.cuda.synchronize()
        with torch.cuda.stream(s1):
            o1 = gdn_conv_decode_mtp_verify(
                d1["qkv"],
                d1["cw"],
                d1["cb"],
                cs1,
                d1["idx"],
                g=d1["g"],
                beta=d1["b"],
                ssm_states=st1,
                cache_indices=d1["idx"],
                disable_conv_state_update=False,
                disable_state_update=False,
                T=T,
                num_q_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
            )
        with torch.cuda.stream(s2):
            o2 = gdn_conv_decode_mtp_verify(
                d2["qkv"],
                d2["cw"],
                d2["cb"],
                cs2,
                d2["idx"],
                g=d2["g"],
                beta=d2["b"],
                ssm_states=st2,
                cache_indices=d2["idx"],
                disable_conv_state_update=False,
                disable_state_update=False,
                T=T,
                num_q_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
            )
        torch.cuda.synchronize()
        assert torch.equal(o1, o1_ref) and torch.equal(cs1, cs1_ref) and torch.equal(st1, st1_ref)
        assert torch.equal(o2, o2_ref) and torch.equal(cs2, cs2_ref) and torch.equal(st2, st2_ref)


def test_warmup_zero_recompilation_across_dynamic_batch_and_pool():
    """warmup_sm90_gdn pre-compiles all tiers: 0 new cubins for N=1..128."""
    dev = "cuda"
    H, HV, K, V = 4, 12, 128, 128
    warmup_sm90_gdn(H=H, HV=HV, K=K, V=V, mtp_steps=(1, 4), use_gate_in_kernel=False)
    gdn_before = (
        len(gdn_rec_mod._compiled_t1_kernels),
        len(gdn_rec_mod._compiled_vk_kernels),
        len(gdn_rec_mod._compiled_ws_kernels),
    )
    for t in (1, 4):
        for n, pool in ((1, 8), (3, 16), (7, 32), (16, 64), (33, 96), (64, 128), (128, 256)):
            q = torch.randn(n, t, H, K, device=dev, dtype=torch.bfloat16)
            k = torch.randn(n, t, H, K, device=dev, dtype=torch.bfloat16)
            v = torch.randn(n, t, HV, V, device=dev, dtype=torch.bfloat16)
            g = -torch.rand(n, t, HV, device=dev, dtype=torch.float32)
            beta = torch.rand(n, t, HV, device=dev, dtype=torch.float32) * 0.5
            st = torch.zeros(pool, HV, V, K, device=dev, dtype=torch.float32)
            idx = torch.arange(n, device=dev, dtype=torch.int32)
            gdn_decode_mtp(q, k, v, g=g, beta=beta, initial_state_source=st, initial_state_indices=idx)
    gdn_after = (
        len(gdn_rec_mod._compiled_t1_kernels),
        len(gdn_rec_mod._compiled_vk_kernels),
        len(gdn_rec_mod._compiled_ws_kernels),
    )
    assert gdn_after == gdn_before, f"Unexpected GDN recompilation: {gdn_before} -> {gdn_after}"


def test_fresh_object_zero_host_sync_and_zero_hidden_kernel_audit():
    """Audit all GDN hot paths with fresh tensors: 0 host sync, 0 D2H, 0 FillFunctor."""
    dev = "cuda"
    N, T, H, HV, K, V = 16, 4, 8, 24, 128, 128
    D = 2 * H * K + HV * V

    def _fresh_pack(seed):
        torch.manual_seed(seed)
        return dict(
            q1=torch.randn(N, 1, H, K, device=dev, dtype=torch.bfloat16),
            k1=torch.randn(N, 1, H, K, device=dev, dtype=torch.bfloat16),
            v1=torch.randn(N, 1, HV, V, device=dev, dtype=torch.bfloat16),
            g1=-torch.rand(N, 1, HV, device=dev, dtype=torch.float32),
            b1=torch.rand(N, 1, HV, device=dev, dtype=torch.float32) * 0.5,
            o1=torch.empty(N, 1, HV, V, device=dev, dtype=torch.bfloat16),
            q4=torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16),
            k4=torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16),
            v4=torch.randn(N, T, HV, V, device=dev, dtype=torch.bfloat16),
            g4=-torch.rand(N, T, HV, device=dev, dtype=torch.float32),
            b4=torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5,
            o4=torch.empty(N, T, HV, V, device=dev, dtype=torch.bfloat16),
            qkv=torch.randn(N * T, D, device=dev, dtype=torch.bfloat16),
            cw=torch.randn(D, W, device=dev, dtype=torch.float32) * 0.1,
            cb=torch.randn(D, device=dev, dtype=torch.float32) * 0.1,
            cs=torch.randn(N, D, W - 1, device=dev, dtype=torch.float32) * 0.1,
            db=torch.empty(N, T, HV, V, device=dev, dtype=torch.float32),
            kb=torch.empty(N, T, HV, K, device=dev, dtype=torch.float32),
            gb=torch.empty(N, T, HV, device=dev, dtype=torch.float32),
            st=torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05,
            st_kv=torch.randn(N, HV, K, V, device=dev, dtype=torch.float32) * 0.05,
            idx=torch.arange(N, device=dev, dtype=torch.int32),
            z4=torch.randn(N, T, HV, V, device=dev, dtype=torch.bfloat16),
            nw=torch.ones(V, device=dev, dtype=torch.float32),
            icw=torch.randn(N, T, D, W - 1, device=dev, dtype=torch.float32) * 0.1,
            acc=torch.randint(1, T + 1, (N,), device=dev, dtype=torch.int32),
            cu=torch.arange(0, (N + 1) * T, T, device=dev, dtype=torch.int32),
            qv=torch.randn(N * T, H, K, device=dev, dtype=torch.bfloat16),
            kv=torch.randn(N * T, H, K, device=dev, dtype=torch.bfloat16),
            vv=torch.randn(N * T, HV, V, device=dev, dtype=torch.bfloat16),
            gv=-torch.rand(N * T, HV, device=dev, dtype=torch.float32),
            bv=torch.rand(N * T, HV, device=dev, dtype=torch.float32) * 0.5,
            ov=torch.empty(N * T, HV, V, device=dev, dtype=torch.bfloat16),
        )

    def _run_all(p):
        gdn_decode(
            p["q1"],
            p["k1"],
            p["v1"],
            g=p["g1"],
            beta=p["b1"],
            initial_state_source=p["st"],
            initial_state_indices=p["idx"],
            out=p["o1"],
        )
        gdn_decode_mtp(
            p["q4"],
            p["k4"],
            p["v4"],
            g=p["g4"],
            beta=p["b4"],
            initial_state_source=p["st"],
            initial_state_indices=p["idx"],
            out=p["o4"],
        )
        gdn_decode_mtp(
            p["q4"],
            p["k4"],
            p["v4"],
            g=p["g4"],
            beta=p["b4"],
            initial_state_source=p["st_kv"],
            initial_state_indices=p["idx"],
            out=p["o4"],
            state_layout="kv",
        )
        gdn_varlen_decode_mtp(
            p["qv"],
            p["kv"],
            p["vv"],
            p["cu"],
            g=p["gv"],
            beta=p["bv"],
            initial_state_source=p["st"],
            initial_state_indices=p["idx"],
            out=p["ov"],
        )
        gdn_conv_decode_mtp_verify(
            p["qkv"],
            p["cw"],
            p["cb"],
            p["cs"],
            p["idx"],
            g=p["g4"],
            beta=p["b4"],
            ssm_states=p["st"],
            cache_indices=p["idx"],
            disable_conv_state_update=False,
            disable_state_update=False,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out=p["o4"],
        )
        gdn_conv_decode_mtp_gated_norm(
            p["qkv"],
            p["cw"],
            p["cb"],
            p["cs"],
            p["idx"],
            z=p["z4"],
            norm_weight=p["nw"],
            g=p["g4"],
            beta=p["b4"],
            ssm_states=p["st"],
            cache_indices=p["idx"],
            disable_conv_state_update=False,
            disable_state_update=False,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out=p["o4"],
        )
        gdn_conv_decode_mtp_kvbuffer(
            p["qkv"],
            p["cw"],
            p["cb"],
            p["cs"],
            p["idx"],
            g=p["g4"],
            beta=p["b4"],
            ssm_states=p["st"],
            cache_indices=p["idx"],
            d_buffer=p["db"],
            k_buffer=p["kb"],
            g_buffer=p["gb"],
            disable_conv_state_update=True,
            disable_state_update=True,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out=p["o4"],
        )
        gdn_flush_kvbuffer_and_conv(
            p["st"],
            p["idx"],
            p["db"],
            p["kb"],
            p["gb"],
            p["acc"],
            conv_state=p["cs"],
            conv_state_indices=p["idx"],
            intermediate_conv_window=p["icw"],
            intermediate_state_indices=p["idx"],
            num_q_heads=H,
        )

    # 1. Warmup outside profiler and sync.
    _run_all(_fresh_pack(1))
    torch.cuda.synchronize()

    # 2. Pre-allocate 3 completely independent fresh tensor sets before profiling.
    fresh_packs = [_fresh_pack(100 + i) for i in range(3)]
    torch.cuda.synchronize()

    # 3. Profile ONLY the 3 fresh call packs; exit profiler BEFORE synchronize().
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        for p in fresh_packs:
            _run_all(p)

    # 4. Synchronize and verify outputs after exiting profiler.
    torch.cuda.synchronize()
    for p in fresh_packs:
        assert torch.isfinite(p["o1"]).all() and torch.isfinite(p["o4"]).all() and torch.isfinite(p["st"]).all()

    events = {evt.key: evt.count for evt in prof.key_averages()}
    forbidden_substrings = (
        "_local_scalar_dense",
        "aten::item",
        "aten::equal",
        "aten::any",
        "aten::all",
        "aten::nonzero",
        "aten::zero_",
        "aten::fill_",
        "FillFunctor",
        "Memcpy DtoH",
        "cudaStreamSynchronize",
    )
    hits = [k for k in events if any(bad in k for bad in forbidden_substrings)]
    assert hits == [], f"Forbidden host-sync / D2H / hidden-fill ops found on hot path: {hits}"
    # torch.profiler.__exit__() invokes at most 1 teardown cudaDeviceSynchronize across all 24 kernel calls.
    dev_syncs = sum(cnt for k, cnt in events.items() if "cudaDeviceSynchronize" in k)
    assert dev_syncs <= 1, f"Unexpected per-call cudaDeviceSynchronize ({dev_syncs}) across 24 hot-path launches"


def test_cuda_graph_100x_determinism_and_1000_launch_stress():
    """100x CUDA Graph replay is bitwise identical; 1000 eager launches have 0 memory leak."""
    torch.manual_seed(9090)
    dev = "cuda"
    N, T, H, HV, K, V = 8, 4, 8, 24, 128, 128
    D = 2 * H * K + HV * V
    qkv = (torch.randn(N * T, D, device=dev) * 0.4).to(torch.bfloat16)
    cw = torch.randn(D, W, device=dev, dtype=torch.float32) * 0.2
    cb = torch.randn(D, device=dev, dtype=torch.float32) * 0.1
    cs0 = torch.randn(N, D, W - 1, device=dev, dtype=torch.float32) * 0.2
    g = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    st0 = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    idx = torch.arange(N, device=dev, dtype=torch.int32)

    # Warmup
    cs_w, st_w = cs0.clone(), st0.clone()
    o_ref = gdn_conv_decode_mtp_verify(
        qkv,
        cw,
        cb,
        cs_w,
        idx,
        g=g,
        beta=beta,
        ssm_states=st_w,
        cache_indices=idx,
        disable_conv_state_update=False,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    torch.cuda.synchronize()

    # Capture graph and replay 100x resetting initial states each time
    cs_g, st_g = cs0.clone(), st0.clone()
    o_g = torch.empty_like(o_ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gdn_conv_decode_mtp_verify(
            qkv,
            cw,
            cb,
            cs_g,
            idx,
            g=g,
            beta=beta,
            ssm_states=st_g,
            cache_indices=idx,
            disable_conv_state_update=False,
            disable_state_update=False,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out=o_g,
        )
    for _ in range(100):
        cs_g.copy_(cs0)
        st_g.copy_(st0)
        o_g.zero_()
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_g, o_ref)
    assert torch.equal(cs_g, cs_w)
    assert torch.equal(st_g, st_w)

    # 1000-launch stress test with pre-allocated out (zero memory growth)
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(dev)
    for _ in range(1000):
        gdn_conv_decode_mtp_verify(
            qkv,
            cw,
            cb,
            cs_g,
            idx,
            g=g,
            beta=beta,
            ssm_states=st_g,
            cache_indices=idx,
            disable_conv_state_update=False,
            disable_state_update=False,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out=o_g,
        )
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated(dev)
    assert mem_after == mem_before, f"Memory grew during 1000 launches: {mem_before} -> {mem_after}"
    assert torch.isfinite(o_g).all() and torch.isfinite(st_g).all()
