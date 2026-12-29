#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Hopper SM90 Fused Short-Conv1d (W=4) + GDN MTP Verify & KVBuffer."""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.kernels import get_kernel, list_kernels
from cula.ops.gdn.decode import (
    gdn_conv_decode_mtp_kvbuffer,
    gdn_conv_decode_mtp_verify,
    gdn_flush_kvbuffer,
    gdn_flush_kvbuffer_all_layers,
)

W = 4


def _torch_conv_gdn_ref(
    inp: dict,
    N: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    *,
    scale: float | None = None,
    lower_bound: float | None = None,
    use_precomputed: bool = False,
    has_bias: bool = True,
    disable_state_update: bool = True,
):
    dev = inp["mixed_qkv"].device
    D = 2 * H * K + HV * V
    scale_val = K**-0.5 if scale is None else scale
    mixed = inp["mixed_qkv"].float()
    w = inp["conv_weight"]
    bias = inp["conv_bias"] if has_bias else torch.zeros_like(inp["conv_bias"])
    cs0 = inp["conv_state"].float()  # [lines, D, 3]
    ssm0 = inp["ssm_states"].float()  # [slots, HV, V, K]
    cidx = inp["cache_indices"]
    conv_idx = inp["conv_state_indices"]
    inter_idx = inp["inter_state_indices"]
    pool_size = ssm0.shape[0]
    lines = cs0.shape[0]

    o = torch.zeros(N, T, HV, V, device=dev, dtype=torch.float32)
    ssm_out = ssm0.clone()
    ssm_snap = torch.zeros(N, T, HV, V, K, device=dev, dtype=torch.float32)
    win_snap = torch.zeros(inp["inter_lines"], T, D, W - 1, device=dev, dtype=torch.float32)
    conv_state_out = cs0.clone()

    A = torch.exp(inp["A_log"].float())
    for n in range(N):
        slot = int(cidx[n].item())
        cslot = int(conv_idx[n].item())
        islot = int(inter_idx[n].item())
        if slot < 0 or slot >= pool_size or cslot < 0 or cslot >= lines:
            continue

        hist = cs0[cslot].T  # [3, D]
        x = mixed[n * T : (n + 1) * T]  # [T, D]
        xfull = torch.cat([hist, x], dim=0)  # [3+T, D]

        y = torch.zeros(T, D, device=dev, dtype=torch.float32)
        for t in range(T):
            acc = bias.clone()
            for m in range(W):
                acc = acc + w[:, m] * xfull[t + m]
            y[t] = F.silu(acc)
            if islot >= 0:
                win_snap[islot, t] = xfull[t + 1 : t + W].T
        y = y.to(torch.bfloat16).float()
        conv_state_out[cslot] = xfull[-(W - 1) :].T

        qy = y[:, : H * K].view(T, H, K)
        ky = y[:, H * K : 2 * H * K].view(T, H, K)
        vy = y[:, 2 * H * K :].view(T, HV, V)

        S_all = ssm0[slot].clone()
        group = HV // H
        for hv in range(HV):
            ih = hv // group
            S = S_all[hv]
            for t in range(T):
                qb = qy[t, ih]
                kb = ky[t, ih]
                vb = vy[t, hv]
                qb = qb / torch.sqrt((qb * qb).sum() + 1e-6) * scale_val
                kb = kb / torch.sqrt((kb * kb).sum() + 1e-6)
                if use_precomputed:
                    alpha = torch.exp(inp["g"][n, t, hv].float())
                    bt = inp["beta"][n, t, hv].float()
                else:
                    gx = inp["a"][n, t, hv].float() + inp["dt_bias"][hv].float()
                    if lower_bound is not None:
                        g_log = lower_bound * torch.sigmoid(A[hv] * gx)
                    else:
                        g_log = -A[hv] * F.softplus(gx)
                    alpha = torch.exp(g_log)
                    bt = torch.sigmoid(inp["b"][n, t, hv].float())
                S = S * alpha
                v_new = (vb - S @ kb) * bt
                S = S + v_new[:, None] * kb[None, :]
                o[n, t, hv] = S @ qb
                ssm_snap[n, t, hv] = S
            S_all[hv] = S
        if not disable_state_update:
            ssm_out[slot] = S_all

    return dict(
        o=o,
        ssm_out=ssm_out,
        ssm_snap=ssm_snap,
        win_snap=win_snap,
        conv_state_out=conv_state_out,
    )


def _make_conv_inputs(N, T, H, HV, K=128, V=128, *, pool_size=None, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    pool_size = max(N + 3, 6) if pool_size is None else pool_size
    D = 2 * H * K + HV * V
    a = (torch.randn(N, T, HV, device=dev) * 0.5).to(torch.bfloat16)
    b = (torch.randn(N, T, HV, device=dev) * 0.5).to(torch.bfloat16)
    return dict(
        D=D,
        pool_size=pool_size,
        inter_lines=pool_size,
        mixed_qkv=(torch.randn(N * T, D, device=dev) * 0.5).to(torch.bfloat16),
        conv_weight=torch.randn(D, W, device=dev) * 0.3,
        conv_bias=torch.randn(D, device=dev) * 0.1,
        conv_state=torch.randn(pool_size, D, W - 1, device=dev) * 0.3,
        a=a,
        b=b,
        g=-torch.rand(N, T, HV, device=dev) * 1.5,
        beta=torch.sigmoid(b.float()),
        A_log=-torch.rand(HV, device=dev) * 2.0,
        dt_bias=torch.randn(HV, device=dev) * 0.1,
        ssm_states=torch.randn(pool_size, HV, V, K, device=dev) * 0.02,
        conv_state_indices=torch.tensor([(pool_size - 1 - i) % pool_size for i in range(N)], device=dev, dtype=torch.int32),
        cache_indices=torch.tensor([(2 * i + 1) % pool_size for i in range(N)], device=dev, dtype=torch.int32),
        inter_state_indices=torch.tensor([(i + 1) % pool_size for i in range(N)], device=dev, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "H,HV",
    [
        pytest.param(16, 48, id="gva3_16x48"),
        pytest.param(8, 24, id="gva3_8x24"),
        pytest.param(4, 12, id="gva3_4x12"),
        pytest.param(2, 6, id="gva3_2x6"),
    ],
)
@pytest.mark.parametrize("T", [1, 2, 4, 8])
@pytest.mark.parametrize("variant", ["small_batch", "large_batch"])
def test_gdn_conv_mtp_verify_gva_and_variants(H, HV, T, variant):
    N, K, V = 3, 128, 128
    inp = _make_conv_inputs(N, T, H, HV, K, V, seed=10 + HV + T)
    ref = _torch_conv_gdn_ref(inp, N, T, H, HV, K, V, lower_bound=-5.0, disable_state_update=False)

    conv_state = inp["conv_state"].clone()
    ssm_states = inp["ssm_states"].clone()
    conv_win = torch.zeros(inp["inter_lines"], T, inp["D"], W - 1, device="cuda", dtype=torch.float32)
    inter_ssm = torch.zeros(N, T, HV, V, K, device="cuda", dtype=torch.float32)

    o = gdn_conv_decode_mtp_verify(
        inp["mixed_qkv"],
        inp["conv_weight"],
        inp["conv_bias"],
        conv_state,
        inp["conv_state_indices"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        ssm_states=ssm_states,
        cache_indices=inp["cache_indices"],
        intermediate_conv_window=conv_win,
        intermediate_state_indices=inp["inter_state_indices"],
        intermediate_states_buffer=inter_ssm,
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        lower_bound=-5.0,
        variant=variant,
    )
    assert torch.equal(conv_state, ref["conv_state_out"])
    assert torch.equal(conv_win, ref["win_snap"])
    torch.testing.assert_close(o.float(), ref["o"], atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(ssm_states, ref["ssm_out"], atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(inter_ssm, ref["ssm_snap"], atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("variant", ["small_batch", "large_batch"])
@pytest.mark.parametrize("conv_mode", ["inplace", "out_of_place", "disabled"])
def test_gdn_conv_state_writeback_modes_and_no_bias(variant, conv_mode):
    N, T, H, HV, K, V = 4, 4, 4, 12, 128, 128
    inp = _make_conv_inputs(N, T, H, HV, K, V, seed=77)
    ref = _torch_conv_gdn_ref(inp, N, T, H, HV, K, V, use_precomputed=True, has_bias=False, disable_state_update=True)

    conv_state = inp["conv_state"].clone()
    conv_state_orig = conv_state.clone()
    conv_state_out = conv_state.clone() if conv_mode == "out_of_place" else None
    ssm_states = inp["ssm_states"].clone()

    o = gdn_conv_decode_mtp_verify(
        inp["mixed_qkv"],
        inp["conv_weight"],
        None,
        conv_state,
        inp["conv_state_indices"],
        g=inp["g"],
        beta=inp["beta"],
        ssm_states=ssm_states,
        cache_indices=inp["cache_indices"],
        conv_state_out=conv_state_out,
        disable_conv_state_update=(conv_mode == "disabled"),
        disable_state_update=True,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        variant=variant,
    )
    assert torch.equal(ssm_states, inp["ssm_states"])
    torch.testing.assert_close(o.float(), ref["o"], atol=3e-2, rtol=2e-2)
    if conv_mode == "inplace":
        assert torch.equal(conv_state, ref["conv_state_out"])
    elif conv_mode == "out_of_place":
        assert torch.equal(conv_state, conv_state_orig)  # input untouched!
        assert torch.equal(conv_state_out, ref["conv_state_out"])
    else:
        assert torch.equal(conv_state, conv_state_orig)


@pytest.mark.parametrize("T", [1, 2, 4, 8])
@pytest.mark.parametrize("H,HV", [(16, 48), (4, 12)])
def test_gdn_conv_mtp_kvbuffer_and_flush(T, H, HV):
    N, K, V = 4, 128, 128
    inp = _make_conv_inputs(N, T, H, HV, K, V, seed=200 + T + HV)
    ref = _torch_conv_gdn_ref(inp, N, T, H, HV, K, V, lower_bound=-5.0, disable_state_update=True)

    conv_state = inp["conv_state"].clone()
    conv_win = torch.zeros(inp["inter_lines"], T, inp["D"], W - 1, device="cuda", dtype=torch.float32)
    ssm_states = inp["ssm_states"].clone()
    d_buf = torch.empty(N, T, HV, V, device="cuda", dtype=torch.float32)
    k_buf = torch.empty(N, T, HV, K, device="cuda", dtype=torch.float32)
    g_buf = torch.empty(N, T, HV, device="cuda", dtype=torch.float32)  # scalar!

    o = gdn_conv_decode_mtp_kvbuffer(
        inp["mixed_qkv"],
        inp["conv_weight"],
        inp["conv_bias"],
        conv_state,
        inp["conv_state_indices"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        ssm_states=ssm_states,
        cache_indices=inp["cache_indices"],
        intermediate_conv_window=conv_win,
        intermediate_state_indices=inp["inter_state_indices"],
        disable_state_update=True,
        d_buffer=d_buf,
        k_buffer=k_buf,
        g_buffer=g_buf,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        lower_bound=-5.0,
    )
    assert torch.equal(conv_state, ref["conv_state_out"])
    assert torch.equal(conv_win, ref["win_snap"])
    assert torch.equal(ssm_states, inp["ssm_states"])
    torch.testing.assert_close(o.float(), ref["o"], atol=3e-2, rtol=2e-2)

    # Flush per-request heterogeneous accept lengths including 0, 1, mid, T.
    accept = torch.tensor([0, 1, max(1, T // 2), T], device="cuda", dtype=torch.int32)
    flushed = inp["ssm_states"].clone()
    gdn_flush_kvbuffer(flushed, inp["cache_indices"], d_buf, k_buf, g_buf, accept)
    for n in range(N):
        slot = int(inp["cache_indices"][n].item())
        m = int(accept[n].item())
        expected_s = inp["ssm_states"][slot] if m == 0 else ref["ssm_snap"][n, m - 1]
        torch.testing.assert_close(flushed[slot], expected_s, atol=3e-2, rtol=2e-2)


def test_gdn_flush_kvbuffer_all_layers():
    L, pool, N, T, HV, K, V = 4, 6, 3, 4, 12, 128, 128
    torch.manual_seed(321)
    state_pool = torch.randn(L, pool, HV, V, K, device="cuda", dtype=torch.float32) * 0.05
    d_buf = torch.randn(L, N, T, HV, V, device="cuda", dtype=torch.float32) * 0.1
    k_buf = F.normalize(torch.randn(L, N, T, HV, K, device="cuda", dtype=torch.float32), dim=-1)
    g_buf = torch.rand(L, N, T, HV, device="cuda", dtype=torch.float32) * 0.8 + 0.1  # scalar alpha
    indices = torch.tensor([5, 2, 0], device="cuda", dtype=torch.int32)
    accept = torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32)

    expected = state_pool.clone()
    for n in range(N):
        slot = int(indices[n].item())
        m = int(accept[n].item())
        dst = expected[:, slot]
        for t in range(m):
            dst = dst * g_buf[:, n, t, :, None, None] + d_buf[:, n, t, :, :, None] * k_buf[:, n, t, :, None, :]
        expected[:, slot] = dst

    gdn_flush_kvbuffer_all_layers(state_pool, indices, d_buf, k_buf, g_buf, accept)
    torch.testing.assert_close(state_pool, expected, atol=1e-4, rtol=1e-4)


def test_gdn_conv_cuda_graph_capture_and_registry():
    # Registry sanity check
    assert get_kernel("gdn_conv_decode_mtp_verify").family == "gdn"
    assert get_kernel("gdn_conv_decode_mtp_kvbuffer").family == "gdn"
    assert len(list_kernels(family="gdn")) == 12

    N, T, H, HV, K, V = 4, 4, 16, 48, 128, 128
    inp = _make_conv_inputs(N, T, H, HV, K, V, seed=900)
    cs_eager = inp["conv_state"].clone()
    st_eager = inp["ssm_states"].clone()
    out_eager = torch.empty(N, T, HV, V, device="cuda", dtype=torch.bfloat16)

    gdn_conv_decode_mtp_verify(
        inp["mixed_qkv"],
        inp["conv_weight"],
        inp["conv_bias"],
        cs_eager,
        inp["conv_state_indices"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        ssm_states=st_eager,
        cache_indices=inp["cache_indices"],
        disable_state_update=False,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        out=out_eager,
    )
    torch.cuda.synchronize()

    cs_graph = inp["conv_state"].clone()
    st_graph = inp["ssm_states"].clone()
    out_graph = torch.empty_like(out_eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gdn_conv_decode_mtp_verify(
            inp["mixed_qkv"],
            inp["conv_weight"],
            inp["conv_bias"],
            cs_graph,
            inp["conv_state_indices"],
            a=inp["a"],
            b=inp["b"],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            ssm_states=st_graph,
            cache_indices=inp["cache_indices"],
            disable_state_update=False,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out=out_graph,
        )

    cs_graph.copy_(inp["conv_state"])
    st_graph.copy_(inp["ssm_states"])
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(cs_graph, cs_eager)
    assert torch.equal(st_graph, st_eager)
