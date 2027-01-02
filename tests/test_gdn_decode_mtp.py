#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Hopper SM90 GDN Single-Token, Packed, and MTP Recurrent Decode.

Covers:
  - FP32 PyTorch reference oracle for scalar-decay GDN
  - Non-power-of-two 3:1 GVA (Qwen3.5/Qwen4: H=16->Hv=48, TP2 8->24, TP4 4->12, TP8 2->6)
  - MHA (1:1), 2:1 GVA, 4:1 GVA
  - MTP step counts T in {1, 2, 4, 8}
  - Fused gate (A_log, a, dt_bias, softplus & safe lower_bound) and precomputed (g, beta)
  - Paged state_indices (non-contiguous slots, -1 padding, out-of-range safety)
  - Weak decay (g=0) and strong decay (g=-10 / large a) numerical boundaries
  - State dtypes (fp32, bf16) and disable_state_update / intermediate_states_buffer
  - Packed mixed_qkv zero-copy decode
  - CUDA Graph capture & deterministic replay with fixed compile cache
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.ops.gdn.decode import (
    gdn_decode,
    gdn_decode_mtp,
    gdn_decode_mtp_recurrent,
    gdn_decode_mtp_recurrent_ws,
    gdn_packed_decode,
)


def torch_gdn_mtp_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
    apply_beta_sigmoid: bool | None = None,
    allow_neg_eigval: bool = False,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float | None = None,
    disable_state_update: bool = False,
):
    """FP32 ground-truth scalar-decay GDN recurrence over T tokens on paged [pool, HV, V, K]."""
    N, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    group = HV // H
    scale_val = K**-0.5 if scale is None else scale
    pool_size = state_pool.shape[0]
    pool_out = state_pool.float().clone()
    o = torch.zeros(N, T, HV, V, dtype=torch.float32, device=q.device)
    inter = torch.zeros(N, T, HV, V, K, dtype=torch.float32, device=q.device)

    use_gate = A_log is not None
    A = torch.exp(A_log.float()) if use_gate else None
    raw_g = (a if a is not None else g).float()
    raw_b = (b if b is not None else beta).float()
    do_sig = (b is not None) if apply_beta_sigmoid is None else apply_beta_sigmoid

    for n in range(N):
        slot = int(state_indices[n].item())
        if slot < 0 or slot >= pool_size:
            continue
        S = pool_out[slot].clone()  # [HV, V, K]
        for t in range(T):
            for hv in range(HV):
                ih = hv // group
                qv = q[n, t, ih].float()
                kv = k[n, t, ih].float()
                vv = v[n, t, hv].float()
                if use_qk_l2norm:
                    qv = qv / torch.sqrt((qv * qv).sum() + 1e-6)
                    kv = kv / torch.sqrt((kv * kv).sum() + 1e-6)
                qv = qv * scale_val

                if use_gate:
                    x = raw_g[n, t, hv] + (dt_bias[hv].float() if dt_bias is not None else 0.0)
                    if lower_bound is not None:
                        g_log = lower_bound * torch.sigmoid(A[hv] * x)
                    else:
                        sp = F.softplus(x, beta=softplus_beta, threshold=softplus_threshold)
                        g_log = -A[hv] * sp
                else:
                    g_log = raw_g[n, t, hv]
                alpha = torch.exp(g_log)

                bt = torch.sigmoid(raw_b[n, t, hv]) if do_sig else raw_b[n, t, hv]
                if do_sig and allow_neg_eigval:
                    bt = bt * 2.0

                S_hv = S[hv] * alpha
                s_vec = S_hv @ kv
                v_new = bt * (vv - s_vec)
                S_hv = S_hv + v_new[:, None] * kv[None, :]
                o[n, t, hv] = S_hv @ qv
                S[hv] = S_hv
                inter[n, t, hv] = S_hv
        if not disable_state_update:
            pool_out[slot] = S

    return o, pool_out, inter


def _make_gdn_inputs(N, T, H, HV, K=128, V=128, *, pool_size=None, state_dtype=torch.float32, seed=42):
    torch.manual_seed(seed)
    dev = "cuda"
    pool_size = max(N + 4, 8) if pool_size is None else pool_size
    q = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(N, T, HV, V, device=dev, dtype=torch.bfloat16)
    a = (torch.randn(N, T, HV, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    b = torch.randn(N, T, HV, device=dev, dtype=torch.bfloat16)
    A_log = -torch.rand(HV, device=dev, dtype=torch.float32) * 2.0
    dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.2
    state = (torch.randn(pool_size, HV, V, K, device=dev, dtype=torch.float32) * 0.05).to(state_dtype)
    perm = torch.randperm(pool_size, device=dev, dtype=torch.int32)[:N]
    return dict(q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state, indices=perm)


@pytest.mark.parametrize(
    "H,HV",
    [
        pytest.param(16, 48, id="gva3_qwen4_full_16x48"),
        pytest.param(8, 24, id="gva3_tp2_8x24"),
        pytest.param(4, 12, id="gva3_tp4_4x12"),
        pytest.param(2, 6, id="gva3_tp8_2x6"),
        pytest.param(8, 8, id="mha_8x8"),
        pytest.param(4, 16, id="gva4_4x16"),
    ],
)
@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_gdn_mtp_vk_fused_gate_gva(H, HV, T):
    N, K, V = 4, 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, seed=100 + HV + T)
    o_ref, st_ref, _ = torch_gdn_mtp_ref(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["state"],
        inp["indices"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
    )
    st = inp["state"].clone()
    o = gdn_decode_mtp_recurrent(
        inp["q"],
        inp["k"],
        inp["v"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=st,
        initial_state_indices=inp["indices"],
    )
    torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(st, st_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("H,HV", [(16, 48), (8, 24), (4, 12), (2, 6)])
@pytest.mark.parametrize("T", [1, 4, 8])
@pytest.mark.parametrize("use_smem_v", [False, True])
def test_gdn_mtp_ws_gva(H, HV, T, use_smem_v):
    N, K, V = 3, 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, seed=200 + HV + T)
    o_ref, st_ref, _ = torch_gdn_mtp_ref(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["state"],
        inp["indices"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
    )
    st = inp["state"].clone()
    o = gdn_decode_mtp_recurrent_ws(
        inp["q"],
        inp["k"],
        inp["v"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=st,
        initial_state_indices=inp["indices"],
        tile_v=32,
        ilp_rows=4,
        use_smem_v=use_smem_v,
    )
    torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(st, st_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("kernel", ["vk", "ws"])
@pytest.mark.parametrize("mode", ["precomputed", "safe_gate", "weak_decay", "strong_decay", "neg_eigval"])
def test_gdn_gate_modes_and_decay_boundaries(kernel, mode):
    N, T, H, HV, K, V = 4, 4, 4, 12, 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, seed=300)
    kwargs = dict(initial_state_indices=inp["indices"])
    ref_kwargs = {}

    if mode == "precomputed":
        g = -torch.rand(N, T, HV, device="cuda", dtype=torch.float32) * 2.0
        beta = torch.sigmoid(inp["b"].float())
        kwargs.update(g=g, beta=beta)
        ref_kwargs.update(g=g, beta=beta)
    elif mode == "safe_gate":
        kwargs.update(a=inp["a"], b=inp["b"], A_log=inp["A_log"], dt_bias=inp["dt_bias"], lower_bound=-5.0)
        ref_kwargs.update(a=inp["a"], b=inp["b"], A_log=inp["A_log"], dt_bias=inp["dt_bias"], lower_bound=-5.0)
    elif mode == "weak_decay":
        # g == 0 -> alpha == 1 (pure delta rule with no decay)
        g = torch.zeros(N, T, HV, device="cuda", dtype=torch.float32)
        beta = torch.sigmoid(inp["b"].float())
        kwargs.update(g=g, beta=beta)
        ref_kwargs.update(g=g, beta=beta)
    elif mode == "strong_decay":
        # Very large positive a -> softplus linear branch (>20) -> exp(-big) -> 0 without NaN
        a_big = torch.full((N, T, HV), 50.0, device="cuda", dtype=torch.bfloat16)
        kwargs.update(a=a_big, b=inp["b"], A_log=inp["A_log"], dt_bias=inp["dt_bias"])
        ref_kwargs.update(a=a_big, b=inp["b"], A_log=inp["A_log"], dt_bias=inp["dt_bias"])
    elif mode == "neg_eigval":
        kwargs.update(a=inp["a"], b=inp["b"], A_log=inp["A_log"], dt_bias=inp["dt_bias"], allow_neg_eigval=True)
        ref_kwargs.update(a=inp["a"], b=inp["b"], A_log=inp["A_log"], dt_bias=inp["dt_bias"], allow_neg_eigval=True)

    o_ref, st_ref, _ = torch_gdn_mtp_ref(inp["q"], inp["k"], inp["v"], inp["state"], inp["indices"], **ref_kwargs)
    st = inp["state"].clone()
    fn = gdn_decode_mtp_recurrent if kernel == "vk" else gdn_decode_mtp_recurrent_ws
    o = fn(inp["q"], inp["k"], inp["v"], initial_state_source=st, **kwargs)
    assert torch.isfinite(o).all() and torch.isfinite(st).all()
    torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(st, st_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("kernel", ["vk", "ws"])
def test_gdn_paged_padding_disable_update_and_intermediate_snapshots(kernel):
    N, T, H, HV, K, V = 4, 4, 4, 12, 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, pool_size=10, seed=400)
    indices = torch.tensor([7, -1, 2, 99], device="cuda", dtype=torch.int32)  # -1 & OOB must be padded

    o_ref, st_ref, inter_ref = torch_gdn_mtp_ref(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["state"],
        indices,
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        disable_state_update=True,
    )
    st = inp["state"].clone()
    inter = torch.zeros(N, T, HV, V, K, device="cuda", dtype=torch.float32)
    out_buf = torch.full((N, T, HV, V), 123.0, device="cuda", dtype=torch.bfloat16)
    fn = gdn_decode_mtp_recurrent if kernel == "vk" else gdn_decode_mtp_recurrent_ws
    o = fn(
        inp["q"],
        inp["k"],
        inp["v"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=st,
        initial_state_indices=indices,
        disable_state_update=True,
        intermediate_states_buffer=inter,
        out=out_buf,
    )
    assert o is out_buf
    assert torch.equal(st, inp["state"])  # untouched due to disable_state_update
    assert (o[1] == 0).all() and (o[3] == 0).all()  # padded slots deterministically zeroed
    torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(inter[0], inter_ref[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(inter[2], inter_ref[2], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_single_token_and_packed_decode(state_dtype):
    N, H, HV, K, V = 6, 8, 24, 128, 128
    inp = _make_gdn_inputs(N, 1, H, HV, K, V, state_dtype=state_dtype, seed=500)
    o_ref, st_ref, _ = torch_gdn_mtp_ref(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["state"],
        inp["indices"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
    )

    st_single = inp["state"].clone()
    o_single = gdn_decode(
        inp["q"].squeeze(1),
        inp["k"].squeeze(1),
        inp["v"].squeeze(1),
        a=inp["a"].squeeze(1),
        b=inp["b"].squeeze(1),
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=st_single,
        initial_state_indices=inp["indices"],
    )

    mixed_qkv = torch.cat(
        [
            inp["q"].reshape(N, H * K),
            inp["k"].reshape(N, H * K),
            inp["v"].reshape(N, HV * V),
        ],
        dim=-1,
    ).contiguous()
    st_packed = inp["state"].clone()
    o_packed = gdn_packed_decode(
        mixed_qkv,
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        state=st_packed,
        state_indices=inp["indices"],
        T=1,
    )

    tol = 3e-2 if state_dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(o_single.float(), o_ref.squeeze(1), atol=tol, rtol=tol)
    torch.testing.assert_close(o_packed.float(), o_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(st_single.float(), st_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(st_packed.float(), st_ref, atol=tol, rtol=tol)


def test_gdn_cuda_graph_capture_and_replay():
    """CUDA Graph capture + deterministic replay with zero cache growth."""
    from cula.ops.gdn.decode.recurrent import _compiled_vk_kernels

    N, T, H, HV, K, V = 8, 4, 16, 48, 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, seed=600)
    st_eager = inp["state"].clone()
    out_eager = torch.empty(N, T, HV, V, device="cuda", dtype=torch.bfloat16)

    # Warmup compile before capture.
    gdn_decode_mtp(
        inp["q"],
        inp["k"],
        inp["v"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=st_eager,
        initial_state_indices=inp["indices"],
        out=out_eager,
    )
    torch.cuda.synchronize()
    cache_before = len(_compiled_vk_kernels)

    st_graph = inp["state"].clone()
    out_graph = torch.empty_like(out_eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gdn_decode_mtp(
            inp["q"],
            inp["k"],
            inp["v"],
            a=inp["a"],
            b=inp["b"],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            initial_state_source=st_graph,
            initial_state_indices=inp["indices"],
            out=out_graph,
        )
    assert len(_compiled_vk_kernels) == cache_before

    # Reset state and replay; must match eager bitwise.
    st_graph.copy_(inp["state"])
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager)
    assert torch.equal(st_graph, st_eager)


@pytest.mark.parametrize(
    "N,T,H,HV",
    [
        (1, 4, 16, 32),
        (16, 4, 16, 32),
        (48, 4, 16, 32),
        (4, 4, 16, 48),
        (4, 1, 16, 32),
    ],
)
def test_gdn_decode_mtp_lossless_ukg_tuples(N, T, H, HV):
    """Lossless (u, k, g) tuple verify matches full-state snapshots via h = exp(g)*h + outer(u, k)."""
    torch.manual_seed(7100 + N * 10 + T + HV)
    K, V = 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, seed=7100 + N + HV)
    dev = "cuda"

    # Reference: full intermediate_states_buffer snapshot (disable_state_update=True).
    st_ref = inp["state"].clone()
    inter_ref = torch.zeros(N, T, HV, V, K, device=dev, dtype=torch.float32)
    out_ref = gdn_decode_mtp(
        inp["q"],
        inp["k"],
        inp["v"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=st_ref,
        initial_state_indices=inp["indices"],
        disable_state_update=True,
        intermediate_states_buffer=inter_ref,
    )

    # Candidate: lossless (u, k, g) tuple ring with non-positional intermediate_state_indices.
    u_slots = N + 4
    u_buf = torch.full((u_slots, T, HV, V), -99.0, device=dev, dtype=torch.float32)
    k_buf = torch.full((u_slots, T, HV, K), -99.0, device=dev, dtype=torch.float32)
    g_buf = torch.full((u_slots, T, HV), -99.0, device=dev, dtype=torch.float32)
    inter_idx = (torch.arange(N, device=dev, dtype=torch.int32) + 2).contiguous()
    # Add a sentinel -1 lane when N >= 4 to verify padded rows are untouched.
    h0_idx = inp["indices"].clone()
    padded_lane = N - 1 if N >= 4 else -1
    if padded_lane >= 0:
        h0_idx[padded_lane] = -1

    st_cand = inp["state"].clone()
    out_cand = gdn_decode_mtp(
        inp["q"],
        inp["k"],
        inp["v"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=st_cand,
        initial_state_indices=h0_idx,
        disable_state_update=True,
        u_states_buffer=u_buf,
        k_states_buffer=k_buf,
        g_states_buffer=g_buf,
        intermediate_state_indices=inter_idx,
    )

    # Initial state must remain bitwise unchanged.
    assert torch.equal(st_cand, inp["state"])
    active_n = N - 1 if padded_lane >= 0 else N
    torch.testing.assert_close(out_cand[:active_n].float(), out_ref[:active_n].float(), atol=1e-3, rtol=1e-3)
    if padded_lane >= 0:
        assert (out_cand[padded_lane] == 0).all()
        pad_slot = int(inter_idx[padded_lane])
        assert (u_buf[pad_slot] == -99.0).all()
        assert (k_buf[pad_slot] == -99.0).all()
        assert (g_buf[pad_slot] == -99.0).all()

    # Exact FP32 rank-1 replay: S_t = exp(g_t) * S_{t-1} + outer(u_t, k_t)
    for n in range(active_n):
        slot_h = int(h0_idx[n])
        slot_u = int(inter_idx[n])
        h = inp["state"][slot_h].clone()
        for t in range(T):
            alpha = torch.exp(g_buf[slot_u, t]).view(HV, 1, 1)
            u_t = u_buf[slot_u, t].unsqueeze(-1)  # [HV, V, 1]
            k_t = k_buf[slot_u, t].unsqueeze(-2)  # [HV, 1, K]
            h = alpha * h + u_t * k_t
            torch.testing.assert_close(h, inter_ref[n, t], atol=1e-5, rtol=1e-5)


def test_gdn_decode_mtp_lossless_ukg_cuda_graph():
    """CUDA Graph capture and bitwise replay for lossless (u, k, g) tuple verify."""
    N, T, H, HV, K, V = 16, 4, 16, 32, 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, seed=7200)
    dev = "cuda"
    u_eager = torch.zeros(N + 2, T, HV, V, device=dev, dtype=torch.float32)
    k_eager = torch.zeros(N + 2, T, HV, K, device=dev, dtype=torch.float32)
    g_eager = torch.zeros(N + 2, T, HV, device=dev, dtype=torch.float32)
    inter_idx = torch.arange(1, N + 1, device=dev, dtype=torch.int32)
    out_eager = torch.empty(N, T, HV, V, device=dev, dtype=torch.bfloat16)

    gdn_decode_mtp(
        inp["q"],
        inp["k"],
        inp["v"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        initial_state_source=inp["state"],
        initial_state_indices=inp["indices"],
        disable_state_update=True,
        u_states_buffer=u_eager,
        k_states_buffer=k_eager,
        g_states_buffer=g_eager,
        intermediate_state_indices=inter_idx,
        out=out_eager,
    )
    torch.cuda.synchronize()

    u_g = torch.zeros_like(u_eager)
    k_g = torch.zeros_like(k_eager)
    g_g = torch.zeros_like(g_eager)
    out_g = torch.empty_like(out_eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gdn_decode_mtp(
            inp["q"],
            inp["k"],
            inp["v"],
            a=inp["a"],
            b=inp["b"],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            initial_state_source=inp["state"],
            initial_state_indices=inp["indices"],
            disable_state_update=True,
            u_states_buffer=u_g,
            k_states_buffer=k_g,
            g_states_buffer=g_g,
            intermediate_state_indices=inter_idx,
            out=out_g,
        )
    u_g.zero_()
    k_g.zero_()
    g_g.zero_()
    out_g.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, out_eager)
    assert torch.equal(u_g, u_eager)
    assert torch.equal(k_g, k_eager)
    assert torch.equal(g_g, g_eager)


def test_gdn_decode_mtp_lossless_ukg_validation():
    """Partial tuple buffers or mixing full intermediate_states_buffer raises ValueError."""
    N, T, H, HV, K, V = 2, 4, 4, 8, 128, 128
    inp = _make_gdn_inputs(N, T, H, HV, K, V, seed=7300)
    dev = "cuda"
    u_buf = torch.zeros(N, T, HV, V, device=dev, dtype=torch.float32)
    k_buf = torch.zeros(N, T, HV, K, device=dev, dtype=torch.float32)
    g_buf = torch.zeros(N, T, HV, device=dev, dtype=torch.float32)
    inter = torch.zeros(N, T, HV, V, K, device=dev, dtype=torch.float32)

    with pytest.raises(ValueError, match="all be provided together"):
        gdn_decode_mtp(
            inp["q"],
            inp["k"],
            inp["v"],
            a=inp["a"],
            b=inp["b"],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            initial_state_source=inp["state"],
            initial_state_indices=inp["indices"],
            u_states_buffer=u_buf,
        )

    with pytest.raises(ValueError, match="Cannot enable both"):
        gdn_decode_mtp(
            inp["q"],
            inp["k"],
            inp["v"],
            a=inp["a"],
            b=inp["b"],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            initial_state_source=inp["state"],
            initial_state_indices=inp["indices"],
            intermediate_states_buffer=inter,
            u_states_buffer=u_buf,
            k_states_buffer=k_buf,
            g_states_buffer=g_buf,
        )
