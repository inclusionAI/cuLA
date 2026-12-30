# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM90 GVA correctness and dispatch tests for KDA bwd_wy_dqkg."""

from __future__ import annotations

import pytest
import torch

import cula.kda.chunk_bwd as cbwd
from cula.kda.chunk import chunk_kda
from cula.ops.kda.index import prepare_chunk_indices
from cula.ops.kda.sm90.bwd_wy_dqkg import chunk_kda_bwd_wy_dqkg_fused


@pytest.mark.cula_fast
@pytest.mark.sm90_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "B, T, H, HV, beta_dtype",
    [
        (2, 256, 4, 8, torch.float32),
        (2, 200, 2, 8, torch.float32),
        (1, 300, 4, 16, torch.bfloat16),
    ],
)
def test_sm90_bwd_wy_dqkg_gva_fixed_matches_triton(B, T, H, HV, beta_dtype):
    torch.manual_seed(42 + B * 17 + T + H * 3 + HV)
    K, V, BT = 128, 128, 64
    scale = K**-0.5
    device = "cuda"
    NT = (T + BT - 1) // BT

    q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    v_new = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand(B, T, HV, K, dtype=torch.float32, device=device) * 0.5
    beta = torch.rand(B, T, HV, dtype=beta_dtype, device=device) * 0.5
    A = torch.randn(B, T, HV, BT, dtype=torch.bfloat16, device=device) * 0.1
    h = torch.randn(B, NT, HV, K, V, dtype=torch.bfloat16, device=device) * 0.2
    do = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    dh = torch.randn(B, NT, HV, K, V, dtype=torch.bfloat16, device=device) * 0.2
    dv = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.2

    assert cbwd._select_chunk_kda_bwd_wy_dqkg_fused(q, v) is chunk_kda_bwd_wy_dqkg_fused
    out_sm90 = chunk_kda_bwd_wy_dqkg_fused(q, k, v, v_new, g, beta, A, h, do, dh, dv, scale=scale)
    out_tri = cbwd.chunk_kda_bwd_wy_dqkg_fused(q, k, v, v_new, g, beta, A, h, do, dh, dv, scale=scale)

    for name, actual, ref in zip(("dq", "dk", "dv", "db", "dg", "dA"), out_sm90, out_tri):
        assert actual.shape == ref.shape, f"{name} shape mismatch: {actual.shape} vs {ref.shape}"
        assert not torch.isnan(actual).any(), f"{name} contains NaN"
        rel = (actual.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
        assert rel < 1e-2, f"{name} relative L2 error too large: {rel:.4e}"


@pytest.mark.cula_fast
@pytest.mark.sm90_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sm90_bwd_wy_dqkg_gva_varlen_and_e2e_backward():
    torch.manual_seed(123)
    H, HV, K, V, BT = 4, 16, 128, 128, 64
    scale = K**-0.5
    device = "cuda"
    cu_seqlens = torch.tensor([0, 73, 200, 384, 400], dtype=torch.int32, device=device)
    total_t = int(cu_seqlens[-1].item())
    ci = prepare_chunk_indices(cu_seqlens, BT)
    total_nt = ci.shape[0]

    q = torch.randn(1, total_t, H, K, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(1, total_t, H, K, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(1, total_t, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    v_new = torch.randn(1, total_t, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand(1, total_t, HV, K, dtype=torch.float32, device=device) * 0.5
    beta = torch.rand(1, total_t, HV, dtype=torch.float32, device=device) * 0.5
    A = torch.randn(1, total_t, HV, BT, dtype=torch.bfloat16, device=device) * 0.1
    h = torch.randn(1, total_nt, HV, K, V, dtype=torch.bfloat16, device=device) * 0.2
    do = torch.randn(1, total_t, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    dh = torch.randn(1, total_nt, HV, K, V, dtype=torch.bfloat16, device=device) * 0.2
    dv = torch.randn(1, total_t, HV, V, dtype=torch.bfloat16, device=device) * 0.2

    out_sm90 = chunk_kda_bwd_wy_dqkg_fused(
        q, k, v, v_new, g, beta, A, h, do, dh, dv, scale=scale, cu_seqlens=cu_seqlens, chunk_indices=ci
    )
    out_tri = cbwd.chunk_kda_bwd_wy_dqkg_fused(
        q, k, v, v_new, g, beta, A, h, do, dh, dv, scale=scale, cu_seqlens=cu_seqlens, chunk_indices=ci
    )
    for name, actual, ref in zip(("dq", "dk", "dv", "db", "dg", "dA"), out_sm90, out_tri):
        assert actual.shape == ref.shape
        rel = (actual.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
        assert rel < 1e-2, f"varlen {name} relative L2 error too large: {rel:.4e}"

    v_bad = torch.randn(1, total_t, H + 1, V, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="divisible by H"):
        chunk_kda_bwd_wy_dqkg_fused(q, k, v_bad, v_new, g, beta, A, h, do, dh, dv, scale=scale)

    q0 = torch.randn(2, 192, H, K, dtype=torch.bfloat16, device=device) * 0.2
    k0 = torch.randn(2, 192, H, K, dtype=torch.bfloat16, device=device) * 0.2
    v0 = torch.randn(2, 192, HV, V, dtype=torch.bfloat16, device=device) * 0.2
    g0 = -torch.rand(2, 192, HV, K, dtype=torch.float32, device=device) * 0.5
    b0 = torch.rand(2, 192, HV, dtype=torch.float32, device=device) * 0.5
    do0 = torch.randn(2, 192, HV, V, dtype=torch.bfloat16, device=device) * 0.2

    def _run(force_triton: bool):
        orig = cbwd._select_chunk_kda_bwd_wy_dqkg_fused
        if force_triton:
            cbwd._select_chunk_kda_bwd_wy_dqkg_fused = lambda q_, v_: cbwd.chunk_kda_bwd_wy_dqkg_fused
        try:
            qt = q0.clone().requires_grad_(True)
            kt = k0.clone().requires_grad_(True)
            vt = v0.clone().requires_grad_(True)
            gt = g0.clone().requires_grad_(True)
            bt = b0.clone().requires_grad_(True)
            o, _ = chunk_kda(qt, kt, vt, gt, bt, use_qk_l2norm_in_kernel=True, safe_gate=True)
            o.backward(do0)
            return qt.grad, kt.grad, vt.grad, gt.grad, bt.grad
        finally:
            cbwd._select_chunk_kda_bwd_wy_dqkg_fused = orig

    for name, actual, ref in zip(("dq", "dk", "dv", "dg", "dbeta"), _run(False), _run(True)):
        rel = (actual.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
        assert rel < 1e-2, f"e2e {name} relative L2 error too large: {rel:.4e}"
