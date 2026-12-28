# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Numerical checks for SM100 tensor-memory reuse across tiles and chunks."""

import pytest
import torch

pytestmark = [pytest.mark.sm100_only, pytest.mark.cula_fast]


def test_dvb_two_value_tiles():
    """With A=I and beta=1, both halves of dv2 must reproduce dv exactly."""
    from cula.ops.kda.sm100.bwd_wy_dqkg import chunk_kda_bwd_wy_dqkg_fused

    torch.manual_seed(13)
    x = torch.zeros(1, 135, 2, 128, device="cuda", dtype=torch.bfloat16)
    dv = torch.randn_like(x)
    beta = torch.ones(x.shape[:-1], device="cuda")
    a = torch.eye(64, dtype=x.dtype, device="cuda").repeat(3, 1)[:135]
    a = a[None, :, None, :].expand(1, 135, 2, 64).contiguous()
    h = torch.zeros(1, 3, 2, 128, 128, device="cuda", dtype=x.dtype)
    cu = torch.tensor([0, 135], device="cuda", dtype=torch.int32)
    indices = torch.tensor([[0, 0], [0, 1], [0, 2]], device="cuda", dtype=torch.int32)
    for _ in range(4):
        _, _, dv2, _, _, _ = chunk_kda_bwd_wy_dqkg_fused(
            x, x, x, x, x.float(), beta, a, h, x, h, dv, cu_seqlens=cu, chunk_indices=indices
        )
        torch.testing.assert_close(dv2, dv, rtol=0, atol=0)


def test_prescan_and_recurrence_exit_state():
    """Four chunks exercise repeated reuse of WH and KV in both kernels."""
    from cula.ops.kda.sm100.cp.pre_scan import chunk_delta_rule_pre_scan
    from cula.ops.kda.sm100.delta_h import chunk_gated_delta_rule_fwd_h

    torch.manual_seed(38)
    k, w, u = [torch.randn(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.03 for _ in range(3)]
    gk = torch.full_like(k, -0.1, dtype=torch.float32)
    cu = torch.tensor([0, 256], device="cuda", dtype=torch.int32)
    hm = chunk_delta_rule_pre_scan(k, w, u, gk, cu, 1)
    _, _, ht = chunk_gated_delta_rule_fwd_h(k, w, u, gk=gk, output_final_state=True, use_intracard_cp=False)
    torch.testing.assert_close(ht, hm[..., :128], rtol=0, atol=0)


def test_packed_tail_schedulers_match_dense():
    """Compare both packed work decoders with separate dense launches, including GVA."""
    from cula.ops.kda.index import prepare_chunk_indices
    from cula.ops.kda.sm100.fwd_o import chunk_gla_fwd_o

    torch.manual_seed(42)
    offsets = [0, 7, 71, 136]
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    indices = prepare_chunk_indices(cu, 64)
    q = torch.randn(1, offsets[-1], 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, offsets[-1], 4, 128, device="cuda", dtype=q.dtype)
    g = torch.randn_like(v, dtype=torch.float32) * 0.1
    h = torch.randn(1, len(indices), 4, 128, 128, device="cuda", dtype=q.dtype) * 0.01
    a = torch.randn(1, offsets[-1], 4, 64, device="cuda", dtype=q.dtype) * 0.1
    scale = 128**-0.5
    expected = torch.full_like(v, torch.nan)
    chunk = 0
    for start, end in zip(offsets, offsets[1:]):
        n = (end - start + 63) // 64
        chunk_gla_fwd_o(
            q[:, start:end],
            v[:, start:end],
            g[:, start:end],
            h[:, chunk : chunk + n],
            expected[:, start:end],
            a[:, start:end],
            scale,
        )
        chunk += n
    for persistent in (True, False):
        out = torch.full_like(v, torch.nan)
        chunk_gla_fwd_o(q, v, g, h, out, a, scale, cu_seqlens=cu, chunk_indices=indices, is_varlen=True, persistent=persistent)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
