# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper pre-scan state reuse without an external reference package."""

import pytest
import torch


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_prescan_matches_k2_across_tiles():
    """Feed the same K1 workspace to both recurrences and exercise repeated M tile reuse."""
    from cula.ops.kda.sm90.cp.pre_scan import launch_pre_scan
    from cula.ops.kda.sm90.fwd import _get_or_alloc_workspaces
    from cula.ops.kda.sm90.k1 import CHUNK, D, launch_k1
    from cula.ops.kda.sm90.k2 import launch_k2

    torch.manual_seed(28)
    tiles, heads = 5, 2
    tokens = tiles * CHUNK
    q, k, v, g = [torch.randn(1, tokens, heads, D, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(4)]
    beta = torch.randn(tokens * heads, device="cuda", dtype=q.dtype)
    a_log = torch.zeros(heads, device="cuda")
    dt_bias = torch.zeros(heads, D, device="cuda")
    ws = _get_or_alloc_workspaces(
        tokens * heads * D, tokens * heads * CHUNK, tiles * heads * D, tokens * heads, q.device, beta.dtype
    )
    launch_k1(q, k, g, a_log, dt_bias, beta, D**-0.5, -5.0, *ws)
    qd, kd, kr, gt, inv, mqk, packed_beta = ws
    final = torch.empty(1, heads, D, D, device="cuda", dtype=torch.float32)
    launch_k2(v, packed_beta, qd, kd, kr, gt, inv, mqk, torch.empty_like(v), final_state=final)
    cu = torch.tensor([0, tiles], device="cuda", dtype=torch.int32)
    order = torch.zeros(1, device="cuda", dtype=torch.int32)
    b, m = torch.empty_like(final), torch.empty_like(final)
    launch_pre_scan(v, packed_beta, kd, kr, gt, inv, b, m, cu, total_tiles=tiles, seg_order=order)
    torch.testing.assert_close(b, final, rtol=0, atol=0)
    assert torch.isfinite(m).all()
