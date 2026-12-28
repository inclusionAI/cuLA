# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

pytest.importorskip("fla")

from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra as fla_bwd_intra
from fla.ops.utils import prepare_chunk_indices

import cula.kda._training_intra as chunk_intra

pytestmark = [pytest.mark.sm100_only, pytest.mark.cula_fast]


def _relative_rmse(actual: torch.Tensor, expected: torch.Tensor) -> float:
    error = (actual.float() - expected.float()).square().mean().sqrt()
    reference_rms = expected.float().square().mean().sqrt()
    return (error / reference_rms.clamp_min(1e-12)).item()


def _make_inputs(beta_dtype: torch.dtype):
    torch.manual_seed(42)
    lengths = [1, 7, 17, 63, 64, 65, 129]
    total = sum(lengths)
    heads, dim, chunk_size = 8, 128, 64
    device = torch.device("cuda")
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        device=device,
        dtype=torch.int32,
    )
    chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size).to(torch.int32)

    q = torch.randn(1, total, heads, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    g = torch.randn(1, total, heads, dim, device=device, dtype=torch.float32) / 10
    beta = torch.randn(1, total, heads, device=device, dtype=beta_dtype)
    d_aq = torch.randn(1, total, heads, chunk_size, device=device, dtype=torch.float32)
    d_ak = torch.randn_like(d_aq)
    dq = torch.randn(1, total, heads, dim, device=device, dtype=torch.float32)
    dk = torch.randn_like(dq)
    db = torch.randn(1, total, heads, device=device)
    dg = torch.randn_like(dq)
    return (
        q,
        k,
        g,
        beta,
        d_aq,
        d_ak,
        dq,
        dk,
        db,
        dg,
        cu_seqlens,
        chunk_indices,
        chunk_size,
    )


@pytest.mark.parametrize("beta_dtype", [torch.bfloat16, torch.float32])
def test_sm100_dispatch_uses_internal_cutedsl_kernel(monkeypatch, beta_dtype: torch.dtype):
    *inputs, chunk_size = _make_inputs(beta_dtype)
    reference = fla_bwd_intra(*inputs, chunk_size=chunk_size, safe_gate=True)

    def fail_if_triton_is_used(*args, **kwargs):
        raise AssertionError("supported SM100 intra backward shape fell back to Triton")

    monkeypatch.setenv("CULA_KDA_BWD_INTRA_BACKEND", "cutedsl")
    monkeypatch.setattr(chunk_intra, "_chunk_kda_bwd_intra_triton", fail_if_triton_is_used)
    actual = chunk_intra.chunk_kda_bwd_intra(
        *inputs,
        chunk_size=chunk_size,
        safe_gate=True,
    )
    torch.cuda.synchronize()

    limits = (8.0e-3, 8.0e-3, 2.0e-2, 2.0e-2)
    errors = tuple(_relative_rmse(got, ref) for got, ref in zip(actual, reference))
    assert all(error < limit for error, limit in zip(errors, limits)), (
        f"SM100 CuTeDSL intra backward relative RMSE {errors} exceeds limits {limits}"
    )
    assert all(torch.isfinite(value).all() for value in actual)
    assert tuple(value.dtype for value in actual) == (
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
        torch.float32,
    )
