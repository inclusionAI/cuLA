# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch

from cula.ops.kda.sm100.recompute_wu import _uniform_problem, recompute_w_u_from_preprocessed, recompute_w_u_fwd
from cula.utils import is_blackwell

pytestmark = pytest.mark.cula_slow


def _requires_sm100():
    if not torch.cuda.is_available() or not is_blackwell():
        pytest.skip("SM100 or SM103 CUDA device required")


@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16])
def test_recompute_wu_repeated_calls_are_bitwise_deterministic(beta_dtype):
    _requires_sm100()
    torch.manual_seed(5)
    batch, seqlen, h_qk, h_v, dim, chunk_size = 2, 63, 2, 4, 128, 64
    k = torch.randn(batch, seqlen, h_qk, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    q = torch.randn_like(k) * 0.1
    v = torch.randn(batch, seqlen, h_v, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    beta = torch.rand(batch, seqlen, h_v, device="cuda", dtype=beta_dtype)
    gk = torch.randn(batch, seqlen, h_v, dim, device="cuda", dtype=torch.float32) * 0.02
    A = torch.randn(batch, seqlen, h_v, chunk_size, device="cuda", dtype=torch.bfloat16) * 0.02

    first = recompute_w_u_fwd(k, v, beta, A, gk, q=q)
    second = recompute_w_u_fwd(k, v, beta, A, gk, q=q)
    for expected, actual in zip(first, second, strict=True):
        assert torch.equal(expected, actual)


@pytest.mark.sanitizer
@pytest.mark.sm100_only
@pytest.mark.skipif(
    os.environ.get("CULA_RUN_SANITIZER_TESTS") != "1" or os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") != "1",
    reason=("set CULA_RUN_SANITIZER_TESTS=1 and PYTORCH_NO_CUDA_MEMORY_CACHING=1 and run under compute-sanitizer"),
)
@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16])
def test_recompute_wu_uneven_tail_beta_load_is_in_bounds(beta_dtype):
    _requires_sm100()
    torch.manual_seed(7)
    batch, seqlen, heads, dim, chunk_size = 1, 65, 1, 128, 64
    k = torch.randn(batch, seqlen, heads, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn_like(k) * 0.1
    beta = torch.rand(batch, seqlen, heads, device="cuda", dtype=beta_dtype)
    gk = torch.randn(batch, seqlen, heads, dim, device="cuda", dtype=torch.float32) * 0.02
    A = torch.randn(batch, seqlen, heads, chunk_size, device="cuda", dtype=torch.bfloat16) * 0.02

    w, u, qg, kg = recompute_w_u_fwd(k, v, beta, A, gk)
    torch.cuda.synchronize()

    assert qg is None
    for output in (w, u, kg):
        assert torch.isfinite(output).all()


@pytest.mark.cula_fast
def test_uniform_layout_requires_complete_unpadded_sequences():
    offsets = torch.tensor([0, 64, 128], dtype=torch.int32)
    assert _uniform_problem(offsets, 128) == (2, 64)
    assert _uniform_problem(offsets, 192) is None
    offsets[1] = 63
    assert _uniform_problem(offsets, 128) is None
    assert _uniform_problem(torch.tensor([1, 65]), 65) is None
    assert _uniform_problem(torch.tensor([0, 0]), 0) is None


@pytest.mark.sm100_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("shape", [(64,), (1, 128), (2, 64)])
@torch.inference_mode()
def test_recompute_packed_inference_offsets(shape):
    k = torch.randn(*shape, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    beta = torch.ones(k.shape[:-1], device="cuda")
    gate = torch.zeros_like(k, dtype=torch.float32)
    sequences = k.numel() // (64 * 2 * 128)
    a = torch.eye(64, device="cuda", dtype=k.dtype)[:, None, :].repeat(sequences, 2, 1).reshape(*shape, 2, 64)
    cu = torch.arange(sequences + 1, device="cuda", dtype=torch.int32) * 64
    w, u, qg, _ = recompute_w_u_fwd(k, v, beta, a, gate, cu_seqlens=cu, q=k)
    torch.testing.assert_close(qg, k, atol=0, rtol=0)
    torch.testing.assert_close(w, k, atol=0, rtol=0)
    torch.testing.assert_close(u, v, atol=0, rtol=0)


@pytest.mark.cula_fast
def test_preprocessed_recompute_wu_matches_torch():
    _requires_sm100()
    torch.manual_seed(1)
    batch, seqlen, heads, dim, chunk_size = 1, 256, 4, 128, 64

    k_scaled = torch.randn(batch, seqlen, heads, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn_like(k_scaled) * 0.1
    beta = torch.rand(batch, seqlen, heads, device="cuda", dtype=torch.bfloat16)
    A = torch.randn(batch, seqlen, heads, chunk_size, device="cuda", dtype=torch.bfloat16) * 0.02
    row = torch.arange(seqlen, device="cuda") % chunk_size
    col = torch.arange(chunk_size, device="cuda")
    A.masked_fill_((col[None, :] > row[:, None]).view(1, seqlen, 1, chunk_size), 0)

    w, u = recompute_w_u_from_preprocessed(k_scaled, v, beta, A)
    w_ref = torch.empty_like(w)
    u_ref = torch.empty_like(u)
    k_beta = (k_scaled.float() * beta.float().unsqueeze(-1)).bfloat16()
    v_beta = (v.float() * beta.float().unsqueeze(-1)).bfloat16()
    for start in range(0, seqlen, chunk_size):
        end = start + chunk_size
        A_tile = A[:, start:end].float()
        w_ref[:, start:end] = torch.einsum("bmhk,bkhd->bmhd", A_tile, k_beta[:, start:end].float())
        u_ref[:, start:end] = torch.einsum("bmhk,bkhd->bmhd", A_tile, v_beta[:, start:end].float())

    torch.testing.assert_close(w, w_ref, rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(u, u_ref, rtol=1e-2, atol=2e-3)
