# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 chunk KDA end-to-end training tests against a token recurrence oracle."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

pytestmark = [
    pytest.mark.kda_fast,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
        reason="SM80-family CUDA device required",
    ),
]

D = 128


def _recurrent(q, k, v, g, beta, lengths):
    repeats = v.size(2) // k.size(2)
    q, k = (x.repeat_interleave(repeats, dim=2) for x in (q, k))
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    output = []
    offset = 0
    for length in lengths:
        state = k.new_zeros(1, k.size(2), k.size(3), v.size(3))
        for t in range(offset, offset + length):
            key = k[:, t, :, :, None]
            state = state * g[:, t, :, :, None].exp()
            residual = v[:, t] - (key * state).sum(-2)
            state = state + key * (beta[:, t, :, None] * residual).unsqueeze(-2)
            output.append((q[:, t, :, :, None] * state).sum(-2) * q.size(-1) ** -0.5)
        offset += length
    return torch.stack(output, dim=1)


def _check_training(lengths, qk_heads=1, value_heads=1, disable_recompute=False):
    from cula.kda import chunk_kda

    torch.manual_seed(2026)
    tokens = sum(lengths)
    cu_seqlens = None
    if len(lengths) > 1:
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    shape = (1, tokens, qk_heads, D)
    q, k = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
    v = torch.randn(1, tokens, value_heads, D, device="cuda", dtype=torch.bfloat16)
    g = torch.rand((1, tokens, value_heads, D), device="cuda") * -0.04
    beta = torch.rand((1, tokens, value_heads), device="cuda")
    dout = torch.randn_like(v)

    ref_inputs = [x.requires_grad_() for x in (q, k, v, g, beta)]
    expected = _recurrent(*ref_inputs, lengths)
    expected.backward(dout.float())

    inputs = [x.detach().clone().requires_grad_() for x in (q, k, v, g, beta)]
    out, _ = chunk_kda(*inputs, cu_seqlens=cu_seqlens, safe_gate=True, disable_recompute=disable_recompute)
    out.backward(dout)
    for name, actual, ref in zip(
        ("output", "dq", "dk", "dv", "dg", "dbeta"),
        [out, *(x.grad for x in inputs)],
        [expected, *(x.grad for x in ref_inputs)],
        strict=True,
    ):
        error = (actual.float() - ref).norm() / ref.norm().clamp_min(1e-12)
        assert error < 0.05, (name, error.item())


@pytest.mark.kda_fast_norecomp
@pytest.mark.parametrize("tokens", [64, 128])
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_sm80_fixed_training_matches_recurrence(tokens, disable_recompute):
    _check_training([tokens], disable_recompute=disable_recompute)


def test_sm80_varlen_training_matches_recurrence():
    _check_training([70, 58])


def test_sm80_gva_training_matches_recurrence():
    _check_training([64], value_heads=2)


def test_sm80_training_accepts_unaligned_contiguous_inputs():
    from cula.kda import chunk_kda

    torch.manual_seed(2027)
    shape = (1, 64, 1, D)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
    g = -torch.rand(shape, device="cuda", dtype=torch.float32) * 0.04
    beta = torch.rand((1, 64, 1), device="cuda", dtype=torch.float32)
    dout = torch.randn_like(v)

    def run(inputs):
        out, _ = chunk_kda(*inputs, safe_gate=True)
        out.backward(dout)
        torch.cuda.synchronize()
        return [out.detach(), *(x.grad for x in inputs)]

    aligned_inputs = [x.detach().clone().requires_grad_() for x in (q, k, v, g, beta)]
    aligned = run(aligned_inputs)

    def offset(t):
        flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
        view = flat[1:].view(t.shape)
        view.copy_(t)
        view.requires_grad_(True)
        assert view.is_contiguous() and view.is_leaf and view.data_ptr() % 16 != 0
        return view

    offset_inputs = [offset(x) for x in (q, k, v, g, beta)]
    actual = run(offset_inputs)
    for name, got, ref in zip(("output", "dq", "dk", "dv", "dg", "dbeta"), actual, aligned, strict=True):
        assert torch.allclose(got.float(), ref.float(), atol=2e-2, rtol=2e-2), name


def test_sm80_dispatch_routes_to_triton_backends(monkeypatch):
    from cula.kda import _training_intra, chunk_bwd, chunk_fwd

    monkeypatch.setattr(chunk_bwd, "get_device_sm_version", lambda _: (8, 6))
    assert chunk_bwd._get_chunk_delta_h_fwd(torch.device("cuda")) is chunk_bwd._sm90_triton_chunk_gated_delta_rule_fwd_h
    assert chunk_bwd._select_recompute_w_u_backend(torch.device("cuda")) == "triton"

    delta_h, fwd_o = chunk_fwd._get_fwd_kernels_for_sm(8, 6)
    assert delta_h is chunk_fwd._sm90_triton_chunk_gated_delta_rule_fwd_h
    assert fwd_o is chunk_fwd._sm90_triton_chunk_gla_fwd_o

    monkeypatch.setenv("CULA_KDA_BWD_INTRA_BACKEND", "cutedsl")
    monkeypatch.setattr(_training_intra, "get_device_sm_version", lambda _: (8, 6))
    monkeypatch.setattr(_training_intra, "_chunk_kda_bwd_intra_triton", lambda *a, **kw: "triton")

    def fail(*a, **kw):
        raise AssertionError("SM80 must not route to the CuTeDSL intra backend")

    monkeypatch.setattr(_training_intra, "_chunk_kda_bwd_intra_cutedsl", fail)
    x = torch.zeros(1, 64, 1, D, dtype=torch.bfloat16)
    beta = torch.zeros(1, 64, 1, dtype=torch.float32)
    assert _training_intra.chunk_kda_bwd_intra(x, x, x, beta, x, x, x, x, beta, x) == "triton"


def test_sm80_rejects_context_parallelism():
    from cula.kda import chunk_kda
    from cula.kda.cp import FLACPContext

    q = torch.randn(1, 64, 1, D, device="cuda", dtype=torch.bfloat16)
    g = torch.zeros(1, 64, 1, D, device="cuda", dtype=torch.float32)
    beta = torch.zeros(1, 64, 1, device="cuda", dtype=torch.float32)
    offsets = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    context = FLACPContext(cu_seqlens=offsets, cu_seqlens_cpu=offsets.cpu())
    with pytest.raises(NotImplementedError, match="FLA context parallelism"):
        chunk_kda(q, q, q, g, beta, cu_seqlens=offsets, safe_gate=True, cp_context=context)
    with pytest.raises(NotImplementedError, match="intracard CP"):
        chunk_kda(q, q, q, g, beta, safe_gate=True, use_intracard_cp=True)

    from cula.kda import chunk_bwd, chunk_fwd

    state = torch.zeros(1, 1, D, D, dtype=torch.float32, device="cuda")
    A = torch.zeros(1, 64, 1, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(NotImplementedError, match="SM80 chunk KDA forward"):
        chunk_fwd.chunk_kda_fwd(q, q, q, g, beta, D**-0.5, state, False, cu_seqlens=offsets, cp_context=context)
    with pytest.raises(NotImplementedError, match="SM80 chunk KDA backward"):
        chunk_bwd.chunk_kda_bwd(q, q, q, beta, A, A, D**-0.5, state, q, state, cu_seqlens=offsets, cp_context=context)
