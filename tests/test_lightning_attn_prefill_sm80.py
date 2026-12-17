# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention prefill tests (run on SM80-family GPUs)."""

from __future__ import annotations

import pytest
import torch
from lightning_attn_reference import chunkwise_lightning_reference, packed_tokenwise_lightning_reference

from cula.lightning import lightning_attn_fwd, lightning_attn_fwd_varlen
from cula.ops.lightning import prefill as dispatch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="SM80-family CUDA device required",
)

HEAD_DIM = 128


def _inputs(batch: int, length: int, qk_heads: int, value_heads: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, length, qk_heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
    k = torch.randn(batch, length, qk_heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
    v = torch.randn(batch, length, value_heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
    decay = torch.rand(value_heads, dtype=torch.float32, device="cuda", generator=g) + 0.05
    return q, k, v, decay


@pytest.mark.parametrize(
    ("batch", "length", "qk_heads", "value_heads", "with_state", "final_state"),
    [
        (1, 65, 1, 1, False, True),
        (1, 70, 1, 2, True, True),
        (1, 32, 2, 2, False, False),
    ],
)
def test_sm80_fixed_matches_chunkwise_reference(batch, length, qk_heads, value_heads, with_state, final_state) -> None:
    q, k, v, decay = _inputs(batch, length, qk_heads, value_heads)
    init = (
        torch.randn(batch, value_heads, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
        if with_state
        else None
    )
    out, state = lightning_attn_fwd(q, k, v, decay, scale=0.7, initial_state=init, output_final_state=final_state)
    ref_out, ref_state = chunkwise_lightning_reference(
        q, k, v, decay, scale=0.7, initial_state=init, output_final_state=final_state
    )
    err = (out.float() - ref_out).abs().max().item()
    assert err < 0.02 * ref_out.abs().max().item() + 1e-6
    if final_state:
        assert (state - ref_state).abs().max().item() < 0.02 * ref_state.abs().max().item() + 1e-6


def test_sm80_packed_matches_tokenwise_reference() -> None:
    lengths = [7, 64, 130]
    total = sum(lengths)
    q, k, v, decay = _inputs(1, total, 1, 2)
    cu_seqlens = torch.tensor([0, 7, 71, total], dtype=torch.int32, device="cuda")
    pool = torch.randn(5, 2, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    indices = torch.tensor([2, 3, 4], dtype=torch.int32, device="cuda")
    initial_pool = pool.clone()
    out, updated_pool = lightning_attn_fwd_varlen(q, k, v, decay, cu_seqlens, state_pool=pool, initial_state_indices=indices)
    ref_out, ref_pool = packed_tokenwise_lightning_reference(
        q, k, v, decay, cu_seqlens, state_pool=initial_pool, initial_state_indices=indices
    )
    err = (out.float() - ref_out).abs().max().item()
    assert err < 0.02 * ref_out.abs().max().item() + 1e-6
    assert (updated_pool - ref_pool).abs().max().item() < 0.02 * ref_pool.abs().max().item() + 1e-6


def test_sm80_dispatch_selects_sm80_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dispatch, "_device_capability", lambda _: (8, 6))
    backend, module = dispatch._backend_module(torch.device("cuda:0"))
    assert backend == "sm80"
    assert module.__name__ == "cula.ops.lightning.prefill_sm80"
    assert (
        dispatch.get_lightning_attn_prefill_backend_identity(torch.device("cuda:0"), varlen=True)
        == "cula.lightning.sm80.cutedsl.prefill.varlen"
    )
