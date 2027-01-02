# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention prefill tests (run on SM80-family GPUs)."""

from __future__ import annotations

import pytest
import torch
from lightning_attn_reference import (
    chunkwise_lightning_reference,
    packed_tokenwise_lightning_reference,
    tokenwise_lightning_reference,
)

from cula.lightning import LinearAttentionChunkwiseDecayModule, lightning_attn_fwd, lightning_attn_fwd_varlen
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


def _assert_slice_matches_tokenwise(out, pool, initial_pool, q, k, v, decay, start, end, slot):
    ref_out, ref_state = tokenwise_lightning_reference(
        q[:, start:end],
        k[:, start:end],
        v[:, start:end],
        decay,
        initial_state=initial_pool[slot : slot + 1],
        output_final_state=True,
    )
    assert torch.allclose(out[:, start:end].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert ref_state is not None
    assert (pool[slot : slot + 1] - ref_state).abs().max().item() < 0.02 * ref_state.abs().max().item() + 1e-6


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
        torch.randn(batch, value_heads, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1 if with_state else None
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


def test_sm80_prefill_rejects_misaligned_qkv() -> None:
    q, k, v, decay = _inputs(1, 64, 1, 1)
    flat = torch.empty(q.numel() + 1, dtype=q.dtype, device=q.device)
    q_bad = flat[1:].view_as(q)
    with pytest.raises(ValueError, match="16-byte aligned"):
        lightning_attn_fwd(q_bad, k, v, decay)
    flat_k = torch.empty(k.numel() + 1, dtype=k.dtype, device=k.device)
    with pytest.raises(ValueError, match="16-byte aligned"):
        lightning_attn_fwd(q, flat_k[1:].view_as(k), v, decay)


def test_sm80_packed_skips_invalid_token_range() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=4)
    pool = torch.randn(2, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    cu = torch.tensor([0, 8, total + 4], dtype=torch.int32, device="cuda")
    indices = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    ref_out, ref_pool = packed_tokenwise_lightning_reference(
        q[:, :8],
        k[:, :8],
        v[:, :8],
        decay,
        [0, 8],
        state_pool=initial_pool,
        initial_state_indices=[0],
    )
    assert torch.allclose(out[:, :8].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, 8:total] == 0)
    assert (updated[0] - ref_pool[0]).abs().max().item() < 0.02 * ref_pool[0].abs().max().item() + 1e-6
    assert torch.equal(updated[1], initial_pool[1])


def test_sm80_packed_skips_negative_begin_and_out_of_range_slot() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=5)
    pool = torch.randn(2, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    cu = torch.tensor([0, 8, total], dtype=torch.int32, device="cuda")
    # seq0 valid slot 0, seq1 slot == pool_size -> skipped.
    indices = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    ref_out, ref_pool = packed_tokenwise_lightning_reference(
        q[:, :8],
        k[:, :8],
        v[:, :8],
        decay,
        [0, 8],
        state_pool=initial_pool,
        initial_state_indices=[0],
    )
    assert torch.allclose(out[:, :8].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, 8:total] == 0)
    assert (updated[0] - ref_pool[0]).abs().max().item() < 0.02 * ref_pool[0].abs().max().item() + 1e-6
    assert torch.equal(updated[1], initial_pool[1])

    neg_cu = torch.tensor([-2, 8], dtype=torch.int32, device="cuda")
    neg_pool = initial_pool.clone()
    out2, updated2 = lightning_attn_fwd_varlen(
        q, k, v, decay, neg_cu, state_pool=neg_pool, initial_state_indices=torch.tensor([0], dtype=torch.int32, device="cuda")
    )
    assert out2.shape == (1, total, HV, HEAD_DIM)
    assert torch.all(out2 == 0)
    assert torch.equal(updated2, initial_pool)


def test_sm80_packed_state_pool_none_rejects_out_of_range_index_without_oob() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=6)
    cu = torch.tensor([0, 8, total], dtype=torch.int32, device="cuda")
    indices = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    out, pool = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=None, initial_state_indices=indices)
    assert pool.shape == (2, HV, HEAD_DIM, HEAD_DIM)
    ref_out, ref_pool = packed_tokenwise_lightning_reference(
        q[:, :8],
        k[:, :8],
        v[:, :8],
        decay,
        [0, 8],
        state_pool=None,
        initial_state_indices=None,
    )
    assert torch.allclose(out[:, :8].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, 8:total] == 0)
    assert (pool[0] - ref_pool[0]).abs().max().item() < 0.02 * ref_pool[0].abs().max().item() + 1e-6
    assert torch.all(pool[1] == 0)


def test_sm80_packed_duplicate_slot_processes_first_sequence_only() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=7)
    pool = torch.randn(2, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    cu = torch.tensor([0, 8, total], dtype=torch.int32, device="cuda")
    indices = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    ref_out, ref_pool = packed_tokenwise_lightning_reference(
        q[:, :8],
        k[:, :8],
        v[:, :8],
        decay,
        [0, 8],
        state_pool=initial_pool,
        initial_state_indices=[0],
    )
    assert torch.allclose(out[:, :8].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, 8:total] == 0)
    assert (updated[0] - ref_pool[0]).abs().max().item() < 0.02 * ref_pool[0].abs().max().item() + 1e-6
    assert torch.equal(updated[1], initial_pool[1])


def test_sm80_packed_skips_overlapping_range() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=8)
    pool = torch.randn(3, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    cu = torch.tensor([0, 8, 4, total], dtype=torch.int32, device="cuda")
    indices = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 0, 8, 0)
    assert torch.all(out[:, 8:total] == 0)
    assert torch.equal(updated[1], initial_pool[1])
    assert torch.equal(updated[2], initial_pool[2])


def test_sm80_packed_overlap_skip_keeps_adjacent_neighbor() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=9)
    pool = torch.randn(5, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    cu = torch.tensor([0, 4, 8, 4, 8, total], dtype=torch.int32, device="cuda")
    indices = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 0, 4, 0)
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 4, 8, 1)
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 8, total, 4)
    assert torch.equal(updated[2], initial_pool[2])
    assert torch.equal(updated[3], initial_pool[3])


def test_sm80_packed_adjacent_range_at_previous_end_is_allowed() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=10)
    pool = torch.randn(3, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    cu = torch.tensor([0, 8, 8, total], dtype=torch.int32, device="cuda")
    indices = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 0, 8, 0)
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 8, total, 2)
    assert torch.equal(updated[1], initial_pool[1])


@pytest.mark.parametrize("cu_values", [[8, 8, 0, 16], [12, 4, 0, 16]])
@pytest.mark.parametrize("generated_indices", [False, True])
def test_sm80_packed_empty_or_reversed_earlier_range_keeps_final_range(cu_values, generated_indices) -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=13)
    cu = torch.tensor(cu_values, dtype=torch.int32, device="cuda")
    pool = torch.randn(3, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    indices = None if generated_indices else torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 0, total, 2)
    assert torch.equal(updated[0], initial_pool[0])
    assert torch.equal(updated[1], initial_pool[1])

    # Tokens outside every valid range remain zero while skipped slots stay untouched.
    short_cu = torch.tensor([8, 8, 0, 12], dtype=torch.int32, device="cuda")
    pool2 = initial_pool.clone()
    out2, updated2 = lightning_attn_fwd_varlen(q, k, v, decay, short_cu, state_pool=pool2, initial_state_indices=indices)
    _assert_slice_matches_tokenwise(out2, updated2, initial_pool, q, k, v, decay, 0, 12, 2)
    assert torch.all(out2[:, 12:total] == 0)
    assert torch.equal(updated2[0], initial_pool[0])
    assert torch.equal(updated2[1], initial_pool[1])


def test_sm80_packed_overlap_guard_is_cuda_graph_replay_safe() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=12)
    pool = torch.randn(3, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    cu = torch.tensor([0, 4, 8, total], dtype=torch.int32, device="cuda")
    indices = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices)
    pool.copy_(initial_pool)
    cu.copy_(torch.tensor([0, 8, 4, total], dtype=torch.int32, device="cuda"))
    out.fill_(123.0)
    graph.replay()
    torch.cuda.synchronize()
    _assert_slice_matches_tokenwise(out, updated, initial_pool, q, k, v, decay, 0, 8, 0)
    assert torch.all(out[:, 8:total] == 0)
    assert torch.equal(updated[1], initial_pool[1])
    assert torch.equal(updated[2], initial_pool[2])


def test_sm80_packed_generated_state_indices_match_reference() -> None:
    total, H, HV = 16, 1, 2
    q, k, v, decay = _inputs(1, total, H, HV, seed=11)
    cu = torch.tensor([0, 8, total], dtype=torch.int32, device="cuda")
    pool = torch.randn(2, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    initial_pool = pool.clone()
    out, updated = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool)
    ref_out, ref_pool = packed_tokenwise_lightning_reference(
        q, k, v, decay, cu, state_pool=initial_pool, initial_state_indices=None
    )
    assert torch.allclose(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert (updated - ref_pool).abs().max().item() < 0.02 * ref_pool.abs().max().item() + 1e-6

    out2, pool2 = lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=None)
    ref_out2, ref_pool2 = packed_tokenwise_lightning_reference(q, k, v, decay, cu, state_pool=None, initial_state_indices=None)
    assert torch.allclose(out2.float(), ref_out2.float(), atol=2e-2, rtol=2e-2)
    assert (pool2 - ref_pool2).abs().max().item() < 0.02 * ref_pool2.abs().max().item() + 1e-6


def test_sm80_chunkwise_decay_module_matches_reference() -> None:
    q, k, v, decay = _inputs(1, 70, 1, 2, seed=4)
    init = torch.randn(1, 2, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    module = LinearAttentionChunkwiseDecayModule(H=1, HV=2, scale=0.7, has_initial_state=True, output_final_state=True)
    out, state = module(q, k, v, decay, initial_state=init)
    ref_out, ref_state = chunkwise_lightning_reference(q, k, v, decay, scale=0.7, initial_state=init, output_final_state=True)
    assert (out.float() - ref_out).abs().max().item() < 0.02 * ref_out.abs().max().item() + 1e-6
    assert (state - ref_state).abs().max().item() < 0.02 * ref_state.abs().max().item() + 1e-6

    q, k, v, decay = _inputs(1, 7 + 64 + 130, 1, 2, seed=5)
    cu = torch.tensor([0, 7, 71, 201], dtype=torch.int32, device="cuda")
    pool = torch.randn(5, 2, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="cuda") * 0.1
    indices = torch.tensor([2, 3, 4], dtype=torch.int32, device="cuda")
    initial_pool = pool.clone()
    varlen_module = LinearAttentionChunkwiseDecayModule(H=1, HV=2, scale=0.7, is_varlen=True, persistent=False)
    out, updated_pool = varlen_module(q, k, v, decay, cu_seqlens=cu, state_pool=pool, initial_state_indices=indices)
    ref_out, ref_pool = packed_tokenwise_lightning_reference(
        q, k, v, decay, cu, scale=0.7, state_pool=initial_pool, initial_state_indices=indices
    )
    assert (out.float() - ref_out).abs().max().item() < 0.02 * ref_out.abs().max().item() + 1e-6
    assert (updated_pool - ref_pool).abs().max().item() < 0.02 * ref_pool.abs().max().item() + 1e-6
