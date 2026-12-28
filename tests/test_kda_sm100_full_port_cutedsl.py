# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch

from cula.kda.chunk_intra import chunk_kda_fwd_intra
from cula.ops.kda.sm100.full_port import chunk_kda_fwd_full_sm100_from_gk
from cula.ops.kda.sm100.intra_fused import chunk_kda_fwd_intra_sm100_from_gk
from cula.ops.kda.sm100.recompute_wu import recompute_w_u_fwd
from cula.utils import is_blackwell

pytestmark = pytest.mark.cula_slow


def _requires_sm100():
    if not torch.cuda.is_available() or not is_blackwell():
        pytest.skip("SM100 or SM103 CUDA device required")


def _inputs(seed, h_qk=4, h_v=4):
    torch.manual_seed(seed)
    batch, length, dim = 2, 512, 128
    q = torch.randn(batch, length, h_qk, dim, dtype=torch.bfloat16, device="cuda") * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn(batch, length, h_v, dim, dtype=torch.bfloat16, device="cuda") * 0.1
    gk = torch.randn(batch, length, h_v, dim, dtype=torch.float32, device="cuda") * 0.02
    beta = torch.rand(batch, length, h_v, dtype=torch.bfloat16, device="cuda")
    return q, k, v, gk, beta


def _separate(inputs):
    q, k, v, gk, beta = inputs
    Aqk, Akk = chunk_kda_fwd_intra_sm100_from_gk(q, k, gk, beta)
    w, u, qg, kg = recompute_w_u_fwd(k, v, beta, Akk, gk)
    return w, u, qg, kg, Aqk, Akk


def _assert_bitwise(expected, actual):
    for reference, observed in zip(expected, actual):
        if reference is None:
            assert observed is None
        else:
            assert torch.equal(reference, observed)


def test_full_port_matches_separate_exact_path():
    _requires_sm100()
    inputs = _inputs(17)
    reference = _separate(inputs)
    actual = chunk_kda_fwd_full_sm100_from_gk(*inputs, 128**-0.5)
    _assert_bitwise(reference, actual)


def test_full_port_keeps_live_outputs_disjoint():
    _requires_sm100()
    inputs = _inputs(18)
    first = chunk_kda_fwd_full_sm100_from_gk(*inputs, 128**-0.5)
    second = chunk_kda_fwd_full_sm100_from_gk(*inputs, 128**-0.5)
    for lhs, rhs in zip(first, second):
        if lhs is not None:
            assert lhs.data_ptr() != rhs.data_ptr()
    _assert_bitwise(first, second)


def test_full_port_keeps_detached_aliases_disjoint():
    """A detached result must keep its storage from being reused."""
    _requires_sm100()
    first = chunk_kda_fwd_full_sm100_from_gk(*_inputs(181), 128**-0.5)
    w_alias = first[0].detach()
    aqk_alias = first[4].detach()
    w_reference = w_alias.clone()
    aqk_reference = aqk_alias.clone()
    del first
    gc.collect()

    second = chunk_kda_fwd_full_sm100_from_gk(*_inputs(182), 128**-0.5)
    assert w_alias.data_ptr() != second[0].data_ptr()
    assert aqk_alias.data_ptr() != second[4].data_ptr()
    assert torch.equal(w_alias, w_reference)
    assert torch.equal(aqk_alias, aqk_reference)


def test_full_port_isolates_concurrent_streams():
    _requires_sm100()
    inputs_a = _inputs(19)
    inputs_b = _inputs(20)
    reference_a = _separate(inputs_a)
    reference_b = _separate(inputs_b)
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    stream_a.wait_stream(torch.cuda.current_stream())
    stream_b.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream_a):
        actual_a = chunk_kda_fwd_full_sm100_from_gk(*inputs_a, 128**-0.5)
    with torch.cuda.stream(stream_b):
        actual_b = chunk_kda_fwd_full_sm100_from_gk(*inputs_b, 128**-0.5)
    stream_a.synchronize()
    stream_b.synchronize()
    _assert_bitwise(reference_a, actual_a)
    _assert_bitwise(reference_b, actual_b)


def test_full_port_does_not_retain_per_call_outputs():
    _requires_sm100()
    inputs = _inputs(21)
    for _ in range(5):
        chunk_kda_fwd_full_sm100_from_gk(*inputs, 128**-0.5)
    torch.cuda.synchronize()
    gc.collect()
    allocated_before = torch.cuda.memory_allocated()
    for _ in range(100):
        chunk_kda_fwd_full_sm100_from_gk(*inputs, 128**-0.5)
    torch.cuda.synchronize()
    gc.collect()
    allocated_after = torch.cuda.memory_allocated()
    assert allocated_after <= allocated_before + 1024 * 1024


def test_public_gva_dispatch_is_bitwise():
    _requires_sm100()
    inputs = _inputs(29, h_qk=2, h_v=4)
    q, k, v, gk, beta = inputs
    actual = chunk_kda_fwd_intra(q, k, v, gk, beta, safe_gate=True)
    expected = _separate(inputs)
    _assert_bitwise(expected, actual)


def test_public_batch_one_dispatch_uses_stable_modular_path():
    _requires_sm100()
    q, k, v, gk, beta = (tensor[:1] for tensor in _inputs(31))
    inputs = (q, k, v, gk, beta)
    actual = chunk_kda_fwd_intra(q, k, v, gk, beta, safe_gate=True)
    expected = _separate(inputs)
    _assert_bitwise(expected, actual)


@pytest.mark.parametrize("packed", [False, True])
def test_intra_observes_current_stream_writes(packed):
    _requires_sm100()
    q, k, _, gk, beta = _inputs(22, h_qk=1, h_v=1)
    q, k, gk, beta = (x[:1] for x in (q, k, gk, beta))
    cu = torch.tensor([0, 193, 512], device=q.device, dtype=torch.int32) if packed else None

    def run(q, k):
        return chunk_kda_fwd_intra_sm100_from_gk(q, k, gk, beta, cu_seqlens=cu)

    expected = run(q, k)
    q1, k1 = torch.zeros_like(q), torch.zeros_like(k)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Warm the CUDA allocator so an allocation cannot hide a missing
        # dependency by synchronizing the device.
        run(q1, k1)
        torch.cuda._sleep(100_000_000)
        q1.copy_(q)
        k1.copy_(k)
        actual = run(q1, k1)
    stream.synchronize()
    _assert_bitwise(expected, actual)
