# SPDX-License-Identifier: Apache-2.0

"""Check the optional SM90 plan against the token recurrence, independently of CP."""

import pytest
import torch

from cula.ops.kda.sm90.relay import RelayPrefill

pytestmark = [
    pytest.mark.sm90_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]

TOKENS = 8192
DIM = 128
LOWER_BOUND = -5.0


def _normalize(x):
    x = x.double()
    return x * (x.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt()


def _reference(q, k, v, g, beta, a_log, dt_bias, initial):
    """Direct FP64 recurrence. Use KV internally and convert to VK at the boundary."""
    queries = _normalize(q) * (DIM**-0.5)
    keys = _normalize(k)
    values = v.double()
    logits = (g.double() + dt_bias.double()) * a_log.double().exp()[:, None]
    decay = (LOWER_BOUND * logits.sigmoid()).exp()
    strength = beta.double().sigmoid()
    state = initial.double().transpose(-1, -2)
    output = torch.empty_like(queries)

    for t in range(q.shape[1]):
        state = state * decay[:, t, :, :, None]
        key = keys[:, t, :, None, :]
        residual = values[:, t] - (key @ state).squeeze(-2)
        update = residual * strength[:, t, :, None]
        state = state + key.transpose(-1, -2) * update.unsqueeze(-2)
        output[:, t] = (queries[:, t, :, None, :] @ state).squeeze(-2)

    return output, state.transpose(-1, -2).contiguous()


def _relative_l2(got, ref):
    assert ref.dtype == torch.float64
    assert got.shape == ref.shape
    assert torch.isfinite(got).all() and torch.isfinite(ref).all()
    return ((got.double() - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def _inputs(heads, seed):
    torch.manual_seed(seed)
    shape = (1, TOKENS, heads, DIM)
    q, k, v, g = [torch.randn(shape, dtype=torch.bfloat16, device="cuda") for _ in range(4)]
    g.mul_(0.65).sub_(1.25)
    beta = torch.randn(shape[:-1], dtype=q.dtype, device=q.device)
    a_log = torch.linspace(-0.4, 0.4, heads, device=q.device)
    dt_bias = torch.full((heads, DIM), -2.0, device=q.device)
    initial = torch.randn((1, heads, DIM, DIM), device=q.device) * 0.02
    return q, k, v, g, beta, a_log, dt_bias, initial


@pytest.mark.parametrize(
    ("heads", "seed"),
    [
        pytest.param(8, 1911, marks=pytest.mark.kda_fast),
        # Include cases where serial BF16 rounding changes the peak error.
        pytest.param(16, 2011, marks=pytest.mark.kda_slow),
        pytest.param(32, 2026, marks=pytest.mark.kda_slow),
    ],
)
@torch.inference_mode()
def test_relay_dense_fp64(heads, seed):
    inputs = _inputs(heads, seed)
    plan = RelayPrefill(heads, inputs[0].device)
    out, state = plan(*inputs, lower_bound=LOWER_BOUND)
    expected, final = _reference(*inputs)
    assert out.dtype == torch.bfloat16
    assert state.dtype == torch.float32
    assert _relative_l2(out, expected) < 5e-3
    assert _relative_l2(state, final) < 1.5e-3


@pytest.mark.kda_slow
@pytest.mark.parametrize("weak_write", [False, True], ids=["zero-initial", "weak-write"])
@torch.inference_mode()
def test_relay_slow_decay_64k_fp64(weak_write):
    """Run eight real calls. Never replace the plan's state with a reference state."""
    heads = 8
    q, k, v, g, beta, a_log, dt_bias, initial = _inputs(heads, seed=1931)
    g.fill_(-10.0)
    beta.fill_(-10.0 if weak_write else 0.0)
    a_log.zero_()
    dt_bias.zero_()
    state = initial.mul(5) if weak_write else torch.zeros_like(initial)
    reference_state = state.double()
    plan = RelayPrefill(heads, q.device)

    for block in range(8):
        if block:
            q.normal_()
            k.normal_()
            v.normal_()
        args = q, k, v, g, beta, a_log, dt_bias
        out, state = plan(*args, state, lower_bound=LOWER_BOUND)
        expected, reference_state = _reference(*args, reference_state)

        # Check every window. A single global norm can hide late drift.
        out_error = _relative_l2(out, expected)
        state_error = _relative_l2(state, reference_state)
        assert out_error < 5e-3, (block, out_error)
        assert state_error < 3.5e-3, (block, state_error)


@pytest.mark.kda_slow
@torch.inference_mode()
def test_relay_zero_readout_large_state():
    """A finite entry of 2**16 used to become inf, followed by 0 * inf in K2."""
    inputs = _inputs(8, seed=1821)
    for tensor in inputs:
        tensor.zero_()
    inputs[-1].fill_(65536)
    plan = RelayPrefill(8, inputs[0].device)
    out, state = plan(*inputs, lower_bound=LOWER_BOUND)
    expected, final = _reference(*inputs)
    assert torch.equal(out, expected.bfloat16())
    assert torch.equal(state, final.float())


@pytest.mark.kda_slow
@torch.inference_mode()
def test_relay_large_values_graph_fp64():
    """Recompute scales on replay, including negative writes and a nonzero handoff."""
    with torch.cuda.stream(torch.cuda.Stream()):
        inputs = _inputs(8, seed=1821)
        q, k, v, g, beta, a_log, dt_bias, initial = inputs
        plan = RelayPrefill(8, q.device)
        plan(*inputs, lower_bound=LOWER_BOUND)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out, state = plan(*inputs, lower_bound=LOWER_BOUND)

        # A large state alone exercises K2. A large V alone must also
        # survive the scan before K2 reads the next segment's entry.
        for case in ("entry", "write", "ordinary"):
            if case == "entry":
                initial.zero_()
                initial[0, 0, -1, -1] = -(2**17)
            elif case == "write":
                for tensor in inputs:
                    tensor.zero_()
                # The last token of each segment writes a different head.
                # Only one value lane is large, so a missed max is observable.
                for head in range(8):
                    t = (head + 1) * 1024 - 1
                    k[0, t, head, 0] = 1
                    v[0, t, head, 127 - head] = -(2**18)
                    q[0, t : t + 2, head, 0] = 1
            else:
                for dst, src in zip(inputs, _inputs(8, seed=1911), strict=True):
                    dst.copy_(src)
            graph.replay()
            expected, final = _reference(*inputs)
            assert _relative_l2(out, expected) < 5e-3, case
            assert _relative_l2(state, final) < 1.5e-3, case
