# SPDX-License-Identifier: Apache-2.0

"""Check the optional SM90 plan against the token recurrence, independently of CP."""

import pytest
import torch

from cula.kda import kda_prefill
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
    """Change the range on replay, including negative writes and a nonzero handoff."""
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
                # At 8 heads a segment spans 512 tokens. Write at the end
                # of every other segment and read across the next boundary.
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


@pytest.mark.kda_slow
@pytest.mark.parametrize(
    ("token", "write", "logit", "outlier", "column"),
    [
        (8190, 2.0**-12, 0.0, -(2.0**24), 0),
        (8190, 2.0**-12, 0.0, -(2.0**24), 127),
        (7168, 2.0**-12, 0.0, 2.0**24, 0),
        (8190, 2.0**-4, -10.0, 2.0**16, 0),
        (8190, 1.0, -24.0, -(2.0**32), 127),
    ],
)
@torch.inference_mode()
def test_relay_future_value_does_not_change_prefix(token, write, logit, outlier, column):
    """Check a weak coordinate independently of the large norm of the whole state."""
    args = _inputs(8, seed=407)
    for x in args:
        x.zero_()
    q, k, v, gate, beta, *_ = args
    gate.fill_(-10)
    beta.fill_(logit)
    q[0, token, 0, 1] = 1
    k[0, token, 0, 1] = 1
    k[0, -1, 0, 0] = 1
    v[0, token, 0, 127] = write

    plan = RelayPrefill(8, q.device)
    before, _ = plan(*args, lower_bound=LOWER_BOUND)
    v[0, -1, 0, column] = outlier
    after, state = plan(*args, lower_bound=LOWER_BOUND)
    ref, final = _reference(*args)

    assert torch.equal(before[:, :-1], after[:, :-1])
    assert torch.isfinite(after).all() and torch.isfinite(state).all()
    assert ref[0, token, 0, 127] > 0 and final[0, 0, 127, 1] > 0
    torch.testing.assert_close(after[0, token, 0, 127].double(), ref[0, token, 0, 127], rtol=0.01, atol=0)
    torch.testing.assert_close(state[0, 0, 127, 1].double(), final[0, 0, 127, 1], rtol=0.01, atol=0)


@pytest.mark.kda_slow
@pytest.mark.parametrize("heads", [8, 16, 32])
@torch.inference_mode()
def test_relay_score_switch(heads):
    """The score can change the next entry, never a read in the current segment."""
    args = _inputs(heads, seed=4781)
    q, _, _, gate, beta, a_log, bias, _ = args
    gate.fill_(-10.0)
    a_log.zero_()
    bias.zero_()
    beta.zero_()
    adaptive = RelayPrefill(heads, q.device)
    full = RelayPrefill(heads, q.device, full_compensation=True)
    reference = full(*args, lower_bound=LOWER_BOUND)
    original = adaptive(*args, lower_bound=LOWER_BOUND)
    for got, expected in zip(original, reference, strict=True):
        assert torch.equal(got, expected)

    end = TOKENS // adaptive.segments
    # Make the first 64 tokens strong for both runs. Changing only the
    # final 64 tokens must switch the decision without changing the prefix.
    gate[:, :64].fill_(-3)
    original = adaptive(*args, lower_bound=LOWER_BOUND)
    assert (adaptive.work.decay[-256:-128][:heads] <= 2).all()
    gate[:, end - 64 : end].fill_(-3)
    # Any read from a skipped low-key tile would now propagate a NaN.
    adaptive.work.k_restored.chunk(2)[1].fill_(torch.nan)
    y, state = adaptive(*args, lower_bound=LOWER_BOUND)
    assert (adaptive.work.decay[-256:-128][:heads] > 2).all()
    assert torch.equal(y[:, : end - 64], original[0][:, : end - 64])
    assert torch.isfinite(y).all() and torch.isfinite(state).all()
    # A single persistent channel should keep both residuals on every tile.
    gate[..., 0].fill_(-10)
    expected = full(*args, lower_bound=LOWER_BOUND)
    replayed = adaptive(*args, lower_bound=LOWER_BOUND)
    for got, ref in zip(replayed, expected, strict=True):
        assert torch.equal(got, ref)


@pytest.mark.kda_slow
@torch.inference_mode()
def test_relay_transposed_carry():
    """A transposed FP32 transition must produce the same boundary states."""
    from cula.ops.kda.sm90.relay.carry import carry

    torch.manual_seed(384)
    m = torch.eye(128, device="cuda") + torch.randn(8, 16, 128, 128, device="cuda") * 0.01
    bias = torch.randn_like(m) * 0.02
    initial = torch.randn_like(bias[:1])
    a = torch.empty(9, 16, 128, 128, device="cuda")
    b = torch.empty_like(a)
    carry(initial, m, bias, a)
    carry(initial, m.mT.contiguous(), bias, b, transposed=True)
    assert torch.equal(a, b)


@pytest.mark.kda_slow
@torch.inference_mode()
def test_relay_precision_and_inverse():
    """Check an entire tile, including the cross-block part of the inverse."""
    args = _inputs(8, seed=8401)
    for x in args:
        x.zero_()
    q, k, _, gate, *_ = args
    gate.fill_(-60)
    idx = torch.arange(16, device=q.device)
    k[0, :16, :, 0] = 1
    k[0, :16, :, 1] = (idx % 3)[:, None] * 0.25
    k[0, :16, :, 2] = (idx % 5)[:, None] * 0.125
    plan = RelayPrefill(8, q.device)
    y, state = plan(*args, lower_bound=LOWER_BOUND)
    w = plan.work
    for tensor in (w.q_decayed, w.k_decayed, w.k_restored, w.local_qk, w.inverse, y):
        assert tensor.dtype == torch.bfloat16
    for tensor in (w.decay, w.beta, plan.bias, plan.transition, plan.entries, state):
        assert tensor.dtype == torch.float32
    # Gate -60 gives unit decay in FP32, and raw beta=0 gives strength 0.5.
    normalized = _normalize(k[0, :16, 0])
    key = normalized.bfloat16().double()
    # Only the inverse-scaled key has a local residual plane.
    restored = key + (normalized - key).bfloat16().double()
    lower = (0.5 * (key @ restored.T)).tril(-1)
    eye = torch.eye(16, device=q.device, dtype=torch.float64)
    ref = torch.linalg.solve_triangular(eye + lower, eye, upper=False)
    tile = w.inverse[:256].reshape(16, 16)
    assert torch.equal(tile, ref.bfloat16())
    assert torch.equal(tile.diagonal(), torch.ones_like(tile.diagonal()))


@pytest.mark.kda_slow
@torch.inference_mode()
def test_relay_safe_gate_limit():
    """Exercise log decay -80 in a 16-token tile and a high-magnitude entry."""
    args = _inputs(8, seed=1729)
    args[3].fill_(40)
    args[5].zero_()
    args[6].zero_()
    args[-1].mul_(2.0**22)
    plan = RelayPrefill(8, args[0].device)
    y, state = plan(*args, lower_bound=LOWER_BOUND)
    expected, final = _reference(*args)
    assert _relative_l2(y, expected) < 5e-3
    assert _relative_l2(state, final) < 1.5e-3
    w = plan.work
    for x in (w.k_decayed, w.q_decayed, w.inverse, w.local_qk, plan.bias, plan.transition, plan.entries):
        assert torch.isfinite(x).all()


@pytest.mark.kda_slow
@torch.inference_mode()
def test_relay_quiet_segment_tail():
    """When only the tail decays rapidly, preserve the earlier writes."""
    args = _inputs(8, seed=25401)
    q, _, v, gate, beta, a_log, bias, state = args
    for t in (a_log, bias, state, beta):
        t.zero_()
    gate.fill_(-10)
    gate.view(-1, 512, 8, DIM)[:, -64:].fill_(-4)
    v.view(-1, 512, 8, DIM)[:, -64:].zero_()
    plan = RelayPrefill(8, q.device)
    full = RelayPrefill(8, q.device, full_compensation=True)
    y, last = plan(*args, lower_bound=LOWER_BOUND)
    ref, final = full(*args, lower_bound=LOWER_BOUND)
    assert torch.equal(y, ref)
    assert torch.equal(last, final)
    assert (plan.work.decay[-256:-128] <= 2).all()


@pytest.mark.kda_fast
@torch.inference_mode()
def test_relay_prefill_continuation():
    """Use one public call for the full window and an unaligned tail."""
    x = _inputs(8, seed=672)
    plan = RelayPrefill(8, x[0].device)
    qkvgb = tuple(torch.cat((a, a[:, :17]), dim=1) for a in x[:5])
    options = dict(relay_plan=plan, A_log=x[5], dt_bias=x[6].flatten(), use_beta_sigmoid_in_kernel=True)
    first, state = plan(*x, lower_bound=LOWER_BOUND)
    last, expected = plan(*(a[:, :17] for a in x[:5]), *x[5:7], state, lower_bound=LOWER_BOUND)
    out = torch.empty_like(qkvgb[2])
    final = torch.empty_like(state)
    y, s = kda_prefill(*qkvgb, initial_state=x[-1], out=out, final_state=final, **options)
    assert y is out and s is final
    assert torch.equal(y[:, :TOKENS], first) and torch.equal(y[:, TOKENS:], last)
    assert torch.equal(s, expected)
    with pytest.raises(ValueError, match="overlap"):
        kda_prefill(*qkvgb, out=qkvgb[2], **options)
    with pytest.raises(NotImplementedError, match="segmentation"):
        kda_prefill(*qkvgb, use_intracard_cp=True, **options)
    with pytest.raises(NotImplementedError, match="dense"):
        kda_prefill(*qkvgb, cu_seqlens=torch.tensor([0, TOKENS + 17], device=y.device, dtype=torch.int32), **options)

    # The public entry also accepts a post-sigmoid beta and no initial state.
    short = tuple(a[:, :17] for a in x[:4])
    prob = x[4][:, :17].float().sigmoid()
    logits = torch.logit(prob, eps=1e-6).bfloat16()
    want, _ = plan(*short, logits, *x[5:7], torch.zeros_like(state), lower_bound=LOWER_BOUND)
    got, end = kda_prefill(*short, prob, A_log=x[5], dt_bias=x[6], relay_plan=plan, output_final_state=False)
    assert end is None and torch.equal(got, want)


@pytest.mark.kda_fast
@torch.inference_mode()
def test_relay_partial_tile_extreme_state():
    """The largest FP32 state must not erase a small, unrelated write."""
    x = _inputs(8, seed=224)
    for item in x:
        item.zero_()
    q, k, v, g, _, _, _, state = x
    state[0, 0, 0, 0] = -torch.finfo(torch.float32).max
    q[0, 0, 0, 1] = k[0, 0, 0, 1] = 1
    v[0, 0, 0, 7] = 2.0**-80
    g.fill_(-10)
    args = tuple(a[:, :17] for a in x[:5]) + x[5:]
    plan = RelayPrefill(8, q.device)
    y, s = plan(*args, lower_bound=LOWER_BOUND)
    y64, s64 = _reference(*args)
    assert torch.isfinite(y).all() and torch.isfinite(s).all()
    torch.testing.assert_close(y[0, 0, 0, 7].double(), y64[0, 0, 0, 7], atol=0, rtol=0.01)
    torch.testing.assert_close(s[0, 0, 7, 1].double(), s64[0, 0, 7, 1], atol=0, rtol=0.01)
    v[:, 17].fill_(2**24)
    full, _ = plan(*x, lower_bound=LOWER_BOUND)
    assert torch.equal(full[:, :17], y)


@pytest.mark.kda_fast
@torch.inference_mode()
def test_relay_strong_correction():
    """Check the residual when a write almost cancels a large nonzero read."""
    x = _inputs(8, seed=223)
    for item in x:
        item.zero_()
    q, k, _, g, beta, _, _, state = x
    state[0, 0, 0, 0] = torch.finfo(torch.float32).max
    q[0, 0, 0, 0] = k[0, 0, 0, 0] = 1
    beta[0, 0, 0] = 4
    g.fill_(-10)
    args = tuple(a[:, :17] for a in x[:5]) + x[5:]
    y, s = RelayPrefill(8, q.device)(*args, lower_bound=LOWER_BOUND)
    y64, s64 = _reference(*args)
    assert torch.isfinite(y).all() and torch.isfinite(s).all()
    torch.testing.assert_close(y[0, 0, 0, 0].double(), y64[0, 0, 0, 0], atol=0, rtol=0.01)
    torch.testing.assert_close(s[0, 0, 0, 0].double(), s64[0, 0, 0, 0], atol=0, rtol=0.02)
