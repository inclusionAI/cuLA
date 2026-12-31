# SPDX-License-Identifier: Apache-2.0

"""Numerical, layout and storage lifetime contracts for the opt-in plan."""

import pytest
import torch

from cula.kda import kda_prefill
from cula.kda.flashkda import cula_kda_prefill
from cula.ops.kda.sm90.relay import RelayPrefill

pytestmark = [
    pytest.mark.kda_fast,
    pytest.mark.sm90_only,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires SM90"),
]


def _relative_l2(actual, reference):
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    return ((actual.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-8)).item()


@pytest.mark.parametrize("heads", [8, 16, 32])
@torch.inference_mode()
def test_relay_prefill(heads):
    torch.manual_seed(317)
    with torch.cuda.stream(torch.cuda.Stream()):
        plan = RelayPrefill(heads, torch.device("cuda"))
        assert plan.segments == 128 // heads
        q, k, v, g = [torch.randn((1, 8192, heads, 128), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
        beta = torch.randn(q.shape[:-1], device="cuda", dtype=torch.bfloat16)
        log = torch.linspace(-0.4, 0.4, heads, device="cuda")
        bias = torch.full((heads, 128), -2.0, device="cuda")
        state = torch.zeros((1, heads, 128, 128), device="cuda")
        args = (q, k, v, g, beta, log, bias, state)
        with pytest.raises(NotImplementedError):
            plan(*args, lower_bound=None)
        with pytest.raises(ValueError):
            plan(q[:, :4096], *args[1:], lower_bound=-5.0)
        with pytest.raises(ValueError):
            plan(q, k, v, g, beta, log, bias, state.bfloat16(), lower_bound=-5.0)
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError):
            plan(*args, lower_bound=-5.0)
        with pytest.raises(ValueError, match="beta"):
            plan(q, k, v, g, beta[..., :1].expand_as(beta), log, bias, state, lower_bound=-5.0)
        with pytest.raises(ValueError, match="initial_state"):
            plan(*args[:-1], None, lower_bound=-5.0)
        first = plan(*args, lower_bound=-5.0)
        saved = [z.clone() for z in first]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = plan(*args, lower_bound=-5.0)
        for shift in (-1.25, 4.0, -5.0):
            g.normal_(mean=shift, std=0.65)
            if shift > 0:
                state.normal_(std=0.02)
            before = state.clone()
            graph.replay()
            expected = cula_kda_prefill(
                q,
                k,
                v,
                g,
                beta,
                A_log=log,
                dt_bias=bias,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                use_gate_in_kernel=True,
                safe_gate=True,
                lower_bound=-5.0,
                use_intracard_cp="auto",
            )
            assert torch.equal(before, state)
            for got, ref in zip(result, expected):
                assert _relative_l2(got, ref) < 0.01
            state.copy_(result[1])
        for old, ref in zip(first, saved):
            assert torch.equal(old, ref)


def test_relay_carry_validation():
    from cula.ops.kda.sm90.relay.carry import carry

    state = torch.zeros((1, 8, 128, 128), device="cuda")
    entries = state.new_empty((2, 8, 128, 128))
    with pytest.raises(TypeError, match="FP32"):
        carry(state, state.bfloat16(), state, entries)
    with pytest.raises(ValueError, match="map"):
        carry(state, state[:0], state[:0], entries)
    with pytest.raises(ValueError, match="contiguous"):
        carry(state, state.mT, state, entries)


@pytest.mark.parametrize("heads", [8, 16, 32])
@torch.inference_mode()
def test_relay_nontrivial_map(heads):
    from cula.ops.kda.sm90.relay.carry import carry

    torch.manual_seed(181)
    m = torch.randn((8, heads, 128, 128), device="cuda") * 0.01 + torch.eye(128, device="cuda") * 0.95
    b = torch.randn_like(m) * 0.02
    s = torch.randn((1, heads, 128, 128), device="cuda") * 0.1
    entries = torch.empty((9, heads, 128, 128), device="cuda")
    carry(s, m, b, entries)
    for _ in range(2):
        b.normal_(std=0.025)
        s.normal_(std=0.1)
        carry(s, m, b, entries)
        ref = [s.double()]
        for j in range(8):
            ref.append(ref[-1] @ m[j].double() + b[j].double())
        expected = torch.cat(ref)
        assert torch.equal(s, entries[:1])
        assert _relative_l2(entries, expected) < 3e-5
        saved = entries.clone()
        for _ in range(32):
            carry(s, m, b, entries)
        assert torch.equal(entries, saved)


@pytest.mark.parametrize(
    ("batch", "value_heads", "packed"),
    [
        pytest.param(2, 8, False, id="batch"),
        pytest.param(1, 8, True, id="varlen"),
        pytest.param(1, 16, False, id="gva2"),
        pytest.param(1, 32, True, id="varlen-gva4"),
    ],
)
@torch.inference_mode()
def test_relay_dispatch_boundary(batch, value_heads, packed):
    """An explicit plan must fail before writing anything. Omitting it keeps FlashKDA available."""
    torch.manual_seed(347)
    q = torch.randn((batch, 37, 8, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = q.new_empty((batch, 37, value_heads, 128)).normal_()
    g = torch.randn_like(v)
    beta = torch.randn(v.shape[:-1], device=q.device)
    n = 3 if packed else batch
    state = torch.randn((n, value_heads, 128, 128), device=q.device) * 0.01
    before = state.clone()
    out = torch.full_like(v, float("nan"))
    end = torch.full_like(state, float("nan"))
    args = dict(
        A_log=torch.zeros(value_heads, device=q.device),
        dt_bias=torch.zeros(value_heads, 128, device=q.device),
        initial_state=state,
        output_final_state=True,
        use_beta_sigmoid_in_kernel=True,
        out=out,
        final_state=end,
    )
    if packed:
        offsets = torch.tensor([0, 1, 18, 37], dtype=torch.int32)
        args.update(cu_seqlens=offsets.to(q.device), cu_seqlens_cpu=offsets)

    plan = RelayPrefill(8, q.device)
    with pytest.raises(NotImplementedError, match="dense"):
        kda_prefill(q, k, v, g, beta, relay_plan=plan, **args)
    assert out.isnan().all() and end.isnan().all()
    assert torch.equal(state, before)

    y, ht = kda_prefill(q, k, v, g, beta, **args)
    assert y is out and ht is end
    assert y.isfinite().all() and ht.isfinite().all()
    assert torch.equal(state, before)


@pytest.mark.parametrize("heads", [4, 12])
def test_relay_rejects_unsupported_head_counts(heads):
    with pytest.raises(NotImplementedError, match="heads"):
        RelayPrefill(heads, torch.device("cuda"))
