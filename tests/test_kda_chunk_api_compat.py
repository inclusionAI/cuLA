# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import inspect

import pytest
import torch

pytest.importorskip("triton")

import cula.kda.chunk as chunk


def _inputs():
    q = torch.zeros(1, 2, 1, 128, dtype=torch.bfloat16)
    beta = torch.zeros(1, 2, 1, dtype=torch.bfloat16)
    return q, q.clone(), q.clone(), torch.zeros_like(q, dtype=torch.float32), beta


def test_fla_05_keywords_are_explicit_in_public_signature():
    parameters = inspect.signature(chunk.chunk_kda).parameters
    for name in ("use_beta_sigmoid_in_kernel", "allow_neg_eigval", "state_v_first"):
        assert name in parameters


def test_fla_05_beta_keywords_reach_autograd_wrapper(monkeypatch):
    captured = None

    def fake_apply(*args):
        nonlocal captured
        captured = args
        return args[2], None

    monkeypatch.setattr(chunk.ChunkKDAFunction, "apply", fake_apply)
    q, k, v, g, beta = _inputs()
    out, final_state = chunk.chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=True,
    )

    assert out is v
    assert final_state is None
    assert captured is not None
    assert captured[12:14] == (True, True)


def test_legacy_positional_arguments_keep_their_order(monkeypatch):
    captured = None

    def fake_apply(*args):
        nonlocal captured
        captured = args
        return args[2], None

    monkeypatch.setattr(chunk.ChunkKDAFunction, "apply", fake_apply)
    q, k, v, g, beta = _inputs()
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
    chunk.chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        None,
        None,
        False,
        False,
        False,
        cu_seqlens,
        cu_seqlens,
        True,
        -5.0,
        True,
        False,
        None,
        False,
    )

    assert captured is not None
    assert captured[10:12] == (False, False)
    assert captured[14] is cu_seqlens
    assert captured[15] is cu_seqlens
    assert captured[16:18] == (True, -5.0)
    assert captured[18] is True


def test_state_v_first_is_normalized_at_api_boundary(monkeypatch):
    captured_state = None

    def fake_apply(*args):
        nonlocal captured_state
        captured_state = args[8]
        return args[2], captured_state

    monkeypatch.setattr(chunk.ChunkKDAFunction, "apply", fake_apply)
    q, k, v, g, beta = _inputs()
    state_v_first = torch.arange(128 * 128, dtype=torch.float32).reshape(1, 1, 128, 128)
    _, final_state = chunk.chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        initial_state=state_v_first,
        output_final_state=True,
        state_v_first=True,
    )

    assert captured_state is not None
    assert torch.equal(captured_state, state_v_first.transpose(-2, -1))
    assert torch.equal(final_state, state_v_first)
    assert final_state.is_contiguous()


def test_deprecated_state_layout_name_is_supported(monkeypatch):
    monkeypatch.setattr(chunk.ChunkKDAFunction, "apply", lambda *args: (args[2], args[8]))
    q, k, v, g, beta = _inputs()
    state = torch.zeros(1, 1, 128, 128, dtype=torch.float32)

    with pytest.deprecated_call(match="renamed to `state_v_first`"):
        _, final_state = chunk.chunk_kda(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            output_final_state=True,
            transpose_state_layout=True,
        )
    assert torch.equal(final_state, state)


def test_allow_neg_eigval_requires_beta_activation():
    q, k, v, g, beta = _inputs()
    with pytest.raises(ValueError, match="requires `use_beta_sigmoid_in_kernel=True`"):
        chunk.chunk_kda(q, k, v, g, beta, allow_neg_eigval=True)


@pytest.mark.parametrize("chunk_size", [32, 128])
def test_unsupported_chunk_size_has_actionable_error(chunk_size):
    q, k, v, g, beta = _inputs()
    with pytest.raises(ValueError, match="require chunk_size=64"):
        chunk.chunk_kda(q, k, v, g, beta, chunk_size=chunk_size)


def test_beta_activation_and_gradient():
    from cula.kda._beta import beta_sigmoid_bwd, beta_sigmoid_fwd

    beta = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
    grad = torch.tensor([0.5, -1.0, 2.0])
    expected = beta.sigmoid() * 2.0
    expected.backward(grad)
    torch.testing.assert_close(beta_sigmoid_fwd(beta.detach(), scale=2.0), expected)
    torch.testing.assert_close(beta_sigmoid_bwd(beta.detach(), grad, scale=2.0), beta.grad)


@pytest.mark.parametrize("shape", [(1, 1, 1, 128), (2, 2, 1, 128), (1, 2, 128)])
def test_reject_mismatched_values(shape):
    q, k, _, g, beta = _inputs()
    with pytest.raises(ValueError, match="batch and token dimensions"):
        chunk.chunk_kda(q, k, q.new_empty(shape), g, beta)


@pytest.mark.parametrize("state_v_first", [False, True])
@pytest.mark.parametrize("shape", [(1, 1, 128, 128), (1, 2, 64, 128), (1, 2, 128, 64), (2, 2, 128, 128), (1, 2, 128)])
def test_reject_incomplete_gva_state(shape, state_v_first):
    q, k, v, g, beta = _inputs()
    with pytest.raises(ValueError, match="initial_state shape"):
        chunk.chunk_kda(
            q,
            k,
            v.repeat(1, 1, 2, 1),
            g.repeat(1, 1, 2, 1),
            beta.repeat(1, 1, 2),
            initial_state=torch.empty(shape),
            state_v_first=state_v_first,
        )


def test_packed_state_count_follows_sequences():
    offsets = torch.tensor([0, 1, 2], dtype=torch.int32)
    with pytest.raises(ValueError, match="initial_state shape"):
        chunk.chunk_kda(*_inputs(), initial_state=torch.zeros(1, 1, 128, 128), cu_seqlens=offsets)


@pytest.mark.parametrize("tokens", [0, 1, 129])
def test_reject_unshardable_packed_cp(tokens):
    from cula._vendor.fla.ops.cp.context import get_cp_cu_seqlens

    offsets = torch.tensor([0, tokens], dtype=torch.int32)
    with pytest.raises(ValueError, match="positive and divisible"):
        get_cp_cu_seqlens(offsets, cu_seqlens_cpu=offsets, world_size=2, rank=1)


def test_sm90_forced_intracard_cp_raises(monkeypatch):
    from cula.kda import chunk_fwd
    from cula.ops.kda.cp_mode import CPMode, NotSplittableError

    monkeypatch.setattr(chunk_fwd, "_triton_chunk_gated_delta_rule_fwd_h", lambda **kwargs: "serial")
    q, k, v, *_ = _inputs()
    run = chunk_fwd._sm90_triton_chunk_gated_delta_rule_fwd_h
    for mode in (None, CPMode.OFF, CPMode.AUTO):
        assert run(q, k, v, use_intracard_cp=mode) == "serial"
    with pytest.raises(NotSplittableError):
        run(q, k, v, use_intracard_cp=CPMode.FORCE)


@pytest.mark.parametrize(
    ("heads", "bias_shape", "error"),
    [(1, (256,), "A_log"), (2, (128,), "dt_bias"), (2, (2, 128), "dt_bias")],
)
def test_gate_parameters_follow_value_heads(heads, bias_shape, error):
    q, k, v, g, beta = _inputs()
    with pytest.raises(ValueError, match=error):
        chunk.chunk_kda(
            q,
            k,
            v.repeat(1, 1, 2, 1),
            g.repeat(1, 1, 2, 1),
            beta.repeat(1, 1, 2),
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            A_log=torch.zeros(heads),
            dt_bias=torch.zeros(bias_shape),
        )


@pytest.mark.parametrize("offsets", [[], [0], [[0, 2]], [1, 2], [0, 3, 2], [0, 3]])
def test_reject_invalid_packed_offsets(offsets):
    cu = torch.tensor(offsets, dtype=torch.int32)
    with pytest.raises(ValueError, match="cu_seqlens"):
        chunk.chunk_kda(*_inputs(), cu_seqlens=cu, cu_seqlens_cpu=cu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reject_stale_packed_offsets_without_cpu_mirror():
    cu = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    inputs = [x.cuda() for x in _inputs()]
    assert chunk.validated_cu_seqlens_cpu(cu, None).tolist() == [0, 2]
    cu[-1] = 128
    with pytest.raises(ValueError, match="local token count"):
        chunk.chunk_kda(*inputs, cu_seqlens=cu, safe_gate=True)


def test_reject_inconsistent_cp_metadata():
    from cula._vendor.fla.ops.cp.context import get_cp_cu_seqlens

    cu = torch.tensor([0, 2, 6], dtype=torch.int32)
    with pytest.raises(ValueError, match="same shape"):
        get_cp_cu_seqlens(cu, cu_seqlens_cpu=cu[:2], world_size=2, rank=1)
    ctx = get_cp_cu_seqlens(cu, world_size=2, rank=1)
    with pytest.raises(ValueError, match="local token count"):
        chunk.chunk_kda(*_inputs(), cp_context=ctx)


@pytest.mark.parametrize(
    ("tokens", "heads", "error"),
    [(262144, 64, "value elements"), (1, 65536, "value heads"), (65536 * 64, 1, "chunks")],
)
def test_reject_unsupported_launch_sizes(tokens, heads, error):
    x = torch.empty((1, tokens, heads, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match=error):
        chunk.chunk_kda(x, x, x, x, x[..., 0])


def _meta_inputs(batch, tokens, qk_heads, value_heads):
    q = torch.empty((batch, tokens, qk_heads, 128), dtype=torch.bfloat16, device="meta")
    v = torch.empty((batch, tokens, value_heads, 128), dtype=torch.bfloat16, device="meta")
    g = torch.empty((batch, tokens, value_heads, 128), dtype=torch.float32, device="meta")
    beta = torch.empty((batch, tokens, value_heads), dtype=torch.bfloat16, device="meta")
    return q, q.clone(), v, g, beta


def test_chunk_total_chunks_from_shapes_and_cpu_offsets():
    assert chunk._total_chunks(2, 65, None) == 4
    cu = torch.tensor([0, 1, 1, 65], dtype=torch.int32)
    assert chunk._total_chunks(1, 64, cu) == 2


@pytest.mark.parametrize(
    ("batch", "tokens", "value_heads", "cu"),
    [
        (1, 2048, 64, torch.arange(0, 2049, dtype=torch.int32)),
        (1, 2049, 64, torch.arange(0, 2050, dtype=torch.int32)),
        (1, 192, 65535, None),
    ],
)
def test_reject_oversized_intermediate_state_without_launching(batch, tokens, value_heads, cu):
    q, k, v, g, beta = _meta_inputs(batch, tokens, 1, value_heads)
    with pytest.raises(ValueError, match="h/dH state elements"):
        chunk.chunk_kda(q, k, v, g, beta, cu_seqlens=cu, cu_seqlens_cpu=cu)


def test_accepts_state_extent_below_limit_shape_without_launching(monkeypatch):
    captured = None

    def fake_apply(*args):
        nonlocal captured
        captured = args
        return args[2], None

    monkeypatch.setattr(chunk.ChunkKDAFunction, "apply", fake_apply)
    cu = torch.arange(0, 2048, dtype=torch.int32)
    q, k, v, g, beta = _meta_inputs(1, 2047, 1, 64)
    out = chunk.chunk_kda(q, k, v, g, beta, cu_seqlens=cu, cu_seqlens_cpu=cu)
    assert captured is not None
    assert out[0] is v and out[1] is None
