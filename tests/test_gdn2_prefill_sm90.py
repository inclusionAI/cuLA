# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import threading
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from cula.gdn2 import (
    NotSplittableError,
    chunk_gdn2,
    get_sm90_gdn2_backend,
    get_sm90_gdn2_backend_identity,
    is_sm90_gdn2_available,
    warmup_sm90_gdn2,
)
from cula.ops.gdn2.sm90 import (
    HEAD_SIZE,
    MAX_SEQUENCES,
    SM90_BACKEND_ID,
    SUPPORTED_G_MIN,
    SUPPORTED_Q_HEADS,
    SUPPORTED_V_HEADS,
    VALUE_SIZE,
    cp_driver,
)
from cula.ops.gdn2.sm90 import (
    prefill as sm90_prefill,
)
from cula.ops.gdn2.sm90.prefill import _compiled

_OUTPUT_RTOL = 0.01
_OUTPUT_ATOL = 0.01
_STATE_RTOL = 0.001
_STATE_ATOL = 0.005


@dataclass(frozen=True)
class _Case:
    case_id: str
    lengths: tuple[int, ...]
    value_heads: int
    initial_state: bool
    output_final_state: bool


_CASES = (
    _Case("mha-single-token", (1,), 16, False, False),
    _Case("mha-tail-and-init", (65, 1), 16, True, True),
    _Case("mha-initial-no-final", (65, 63), 16, True, False),
    _Case("mha-production-t1024", (1024,), 16, True, True),
    _Case("mha-t64-short-baseline", (64,), 16, True, True),
    _Case("mha-t65-v64-boundary", (65,), 16, True, True),
    _Case("mha-max-sequences", (1,) * 32, 16, False, True),
    _Case("gva2-packed-tails", (1, 63, 65, 2), 32, False, True),
    _Case("gva4-init", (4,), 64, True, True),
)


def _is_supported_sm90() -> bool:
    return is_sm90_gdn2_available()


requires_sm90 = pytest.mark.skipif(
    not _is_supported_sm90(),
    reason="requires SM90a GPU and supported nvidia-cutlass-dsl range",
)


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    assert bool(torch.isfinite(tensor).all()), f"{name} contains NaN or Inf"


def _make_inputs(case: _Case) -> dict[str, torch.Tensor | None]:
    generator = torch.Generator(device="cpu").manual_seed(20260727)
    total_tokens = sum(case.lengths)
    q_shape = (total_tokens, SUPPORTED_Q_HEADS, HEAD_SIZE)
    v_shape = (total_tokens, case.value_heads, VALUE_SIZE)

    def _bf16_normal(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16).cuda()

    q = _bf16_normal(q_shape, 0.03)
    k = _bf16_normal(q_shape, 0.01)
    v = _bf16_normal(v_shape, 0.1)
    g = (-torch.rand(q_shape, generator=generator, dtype=torch.float32) * 0.05).cuda()
    b = torch.rand(q_shape, generator=generator).to(torch.bfloat16).cuda()
    w = torch.rand(v_shape, generator=generator).to(torch.bfloat16).cuda()
    offsets = [0]
    for length in case.lengths:
        offsets.append(offsets[-1] + length)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int64, device="cuda")
    initial_state = None
    if case.initial_state:
        initial_state = (
            torch.randn(
                (
                    len(case.lengths),
                    case.value_heads,
                    VALUE_SIZE,
                    HEAD_SIZE,
                ),
                generator=generator,
            )
            * 0.005
        ).cuda()
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "b": b,
        "w": w,
        "cu_seqlens": cu_seqlens,
        "initial_state": initial_state,
    }


def test_backend_identity_contract() -> None:
    assert get_sm90_gdn2_backend() == "dsl"
    assert get_sm90_gdn2_backend_identity() == SM90_BACKEND_ID
    assert SM90_BACKEND_ID == "sm90a_cutedsl_gdn2_prefill_v1"
    assert MAX_SEQUENCES == 32
    assert SUPPORTED_Q_HEADS == 16
    assert SUPPORTED_V_HEADS == (16, 32, 48, 64)


def test_gdn2_has_no_gdn_namespace_dependency() -> None:
    source_root = Path(__file__).resolve().parents[1] / "cula"
    source_files = sorted((source_root / "gdn2").rglob("*.py")) + sorted(
        (source_root / "ops" / "gdn2").rglob("*.py"),
    )
    assert source_files, f"Expected GDN2 Python sources under {source_root}"
    imported_modules: set[str] = set()
    for path in source_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.add(node.module)
            elif isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)

    forbidden = sorted(
        module
        for module in imported_modules
        if module == "cula.gdn"
        or module.startswith("cula.gdn.")
        or module == "cula.ops.gdn"
        or module.startswith("cula.ops.gdn.")
    )
    assert forbidden == []


@requires_sm90
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.case_id)
@torch.inference_mode()
def test_prefill_matches_tokenwise_reference(case: _Case) -> None:
    inputs = _make_inputs(case)
    read_only_before = {name: tensor.detach().clone() for name, tensor in inputs.items() if isinstance(tensor, torch.Tensor)}
    scale = HEAD_SIZE**-0.5
    expected_output, expected_state = tokenwise_gdn2_reference(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["b"],
        inputs["w"],
        cu_seqlens=inputs["cu_seqlens"],
        initial_state=inputs["initial_state"],
        output_final_state=case.output_final_state,
        scale=scale,
    )

    output_storage = torch.full(
        (sum(case.lengths) + 2, case.value_heads, VALUE_SIZE),
        -123.0,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output = output_storage[1:-1]
    state_storage = None
    output_state = None
    if case.output_final_state:
        state_storage = torch.full(
            (
                len(case.lengths) + 2,
                case.value_heads,
                VALUE_SIZE,
                HEAD_SIZE,
            ),
            -987654.0,
            dtype=torch.float32,
            device="cuda",
        )
        output_state = state_storage[1:-1]

    actual = chunk_gdn2(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["b"],
        inputs["w"],
        initial_state=inputs["initial_state"],
        output_final_state=case.output_final_state,
        cu_seqlens=inputs["cu_seqlens"],
        scale=scale,
        output=output,
        output_state=output_state,
    )
    torch.cuda.synchronize()

    if case.output_final_state:
        actual_output, actual_state = actual
        assert actual_state is output_state
    else:
        actual_output = actual
        actual_state = None
    assert actual_output is output
    _assert_finite("reference output", expected_output)
    _assert_finite("product output", actual_output)
    torch.testing.assert_close(
        actual_output,
        expected_output.to(dtype=actual_output.dtype),
        rtol=_OUTPUT_RTOL,
        atol=_OUTPUT_ATOL,
    )
    if expected_state is not None:
        assert actual_state is not None
        _assert_finite("reference final state", expected_state)
        _assert_finite("product final state", actual_state)
        torch.testing.assert_close(
            actual_state,
            expected_state,
            rtol=_STATE_RTOL,
            atol=_STATE_ATOL,
        )

    first_output = actual_output.detach().clone()
    first_state = None if actual_state is None else actual_state.detach().clone()
    repeated = chunk_gdn2(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["b"],
        inputs["w"],
        initial_state=inputs["initial_state"],
        output_final_state=case.output_final_state,
        cu_seqlens=inputs["cu_seqlens"],
        scale=scale,
        output=output,
        output_state=output_state,
    )
    torch.cuda.synchronize()
    if case.output_final_state:
        repeated_output, repeated_state = repeated
        assert repeated_state is output_state
        assert first_state is not None
        assert torch.equal(repeated_state, first_state)
    else:
        repeated_output = repeated
    assert repeated_output is output
    assert torch.equal(repeated_output, first_output)
    _assert_finite("repeated product output", repeated_output)

    assert bool((output_storage[0] == -123.0).all())
    assert bool((output_storage[-1] == -123.0).all())
    if state_storage is not None:
        assert bool((state_storage[0] == -987654.0).all())
        assert bool((state_storage[-1] == -987654.0).all())
    for name, before in read_only_before.items():
        torch.testing.assert_close(inputs[name], before, rtol=0, atol=0)


@requires_sm90
@torch.inference_mode()
def test_unsupported_metadata_fails_before_compile() -> None:
    def _attempt(*, q_heads: int, value_heads: int, sequences: int) -> None:
        q = torch.zeros(sequences, q_heads, HEAD_SIZE, dtype=torch.bfloat16, device="cuda")
        k = torch.zeros_like(q)
        v = torch.zeros(
            sequences,
            value_heads,
            VALUE_SIZE,
            dtype=torch.bfloat16,
            device="cuda",
        )
        g = torch.zeros_like(q, dtype=torch.float32)
        b = torch.zeros_like(q)
        w = torch.zeros_like(v)
        cu_seqlens = torch.arange(sequences + 1, dtype=torch.int64, device="cuda")
        chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu_seqlens)

    compile_count = len(_compiled)
    with pytest.raises(NotImplementedError, match="GQA"):
        _attempt(q_heads=16, value_heads=8, sequences=1)
    with pytest.raises(NotImplementedError, match="Hv // Hq"):
        _attempt(q_heads=16, value_heads=80, sequences=1)
    with pytest.raises(ValueError, match="integer multiple"):
        _attempt(q_heads=16, value_heads=24, sequences=1)
    assert len(_compiled) == compile_count


@requires_sm90
def test_availability_on_current_device() -> None:
    assert is_sm90_gdn2_available()
    assert is_sm90_gdn2_available(torch.cuda.current_device())
    assert not is_sm90_gdn2_available("cpu")


@requires_sm90
@torch.inference_mode()
def test_compile_cache_boundaries() -> None:
    """K1+K2 dynamic-shape specialization caches keep T and N dynamic inside each route.

    Moving across ``N=1, T<=64`` (V128 single-seq), ``N=1, T>64`` (V64 single-seq),
    and ``N>1`` (V128 packed + GPU MetaKernel) compiles the required specializations
    once, while varying T or N within each route adds zero new cache entries.
    """

    from cula.ops.gdn2.sm90 import prefill as sm90_prefill

    def _run(lengths: tuple[int, ...], final_state: bool) -> int:
        case = _Case(
            case_id=f"cache-{len(lengths)}seq-{sum(lengths)}tok-{final_state}",
            lengths=lengths,
            value_heads=16,
            initial_state=True,
            output_final_state=final_state,
        )
        inputs = _make_inputs(case)
        before = len(sm90_prefill._compiled)
        chunk_gdn2(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["g"],
            inputs["b"],
            inputs["w"],
            initial_state=inputs["initial_state"],
            output_final_state=case.output_final_state,
            cu_seqlens=inputs["cu_seqlens"],
            use_intracard_cp=False,
        )
        torch.cuda.synchronize()
        return len(sm90_prefill._compiled) - before

    # Warm all three routes once.
    _run((64,), True)
    _run((65,), True)
    _run((40, 25), True)

    # T and N stay fully dynamic inside each route -> zero new compilations!
    assert _run((32,), True) == 0
    assert _run((1024,), True) == 0
    assert _run((30, 20, 14), True) == 0

    # No-final-state mode: warm once per route, then verify zero recompiles.
    _run((64,), False)
    _run((65,), False)
    _run((40, 25), False)
    assert _run((32,), False) == 0
    assert _run((512,), False) == 0
    assert _run((17, 19, 21), False) == 0


def _check_inverse_case(q, k, v, g, b, w, *, initial_state=None):
    cu = torch.tensor([0, q.shape[0]], device=q.device, dtype=torch.int32)
    kwargs = dict(cu_seqlens=cu, scale=1.0, initial_state=initial_state, output_final_state=True)
    ref_out, ref_state = tokenwise_gdn2_reference(q, k, v, g, b, w, **kwargs)
    out, state = chunk_gdn2(q, k, v, g, b, w, **kwargs, use_intracard_cp=False)
    _assert_finite("inverse output", out)
    _assert_finite("inverse final state", state)
    torch.testing.assert_close(out.float(), ref_out, rtol=_OUTPUT_RTOL, atol=_OUTPUT_ATOL)
    torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    return out, state


@requires_sm90
@pytest.mark.parametrize(
    ("case", "tokens"),
    [("inverse-overflow", 4), ("erase-underflow", 5), ("erase-overflow", 2), ("diagonal-rounding", 3)],
)
@torch.inference_mode()
def test_inverse_range_and_diagonal_precision(case: str, tokens: int) -> None:
    q = torch.zeros((tokens, 1, HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q)
    v = torch.zeros((tokens, 1, VALUE_SIZE), dtype=torch.bfloat16, device="cuda")
    g = torch.zeros_like(q, dtype=torch.float32)
    q[:, 0, 0] = 1
    if case == "inverse-overflow":
        # Inverse[3, 0] = -128 * 127**2 despite a zero recurrence.
        q.fill_(1)
        k.fill_(1)
    elif case == "erase-underflow":
        g.fill_(-5)
        k[0, 0, 0] = k[-1, 0, 0] = 1
        k[1:-1, 0, 1] = 1
        v[0, 0, 0] = 2**30
    elif case == "erase-overflow":
        q[:, 0, 0] = 2**-8
        k[:, 0, 0] = 256
        v[0, 0, 0] = 2**-16
    else:
        k[:, 0, 0] = torch.tensor([31, 21, 30], device=q.device, dtype=k.dtype) / 32
        v[0, 0, 0] = 2
    out, state = _check_inverse_case(q, k, v, g, torch.ones_like(q), torch.ones_like(v))
    if case == "inverse-overflow":
        assert torch.count_nonzero(out) == 0
        assert torch.count_nonzero(state) == 0


@requires_sm90
@pytest.mark.parametrize("tokens", [8, 9, 16, 17, 32, 33, 63, 64, 65])
@torch.inference_mode()
def test_inverse_merge_boundaries(tokens: int) -> None:
    gen = torch.Generator().manual_seed(113)
    shape = (tokens, 1, HEAD_SIZE)
    shared = torch.randn((1, 1, HEAD_SIZE), generator=gen)
    k = F.normalize(shared + 0.25 * torch.randn(shape, generator=gen), dim=-1).bfloat16().cuda()
    q = F.normalize(torch.randn(shape, generator=gen), dim=-1).bfloat16().cuda()
    v = (0.05 * torch.randn((tokens, 1, VALUE_SIZE), generator=gen)).bfloat16().cuda()
    g = (-0.005 * torch.rand(shape, generator=gen)).cuda()
    init = (0.02 * torch.randn((1, 1, VALUE_SIZE, HEAD_SIZE), generator=gen)).cuda()
    _check_inverse_case(q, k, v, g, torch.ones_like(q), torch.ones_like(v), initial_state=init)


@requires_sm90
@torch.inference_mode()
def test_sparse_cross_block_decay_survives() -> None:
    """A strong-decay, high-magnitude pair must not be flushed to zero.

    With uniform ``g = -1`` the distance-two block correction is
    ``exp(-32) ~ 1.27e-14`` -- exactly zero in FP16 -- while
    ``q[32] = k[0] = 1e7`` makes the true token-32 contribution O(0.1).
    The pair corrections therefore have to stay FP32 end to end. This is
    the reviewer's directed regression for the sparse ``exp(-32)`` case.
    """

    total_tokens = 64
    q = torch.zeros(total_tokens, SUPPORTED_Q_HEADS, HEAD_SIZE, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q)
    v = torch.zeros(total_tokens, SUPPORTED_Q_HEADS, VALUE_SIZE, dtype=torch.bfloat16, device="cuda")
    w = torch.zeros_like(v)
    b = torch.zeros_like(q)
    g = torch.full((total_tokens, SUPPORTED_Q_HEADS, HEAD_SIZE), -1.0, dtype=torch.float32, device="cuda")
    # One channel carries the compensated pair; distance-three gets its own.
    k[0, :, 0] = 1.0e7
    q[32, :, 0] = 1.0e7
    k[1, :, 1] = 1.0e7
    q[49, :, 1] = 1.0e7
    v[0, :, 0] = 1.0
    v[1, :, 1] = 1.0
    w[0, :, 0] = 1.0
    w[1, :, 1] = 1.0
    cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.int64, device="cuda")

    expected, _ = tokenwise_gdn2_reference(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu_seqlens,
        initial_state=None,
        output_final_state=False,
        scale=HEAD_SIZE**-0.5,
    )
    actual = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu_seqlens,
        scale=HEAD_SIZE**-0.5,
    )
    torch.cuda.synchronize()
    _assert_finite("product output", actual)
    reference_32 = float(expected[32, 0, 0])
    assert abs(reference_32) > 0.05, "test construction lost the compensated pair"
    assert abs(float(actual[32, 0, 0]) - reference_32) <= 0.05 * abs(reference_32)
    reference_49 = float(expected[49, 0, 1])
    assert abs(reference_49) > 1e-9, "distance-three construction degenerate"
    assert abs(float(actual[49, 0, 1]) - reference_49) <= 0.05 * abs(reference_49)


@requires_sm90
@torch.inference_mode()
def test_sparse_unit_input_33_token_write_survives() -> None:
    """Reviewer 12-23 P1 regression: a valid 33-token unit-input write must survive.

    All decay occurs before or at the write (g[1:16, 0, 0] = -2), so the exact
    recurrence yields o[32, 0, 0] = 1 / sqrt(128). Storing the distance-two
    factor exp(-30) in FP16 would flush the contribution to zero.
    """

    total_tokens = 33
    q = torch.zeros(total_tokens, SUPPORTED_Q_HEADS, HEAD_SIZE, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q)
    v = torch.zeros(total_tokens, SUPPORTED_Q_HEADS, VALUE_SIZE, dtype=torch.bfloat16, device="cuda")
    w = torch.zeros_like(v)
    b = torch.zeros_like(q)
    g = torch.zeros(total_tokens, SUPPORTED_Q_HEADS, HEAD_SIZE, dtype=torch.float32, device="cuda")
    g[1:16, 0, 0] = -2.0
    k[15, 0, 0] = 1.0
    v[15, 0, 0] = 1.0
    w[15, 0, 0] = 1.0
    q[32, 0, 0] = 1.0
    cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.int64, device="cuda")

    scale = HEAD_SIZE**-0.5
    expected, _ = tokenwise_gdn2_reference(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu_seqlens,
        initial_state=None,
        output_final_state=False,
        scale=scale,
    )
    actual = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu_seqlens,
        scale=scale,
    )
    torch.cuda.synchronize()
    _assert_finite("product output", actual)
    ref_val = float(expected[32, 0, 0])
    assert abs(ref_val - scale) < 1e-3, f"expected ~1/sqrt(128), got {ref_val}"
    assert abs(float(actual[32, 0, 0]) - ref_val) <= 0.02 * abs(ref_val), (
        f"33-token write lost: actual={float(actual[32, 0, 0])}, expected={ref_val}"
    )


@requires_sm90
@torch.inference_mode()
def test_finite_bf16_magnitude_stays_finite() -> None:
    """Large finite BF16 keys at the decay boundary must not produce NaN.

    ``k = 999424`` with ``g = -5`` made the previous block-start-referenced
    BF16 key operand overflow (``k * exp(75) > FP32_MAX``), turning an exact
    zero recurrence into NaN through ``0 * Inf``. The stored key operand now
    carries only non-positive exponents. This is the reviewer's directed
    regression for the finite-BF16 case.
    """

    total_tokens = 64
    shape = (total_tokens, SUPPORTED_Q_HEADS, HEAD_SIZE)
    q = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    k = torch.full(shape, 999424.0, dtype=torch.bfloat16, device="cuda")
    k[::2] = -999424.0
    v = torch.zeros(total_tokens, SUPPORTED_Q_HEADS, VALUE_SIZE, dtype=torch.bfloat16, device="cuda")
    w = torch.zeros_like(v)
    b = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    g = torch.full(shape, -5.0, dtype=torch.float32, device="cuda")
    cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.int64, device="cuda")

    output, final_state = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    torch.cuda.synchronize()
    _assert_finite("product output", output)
    _assert_finite("product final state", final_state)
    assert float(output.abs().max()) == 0.0
    assert float(final_state.abs().max()) == 0.0

    # And a non-degenerate variant: normal q against the same huge keys must
    # still match the tokenwise reference. The erase gate stays zero so the
    # recurrence itself is bounded (uniform |k| ~ 1e6 with erase feedback is
    # mathematically divergent); the huge keys still exercise every stored
    # key operand and diagonal fold at full magnitude.
    generator = torch.Generator(device="cpu").manual_seed(20260827)
    q2 = (torch.randn(shape, generator=generator) * 0.03).to(torch.bfloat16).cuda()
    v2 = (torch.randn(total_tokens, SUPPORTED_Q_HEADS, VALUE_SIZE, generator=generator) * 0.1).to(torch.bfloat16).cuda()
    w2 = torch.rand(total_tokens, SUPPORTED_Q_HEADS, VALUE_SIZE, generator=generator).to(torch.bfloat16).cuda()
    b2 = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    expected, expected_state = tokenwise_gdn2_reference(
        q2,
        k,
        v2,
        g,
        b2,
        w2,
        cu_seqlens=cu_seqlens,
        initial_state=None,
        output_final_state=True,
        scale=HEAD_SIZE**-0.5,
    )
    actual, actual_state = chunk_gdn2(
        q2,
        k,
        v2,
        g,
        b2,
        w2,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        scale=HEAD_SIZE**-0.5,
    )
    torch.cuda.synchronize()
    _assert_finite("reference output", expected)
    _assert_finite("product output", actual)
    torch.testing.assert_close(
        actual,
        expected.to(dtype=actual.dtype),
        rtol=0.02,
        atol=0.02 * float(expected.abs().max()),
    )
    _assert_finite("product final state", actual_state)
    torch.testing.assert_close(
        actual_state,
        expected_state,
        rtol=0.005,
        atol=0.005 * float(expected_state.abs().max()),
    )


def test_cutlass_dsl_version_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The availability gate enforces the one documented version range."""

    from cula.gdn2 import prefill as gdn2_prefill

    def _probe(version: str | None) -> str | None:
        monkeypatch.setattr(
            gdn2_prefill,
            "_installed_cutlass_dsl_version",
            lambda: version,
        )
        gdn2_prefill._supported_cutlass_dsl_version.cache_clear()
        try:
            return gdn2_prefill._supported_cutlass_dsl_version()
        finally:
            gdn2_prefill._supported_cutlass_dsl_version.cache_clear()

    # Endpoints are exercised on H20; interior versions follow the vendor's
    # release ordering. Local/post releases of a supported version stay
    # supported; pre-releases and unparseable strings do not.
    supported = ("4.6.2", "4.7.0", "4.8.1", "4.6.2+cu13", "4.6.2.post1")
    unsupported = (
        None,
        "4.4.2",
        "4.5.0",
        "4.5.1",
        "4.6.0",
        "4.6.1",
        "4.9.0",
        "5.0.0",
        "4.6",
        "4.6.2rc1",
        "not-a-version",
    )
    for version in supported:
        assert _probe(version) == version, version
    for version in unsupported:
        assert _probe(version) is None, version

    # Verify chunk_gdn2 rejects unsupported versions at dispatch time on SM90.
    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
        monkeypatch.setattr(gdn2_prefill, "_installed_cutlass_dsl_version", lambda: "4.9.0")
        gdn2_prefill._supported_cutlass_dsl_version.cache_clear()
        try:
            assert not is_sm90_gdn2_available()
            q = torch.zeros(4, SUPPORTED_Q_HEADS, HEAD_SIZE, dtype=torch.bfloat16, device="cuda")
            v = torch.zeros(4, 16, VALUE_SIZE, dtype=torch.bfloat16, device="cuda")
            g = torch.zeros(4, SUPPORTED_Q_HEADS, HEAD_SIZE, dtype=torch.float32, device="cuda")
            cu = torch.tensor([0, 4], dtype=torch.int64, device="cuda")
            with pytest.raises(RuntimeError, match="nvidia-cutlass-dsl"):
                chunk_gdn2(q, q, v, g, q, v, cu_seqlens=cu)
        finally:
            gdn2_prefill._supported_cutlass_dsl_version.cache_clear()


@dataclass(frozen=True)
class _DecayCase:
    case_id: str
    lengths: tuple[int, ...]
    decay: float | None  # None -> mixed uniform in [SUPPORTED_G_MIN, 0]
    gate_mode: str  # "random" | "zeros" | "ones"


_DECAY_CASES = (
    _DecayCase("uniform-g1", (150,), -1.0, "random"),
    _DecayCase("uniform-g2", (129,), -2.0, "random"),
    _DecayCase("uniform-g5-bound", (150,), SUPPORTED_G_MIN, "random"),
    _DecayCase("mixed-strong-decay", (65, 40), None, "random"),
    _DecayCase("gate-endpoint-zeros", (100,), -1.0, "zeros"),
    _DecayCase("gate-endpoint-ones", (100,), -1.0, "ones"),
)


def _make_decay_inputs(case: _DecayCase) -> dict[str, torch.Tensor | None]:
    generator = torch.Generator(device="cpu").manual_seed(20260814)
    total_tokens = sum(case.lengths)
    q_shape = (total_tokens, SUPPORTED_Q_HEADS, HEAD_SIZE)
    v_shape = (total_tokens, 16, VALUE_SIZE)

    def _bf16_normal(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16).cuda()

    q = _bf16_normal(q_shape, 0.03)
    k = _bf16_normal(q_shape, 0.01)
    v = _bf16_normal(v_shape, 0.1)
    if case.decay is None:
        g = (torch.rand(q_shape, generator=generator, dtype=torch.float32) * SUPPORTED_G_MIN).cuda()
    else:
        g = torch.full(q_shape, case.decay, dtype=torch.float32).cuda()
    if case.gate_mode == "zeros":
        b = torch.zeros(q_shape, dtype=torch.bfloat16).cuda()
    elif case.gate_mode == "ones":
        b = torch.ones(q_shape, dtype=torch.bfloat16).cuda()
    else:
        b = torch.rand(q_shape, generator=generator).to(torch.bfloat16).cuda()
    w = torch.rand(v_shape, generator=generator).to(torch.bfloat16).cuda()
    offsets = [0]
    for length in case.lengths:
        offsets.append(offsets[-1] + length)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int64, device="cuda")
    initial_state = (
        torch.randn(
            (len(case.lengths), 16, VALUE_SIZE, HEAD_SIZE),
            generator=generator,
        )
        * 0.005
    ).cuda()
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "b": b,
        "w": w,
        "cu_seqlens": cu_seqlens,
        "initial_state": initial_state,
    }


@requires_sm90
@pytest.mark.parametrize("case", _DECAY_CASES, ids=lambda case: case.case_id)
@torch.inference_mode()
def test_adversarial_decay_matches_tokenwise_reference(case: _DecayCase) -> None:
    """Strong in-contract decays stay finite and match the exact recurrence.

    The released chunk-start factorization overflowed FP32 for uniform
    ``g <= -1.5`` (64-token channel prefixes beyond ~88.7 nats) and poisoned
    the rest of the sequence with NaN. These cases pin the blockwise-rebased
    factorization across the documented ``[-5, 0]`` contract, the erase-gate
    endpoints, and the ``g = -5`` boundary itself.
    """

    inputs = _make_decay_inputs(case)
    scale = HEAD_SIZE**-0.5
    expected_output, expected_state = tokenwise_gdn2_reference(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["b"],
        inputs["w"],
        cu_seqlens=inputs["cu_seqlens"],
        initial_state=inputs["initial_state"],
        output_final_state=True,
        scale=scale,
    )
    actual_output, actual_state = chunk_gdn2(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["b"],
        inputs["w"],
        initial_state=inputs["initial_state"],
        output_final_state=True,
        cu_seqlens=inputs["cu_seqlens"],
        scale=scale,
        validate_inputs=True,
    )
    torch.cuda.synchronize()
    _assert_finite("reference output", expected_output)
    _assert_finite("product output", actual_output)
    _assert_finite("reference final state", expected_state)
    _assert_finite("product final state", actual_state)
    torch.testing.assert_close(
        actual_output,
        expected_output.to(dtype=actual_output.dtype),
        rtol=_OUTPUT_RTOL,
        atol=_OUTPUT_ATOL,
    )
    torch.testing.assert_close(
        actual_state,
        expected_state,
        rtol=_STATE_RTOL,
        atol=_STATE_ATOL,
    )


@requires_sm90
@torch.inference_mode()
def test_decay_below_bound_rejected() -> None:
    """validate_inputs enforces the documented elementwise g >= -5 bound."""

    case = _DecayCase("reject", (65,), SUPPORTED_G_MIN, "random")
    inputs = _make_decay_inputs(case)
    inputs["g"][3, 5, 7] = SUPPORTED_G_MIN - 0.5
    with pytest.raises(ValueError, match="elementwise >="):
        chunk_gdn2(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["g"],
            inputs["b"],
            inputs["w"],
            initial_state=inputs["initial_state"],
            output_final_state=True,
            cu_seqlens=inputs["cu_seqlens"],
            validate_inputs=True,
        )


# ---------------------------------------------------------------------------
# Independent pure-PyTorch tokenwise reference
# ---------------------------------------------------------------------------


def _expand_qk_heads(
    tensor: torch.Tensor,
    value_heads: int,
) -> torch.Tensor:
    """Expand query-owned channels to their value-head owners in FP32."""

    group_size = value_heads // tensor.shape[1]
    owner = torch.arange(
        value_heads,
        device=tensor.device,
    ).div(group_size, rounding_mode="floor")
    return tensor.index_select(1, owner).float()


@torch.inference_mode()
def tokenwise_gdn2_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate the GDN2 recurrence token by token using only PyTorch ops.

    The public recurrent state is accepted and returned in ``[N,Hv,V,K]``
    orientation. Accumulation and the returned reference output use FP32.
    """

    offsets = tuple(int(value) for value in cu_seqlens.detach().cpu().tolist())
    value_heads = v.shape[1]
    key_size = q.shape[-1]
    value_size = v.shape[-1]
    qh = _expand_qk_heads(q, value_heads)
    kh = _expand_qk_heads(k, value_heads)
    gh = _expand_qk_heads(g, value_heads)
    bh = _expand_qk_heads(b, value_heads)
    vf = v.float()
    wf = w.float()
    output = torch.empty_like(v, dtype=torch.float32)
    final_states: list[torch.Tensor] = []

    for sequence, (start, end) in enumerate(pairwise(offsets)):
        if initial_state is None:
            state = torch.zeros(
                value_heads,
                key_size,
                value_size,
                device=v.device,
                dtype=torch.float32,
            )
        else:
            state = initial_state[sequence].transpose(-1, -2).contiguous().clone()
        for token in range(start, end):
            decayed = state * gh[token].exp().unsqueeze(-1)
            erase_key = bh[token] * kh[token]
            erase_read = torch.einsum(
                "hk,hkv->hv",
                erase_key,
                decayed,
            )
            new_value = wf[token] * vf[token] - erase_read
            state = decayed + kh[token].unsqueeze(-1) * new_value.unsqueeze(-2)
            output[token] = scale * torch.einsum(
                "hk,hkv->hv",
                qh[token],
                state,
            )
        if output_final_state:
            final_states.append(
                state.transpose(-1, -2).contiguous(),
            )

    return (
        output,
        (torch.stack(final_states) if output_final_state else None),
    )


# ---------------------------------------------------------------------------
# Production serving contract tests
# ---------------------------------------------------------------------------

_OUT_RTOL = 0.015
_OUT_ATOL = 0.015
_ST_RTOL = 0.002
_ST_ATOL = 0.006


def _make_batch(
    lengths: tuple[int, ...],
    hq: int,
    hv: int,
    *,
    cu_dtype: torch.dtype = torch.int64,
    with_init: bool = True,
    seed: int = 20261224,
    normalize_qk: bool = False,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t_total = sum(lengths)
    q_f = torch.randn((t_total, hq, HEAD_SIZE), generator=gen)
    k_f = torch.randn((t_total, hq, HEAD_SIZE), generator=gen)
    if normalize_qk:
        q = F.normalize(q_f, dim=-1).to(torch.bfloat16).cuda()
        k = F.normalize(k_f, dim=-1).to(torch.bfloat16).cuda()
    else:
        q = (q_f * 0.05).to(torch.bfloat16).cuda()
        k = (k_f * 0.05).to(torch.bfloat16).cuda()
    v = (torch.randn((t_total, hv, VALUE_SIZE), generator=gen) * 0.1).to(torch.bfloat16).cuda()
    g = (-0.01 - 0.19 * torch.rand((t_total, hq, HEAD_SIZE), generator=gen)).to(torch.float32).cuda()
    b = torch.rand((t_total, hq, HEAD_SIZE), generator=gen).to(torch.bfloat16).cuda()
    w = torch.rand((t_total, hv, VALUE_SIZE), generator=gen).to(torch.bfloat16).cuda()
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    cu = torch.tensor(offsets, dtype=cu_dtype, device="cuda")
    init = (
        (torch.randn((len(lengths), hv, VALUE_SIZE, HEAD_SIZE), generator=gen) * 0.1).to(torch.float32).cuda()
        if with_init
        else None
    )
    return q, k, v, g, b, w, cu, init


@requires_sm90
@pytest.mark.parametrize(
    ("hq", "hv", "lengths"),
    [
        (2, 2, (17, 65)),
        (4, 8, (129,)),
        (4, 12, (192,)),
        (4, 16, (64, 33, 5)),
        (8, 16, (256,)),
        (8, 24, (65, 1, 130)),
        (8, 32, (70, 12)),
        (16, 32, (256,)),
        (16, 48, (192,)),
    ],
)
@torch.inference_mode()
def test_tp_sharded_head_counts(hq: int, hv: int, lengths: tuple[int, ...]) -> None:
    q, k, v, g, b, w, cu, init = _make_batch(lengths, hq, hv, cu_dtype=torch.int32)
    scale = HEAD_SIZE**-0.5
    ref_o, ref_s = tokenwise_gdn2_reference(
        q, k, v, g, b, w, cu_seqlens=cu.to(torch.int64), initial_state=init, output_final_state=True, scale=scale
    )
    out, st = chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True, scale=scale)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref_o.to(torch.bfloat16), rtol=_OUT_RTOL, atol=_OUT_ATOL)
    torch.testing.assert_close(st, ref_s, rtol=_ST_RTOL, atol=_ST_ATOL)


@requires_sm90
@torch.inference_mode()
def test_large_batch_n64_and_n128_int32_cu_seqlens() -> None:
    for n_seq, seed in ((64, 42), (128, 128)):
        lengths = tuple(1 + (i % 9) for i in range(n_seq))
        q, k, v, g, b, w, cu, init = _make_batch(lengths, 8, 16, cu_dtype=torch.int32, seed=seed)
        scale = HEAD_SIZE**-0.5
        ref_o, ref_s = tokenwise_gdn2_reference(
            q, k, v, g, b, w, cu_seqlens=cu.to(torch.int64), initial_state=init, output_final_state=True, scale=scale
        )
        out, st = chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True, scale=scale)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref_o.to(torch.bfloat16), rtol=_OUT_RTOL, atol=_OUT_ATOL)
        torch.testing.assert_close(st, ref_s, rtol=_ST_RTOL, atol=_ST_ATOL)


@requires_sm90
@torch.inference_mode()
def test_fused_qkv_strided_views() -> None:
    lengths = (73, 19)
    hq, hv = 4, 8
    q, k, v, g, b, w, cu, init = _make_batch(lengths, hq, hv, cu_dtype=torch.int32, seed=77)
    fused = torch.cat([q, k, b, v, w], dim=1)
    q_v = fused[:, 0:hq, :]
    k_v = fused[:, hq : 2 * hq, :]
    b_v = fused[:, 2 * hq : 3 * hq, :]
    v_v = fused[:, 3 * hq : 3 * hq + hv, :]
    w_v = fused[:, 3 * hq + hv : 3 * hq + 2 * hv, :]
    assert not q_v.is_contiguous() and not v_v.is_contiguous()

    ref_o, ref_s = chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True)
    out_v, st_v = chunk_gdn2(q_v, k_v, v_v, g, b_v, w_v, cu_seqlens=cu, initial_state=init, output_final_state=True)
    # Also verify first-turn prefill with strided views and initial_state=None
    ref_o0, ref_s0 = chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=None, output_final_state=True)
    out_v0, st_v0 = chunk_gdn2(q_v, k_v, v_v, g, b_v, w_v, cu_seqlens=cu, initial_state=None, output_final_state=True)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_v, ref_o, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(st_v, ref_s, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_v0, ref_o0, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(st_v0, ref_s0, rtol=1e-4, atol=1e-4)


@requires_sm90
@torch.inference_mode()
def test_paged_state_pool_inplace_and_mixed_fresh_sentinel() -> None:
    lengths = (65, 33, 17, 70)
    hq, hv = 8, 16
    q, k, v, g, b, w, cu, init = _make_batch(lengths, hq, hv, cu_dtype=torch.int32, seed=99)
    assert init is not None
    ref_init = init.clone()
    ref_init[1].zero_()
    ref_o, ref_s = tokenwise_gdn2_reference(
        q, k, v, g, b, w, cu_seqlens=cu.to(torch.int64), initial_state=ref_init, output_final_state=True, scale=HEAD_SIZE**-0.5
    )

    pool_size = 16
    pool = torch.full((pool_size, hv, VALUE_SIZE, HEAD_SIZE), 777.0, dtype=torch.float32, device="cuda")
    init_slots = [11, -1, 3, 14]
    final_slots = [11, 5, -1, 14]
    for seq_i, slot in enumerate(init_slots):
        if slot >= 0:
            pool[slot].copy_(init[seq_i])

    init_idx = torch.tensor(init_slots, dtype=torch.int32, device="cuda")
    final_idx = torch.tensor(final_slots, dtype=torch.int32, device="cuda")
    out, ret_pool = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu,
        initial_state=pool,
        output_final_state=True,
        output_state=pool,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        validate_inputs=True,
    )
    torch.cuda.synchronize()
    assert ret_pool is pool
    torch.testing.assert_close(out, ref_o.to(torch.bfloat16), rtol=_OUT_RTOL, atol=_OUT_ATOL)
    torch.testing.assert_close(pool[11], ref_s[0], rtol=_ST_RTOL, atol=_ST_ATOL)
    torch.testing.assert_close(pool[5], ref_s[1], rtol=_ST_RTOL, atol=_ST_ATOL)
    torch.testing.assert_close(pool[14], ref_s[3], rtol=_ST_RTOL, atol=_ST_ATOL)
    torch.testing.assert_close(pool[3], init[2], rtol=0, atol=0)
    assert bool((pool[0] == 777.0).all())


@requires_sm90
@pytest.mark.parametrize(
    ("reads", "writes"),
    [([0, 1], [1, 0]), ([0, 1], [2, 0]), ([0, 0], [0, 1])],
)
@torch.inference_mode()
def test_shared_pool_rejects_cross_sequence_writers(reads, writes) -> None:
    q, k, v, g, b, w, cu, init = _make_batch((1, 1), 2, 2)
    pool = torch.cat((init, torch.zeros_like(init)))
    before = pool.clone()
    with pytest.raises(ValueError, match="cross-sequence state slot conflict"):
        chunk_gdn2(
            q,
            k.zero_(),
            v,
            g.zero_(),
            b,
            w,
            cu_seqlens=cu,
            initial_state=pool,
            output_state=pool.view_as(pool),
            output_final_state=True,
            initial_state_indices=torch.tensor(reads, dtype=torch.int32, device="cuda"),
            final_state_indices=torch.tensor(writes, dtype=torch.int64, device="cuda"),
            validate_inputs=True,
        )
    assert torch.equal(pool, before)


@requires_sm90
@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize(("reads", "writes"), [([0, 1], [0, 1]), ([0, 0], [2, 3]), ([-1, 1], [0, -1])])
@torch.inference_mode()
def test_shared_pool_valid_slots(reads, writes, validate) -> None:
    q, k, v, g, b, w, cu, init = _make_batch((3, 5), 2, 2)
    pool = torch.cat((init, torch.zeros_like(init)))
    before = pool.clone()
    snapshot = torch.stack([before[s] if s >= 0 else torch.zeros_like(before[0]) for s in reads])
    ref_o, ref_s = tokenwise_gdn2_reference(
        q, k, v, g, b, w, cu_seqlens=cu, initial_state=snapshot, output_final_state=True, scale=HEAD_SIZE**-0.5
    )
    out, result = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu,
        initial_state=pool,
        output_state=pool,
        output_final_state=True,
        initial_state_indices=torch.tensor(reads, dtype=torch.int32, device="cuda"),
        final_state_indices=torch.tensor(writes, dtype=torch.int64, device="cuda"),
        validate_inputs=validate,
    )
    assert result.data_ptr() == pool.data_ptr()
    torch.testing.assert_close(out, ref_o.bfloat16(), rtol=_OUTPUT_RTOL, atol=_OUTPUT_ATOL)
    for slot in range(len(pool)):
        if slot in writes:
            torch.testing.assert_close(pool[slot], ref_s[writes.index(slot)], rtol=_STATE_RTOL, atol=_STATE_ATOL)
        else:
            assert torch.equal(pool[slot], before[slot])


@requires_sm90
@pytest.mark.parametrize(
    ("cu_dtype", "init_dtype", "final_dtype"),
    [(torch.int64, torch.int32, torch.int64), (torch.int32, torch.int32, torch.int64)],
)
@torch.inference_mode()
def test_warmup_mixed_paged_index_dtypes(cu_dtype, init_dtype, final_dtype) -> None:
    warmup_sm90_gdn2(
        num_q_heads=2,
        num_v_heads=4,
        paged_state=True,
        cu_seqlens_dtype=cu_dtype,
        initial_state_indices_dtype=init_dtype,
        final_state_indices_dtype=final_dtype,
        max_tokens=128,
    )
    before = set(_compiled)
    for lengths in ((32,), (128,), (65, 63)):
        q, k, v, g, b, w, cu, init = _make_batch(lengths, 2, 4, cu_dtype=cu_dtype)
        chunk_gdn2(
            q,
            k,
            v,
            g,
            b,
            w,
            cu_seqlens=cu,
            initial_state=init,
            output_state=init,
            output_final_state=True,
            initial_state_indices=torch.arange(len(lengths), device="cuda", dtype=init_dtype),
            final_state_indices=torch.arange(len(lengths), device="cuda", dtype=final_dtype),
            use_intracard_cp=False,
        )
    torch.cuda.synchronize()
    assert set(_compiled) == before


@requires_sm90
@torch.inference_mode()
def test_chunked_prefill_4x256_matches_single_1024() -> None:
    hq, hv = 8, 16
    q, k, v, g, b, w, cu_full, init = _make_batch((1024,), hq, hv, cu_dtype=torch.int32, seed=1234)
    full_o, full_s = chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu_full, initial_state=init, output_final_state=True)
    state = init.clone()
    outs = []
    cu_chunk = torch.tensor([0, 256], dtype=torch.int32, device="cuda")
    for start in range(0, 1024, 256):
        end = start + 256
        o_c, state = chunk_gdn2(
            q[start:end],
            k[start:end],
            v[start:end],
            g[start:end],
            b[start:end],
            w[start:end],
            cu_seqlens=cu_chunk,
            initial_state=state,
            output_final_state=True,
        )
        outs.append(o_c)
    torch.cuda.synchronize()
    chunked_o = torch.cat(outs, dim=0)
    torch.testing.assert_close(chunked_o, full_o, rtol=_OUT_RTOL, atol=_OUT_ATOL)
    torch.testing.assert_close(state, full_s, rtol=_ST_RTOL, atol=_ST_ATOL)


@requires_sm90
@torch.inference_mode()
def test_warmup_and_cuda_graph_100x_replay_single_and_packed() -> None:
    hq, hv = 4, 8
    warmup_sm90_gdn2(
        num_q_heads=hq,
        num_v_heads=hv,
        has_initial_state=True,
        output_final_state=True,
        paged_state=True,
        cu_seqlens_dtype=torch.int32,
        max_tokens=1024,
    )
    # Test both N=1 (single_seq fast path) and N=8 (packed varlen MetaKernel + K1 + K2 zero-host-sync!)
    for lengths, slots in (((128,), [2]), ((65, 17, 130, 5, 64, 33, 96, 12), [7, -1, 2, 5, -1, 0, 9, 4])):
        q, k, v, g, b, w, cu, init = _make_batch(lengths, hq, hv, cu_dtype=torch.int32, seed=555 + len(lengths))
        assert init is not None
        pool_in = torch.zeros((12, hv, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device="cuda")
        pool_out = torch.zeros_like(pool_in)
        for i, sl in enumerate(slots):
            if sl >= 0:
                pool_in[sl].copy_(init[i])
        init_idx = torch.tensor(slots, dtype=torch.int32, device="cuda")
        final_idx = torch.tensor([i for i in range(len(slots))], dtype=torch.int32, device="cuda")
        out_buf = torch.empty((sum(lengths), hv, VALUE_SIZE), dtype=torch.bfloat16, device="cuda")

        eager_o, eager_pool = chunk_gdn2(
            q,
            k,
            v,
            g,
            b,
            w,
            cu_seqlens=cu,
            initial_state=pool_in,
            output_final_state=True,
            output=out_buf.clone(),
            output_state=pool_out.clone(),
            initial_state_indices=init_idx,
            final_state_indices=final_idx,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            chunk_gdn2(
                q,
                k,
                v,
                g,
                b,
                w,
                cu_seqlens=cu,
                initial_state=pool_in,
                output_final_state=True,
                output=out_buf,
                output_state=pool_out,
                initial_state_indices=init_idx,
                final_state_indices=final_idx,
            )
            with torch.cuda.graph(graph, stream=stream):
                chunk_gdn2(
                    q,
                    k,
                    v,
                    g,
                    b,
                    w,
                    cu_seqlens=cu,
                    initial_state=pool_in,
                    output_final_state=True,
                    output=out_buf,
                    output_state=pool_out,
                    initial_state_indices=init_idx,
                    final_state_indices=final_idx,
                )
        stream.synchronize()
        for _ in range(100):
            out_buf.zero_()
            pool_out.zero_()
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_buf, eager_o)
        for i in range(len(slots)):
            assert torch.equal(pool_out[i], eager_pool[i])


@requires_sm90
@pytest.mark.parametrize(
    ("lengths", "force_cp", "cold"),
    [((128,), False, False), ((65, 17), False, False), ((97,), True, True), ((769,), True, False)],
)
@torch.inference_mode()
def test_graph_private_workspace_survives_clear_and_churn(lengths, force_cp, cold, monkeypatch) -> None:
    # Detect borrowing a warm slab even if the allocator never reuses its address.
    class TrackedCache(dict):
        def __getitem__(self, key):
            assert not torch.cuda.is_current_stream_capturing()
            return super().__getitem__(key)

        def get(self, key, default=None):
            assert not torch.cuda.is_current_stream_capturing()
            return super().get(key, default)

        def __setitem__(self, key, value):
            assert not torch.cuda.is_current_stream_capturing()
            super().__setitem__(key, value)

    for module, names in (
        (sm90_prefill, ("_WS_SLABS", "_WS_VIEWS", "_DUMMY_I32")),
        (cp_driver, ("_EYE_CACHE", "_ZERO_VW_CACHE", "_META_CACHE", "_AUX_STREAMS")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, TrackedCache())

    q, k, v, g, b, w, cu, init = _make_batch(lengths, 2, 4, seed=453, normalize_qk=True)

    def launch():
        return chunk_gdn2(
            q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True, use_intracard_cp=force_cp
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        ref_o, ref_s = launch()
        key = (q.device.index, stream.cuda_stream)
        size = sm90_prefill._WS_SLABS[key].numel()
        assert sm90_prefill._WS_VIEWS
        if force_cp:
            assert cp_driver._META_CACHE
        # Exercise a cold capture as well as captures with exact eager hits.
        if cold:
            sm90_prefill.clear_workspace()
        with torch.cuda.graph(graph, stream=stream):
            out, state = launch()
        if cold:
            assert not sm90_prefill._WS_SLABS and not sm90_prefill._WS_VIEWS
            assert not cp_driver._META_CACHE
        sm90_prefill.clear_workspace()
        assert not sm90_prefill._WS_SLABS and not sm90_prefill._WS_VIEWS
        assert not cp_driver._EYE_CACHE and not cp_driver._ZERO_VW_CACHE and not cp_driver._META_CACHE
        sentinel = torch.full((size,), 0xA5, device=q.device, dtype=torch.uint8)
        for _ in range(3):
            torch.empty_like(sentinel).fill_(0x5A)
            out.zero_()
            state.zero_()
            graph.replay()
            assert torch.equal(out, ref_o)
            assert torch.equal(state, ref_s)
            assert (sentinel == 0xA5).all()


@requires_sm90
@torch.inference_mode()
def test_intracard_cp_concurrent_cold_cache_and_growth() -> None:
    # Four chunks then thirteen: both the number and size of middle segments grow.
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    batches = [_make_batch((tokens,), 2, 4, seed=seed, normalize_qk=True) for tokens in (193, 769) for seed in (688, 689)]

    def launch(batch):
        q, k, v, g, b, w, cu, init = batch
        return chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True, use_intracard_cp=True)

    # Warm the compiled kernels, then exercise eager misses without a JIT delay.
    expected = [launch(batch) for batch in batches]
    torch.cuda.synchronize()
    sm90_prefill.clear_workspace()
    results = []
    for i, batch in enumerate(batches):
        with torch.cuda.stream(streams[i % 2]):
            results.append(launch(batch))
    for cache in (cp_driver._EYE_CACHE, cp_driver._ZERO_VW_CACHE, cp_driver._META_CACHE):
        assert {key[1] for key in cache} == {s.cuda_stream for s in streams}
    sm90_prefill.clear_workspace()
    torch.cuda.synchronize()
    for (out, state), (ref_o, ref_s) in zip(results, expected):
        assert torch.equal(out, ref_o)
        assert torch.equal(state, ref_s)


@requires_sm90
@torch.inference_mode()
def test_intracard_cp_force_and_auto_match_serial() -> None:
    # 1. Force CP with paged state pool on T=1024 (GVA2 TP4)
    hq, hv = 4, 8
    q, k, v, g, b, w, cu, init = _make_batch((1024,), hq, hv, cu_dtype=torch.int32, seed=888, normalize_qk=True)
    assert init is not None
    pool_ser = torch.zeros((4, hv, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device="cuda")
    pool_ser[2].copy_(init[0])
    pool_cp = pool_ser.clone()
    idx_in = torch.tensor([2], dtype=torch.int32, device="cuda")
    idx_out = torch.tensor([3], dtype=torch.int32, device="cuda")

    ser_o, _ = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu,
        initial_state=pool_ser,
        output_final_state=True,
        output_state=pool_ser,
        initial_state_indices=idx_in,
        final_state_indices=idx_out,
        use_intracard_cp=False,
    )
    cp_o, _ = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        cu_seqlens=cu,
        initial_state=pool_cp,
        output_final_state=True,
        output_state=pool_cp,
        initial_state_indices=idx_in,
        final_state_indices=idx_out,
        use_intracard_cp=True,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(cp_o, ser_o, rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(pool_cp[3], pool_ser[3], rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(pool_cp[2], init[0], rtol=0, atol=0)

    # 2. Auto CP on T=4096, TP4 (Hq=4, Hv=8) engages automatically and matches serial
    q4, k4, v4, g4, b4, w4, cu4, init4 = _make_batch((4096,), hq, hv, cu_dtype=torch.int32, seed=999, normalize_qk=True)
    ser4_o, ser4_s = chunk_gdn2(
        q4, k4, v4, g4, b4, w4, cu_seqlens=cu4, initial_state=init4, output_final_state=True, use_intracard_cp=False
    )
    auto4_o, auto4_s = chunk_gdn2(
        q4, k4, v4, g4, b4, w4, cu_seqlens=cu4, initial_state=init4, output_final_state=True, use_intracard_cp="auto"
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(auto4_o, ser4_o, rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(auto4_s, ser4_s, rtol=1e-2, atol=2e-3)


@requires_sm90
@torch.inference_mode()
def test_intracard_cp_error_contracts() -> None:
    q, k, v, g, b, w, cu_packed, _ = _make_batch((64, 64), 4, 8, cu_dtype=torch.int32, with_init=False)
    with pytest.raises(NotSplittableError):
        chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu_packed, use_intracard_cp=True)

    q1, k1, v1, g1, b1, w1, cu_short, _ = _make_batch((64,), 4, 8, cu_dtype=torch.int32, with_init=False)
    with pytest.raises(NotSplittableError):
        chunk_gdn2(q1, k1, v1, g1, b1, w1, cu_seqlens=cu_short, use_intracard_cp=True)

    with pytest.raises(ValueError, match="use_intracard_cp"):
        chunk_gdn2(q1, k1, v1, g1, b1, w1, cu_seqlens=cu_short, use_intracard_cp="bogus")  # type: ignore[arg-type]


@requires_sm90
@torch.inference_mode()
def test_multi_stream_concurrent_execution() -> None:
    # Two independent CUDA streams executing distinct packed MHA / GVA2 / Qwen3.5 3:1 GVA
    # workloads concurrently must maintain isolated per-stream workspace slabs and match
    # sequential reference runs bitwise.
    b1 = _make_batch((129, 64, 33), 8, 16, cu_dtype=torch.int32, seed=401)
    b2 = _make_batch((97, 130, 65), 8, 24, cu_dtype=torch.int32, seed=402)
    ref1_o, ref1_s = chunk_gdn2(
        b1[0],
        b1[1],
        b1[2],
        b1[3],
        b1[4],
        b1[5],
        cu_seqlens=b1[6],
        initial_state=b1[7],
        output_final_state=True,
    )
    ref2_o, ref2_s = chunk_gdn2(
        b2[0],
        b2[1],
        b2[2],
        b2[3],
        b2[4],
        b2[5],
        cu_seqlens=b2[6],
        initial_state=b2[7],
        output_final_state=True,
    )
    torch.cuda.synchronize()

    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    with torch.cuda.stream(s1):
        out1_o, out1_s = chunk_gdn2(
            b1[0],
            b1[1],
            b1[2],
            b1[3],
            b1[4],
            b1[5],
            cu_seqlens=b1[6],
            initial_state=b1[7],
            output_final_state=True,
        )
    with torch.cuda.stream(s2):
        out2_o, out2_s = chunk_gdn2(
            b2[0],
            b2[1],
            b2[2],
            b2[3],
            b2[4],
            b2[5],
            cu_seqlens=b2[6],
            initial_state=b2[7],
            output_final_state=True,
        )
    torch.cuda.synchronize()
    assert torch.equal(out1_o, ref1_o)
    assert torch.equal(out1_s, ref1_s)
    assert torch.equal(out2_o, ref2_o)
    assert torch.equal(out2_s, ref2_s)


@requires_sm90
@torch.inference_mode()
def test_workspace_view_cache_bounded_and_clearable() -> None:
    q, k, v, g, b, w, cu, init = _make_batch((128,), 4, 8, cu_dtype=torch.int32, seed=501)
    ref_o, ref_s = chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True)
    torch.cuda.synchronize()
    assert len(sm90_prefill._WS_SLABS) >= 1
    assert len(sm90_prefill._WS_VIEWS) >= 1
    assert len(sm90_prefill._WS_VIEWS) <= 4096

    sm90_prefill.clear_workspace()
    assert len(sm90_prefill._WS_SLABS) == 0
    assert len(sm90_prefill._WS_VIEWS) == 0

    out_o, out_s = chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True)
    torch.cuda.synchronize()
    assert torch.equal(out_o, ref_o)
    assert torch.equal(out_s, ref_s)


@requires_sm90
@torch.inference_mode()
def test_workspace_slab_growth_releases_stale_views() -> None:
    """Replacing a stream's eager slab must evict views backed by the old slab."""
    sm90_prefill.clear_workspace()
    s_grow = torch.cuda.Stream()
    s_other = torch.cuda.Stream()
    dev = torch.device("cuda", torch.cuda.current_device())
    key_grow = (dev.index, s_grow.cuda_stream)
    key_other = (dev.index, s_other.cuda_stream)

    # Seed an unrelated stream so we also verify growth eviction is stream-scoped.
    with torch.cuda.stream(s_other):
        sm90_prefill._slice_workspace(dev, s_other.cuda_stream, 2, 4, 1, need_meta=False)
    other_ptr = sm90_prefill._WS_SLABS[key_other].untyped_storage().data_ptr()

    prev_bytes = 0
    for total_chunks in (1, 2, 4, 8, 12):
        with torch.cuda.stream(s_grow):
            sm90_prefill._slice_workspace(dev, s_grow.cuda_stream, total_chunks, 4, 1, need_meta=False)
        slab = sm90_prefill._WS_SLABS[key_grow]
        assert slab.numel() > prev_bytes
        prev_bytes = slab.numel()

        live_ptrs = {slab.untyped_storage().data_ptr()}
        grow_views = [entry for k, entry in sm90_prefill._WS_VIEWS.items() if k[:2] == key_grow]
        assert len(grow_views) == 1
        for _, ws, meta in grow_views:
            for tensor in ws:
                live_ptrs.add(tensor.untyped_storage().data_ptr())
            if meta is not None:
                for tensor in meta:
                    live_ptrs.add(tensor.untyped_storage().data_ptr())
        assert len(live_ptrs) == 1
        assert sm90_prefill._WS_SLABS[key_other].untyped_storage().data_ptr() == other_ptr
        assert any(k[:2] == key_other for k in sm90_prefill._WS_VIEWS)


@requires_sm90
@torch.inference_mode()
def test_same_stream_multithreaded_submission_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two host threads submitting to one explicit CUDA stream must not overwrite each other's factors."""
    batch_a = _make_batch((128,), 4, 8, cu_dtype=torch.int32, seed=701, normalize_qk=True)
    batch_b = _make_batch((128,), 4, 8, cu_dtype=torch.int32, seed=702, normalize_qk=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def _run(batch):
        q, k, v, g, b, w, cu, init = batch
        return chunk_gdn2(q, k, v, g, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True)

    # Warm kernels and compute serial references on the same stream.
    with torch.cuda.stream(stream):
        ref_a_o, ref_a_s = _run(batch_a)
        ref_b_o, ref_b_s = _run(batch_b)
    torch.cuda.synchronize()
    assert not torch.equal(ref_a_o, ref_b_o)

    a_after_k1 = threading.Event()
    b_finished = threading.Event()
    b_overlapped_a = False
    first_k1_hooked = False
    hook_lock = threading.Lock()
    orig_compile_k1 = sm90_prefill._compile_k1

    def _wrapped_compile_k1(*args, **kwargs):
        real_k1 = orig_compile_k1(*args, **kwargs)

        def _k1_with_interleave(*k1_args, **k1_kwargs):
            nonlocal first_k1_hooked, b_overlapped_a
            real_k1(*k1_args, **k1_kwargs)
            is_first = False
            with hook_lock:
                if not first_k1_hooked:
                    first_k1_hooked = True
                    is_first = True
            if is_first:
                a_after_k1.set()
                # Without per-stream submission locking, Thread B runs K1+K2
                # here and overwrites the shared slab before Thread A runs K2.
                if b_finished.wait(timeout=0.2):
                    b_overlapped_a = True

        return _k1_with_interleave

    monkeypatch.setattr(sm90_prefill, "_compile_k1", _wrapped_compile_k1)

    results: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    errors: list[BaseException] = []

    def _worker_a() -> None:
        try:
            with torch.inference_mode(), torch.cuda.stream(stream):
                results["a"] = _run(batch_a)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
            a_after_k1.set()

    def _worker_b() -> None:
        try:
            assert a_after_k1.wait(timeout=5.0)
            with torch.inference_mode(), torch.cuda.stream(stream):
                results["b"] = _run(batch_b)
            b_finished.set()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
            b_finished.set()

    t_a = threading.Thread(target=_worker_a)
    t_b = threading.Thread(target=_worker_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=15.0)
    t_b.join(timeout=15.0)
    assert not t_a.is_alive() and not t_b.is_alive()
    assert not errors, errors
    torch.cuda.synchronize()

    assert not b_overlapped_a
    assert torch.equal(results["a"][0], ref_a_o)
    assert torch.equal(results["a"][1], ref_a_s)
    assert torch.equal(results["b"][0], ref_b_o)
    assert torch.equal(results["b"][1], ref_b_s)


@requires_sm90
@torch.inference_mode()
def test_numerical_stability_extreme_decays_and_zeros() -> None:
    # 1. Extreme negative decay (g = -50.0 -> full decay to 0 without NaN/Inf)
    q, k, v, g, b, w, cu, init = _make_batch((128, 65), 4, 8, cu_dtype=torch.int32, seed=601)
    g_ext = torch.full_like(g, -50.0)
    o_ext, s_ext = chunk_gdn2(q, k, v, g_ext, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True)
    torch.cuda.synchronize()
    assert torch.isfinite(o_ext).all()
    assert torch.isfinite(s_ext).all()

    # 2. Zero decay (g = 0.0 -> pure delta rule without decay)
    g_zero = torch.zeros_like(g)
    o_z, s_z = chunk_gdn2(q, k, v, g_zero, b, w, cu_seqlens=cu, initial_state=init, output_final_state=True)
    torch.cuda.synchronize()
    assert torch.isfinite(o_z).all()
    assert torch.isfinite(s_z).all()

    # 3. All-zero inputs produce exact zeros
    o_0, s_0 = chunk_gdn2(
        torch.zeros_like(q),
        torch.zeros_like(k),
        torch.zeros_like(v),
        g_zero,
        torch.zeros_like(b),
        torch.zeros_like(w),
        cu_seqlens=cu,
        initial_state=torch.zeros_like(init),
        output_final_state=True,
    )
    torch.cuda.synchronize()
    assert (o_0 == 0).all()
    assert (s_0 == 0).all()
