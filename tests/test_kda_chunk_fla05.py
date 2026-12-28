# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import inspect

import pytest
import torch

pytest.importorskip("fla")

from fla.ops.kda.chunk import chunk_kda as fla_chunk_kda

from cula.kda import chunk_kda as cula_chunk_kda

pytestmark = [
    pytest.mark.cula_fast,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(
        not {"state_v_first", "transpose_state_layout"}.intersection(inspect.signature(fla_chunk_kda).parameters),
        reason="reference lacks transposed state support",
    ),
]


def _run(fn, *, allow_neg_eigval: bool):
    torch.manual_seed(42)
    q = torch.randn(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    g = (-torch.rand(1, 64, 1, 128, device="cuda", dtype=torch.float32) * 0.02).requires_grad_()
    beta = torch.randn(1, 64, 1, device="cuda", dtype=torch.float32, requires_grad=True)
    state = (torch.randn(1, 1, 128, 128, device="cuda", dtype=torch.float32) * 0.01).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.randn_like(state)

    # The PyPI 0.5.0 release predates the fused beta API and the layout rename.
    params = inspect.signature(fn).parameters
    options = {"state_v_first" if "state_v_first" in params else "transpose_state_layout": True}
    if "use_beta_sigmoid_in_kernel" in params:
        options.update(use_beta_sigmoid_in_kernel=True, allow_neg_eigval=allow_neg_eigval)
        beta_input = beta
    else:
        beta_input = beta.sigmoid() * (2.0 if allow_neg_eigval else 1.0)
    o, ht = fn(
        q,
        k,
        v,
        g,
        beta_input,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        safe_gate=True,
        **options,
    )
    torch.autograd.backward((o, ht), (do, dht))
    torch.cuda.synchronize()
    return o, ht, q.grad, k.grad, v.grad, g.grad, beta.grad, state.grad


def _relative_rmse(actual: torch.Tensor, expected: torch.Tensor) -> float:
    error = (actual.float() - expected.float()).square().mean().sqrt()
    reference_rms = expected.float().square().mean().sqrt()
    return (error / reference_rms.clamp_min(1e-12)).item()


@pytest.mark.parametrize("allow_neg_eigval", [False, True], ids=["sigmoid", "two_sigmoid"])
def test_fla_05_beta_and_state_options_match_baseline(allow_neg_eigval):
    reference = _run(fla_chunk_kda, allow_neg_eigval=allow_neg_eigval)
    actual = _run(cula_chunk_kda, allow_neg_eigval=allow_neg_eigval)

    # SM90 is bitwise for o/dv and nearly bitwise for states, while SM100 uses
    # a different accumulation order. Keep the same error budgets as the
    # existing SM100 KDA training baseline.
    limits = (5e-3, 5e-3, 8e-3, 8e-3, 8e-3, 2e-2, 2e-2, 8e-3)
    errors = tuple(_relative_rmse(got, ref) for got, ref in zip(actual, reference))
    assert all(error <= limit for error, limit in zip(errors, limits)), (errors, limits)
