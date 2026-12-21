# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for the optional kda-training extra."""

from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
import torch.nn.functional as F

try:
    enabled = version("fla-core") == "0.6.2"
except PackageNotFoundError:
    enabled = False

pytestmark = pytest.mark.skipif(not enabled or not torch.cuda.is_available(), reason="requires kda-training and CUDA")


def test_packed_training():
    from fla.ops.kda.naive import naive_recurrent_kda

    from cula.kda.chunk_bwd import chunk_kda_bwd
    from cula.kda.chunk_fwd import chunk_kda_fwd
    from cula.kda.cp import prepare_chunk_indices

    torch.manual_seed(17)
    shape = (1, 97, 2, 128)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q, k = (F.normalize(torch.randn(shape, **opts), dim=-1) for _ in range(2))
    v, g, do = (torch.randn(shape, **opts) for _ in range(3))
    beta = torch.randn(shape[:-1], **opts).sigmoid()
    a = torch.zeros(2, device="cuda")
    bias = torch.randn(256, device="cuda") * 0.1
    cpu = torch.tensor([0, 27, 97], dtype=torch.int32)
    cu = cpu.cuda()
    indices = prepare_chunk_indices(cu.long(), 64, cpu.long()).int()
    assert indices.tolist() == [[0, 0], [1, 0], [1, 1]]
    args = dict(
        q=q,
        k=k,
        v=v,
        beta=beta,
        scale=0.125,
        initial_state=None,
        cu_seqlens=cu,
        cu_seqlens_cpu=cpu,
        chunk_indices=indices,
        chunk_size=64,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        A_log=a,
        dt_bias=bias,
        cp_context=None,
    )
    result = chunk_kda_fwd(g=g, output_final_state=False, **args)
    assert len(result) == 12 and result[-1] is None
    grads = chunk_kda_bwd(g_org=g, do=do, dht=None, Aqk=result[3], Akk=result[4], **args)
    dq, dk, dv, db, dg, _, da, dbias = grads

    # Reset the reference state at each packed document boundary.
    inputs = [x.float().requires_grad_() for x in (q, k, v, beta, g, a, bias)]
    qr, kr, vr, br, gr, ar, biasr = inputs
    gates = -5.0 * ((gr + biasr.view(2, 128)) * ar.exp()[:, None]).sigmoid()
    outputs = []
    for start, end in zip(cpu.tolist()[:-1], cpu.tolist()[1:], strict=True):
        xs = [x[:, start:end] for x in (qr, kr, vr, gates, br)]
        outputs.append(naive_recurrent_kda(*xs, scale=0.125)[0])
    ref = torch.cat(outputs, dim=1)
    expected = torch.autograd.grad(ref, inputs, do.float())
    for actual, target in zip((result[0], dq, dk, dv, db, dg, da, dbias), (ref, *expected), strict=True):
        assert actual.shape == target.shape
        error = (actual.float() - target).norm() / target.norm().clamp_min(1e-8)
        assert error < 0.04, error


def test_context_parallel_state():
    from cula.kda.cp import build_cp_context, expand_h0

    # Simulate rank 1 of a two-way split. The first local document continues
    # from rank 0, while the second must start from zero.
    cpu = torch.tensor([0, 173, 256], dtype=torch.int32)
    ctx = build_cp_context(cpu.cuda(), group=None, cu_seqlens_cpu=cpu, world_size=2, rank=1, conv1d_kernel_size=4)
    assert ctx.cu_seqlens_cpu.tolist() == [0, 45, 128]
    first = torch.ones(1, 2, 128, 128, device="cuda")
    full = expand_h0(first, context=ctx)
    torch.testing.assert_close(full, torch.cat([first, torch.zeros_like(first)]))
