# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run on one GPU or with torchrun --standalone --nproc-per-node=8 -m pytest."""

import os

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("triton")


def _recurrent(q, k, v, g, beta, lengths):
    repeats = v.size(2) // k.size(2)
    q, k = (x.repeat_interleave(repeats, dim=2) for x in (q, k))
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    output = []
    offset = 0
    for length in lengths:
        state = k.new_zeros(1, k.size(2), k.size(3), v.size(3))
        for t in range(offset, offset + length):
            key = k[:, t, :, :, None]
            state = state * g[:, t, :, :, None].exp()
            residual = v[:, t] - (key * state).sum(-2)
            state = state + key * (beta[:, t, :, None] * residual).unsqueeze(-2)
            output.append((q[:, t, :, :, None] * state).sum(-2) * q.size(-1) ** -0.5)
        offset += length
    return torch.stack(output, dim=1)


@pytest.fixture(scope="module")
def cp_group():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if world == 1:
        yield None
        return
    dist.init_process_group("nccl")
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.kda_fast_norecomp
@pytest.mark.parametrize("value_heads", [1, 2])
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_packed_training_against_recurrence(value_heads, disable_recompute, cp_group):
    from cula.kda import chunk_kda
    from cula.kda.cp import build_cp_context

    world = dist.get_world_size(cp_group) if cp_group is not None else 1
    rank = dist.get_rank(cp_group) if cp_group is not None else 0
    torch.manual_seed(2026)
    tokens = world * 64
    lengths = [tokens // 2 + 5, tokens // 2 - 5]
    offsets = torch.tensor([0, lengths[0], tokens], dtype=torch.int32)
    cu = offsets.cuda()
    shape = (1, tokens, 1, 128)
    q, k = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    shape = (1, tokens, value_heads, 128)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
    g = torch.rand(shape, device="cuda") * -0.04
    beta = torch.rand(shape[:-1], device="cuda")
    dout = torch.randn_like(v)
    ref_inputs = [x.requires_grad_() for x in (q, k, v, g, beta)]
    expected = _recurrent(*ref_inputs, lengths)
    expected.backward(dout.float())
    region = slice(rank * 64, (rank + 1) * 64)
    inputs = [x[:, region].detach().contiguous().requires_grad_() for x in ref_inputs]
    context = build_cp_context(cu, cp_group, cu_seqlens_cpu=offsets) if cp_group is not None else None
    out, _ = chunk_kda(
        *inputs, cu_seqlens=cu, cu_seqlens_cpu=offsets, cp_context=context, safe_gate=True, disable_recompute=disable_recompute
    )
    out.backward(dout[:, region].contiguous())
    for name, actual, ref in zip(
        ("output", "dq", "dk", "dv", "dg", "dbeta"),
        [out, *(x.grad for x in inputs)],
        [expected, *(x.grad for x in ref_inputs)],
        strict=True,
    ):
        target = ref[:, region].float()
        error = (actual.float() - target).norm() / target.norm().clamp_min(1e-12)
        assert error < 0.05, (rank, name, error.item())


def test_public_helpers_without_external_fla():
    import subprocess
    import sys
    import textwrap

    # A fresh interpreter also catches accidental imports when CI has FLA installed.
    program = textwrap.dedent("""
        import sys

        class BlockFLA:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition('.')[0] == 'fla':
                    raise AssertionError(f"unexpected runtime dependency: {fullname}")

        sys.meta_path.insert(0, BlockFLA())
        from cula.kda import chunk_kda
        from cula.kda.cp import FLACPContext, build_cp_context, expand_h0, prepare_chunk_indices
        import torch
        cu = torch.tensor([0, 65, 68], dtype=torch.int32)
        indices = prepare_chunk_indices(cu, 64, cu_seqlens_cpu=cu)
        assert indices.tolist() == [[0, 0], [0, 1], [1, 0]]
        ctx = FLACPContext(cu_seqlens=cu, cu_seqlens_cpu=cu)
        state = torch.ones(1, 1, 2, 2)
        expanded = expand_h0(state, context=ctx)
        assert torch.equal(expanded, torch.cat([state, torch.zeros_like(state)]))
    """)
    subprocess.run([sys.executable, "-c", program], check=True)
