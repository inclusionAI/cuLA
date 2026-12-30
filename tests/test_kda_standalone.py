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


@pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) < 2, reason="requires multiple GPUs"
)
@pytest.mark.distributed
@pytest.mark.kda_fast_norecomp
@pytest.mark.parametrize("disable_recompute", [False, True])
@pytest.mark.parametrize("split", ["even", "uneven", "fallback"])
def test_cp_head_exchange_matches_all_gather(cp_group, split, disable_recompute):
    from unittest.mock import patch

    from cula.kda import chunk_kda
    from cula.kda.cp import build_cp_context

    size = dist.get_world_size(cp_group)
    heads = {"even": size, "uneven": size + size // 2, "fallback": size - 1}[split]
    torch.manual_seed(2026 + dist.get_rank(cp_group))
    local = 256
    # Two crossing documents meet inside a rank. For four or more ranks
    # the first rank owns heads even though its document is entirely local.
    offsets = [0, local] if size >= 4 else [0]
    offsets.extend([size * local // 2 + 17, size * local])
    cpu = torch.tensor(offsets, dtype=torch.int32)
    cu = cpu.cuda()
    shape = (1, local, heads, 128)
    # Grouped Q/K heads must not determine the exchange split.
    qk_heads = 1 if split == "uneven" else heads
    q, k = (torch.randn(1, local, qk_heads, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    v, dout = (torch.randn(shape, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    g = torch.rand(shape, device="cuda") * -0.04
    beta = torch.randn(shape[:-1], device="cuda")
    inputs = [t.requires_grad_() for t in (q, k, v, g, beta)]

    def step(exchange):
        ctx = build_cp_context(cu, cp_group, cu_seqlens_cpu=cpu, head_exchange=exchange)
        out, _ = chunk_kda(
            *inputs,
            cp_context=ctx,
            use_qk_l2norm_in_kernel=True,
            safe_gate=True,
            use_beta_sigmoid_in_kernel=True,
            disable_recompute=disable_recompute,
        )
        return out, *torch.autograd.grad(out, inputs, dout)

    expected = step(False)
    with (
        patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange,
        patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
    ):
        actual = step(True)
    assert (exchange.call_count, gather.call_count) == ((0, 2) if heads < size else (4, 0))
    for name, a, b in zip(("out", "dq", "dk", "dv", "dg", "dbeta"), actual, expected, strict=True):
        assert torch.isfinite(a).all(), name
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), name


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gate_bias_reduction_preserves_fp32_cancellation():
    from cula._vendor.fla.ops.kda.gate import kda_gate_bwd

    g = torch.zeros(1, 2, 1, 128, dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(128, device=g.device)
    dy = torch.full_like(g, -2, dtype=torch.float32)
    dy[:, 1] = 2.006
    dg, dA, dbias = kda_gate_bwd(g, bias[:1], bias, dy)
    # At g = A_log = bias = 0, the derivative is -sigmoid(0) = -0.5.
    expected = -0.5 * dy
    torch.testing.assert_close(dA, -torch.log(torch.tensor([2.0], device=g.device)) * dy.sum(), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(dg, expected.bfloat16())
    torch.testing.assert_close(dbias, expected.sum((0, 1, 2)), rtol=1e-4, atol=1e-7)


@pytest.mark.kda_slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("head_first", [True, False])
def test_packed_cumsum_beyond_int32(head_first):
    from cula._vendor.fla.ops.utils.cumsum import chunk_local_cumsum_vector

    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("requires space for two 4 GiB tensors")
    # Target just the first chunk of the second sequence, whose base is 2**31 elements.
    start, heads, width, chunk_size = 262144, 64, 128, 64
    shape = (1, heads, start + chunk_size, width) if head_first else (1, start + chunk_size, heads, width)
    gates = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    offsets = torch.tensor([0, start, start + chunk_size], device=gates.device, dtype=torch.int32)
    indices = torch.tensor([[1, 0]], device=gates.device, dtype=torch.int32)
    tail = (heads, chunk_size, width) if head_first else (chunk_size, heads, width)
    gates.flatten()[2**31 :].fill_(1)
    result = chunk_local_cumsum_vector(
        gates, chunk_size, cu_seqlens=offsets, chunk_indices=indices, head_first=head_first, output_dtype=gates.dtype
    )
    actual = result.flatten()[2**31 :].view(tail)
    expected = torch.ones_like(actual).cumsum(1 if head_first else 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.kda_slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_recurrent_state_beyond_int32():
    from cula._vendor.fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h

    if torch.cuda.mem_get_info()[0] < 26 * 1024**3:
        pytest.skip("large state test requires 26 GiB free")
    # The last sequence starts at element 2**31. With zero inputs the
    # recurrence and its state gradient must both be the identity.
    x = torch.zeros(2049, 1, 64, 128, device="cuda", dtype=torch.bfloat16)
    state = torch.zeros(2049, 64, 128, 128, device=x.device, dtype=torch.float32)
    state[-1].fill_(1.0)
    h, v, ht = chunk_gated_delta_rule_fwd_h(x, x, x, initial_state=state, output_final_state=True)
    torch.testing.assert_close(ht[-1], state[-1], rtol=0, atol=0)
    del h, v, ht
    _, dh0, _ = chunk_gated_delta_rule_bwd_dhu(x, x, x, x, x, h0=state, dht=state, scale=1.0)
    torch.testing.assert_close(dh0[-1], state[-1], rtol=0, atol=0)


@pytest.mark.kda_slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_recompute_last_gate_beyond_int32():
    from cula._vendor.fla.ops.kda.wy_fast import recompute_w_u_fwd

    if torch.cuda.mem_get_info()[0] < 32 * 1024**3:
        pytest.skip("long sequence recomputation requires 32 GiB free")
    # Use a single sequence so the final chunk's local index alone exceeds
    # signed 32-bit addressing after multiplication by the token stride.
    start, heads, width, chunk_size = 262144, 64, 128, 64
    tokens = start + chunk_size
    x = torch.empty(1, tokens, heads, width, dtype=torch.bfloat16, device="cuda")
    gate = torch.empty_like(x, dtype=torch.float32)
    beta = x.new_empty((1, tokens, heads))
    a = x.new_empty((1, tokens, heads, chunk_size))
    x[:, start:].fill_(1)
    beta[:, start:].fill_(1)
    a[:, start:].zero_()
    gate[:, start:].zero_()
    gate[:, -1].fill_(-1)
    offsets = torch.tensor([0, tokens], device=x.device, dtype=torch.int32)
    indices = torch.tensor([[0, start // chunk_size]], device=x.device, dtype=torch.int32)
    _, _, _, kg = recompute_w_u_fwd(x, x, beta, a, gate, cu_seqlens=offsets, chunk_indices=indices)
    expected = torch.full_like(x[:, start:], 0.5)
    expected[:, -1].fill_(1)
    torch.testing.assert_close(kg[:, start:], expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("tokens", "packed"), [(63, False), (256, False), (63, True)])
def test_inference_then_training(tokens, packed):
    from cula.kda import chunk_kda

    torch.manual_seed(2026)
    shape = (1, tokens, 1, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
    g = torch.rand(shape, device="cuda") * -0.04
    beta = torch.rand(shape[:-1], device="cuda")
    cu = torch.tensor([0, 31, tokens], device="cuda", dtype=torch.int32) if packed else None
    with torch.inference_mode():
        expected, _, states = chunk_kda(q, k, v, g, beta, cu_seqlens=cu, safe_gate=True, return_intermediate_states=True)
        del states

    inputs = [x.requires_grad_() for x in (q, k, v, g, beta)]
    out, _ = chunk_kda(*inputs, cu_seqlens=cu, safe_gate=True, disable_recompute=True)
    torch.testing.assert_close(out, expected)
    out.backward(torch.randn_like(out))
    for x in inputs:
        assert torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_offsets_are_stream_local():
    from cula._vendor.fla.ops.utils.index import prepare_chunk_offsets

    cu = torch.tensor([0, 31, 128], device="cuda", dtype=torch.int32)
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (a, b):
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(a):
        first = prepare_chunk_offsets(cu, 64)
        assert prepare_chunk_offsets(cu, 64) is first
    with torch.cuda.stream(b):
        second = prepare_chunk_offsets(cu, 64)
        assert second is not first
        assert second.tolist() == [0, 1, 3]
    a.synchronize()
