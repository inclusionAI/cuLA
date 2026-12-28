# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention single-token decode tests (run on SM80-family GPUs)."""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import pytest
import torch

from cula.lightning import lightning_attn_fwd
from cula.ops.lightning.decode import _get_decode_cache, linear_attention_decode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="SM80-family CUDA device required",
)

D = 128


def _torch_la_decode_ref(q, k, v, state_bhk, decay_scales, scale):
    """Pure PyTorch reference for single-token decode (state in BHKV layout)."""
    B, H, _ = q.shape
    HV = v.shape[1]
    group = HV // H
    if group > 1:
        q = q.repeat_interleave(group, dim=1)
        k = k.repeat_interleave(group, dim=1)
    if decay_scales.shape[0] == H and HV != H:
        decay_scales = decay_scales.repeat_interleave(group)
    q_f, k_f, v_f = q.float() * scale, k.float(), v.float()
    decay = torch.exp(-decay_scales).view(1, HV, 1, 1)
    state_new = state_bhk * decay + k_f.unsqueeze(-1) * v_f.unsqueeze(-2)
    out = torch.einsum("bhk,bhkv->bhv", q_f, state_new)
    return out.to(torch.bfloat16), state_new


def _run_decode(q, k, v, state_bhk, decay_scales, scale, offsets=None, pool_slots=None):
    B, H, _ = q.shape
    HV = v.shape[1]
    if offsets is None:
        offsets = torch.arange(B, device=q.device, dtype=torch.int32)
    slots = pool_slots if pool_slots is not None else B
    state_pool = torch.zeros(slots, HV, D, D, device=q.device, dtype=torch.float32)
    for b in range(B):
        state_pool[offsets[b]] = state_bhk[b].transpose(-1, -2)
    out = torch.zeros(B, HV, D, device=q.device, dtype=torch.bfloat16)
    linear_attention_decode(
        q,
        k,
        v,
        state_pool.reshape(slots * HV, D, D),
        out,
        softmax_scale=scale,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=offsets,
        decay_scales=decay_scales,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )
    state_out = torch.stack([state_pool[offsets[b]].transpose(-1, -2) for b in range(B)], dim=0)
    return out, state_out.contiguous()


def _make_inputs(B, H, HV=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    HV = H if HV is None else HV
    q = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(B, HV, D, device="cuda", dtype=torch.bfloat16, generator=g)
    state = torch.randn(B, HV, D, D, device="cuda", dtype=torch.float32, generator=g) * 0.01
    return q, k, v, state


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_sm80_decode_matches_reference(batch: int) -> None:
    H = 8
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _make_inputs(batch, H)
    o_ref, s_ref = _torch_la_decode_ref(q, k, v, state, decay, scale)
    o_got, s_got = _run_decode(q, k, v, state, decay, scale)
    out_rel = ((o_got.float() - o_ref.float()).pow(2).mean().sqrt() / o_ref.float().abs().max()).item()
    state_rel = ((s_got - s_ref).pow(2).mean().sqrt() / s_ref.abs().max()).item()
    assert out_rel < 0.01, f"output rel RMSE {out_rel}"
    assert state_rel < 0.001, f"state rel RMSE {state_rel}"


@pytest.mark.parametrize("decay_space", ["qk", "value"])
def test_sm80_decode_gva_and_pool_offsets(decay_space: str) -> None:
    B, H, HV = 3, 8, 16
    scale = D**-0.5
    decay_hv = 0.5 * torch.arange(HV, device="cuda", dtype=torch.float32) / HV
    decay = decay_hv[::2] if decay_space == "qk" else decay_hv
    q, k, v, state = _make_inputs(B, H, HV=HV)
    offsets = torch.tensor([4, 1, 2], device="cuda", dtype=torch.int32)
    o_ref, s_ref = _torch_la_decode_ref(q, k, v, state, decay, scale)
    o_got, s_got = _run_decode(q, k, v, state, decay, scale, offsets=offsets, pool_slots=5)
    out_rel = ((o_got.float() - o_ref.float()).pow(2).mean().sqrt() / o_ref.float().abs().max()).item()
    state_rel = ((s_got - s_ref).pow(2).mean().sqrt() / s_ref.abs().max()).item()
    assert out_rel < 0.01, f"GVA output rel RMSE {out_rel}"
    assert state_rel < 0.001, f"GVA state rel RMSE {state_rel}"


def test_sm80_decode_zero_state_and_zero_decay() -> None:
    B, H = 2, 4
    scale = D**-0.5
    q, k, v, state = _make_inputs(B, H)
    zero_state = torch.zeros_like(state)
    decay = 0.3 * torch.ones(H, device="cuda", dtype=torch.float32)
    o_ref, s_ref = _torch_la_decode_ref(q, k, v, zero_state, decay, scale)
    o_got, s_got = _run_decode(q, k, v, zero_state, decay, scale)
    assert ((o_got.float() - o_ref.float()).pow(2).mean().sqrt() / o_ref.float().abs().max()).item() < 0.01
    assert ((s_got - s_ref).pow(2).mean().sqrt() / s_ref.abs().max()).item() < 0.001


def test_sm80_decode_rejects_out_overlapping_q_or_k() -> None:
    H = 4
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _make_inputs(2, H)
    state_pool = state.permute(0, 1, 3, 2).contiguous().reshape(-1, D, D)
    offsets = torch.arange(2, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap"):
        linear_attention_decode(
            q,
            k,
            v,
            state_pool,
            q,
            softmax_scale=scale,
            stride_q=0,
            stride_k=0,
            stride_v=0,
            stride_s=0,
            stride_o=0,
            s_offsets=offsets,
            decay_scales=decay,
            HEAD_DIM=D,
            K_SPLIT_DIM=D,
            V_SPLIT_DIM=D,
        )


def test_sm80_prefill_to_decode_state_continuity() -> None:
    import importlib.util

    if importlib.util.find_spec("cula.ops.lightning.prefill_sm80") is None:
        pytest.skip("SM80 prefill backend is not present in this branch")
    B, T, H, HV = 1, 70, 4, 4
    scale = D**-0.5
    decay = 0.2 * torch.rand(HV, device="cuda", dtype=torch.float32) + 0.05
    g = torch.Generator(device="cuda").manual_seed(3)
    q_pre = torch.randn(B, T, H, D, device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    k_pre = torch.randn(B, T, H, D, device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    v_pre = torch.randn(B, T, HV, D, device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    _, final_state = lightning_attn_fwd(q_pre, k_pre, v_pre, decay, output_final_state=True)
    q, k, v, _ = _make_inputs(B, H, HV=HV, seed=7)
    state_bhk = final_state.transpose(-1, -2).contiguous()
    o_ref, _ = _torch_la_decode_ref(q, k, v, state_bhk, decay, scale)
    o_got, _ = _run_decode(q, k, v, state_bhk, decay, scale)
    out_rel = ((o_got.float() - o_ref.float()).pow(2).mean().sqrt() / o_ref.float().abs().max()).item()
    assert out_rel < 0.01, f"prefill->decode output rel RMSE {out_rel}"


def test_sm80_decode_compiled_handle_matches_wrapper() -> None:
    B, H = 2, 4
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _make_inputs(B, H, seed=13)
    state_w = state.permute(0, 1, 3, 2).contiguous().clone().reshape(B * H, D, D)
    out_w = torch.zeros(B, H, D, device="cuda", dtype=torch.bfloat16)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    linear_attention_decode(
        q,
        k,
        v,
        state_w,
        out_w,
        softmax_scale=scale,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=offsets,
        decay_scales=decay,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )
    cache = _get_decode_cache(q, k, v, state_w, scale)
    assert "compiled" in cache
    # A warm compact kernel must not be reused for a different layout or dtype.
    packed = torch.stack((q, k, v), dim=1).unbind(1)
    for inputs in (packed, (q.float(), k.float(), v.float())):
        other = _get_decode_cache(*inputs, state_w, scale)
        assert other.get("compiled") is not cache["compiled"]
        assert other is _get_decode_cache(*inputs, state_w, scale)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    state_h = state.permute(0, 1, 3, 2).contiguous().clone().reshape(B * H, D, D)
    out_h = torch.zeros_like(out_w)
    cache["compiled"](state_h, decay, q, k, v, out_h, offsets, stream)
    torch.cuda.synchronize()
    assert torch.equal(out_h, out_w)
    assert torch.equal(state_h, state_w)


@pytest.mark.parametrize("layout", ["contiguous_bf16", "packed_bf16", "fp32"])
@pytest.mark.parametrize("batch", [3, 33])
def test_sm80_decode_skips_invalid_pool_offsets(layout: str, batch: int) -> None:
    B, H = batch, 4
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, _ = _make_inputs(B, H, seed=21)
    if layout == "packed_bf16":
        q, k, v = torch.stack((q, k, v), dim=1).unbind(1)
    elif layout == "fp32":
        q, k, v = q.float(), k.float(), v.float()
    dtype = q.dtype
    slots = 2
    sentinel = 7.0
    state_pool = torch.full((slots, H, D, D), sentinel, device="cuda", dtype=torch.float32)
    state_pool[0].zero_()
    pool_before = state_pool.clone()
    out_sentinel = 3.0
    out = torch.full((B, H, D), out_sentinel, device="cuda", dtype=dtype)
    offsets = torch.tensor([0] + [-1, slots] * ((B - 1) // 2) + ([0] if B % 2 == 0 else []), device="cuda", dtype=torch.int32)
    assert offsets.shape == (B,)
    linear_attention_decode(
        q,
        k,
        v,
        state_pool.reshape(slots * H, D, D),
        out,
        softmax_scale=scale,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=offsets,
        decay_scales=decay,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )
    torch.cuda.synchronize()
    invalid = offsets != 0
    assert torch.all(out[invalid] == out_sentinel)
    assert not torch.all(out[~invalid] == out_sentinel)
    assert torch.equal(state_pool[1], pool_before[1])
    assert not torch.equal(state_pool[0], pool_before[0])


@pytest.mark.parametrize("layout", ["contiguous_bf16", "packed_bf16", "fp32"])
def test_sm80_decode_duplicate_offsets_all_layouts(layout: str) -> None:
    B, H = 2, 4
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _make_inputs(B, H, seed=22)
    if layout == "packed_bf16":
        q, k, v = torch.stack((q, k, v), dim=1).unbind(1)
    elif layout == "fp32":
        q, k, v = q.float(), k.float(), v.float()
    dtype = q.dtype
    slots = 2
    sentinel = 7.0
    state_pool = torch.full((slots, H, D, D), sentinel, device="cuda", dtype=torch.float32)
    state_pool[0] = state[0].transpose(-1, -2)
    neighbor = state_pool[1].clone()
    out = torch.full((B, H, D), 3.0, device="cuda", dtype=dtype)
    offsets = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    linear_attention_decode(
        q,
        k,
        v,
        state_pool.reshape(slots * H, D, D),
        out,
        softmax_scale=scale,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=offsets,
        decay_scales=decay,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )
    torch.cuda.synchronize()
    ref_o, ref_s = _torch_la_decode_ref(q[:1], k[:1], v[:1], state[:1], decay, scale)
    assert torch.all(out[1] == 3.0)
    torch.testing.assert_close(out[:1].float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state_pool[0].transpose(-1, -2)[None], ref_s, atol=2e-3, rtol=2e-2)
    assert torch.equal(state_pool[1], neighbor)


@pytest.mark.parametrize("alias", ["shifted", "exact"])
def test_sm80_decode_out_v_overlap_guard(alias: str) -> None:
    B, H = 2, 8
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _make_inputs(B, H, seed=21)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    if alias == "shifted":
        numel = v.numel()
        buf = torch.randn(numel + D, device="cuda", dtype=torch.bfloat16)
        v_view = buf[:numel].view_as(v)
        out = buf[D : D + numel].view_as(v)
        state_pool = state.transpose(-1, -2).contiguous().reshape(B * H, D, D)
        before = state_pool.clone()
        with pytest.raises(ValueError, match="overlap v"):
            linear_attention_decode(
                q,
                k,
                v_view,
                state_pool,
                out,
                softmax_scale=scale,
                stride_q=0,
                stride_k=0,
                stride_v=0,
                stride_s=0,
                stride_o=0,
                s_offsets=offsets,
                decay_scales=decay,
                HEAD_DIM=D,
                K_SPLIT_DIM=D,
                V_SPLIT_DIM=D,
            )
        assert torch.equal(state_pool, before)
        return
    o_ref, s_ref = _torch_la_decode_ref(q, k, v, state, decay, scale)
    state_pool = state.transpose(-1, -2).contiguous().reshape(B * H, D, D)
    out = v.clone()
    linear_attention_decode(
        q,
        k,
        out,
        state_pool,
        out,
        softmax_scale=scale,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=offsets,
        decay_scales=decay,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )
    s_got = state_pool.reshape(B, H, D, D).transpose(-1, -2).contiguous()
    assert ((out.float() - o_ref.float()).pow(2).mean().sqrt() / o_ref.float().abs().max()).item() < 0.01
    assert ((s_got - s_ref).pow(2).mean().sqrt() / s_ref.abs().max()).item() < 0.001


def _run_decode_direct(q, k, v, state_pool, out, decay, scale):
    B, H, _ = q.shape
    offsets = torch.arange(B, device=q.device, dtype=torch.int32)
    linear_attention_decode(
        q,
        k,
        v,
        state_pool,
        out,
        softmax_scale=scale,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=offsets,
        decay_scales=decay,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )


@pytest.mark.parametrize("batch", [2, 33])
def test_sm80_decode_fallback_rejects_shifted_v_overlap(batch: int) -> None:
    B = batch
    H = HV = 1
    scale = D**-0.5
    decay = torch.full((HV,), 0.2, device="cuda", dtype=torch.float32)
    q = torch.randn(B, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, D, device="cuda", dtype=torch.float32)
    numel = B * HV * D
    buf = torch.randn(numel + D, device="cuda", dtype=torch.float32)
    v = buf[:numel].view(B, HV, D)
    out = buf[D : D + numel].view_as(v)
    state_pool = torch.randn(B * HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    before_state = state_pool.clone()
    before_buf = buf.clone()
    with pytest.raises(ValueError, match="overlap v"):
        _run_decode_direct(q, k, v, state_pool, out, decay, scale)
    assert torch.equal(state_pool, before_state)
    assert torch.equal(buf, before_buf)


def test_sm80_decode_fallback_rejects_stride_shifted_packed_v_overlap() -> None:
    B, H, HV = 2, 1, 1
    scale = D**-0.5
    decay = torch.full((HV,), 0.2, device="cuda", dtype=torch.float32)
    storage = torch.randn(7 * D, device="cuda", dtype=torch.bfloat16)
    v = torch.as_strided(storage, (B, H, D), (3 * H * D, H * D, 1), 2 * D)
    out = storage[5 * D : 7 * D].view(B, HV, D)
    q = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16)
    state_pool = torch.randn(B * HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    before_state = state_pool.clone()
    before_storage = storage.clone()
    with pytest.raises(ValueError, match="overlap v"):
        _run_decode_direct(q, k, v, state_pool, out, decay, scale)
    assert torch.equal(state_pool, before_state)
    assert torch.equal(storage, before_storage)


@pytest.mark.parametrize("batch", [2, 33])
def test_sm80_decode_fallback_accepts_exact_inplace_v(batch: int) -> None:
    B = batch
    scale = D**-0.5
    decay = torch.full((1,), 0.2, device="cuda", dtype=torch.float32)
    q = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
    state = torch.randn(B, 1, D, D, device="cuda", dtype=torch.float32) * 0.01
    s_ref = state.transpose(-1, -2).contiguous().reshape(B, D, D).clone()
    out_ref = torch.empty_like(v)
    _run_decode_direct(q, k, v.clone(), s_ref, out_ref, decay, scale)

    s_alias = state.transpose(-1, -2).contiguous().reshape(B, D, D).clone()
    v_alias = v.clone()
    _run_decode_direct(q, k, v_alias, s_alias, v_alias, decay, scale)
    out_rel = ((v_alias - out_ref).pow(2).mean().sqrt() / out_ref.abs().max()).item()
    state_rel = ((s_alias - s_ref).pow(2).mean().sqrt() / s_ref.abs().max()).item()
    assert out_rel < 1e-3
    assert state_rel < 1e-4


def _call_decode_args(q, k, v, s, out, decay, offsets):
    linear_attention_decode(
        q,
        k,
        v,
        s,
        out,
        softmax_scale=D**-0.5,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=offsets,
        decay_scales=decay,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )


@pytest.mark.parametrize("kind", ["out_s", "s_q", "out_decay", "out_offsets"])
def test_sm80_decode_rejects_io_state_and_metadata_aliases(kind: str) -> None:
    B, H = 1, 1
    state_bytes = D * D * 4
    io_bytes = D * 4
    buf = torch.zeros(state_bytes, device="cuda", dtype=torch.uint8)
    before = buf.clone()
    s = buf[:state_bytes].view(torch.float32).view(B, D, D)
    out = buf[:io_bytes].view(torch.float32).view(B, 1, D)
    q = torch.randn(B, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, H, D, device="cuda", dtype=torch.float32)
    decay = torch.full((1,), 0.2, device="cuda", dtype=torch.float32)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    if kind == "out_s":
        match = "out must not overlap s"
    elif kind == "s_q":
        q = buf[:io_bytes].view(torch.float32).view(B, H, D)
        out = torch.empty(B, 1, D, device="cuda", dtype=torch.float32)
        s_shared = buf[:state_bytes].view(torch.float32).view(B, D, D)
        match = "s must not overlap q"
        with pytest.raises(ValueError, match=match):
            _call_decode_args(q, k, v, s_shared, out, decay, offsets)
        return
    elif kind == "out_decay":
        decay = buf[:4].view(torch.float32).view(1)
        s = torch.zeros(B, D, D, device="cuda", dtype=torch.float32)
        match = "out must not overlap decay_scales"
    else:
        offsets = buf[:4].view(torch.int32).view(B)
        s = torch.zeros(B, D, D, device="cuda", dtype=torch.float32)
        match = "out must not overlap s_offsets"
    with pytest.raises(ValueError, match=match):
        _call_decode_args(q, k, v, s, out, decay, offsets)
    assert torch.equal(buf, before)


@pytest.mark.parametrize("batch", [2, 33])
def test_sm80_decode_rejects_short_offsets_before_state_mutation(batch: int) -> None:
    B = batch
    q = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, 1, D, device="cuda", dtype=torch.float32)
    s = torch.randn(B, D, D, device="cuda", dtype=torch.float32) * 0.01
    out = torch.empty_like(v)
    decay = torch.full((1,), 0.2, device="cuda", dtype=torch.float32)
    offsets = torch.zeros(B - 1, device="cuda", dtype=torch.int32)
    before_s, before_out = s.clone(), out.clone()
    with pytest.raises(ValueError, match="s_offsets must have shape"):
        _call_decode_args(q, k, v, s, out, decay, offsets)
    assert torch.equal(s, before_s) and torch.equal(out, before_out)


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_sm80_packed_bf16_batch_growth_cache_separation(order) -> None:
    """Packed BF16 views changing B=1<->2 must not share SM80/fallback cache handles."""
    from cula.ops.lightning.decode import _get_compiled_kernel

    _get_compiled_kernel.cache_clear()
    H, HV = 4, 4
    scale = D**-0.5
    decay = 0.5 * torch.arange(HV, device="cuda", dtype=torch.float32) / HV
    g = torch.Generator(device="cuda").manual_seed(31)
    x = (torch.randn(2, 3, H, D, device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
    state_all = torch.randn(2, HV, D, D, device="cuda", dtype=torch.float32, generator=g) * 0.01
    offsets_all = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    for B in order:
        q, k, v = x[:B].unbind(1)
        assert q.stride() == (3 * H * D, D, 1)
        assert q.is_contiguous() == (B == 1)
        state = state_all[:B]
        offsets = offsets_all[:B]
        pool = torch.zeros(2, HV, D, D, device="cuda", dtype=torch.float32)
        for b in range(B):
            pool[offsets[b]] = state[b].transpose(-1, -2)
        out = torch.zeros(B, HV, D, device="cuda", dtype=torch.bfloat16)
        linear_attention_decode(
            q,
            k,
            v,
            pool.reshape(2 * HV, D, D),
            out,
            softmax_scale=scale,
            stride_q=0,
            stride_k=0,
            stride_v=0,
            stride_s=0,
            stride_o=0,
            s_offsets=offsets,
            decay_scales=decay,
            HEAD_DIM=D,
            K_SPLIT_DIM=D,
            V_SPLIT_DIM=D,
        )
        torch.cuda.synchronize()
        o_ref, s_ref = _torch_la_decode_ref(q, k, v, state, decay, scale)
        torch.testing.assert_close(out.float(), o_ref.float(), atol=2e-2, rtol=2e-2)
        state_out = torch.stack([pool[offsets[b]].transpose(-1, -2) for b in range(B)], dim=0)
        torch.testing.assert_close(state_out, s_ref, atol=2e-3, rtol=2e-3)


def test_sm80_decode_rejects_non_cuda_mixed_device_and_empty_batch() -> None:
    H = 4
    scale = D**-0.5
    q = torch.zeros(1, H, D, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.zeros(1, H, D, dtype=torch.bfloat16)
    s = torch.zeros(H, D, D, dtype=torch.float32)
    out = torch.zeros_like(v)
    offsets = torch.zeros(1, dtype=torch.int32)
    decay = torch.zeros(H, dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA device"):
        linear_attention_decode(q, k, v, s, out, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D)
    qc = q.cuda()
    kc = k.cuda()
    vc = v.cuda()
    sc = s.cuda()
    outc = out.cuda()
    offsetsc = offsets.cuda()
    with pytest.raises(ValueError, match="CUDA device"):
        linear_attention_decode(qc, kc, vc, sc, outc, scale, 0, 0, 0, 0, 0, offsetsc, decay, D, D, D)
    q0 = torch.empty(0, H, D, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="positive"):
        linear_attention_decode(
            q0,
            torch.empty_like(q0),
            torch.empty(0, H, D, dtype=torch.bfloat16, device="cuda"),
            sc,
            torch.empty(0, H, D, dtype=torch.bfloat16, device="cuda"),
            scale,
            0,
            0,
            0,
            0,
            0,
            torch.empty(0, dtype=torch.int32, device="cuda"),
            decay.cuda(),
            D,
            D,
            D,
        )


def test_sm80_handle_run_on_stream_accepts_torch_stream() -> None:
    from cula.ops.lightning.sm80_handle import run_on_stream

    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    seen = []
    result = run_on_stream(
        stream,
        lambda: seen.append(torch.cuda.current_stream(device).cuda_stream) or 7,
        device=device,
    )
    torch.cuda.synchronize(device)
    assert result == 7
    assert seen == [stream.cuda_stream]


def test_sm80_decode_rejects_unaligned_tensor_bases() -> None:
    B, H = 2, 4
    scale = D**-0.5
    q, k, v, state = _make_inputs(B, H, seed=41)
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    state_pool = state.permute(0, 1, 3, 2).contiguous().reshape(B * H, D, D)
    out = torch.zeros(B, H, D, device="cuda", dtype=torch.bfloat16)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    base = torch.empty(q.numel() + 1, device="cuda", dtype=torch.bfloat16)
    q_bad = base[1:].view_as(q)
    assert q_bad.is_contiguous() and q_bad.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        linear_attention_decode(
            q_bad,
            k,
            v,
            state_pool,
            out,
            scale,
            0,
            0,
            0,
            0,
            0,
            offsets,
            decay,
            D,
            D,
            D,
        )


def test_sm80_decode_duplicate_offsets_first_writer_wins() -> None:
    B, H = 2, 4
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _make_inputs(B, H, seed=51)
    pool = torch.zeros(2, H, D, D, device="cuda", dtype=torch.float32)
    pool[0] = state[0].transpose(-1, -2)
    neighbor = state[1].transpose(-1, -2).clone()
    pool[1].copy_(neighbor)
    offsets = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    out = torch.full((B, H, D), 123.0, device="cuda", dtype=torch.bfloat16)
    linear_attention_decode(q, k, v, pool.reshape(2 * H, D, D), out, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D)
    ref_o, ref_s = _torch_la_decode_ref(q[:1], k[:1], v[:1], state[:1], decay, scale)
    assert torch.all(out[1] == 123.0)
    torch.testing.assert_close(out[:1].float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pool[0].transpose(-1, -2)[None], ref_s, atol=2e-3, rtol=2e-2)
    assert torch.equal(pool[1], neighbor)


def test_sm80_decode_graph_replay_changes_unique_offsets_to_duplicates() -> None:
    B, H = 2, 4
    scale = D**-0.5
    decay = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _make_inputs(B, H, seed=52)
    initial = state.transpose(-1, -2).contiguous()
    pool = initial.clone()
    out_buf = torch.full((B, H, D), 123.0, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    linear_attention_decode(q, k, v, pool.reshape(B * H, D, D), out_buf, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        linear_attention_decode(q, k, v, pool.reshape(B * H, D, D), out_buf, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D)
    pool.copy_(initial)
    out_buf.fill_(123.0)
    offsets.copy_(torch.tensor([0, 0], device="cuda", dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    ref_o, ref_s = _torch_la_decode_ref(q[:1], k[:1], v[:1], state[:1], decay, scale)
    assert torch.all(out_buf[1] == 123.0)
    torch.testing.assert_close(out_buf[:1].float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pool[0].transpose(-1, -2)[None], ref_s, atol=2e-3, rtol=2e-2)
    assert torch.equal(pool[1], initial[1])


def test_sm80_decode_accepts_exact_inplace_view_with_singleton_stride_diff() -> None:
    B, H = 1, 1
    scale = D**-0.5
    decay = torch.tensor([0.2], device="cuda", dtype=torch.float32)
    g = torch.Generator(device="cuda").manual_seed(53)
    q = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    base = torch.randn(2, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = base[::2]
    v_orig = v.clone()
    out = v.as_strided(v.shape, (H * D, D, 1))
    assert v.stride() != out.stride()
    state_in = torch.randn(B, H, D, D, device="cuda", dtype=torch.float32, generator=g) * 0.01
    pool = state_in.transpose(-1, -2).contiguous()
    linear_attention_decode(
        q,
        k,
        v,
        pool.reshape(H, D, D),
        out,
        scale,
        0,
        0,
        0,
        0,
        0,
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        decay,
        D,
        D,
        D,
    )
    ref_o, ref_s = _torch_la_decode_ref(q, k, v_orig, state_in, decay, scale)
    torch.testing.assert_close(out.float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pool.transpose(-1, -2), ref_s, atol=2e-3, rtol=2e-2)
