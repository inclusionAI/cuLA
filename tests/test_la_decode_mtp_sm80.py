# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention MTP decode tests (run on SM80-family GPUs)."""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import pytest
import torch

from cula.lightning.la_decode_mtp import get_compiled_la_mtp_handle, linear_attention_decode_mtp

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="SM80-family CUDA device required",
)

D = 128


def _ref(q, k, v, state_bhvk, decay_scales, scale, T, cache=False, disable=False):
    B, _, H, _ = q.shape
    HV = v.shape[2]
    group = HV // H
    q_f, k_f, v_f = q.float() * scale, k.float(), v.float()
    decay_hv = torch.exp(-decay_scales).repeat_interleave(group).view(1, HV, 1, 1)
    state = state_bhvk.clone()
    out = torch.zeros(B, T, HV, D, device=q.device, dtype=torch.float32)
    inter = torch.zeros(B * T * HV, D, D, device=q.device, dtype=torch.float32) if cache else None
    for t in range(T):
        q_t = q_f[:, t].repeat_interleave(group, dim=1)
        k_t = k_f[:, t].repeat_interleave(group, dim=1)
        v_t = v_f[:, t]
        state = state * decay_hv + k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q_t, state)
        if cache:
            for b in range(B):
                inter[b * T * HV + t * HV : b * T * HV + (t + 1) * HV] = state[b]
    return out, (state_bhvk.clone() if disable else state), inter


def _run(q, k, v, state_bhvk, decay, scale, T, cache=False, disable=False, offsets=None, fill=None):
    B, _, H, _ = q.shape
    HV = v.shape[2]
    s = state_bhvk.permute(0, 1, 3, 2).contiguous().clone()
    if fill is not None:
        out = torch.full((B, T, HV, D), fill, device=q.device, dtype=torch.float32)
    else:
        out = torch.zeros(B, T, HV, D, device=q.device, dtype=torch.float32)
    if cache:
        inter = torch.zeros(B * T * HV, D, D, device=q.device, dtype=torch.float32)
    else:
        inter = torch.empty(1, 1, 1, device=q.device, dtype=torch.float32)
    if offsets is None:
        offsets = torch.arange(B, device=q.device, dtype=torch.int32)
    cu = torch.empty(1, device=q.device, dtype=torch.int32)
    linear_attention_decode_mtp(
        q,
        k,
        v,
        s,
        inter,
        out,
        decay_scales=decay,
        s_offsets=offsets,
        cu_seqlens=cu,
        softmax_scale=scale,
        T=T,
        cache_intermediate_states=cache,
        disable_state_update=disable,
        is_varlen=False,
    )
    state_out = s.permute(0, 1, 3, 2).contiguous()
    inter_out = inter.permute(0, 2, 1).contiguous() if cache else None
    return out, state_out, inter_out


def _inputs(B, T, H, HV=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    HV = H if HV is None else HV
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32, generator=g)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32, generator=g)
    v = torch.randn(B, T, HV, D, device="cuda", dtype=torch.float32, generator=g)
    state = torch.randn(B, HV, D, D, device="cuda", dtype=torch.float32, generator=g) * 0.01
    return q, k, v, state


def _rmse_rel(got, ref):
    return ((got - ref).pow(2).mean().sqrt() / (ref.abs().max() + 1e-8)).item()


@pytest.mark.parametrize("B,T,H,HV", [(1, 4, 16, 16), (2, 2, 8, 16), (4, 4, 8, 16)])
def test_sm80_mtp_matches_reference(B, T, H, HV):
    scale = D**-0.5
    decay = 0.3 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _inputs(B, T, H, HV)
    o_ref, s_ref, _ = _ref(q, k, v, state, decay, scale, T)
    o_got, s_got, _ = _run(q, k, v, state, decay, scale, T)
    assert _rmse_rel(o_got, o_ref) < 0.01
    assert _rmse_rel(s_got, s_ref) < 0.001


def test_sm80_mtp_cache_all_and_disable_state_update():
    B, T, H, HV = 2, 3, 8, 8
    scale = D**-0.5
    decay = 0.2 * torch.rand(H, device="cuda", dtype=torch.float32) + 0.05
    q, k, v, state = _inputs(B, T, H, HV, seed=5)
    o_ref, _, inter_ref = _ref(q, k, v, state, decay, scale, T, cache=True)
    o_got, s_got, inter_got = _run(q, k, v, state, decay, scale, T, cache=True, disable=True)
    assert _rmse_rel(o_got, o_ref) < 0.01
    assert _rmse_rel(inter_got, inter_ref) < 0.001
    assert torch.equal(s_got, state)


def test_sm80_mtp_skip_negative_offset():
    B, T, H, HV = 3, 2, 8, 8
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=7)
    offsets = torch.tensor([0, -1, 2], device="cuda", dtype=torch.int32)
    sentinel = 123.0
    o_got, s_got, inter_got = _run(q, k, v, state, decay, scale, T, cache=True, offsets=offsets, fill=sentinel)
    assert torch.all(o_got[1] == sentinel)
    skipped_inter = inter_got[1 * T * HV : 2 * T * HV]
    assert torch.all(skipped_inter == 0.0)
    assert torch.equal(s_got[1], state[1])
    assert not torch.all(o_got[0] == sentinel)


def test_sm80_mtp_validates_intermediate_state_shape() -> None:
    B, T, H, HV = 1, 2, 8, 8
    scale = D**-0.5
    decay = 0.2 * torch.rand(H, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=11)
    out = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="intermediate_states"):
        linear_attention_decode_mtp(
            q,
            k,
            v,
            state.clone(),
            torch.empty(1, D, D, device="cuda"),
            out,
            decay_scales=decay,
            s_offsets=offsets,
            cu_seqlens=cu,
            softmax_scale=scale,
            T=T,
            cache_intermediate_states=True,
            disable_state_update=False,
            is_varlen=False,
        )


def test_sm80_mtp_compiled_handle_matches_wrapper() -> None:
    B, T, H, HV = 2, 2, 8, 8
    scale = D**-0.5
    decay = 0.2 * torch.rand(H, device="cuda", dtype=torch.float32) + 0.05
    q, k, v, state = _inputs(B, T, H, HV, seed=12)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    inter_w = torch.zeros(B * T * HV, D, D, device="cuda", dtype=torch.float32)
    out_w = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    state_w = state.permute(0, 1, 3, 2).contiguous().clone()
    linear_attention_decode_mtp(
        q,
        k,
        v,
        state_w,
        inter_w,
        out_w,
        decay_scales=decay,
        s_offsets=offsets,
        cu_seqlens=cu,
        softmax_scale=scale,
        T=T,
        cache_intermediate_states=True,
        disable_state_update=False,
        is_varlen=False,
    )
    handle = get_compiled_la_mtp_handle(
        B,
        T,
        H,
        HV,
        D,
        D,
        B,
        scale,
        state.device,
        disable_state_update=False,
        cache_intermediate_states=True,
        is_varlen=False,
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    state_h = state.permute(0, 1, 3, 2).contiguous().clone().view(B * HV, D, D)
    inter_h = torch.zeros_like(inter_w)
    out_h = torch.zeros_like(out_w)
    handle(state_h, inter_h, decay, q, k, v, out_h, offsets, cu, stream)
    torch.cuda.synchronize()
    assert torch.equal(out_h, out_w)
    assert torch.equal(inter_h, inter_w)
    assert torch.equal(state_h.view(B, HV, D, D), state_w)


def test_sm80_mtp_skip_upper_bound_offset() -> None:
    B, T, H, HV = 3, 2, 8, 8
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=8)
    offsets = torch.tensor([0, B, 2], device="cuda", dtype=torch.int32)
    sentinel = 123.0
    o_got, s_got, inter_got = _run(q, k, v, state, decay, scale, T, cache=True, offsets=offsets, fill=sentinel)
    assert torch.all(o_got[1] == sentinel)
    skipped_inter = inter_got[1 * T * HV : 2 * T * HV]
    assert torch.all(skipped_inter == 0.0)
    assert torch.equal(s_got[1], state[1])
    assert not torch.all(o_got[0] == sentinel)


@pytest.mark.parametrize("alias", ["q", "k"])
def test_sm80_mtp_rejects_out_overlapping_q_or_k(alias: str) -> None:
    B, T, H, HV = 1, 2, 8, 8
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=13)
    s = state.permute(0, 1, 3, 2).contiguous().clone()
    s_before = s.clone()
    q_before, k_before = q.clone(), k.clone()
    out = q if alias == "q" else k
    inter = torch.zeros(1, 1, 1, device="cuda", dtype=torch.float32)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap q or k"):
        linear_attention_decode_mtp(
            q,
            k,
            v,
            s,
            inter,
            out,
            decay_scales=decay,
            s_offsets=offsets,
            cu_seqlens=cu,
            softmax_scale=scale,
            T=T,
            cache_intermediate_states=False,
            disable_state_update=False,
            is_varlen=False,
        )
    assert torch.equal(s, s_before)
    assert torch.equal(q, q_before) and torch.equal(k, k_before)
    assert torch.all(inter == 0)


def test_sm80_mtp_accepts_pool_sized_intermediate_buffer() -> None:
    B, T, H, HV, pool = 2, 2, 8, 8, 5
    scale = D**-0.5
    decay = 0.2 * torch.rand(H, device="cuda", dtype=torch.float32) + 0.05
    q, k, v, state = _inputs(B, T, H, HV, seed=14)
    o_ref, s_ref, inter_ref = _ref(q, k, v, state, decay, scale, T, cache=True)
    offsets = torch.tensor([4, 1], device="cuda", dtype=torch.int32)
    s = torch.zeros(pool, HV, D, D, device="cuda", dtype=torch.float32)
    s[4] = state[0].transpose(-2, -1)
    s[1] = state[1].transpose(-2, -1)
    inter = torch.zeros(pool * T * HV, D, D, device="cuda", dtype=torch.float32)
    out = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    linear_attention_decode_mtp(
        q,
        k,
        v,
        s,
        inter,
        out,
        decay_scales=decay,
        s_offsets=offsets,
        cu_seqlens=cu,
        softmax_scale=scale,
        T=T,
        cache_intermediate_states=True,
        disable_state_update=False,
        is_varlen=False,
    )
    torch.cuda.synchronize()
    assert _rmse_rel(out, o_ref) < 0.01
    assert _rmse_rel(s[4].transpose(-2, -1), s_ref[0]) < 0.001
    assert _rmse_rel(s[1].transpose(-2, -1), s_ref[1]) < 0.001
    assert _rmse_rel(inter[: B * T * HV].transpose(-2, -1), inter_ref) < 0.001
    assert torch.all(inter[B * T * HV :] == 0)


def test_sm80_mtp_accepts_exact_inplace_v() -> None:
    B, T, H, HV = 1, 2, 8, 8
    scale = D**-0.5
    decay = 0.2 * torch.rand(H, device="cuda", dtype=torch.float32) + 0.05
    q, k, v, state = _inputs(B, T, H, HV, seed=15)
    o_ref, s_ref, _ = _ref(q, k, v, state, decay, scale, T)
    s = state.permute(0, 1, 3, 2).contiguous().clone()
    v_inplace = v.clone()
    inter = torch.empty(1, 1, 1, device="cuda", dtype=torch.float32)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    linear_attention_decode_mtp(
        q,
        k,
        v_inplace,
        s,
        inter,
        v_inplace,
        decay_scales=decay,
        s_offsets=offsets,
        cu_seqlens=cu,
        softmax_scale=scale,
        T=T,
        cache_intermediate_states=False,
        disable_state_update=False,
        is_varlen=False,
    )
    torch.cuda.synchronize()
    assert _rmse_rel(v_inplace, o_ref) < 0.01
    assert _rmse_rel(s.permute(0, 1, 3, 2), s_ref) < 0.001


def test_sm80_mtp_rejects_partial_v_overlap() -> None:
    B, T, H, HV = 1, 2, 8, 8
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, _, state = _inputs(B, T, H, HV, seed=16)
    numel = B * T * HV * D
    buf = torch.randn(numel + D, device="cuda", dtype=torch.float32)
    v = buf[:numel].view(B, T, HV, D)
    out = buf[D : D + numel].view(B, T, HV, D)
    s = state.permute(0, 1, 3, 2).contiguous().clone()
    s_before = s.clone()
    inter = torch.zeros(1, 1, 1, device="cuda", dtype=torch.float32)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap v"):
        linear_attention_decode_mtp(
            q,
            k,
            v,
            s,
            inter,
            out,
            decay_scales=decay,
            s_offsets=offsets,
            cu_seqlens=cu,
            softmax_scale=scale,
            T=T,
            cache_intermediate_states=False,
            disable_state_update=False,
            is_varlen=False,
        )
    assert torch.equal(s, s_before)
    assert torch.all(inter == 0)


def test_sm80_mtp_handle_resolves_actual_intermediate_shape() -> None:
    B, T, H, HV, pool = 2, 2, 8, 8, 5
    scale = D**-0.5
    decay = 0.2 * torch.rand(H, device="cuda", dtype=torch.float32) + 0.05
    q, k, v, state = _inputs(B, T, H, HV, seed=17)
    offsets = torch.tensor([4, 1], device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)

    # Warm both the minimal batch-sized variant and the larger pool-sized one.
    inter_exact = torch.zeros(B * T * HV, D, D, device="cuda", dtype=torch.float32)
    state_exact = torch.zeros(pool, HV, D, D, device="cuda", dtype=torch.float32)
    state_exact[4] = state[0].transpose(-2, -1)
    state_exact[1] = state[1].transpose(-2, -1)
    out_exact = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    linear_attention_decode_mtp(
        q,
        k,
        v,
        state_exact,
        inter_exact,
        out_exact,
        decay_scales=decay,
        s_offsets=offsets,
        cu_seqlens=cu,
        softmax_scale=scale,
        T=T,
        cache_intermediate_states=True,
        disable_state_update=False,
        is_varlen=False,
    )
    inter_pool = torch.zeros(pool * T * HV, D, D, device="cuda", dtype=torch.float32)
    state_pool = state_exact.clone()
    out_pool = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    linear_attention_decode_mtp(
        q,
        k,
        v,
        state_pool,
        inter_pool,
        out_pool,
        decay_scales=decay,
        s_offsets=offsets,
        cu_seqlens=cu,
        softmax_scale=scale,
        T=T,
        cache_intermediate_states=True,
        disable_state_update=False,
        is_varlen=False,
    )
    handle = get_compiled_la_mtp_handle(
        B,
        T,
        H,
        HV,
        D,
        D,
        pool,
        scale,
        state.device,
        disable_state_update=False,
        cache_intermediate_states=True,
        is_varlen=False,
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    inter_h = torch.zeros_like(inter_pool)
    out_h = torch.zeros_like(out_pool)
    state_h = state_exact.clone()
    handle(state_h, inter_h, decay, q, k, v, out_h, offsets, cu, stream)
    torch.cuda.synchronize()
    assert torch.equal(out_h, out_pool)
    assert torch.equal(inter_h, inter_pool)
    assert torch.equal(state_h, state_pool)

    with pytest.raises(RuntimeError, match="intermediate_states shape"):
        handle(
            state_h,
            torch.empty(3, D, D, device="cuda", dtype=torch.float32),
            decay,
            q,
            k,
            v,
            out_h,
            offsets,
            cu,
            stream,
        )


def _mtp_call(q, k, v, s, inter, out, decay, offsets, cu, cache):
    linear_attention_decode_mtp(
        q,
        k,
        v,
        s,
        inter,
        out,
        decay_scales=decay,
        s_offsets=offsets,
        cu_seqlens=cu,
        softmax_scale=D**-0.5,
        T=q.shape[1],
        cache_intermediate_states=cache,
        disable_state_update=False,
        is_varlen=False,
    )


def test_sm80_mtp_rejects_out_state_and_input_aliases():
    B, T, H, HV, pool = 1, 2, 1, 1, 1
    state_bytes = D * D * 4
    io_bytes = B * T * HV * D * 4
    buf = torch.zeros(state_bytes, device="cuda", dtype=torch.uint8)
    before = buf.clone()
    s = buf[:state_bytes].view(torch.float32).view(pool, HV, D, D)
    out = buf[:io_bytes].view(torch.float32).view(B, T, HV, D)
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, T, HV, D, device="cuda", dtype=torch.float32)
    inter = torch.empty(1, 1, 1, device="cuda", dtype=torch.float32)
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="out must not overlap s"):
        _mtp_call(q, k, v, s, inter, out, decay, offsets, cu, False)

    s2 = buf[:state_bytes].view(torch.float32).view(pool, HV, D, D)
    q_alias = buf[:io_bytes].view(torch.float32).view(B, T, H, D)
    out2 = torch.empty(B, T, HV, D, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="s must not overlap q"):
        _mtp_call(q_alias, k, v, s2, inter, out2, decay, offsets, cu, False)
    assert torch.equal(buf, before)


def test_sm80_mtp_rejects_intermediate_cache_aliases():
    B, T, H, HV, pool = 1, 2, 1, 1, 1
    inter_bytes = B * T * HV * D * D * 4
    io_bytes = B * T * HV * D * 4
    buf = torch.zeros(inter_bytes, device="cuda", dtype=torch.uint8)
    before = buf.clone()
    s = torch.zeros(pool, HV, D, D, device="cuda", dtype=torch.float32)
    inter = buf[:inter_bytes].view(torch.float32).view(B * T * HV, D, D)
    out = buf[:io_bytes].view(torch.float32).view(B, T, HV, D)
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, T, HV, D, device="cuda", dtype=torch.float32)
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    offsets = torch.arange(B, device="cuda", dtype=torch.int32)
    cu = torch.empty(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="out must not overlap intermediate_states"):
        _mtp_call(q, k, v, s, inter, out, decay, offsets, cu, True)

    s2 = torch.zeros(pool, HV, D, D, device="cuda", dtype=torch.float32)
    out2 = torch.empty(B, T, HV, D, device="cuda", dtype=torch.float32)
    q_alias = buf[:io_bytes].view(torch.float32).view(B, T, H, D)
    with pytest.raises(ValueError, match="intermediate_states must not overlap q"):
        _mtp_call(q_alias, k, v, s2, inter, out2, decay, offsets, cu, True)
    assert torch.equal(buf, before)


def test_sm80_mtp_duplicate_offsets_first_writer_wins_and_readonly_sharing() -> None:
    B, T, H, HV = 2, 2, 8, 8
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=14)
    # Distinct pool slots so an accidental read from slot 1 cannot match slot 0.
    state[0].fill_(0.25)
    state[1].fill_(-1.5)
    assert not torch.equal(state[0], state[1])
    offsets = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    sentinel = 123.0
    o_got, s_got, inter_got = _run(q, k, v, state, decay, scale, T, cache=True, offsets=offsets, fill=sentinel)
    o_ref, s_ref, inter_ref = _ref(q[:1], k[:1], v[:1], state[:1], decay, scale, T, cache=True)
    assert torch.all(o_got[1] == sentinel)
    assert torch.all(inter_got[1 * T * HV : 2 * T * HV] == 0.0)
    assert _rmse_rel(o_got[:1], o_ref) < 0.01
    assert _rmse_rel(inter_got[: T * HV], inter_ref[: T * HV]) < 0.001
    torch.testing.assert_close(s_got[:1], s_ref, atol=2e-3, rtol=2e-2)
    assert torch.equal(s_got[1], state[1])

    # Read-only sharing (disabled state updates): both rows read slot 0.
    o_ro, s_ro, _ = _run(q, k, v, state, decay, scale, T, cache=False, disable=True, offsets=offsets, fill=sentinel)
    o_ref0, _, _ = _ref(q[:1], k[:1], v[:1], state[:1], decay, scale, T)
    o_ref1, _, _ = _ref(q[1:], k[1:], v[1:], state[:1], decay, scale, T)
    o_wrong0, _, _ = _ref(q[:1], k[:1], v[:1], state[1:], decay, scale, T)
    o_wrong1, _, _ = _ref(q[1:], k[1:], v[1:], state[1:], decay, scale, T)
    # A slot-1 read would be clearly distinguishable from the slot-0 reference.
    assert _rmse_rel(o_wrong0, o_ref0) > 0.1
    assert _rmse_rel(o_wrong1, o_ref1) > 0.1
    assert _rmse_rel(o_ro[:1], o_ref0) < 0.01
    assert _rmse_rel(o_ro[1:], o_ref1) < 0.01
    assert _rmse_rel(o_ro[:1], o_wrong0) > 0.1
    assert _rmse_rel(o_ro[1:], o_wrong1) > 0.1
    assert torch.equal(s_ro, state)
