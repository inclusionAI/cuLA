# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention KV-buffer verify/state-update tests (SM8x GPUs)."""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import pytest
import torch

from cula.lightning.la_state_update_kvbuffer import (
    get_compiled_state_update_kvbuffer_handle,
    linear_attention_state_update_kvbuffer,
    linear_attention_state_update_kvbuffer_fused,
)
from cula.lightning.la_verify_kvbuffer import (
    get_compiled_verify_kvbuffer_handle,
    linear_attention_verify_kvbuffer,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="SM80-family CUDA device required",
)

D = 128


def _ref_mtp(q, k, v, state_bhvk, decay_scales, scale, T):
    B, _, H, _ = q.shape
    HV = v.shape[2]
    group = HV // H
    q_f, k_f, v_f = q.float() * scale, k.float(), v.float()
    decay_hv = torch.exp(-decay_scales).repeat_interleave(group).view(1, HV, 1, 1)
    state = state_bhvk.clone()
    out = torch.zeros(B, T, HV, D, device=q.device, dtype=torch.float32)
    for t in range(T):
        q_t = q_f[:, t].repeat_interleave(group, dim=1)
        k_t = k_f[:, t].repeat_interleave(group, dim=1)
        state = state * decay_hv + k_t.unsqueeze(-1) * v_f[:, t].unsqueeze(-2)
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q_t, state)
    return out


def _ref_state_after_L(state_bhvk, k, v, decay_scales, L_per_batch):
    B, HV, K, V = state_bhvk.shape
    H = k.shape[2]
    group = HV // H
    decay = torch.exp(-decay_scales).repeat_interleave(group).view(1, HV, 1, 1)
    out = state_bhvk.clone()
    for b in range(B):
        running = state_bhvk[b].clone()
        for i in range(int(L_per_batch[b].item())):
            k_b = k[b, i].repeat_interleave(group, dim=0)
            running = running * decay[0] + k_b.unsqueeze(-1) * v[b, i].unsqueeze(-2)
        out[b] = running
    return out


def _inputs(B, T, H, HV, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32, generator=g)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32, generator=g)
    v = torch.randn(B, T, HV, D, device="cuda", dtype=torch.float32, generator=g)
    state = torch.randn(B, HV, D, D, device="cuda", dtype=torch.float32, generator=g) * 0.01
    return q, k, v, state


def _rel(got, ref):
    return ((got - ref).pow(2).mean().sqrt() / (ref.abs().max() + 1e-8)).item()


@pytest.mark.parametrize("B,T,H,HV", [(1, 4, 16, 16), (2, 3, 8, 16), (4, 2, 8, 8)])
def test_sm80_verify_matches_reference(B, T, H, HV):
    scale = D**-0.5
    decay = 0.3 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _inputs(B, T, H, HV)
    o_ref = _ref_mtp(q, k, v, state, decay, scale, T)
    s_cute = state.permute(0, 1, 3, 2).contiguous().clone()
    s_snap = s_cute.clone()
    out = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    linear_attention_verify_kvbuffer(q, k, v, s_cute, out, decay, h0, scale, T)
    assert _rel(out, o_ref) < 0.01
    assert torch.equal(s_cute, s_snap)


def test_sm80_verify_skip_and_kv_write():
    B, T, H, HV = 3, 3, 8, 16
    scale = D**-0.5
    decay = 0.2 * torch.ones(H, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=2)
    s_cute = state.permute(0, 1, 3, 2).contiguous().clone()
    sentinel = 123.0
    out = torch.full((B, T, HV, D), sentinel, device="cuda", dtype=torch.float32)
    h0 = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int32)
    pool = 3
    k_buf = torch.zeros(pool, T, H, D, device="cuda", dtype=torch.float32)
    v_buf = torch.zeros(pool, T, HV, D, device="cuda", dtype=torch.float32)
    linear_attention_verify_kvbuffer(q, k, v, s_cute, out, decay, h0, scale, T, k_buf=k_buf, v_buf=v_buf)
    assert torch.all(out[1] == sentinel)
    for b in (0, 2):
        idx = int(h0[b].item())
        assert torch.equal(k_buf[idx], k[b])
        assert torch.equal(v_buf[idx], v[b])
    assert torch.all(k_buf[1] == 0) and torch.all(v_buf[1] == 0)


@pytest.mark.parametrize("L", [0, 1, 3])
def test_sm80_state_update_various_L(L):
    B, T, H, HV = 3, 4, 8, 16
    decay = 0.3 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    _, k, v, state = _inputs(B, T, H, HV, seed=L + 4)
    Ls = torch.full((B,), L, device="cuda", dtype=torch.int32)
    ref = _ref_state_after_L(state, k, v, decay, Ls)
    s_cute = state.permute(0, 1, 3, 2).contiguous().clone()
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    k_buf = k.contiguous()
    v_buf = v.contiguous()
    linear_attention_state_update_kvbuffer(k_buf, v_buf, s_cute, decay, h0, Ls, T)
    got = s_cute.permute(0, 1, 3, 2).contiguous()
    assert _rel(got, ref) < 0.001


def test_sm80_state_update_skip_negative_and_fused():
    num_layers, B, T, H, HV = 3, 2, 4, 8, 8
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    accepted = torch.tensor([0, T - 1], device="cuda", dtype=torch.int32)
    k_layers, v_layers, states, decays = [], [], [], []
    for layer in range(num_layers):
        _, k, v, state = _inputs(B, T, H, HV, seed=10 + layer)
        k_layers.append(k)
        v_layers.append(v)
        states.append(state.permute(0, 1, 3, 2).contiguous())
        decays.append(0.3 * (layer + 1) * torch.arange(H, device="cuda", dtype=torch.float32) / H)
    k_fused = torch.stack(k_layers)
    v_fused = torch.stack(v_layers)
    s_fused = torch.stack(states)
    decay_fused = torch.stack(decays)

    s_expected = s_fused.clone()
    for layer in range(num_layers):
        linear_attention_state_update_kvbuffer(
            k_fused[layer], v_fused[layer], s_expected[layer], decay_fused[layer], h0, accepted, T
        )
    linear_attention_state_update_kvbuffer_fused(k_fused, v_fused, s_fused, decay_fused, h0, accepted, T)
    assert torch.equal(s_fused, s_expected)


def test_sm80_kvbuffer_compiled_handles_match_wrapper() -> None:
    B, T, H, HV = 2, 2, 8, 8
    pool = B
    scale = D**-0.5
    decay = 0.2 * torch.ones(H, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=20)
    s_w = state.permute(0, 1, 3, 2).contiguous().clone()
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    out_w = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    kb_w = torch.zeros(pool, T, H, D, device="cuda", dtype=torch.float32)
    vb_w = torch.zeros(pool, T, HV, D, device="cuda", dtype=torch.float32)
    linear_attention_verify_kvbuffer(q, k, v, s_w, out_w, decay, h0, scale, T, k_buf=kb_w, v_buf=vb_w)
    vh = get_compiled_verify_kvbuffer_handle(B, T, H, HV, D, D, pool, scale, write_kv=True, device=s_w.device)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    out_h = torch.zeros_like(out_w)
    kb_h = torch.zeros_like(kb_w)
    vb_h = torch.zeros_like(vb_w)
    vh(s_w.view(pool * HV, D, D), decay, q, k, v, out_h, h0, kb_h, vb_h, stream)
    torch.cuda.synchronize()
    assert torch.equal(out_h, out_w)
    assert torch.equal(kb_h, kb_w)
    assert torch.equal(vb_h, vb_w)

    accepted = torch.tensor([1, T], device="cuda", dtype=torch.int32)
    s_ref = state.permute(0, 1, 3, 2).contiguous().clone()
    linear_attention_state_update_kvbuffer(k, v, s_ref, decay, h0, accepted, T)
    uh = get_compiled_state_update_kvbuffer_handle(B, T, H, HV, D, D, pool, device=s_ref.device)
    s_handle = state.permute(0, 1, 3, 2).contiguous().clone()
    uh(s_handle.view(pool * HV, D, D), decay, h0, accepted, k, v, stream)
    torch.cuda.synchronize()
    assert torch.equal(s_handle, s_ref)


def test_sm80_state_update_validates_v_buf_and_decay_shapes() -> None:
    B, T, H, HV = 2, 2, 8, 8
    decay = torch.ones(H, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=21)
    s_cute = state.permute(0, 1, 3, 2).contiguous()
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    accepted = torch.full((B,), T, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="decay_scales"):
        linear_attention_state_update_kvbuffer(k, v, s_cute.clone(), decay[: H - 1], h0, accepted, T)
    with pytest.raises(ValueError, match="v_buf"):
        linear_attention_state_update_kvbuffer(
            k, torch.zeros(1, 1, HV, D, device="cuda"), s_cute.clone(), decay, h0, accepted, T
        )


def test_sm80_verify_skip_upper_bound_and_out_alias_v_preserves_cache() -> None:
    B, T, H, HV = 3, 3, 8, 16
    scale = D**-0.5
    decay = 0.2 * torch.ones(H, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=30)
    s_cute = state.permute(0, 1, 3, 2).contiguous().clone()

    # Upper-bound pool index: slot == pool is skipped, leaving out untouched.
    sentinel = 123.0
    out = torch.full((B, T, HV, D), sentinel, device="cuda", dtype=torch.float32)
    h0 = torch.tensor([2, 3, 0], device="cuda", dtype=torch.int32)
    pool = 3
    k_buf = torch.full((pool, T, H, D), sentinel, device="cuda", dtype=torch.float32)
    v_buf = torch.full((pool, T, HV, D), sentinel, device="cuda", dtype=torch.float32)
    linear_attention_verify_kvbuffer(q, k, v, s_cute, out, decay, h0, scale, T, k_buf=k_buf, v_buf=v_buf)
    assert torch.all(out[1] == sentinel)
    for b, slot in ((0, 2), (2, 0)):
        assert torch.equal(k_buf[slot], k[b])
        assert torch.equal(v_buf[slot], v[b])
    assert torch.all(k_buf[1] == sentinel)
    assert torch.all(v_buf[1] == sentinel)

    # out == v must still store the original v into v_buf.
    v_alias = v.clone()
    v_original = v_alias.clone()
    out_alias = v_alias
    s_alias = state.permute(0, 1, 3, 2).contiguous().clone()
    h0_valid = torch.arange(B, device="cuda", dtype=torch.int32)
    k_buf2 = torch.zeros(pool, T, H, D, device="cuda", dtype=torch.float32)
    v_buf2 = torch.zeros(pool, T, HV, D, device="cuda", dtype=torch.float32)
    linear_attention_verify_kvbuffer(
        q,
        k,
        v_alias,
        s_alias,
        out_alias,
        decay,
        h0_valid,
        scale,
        T,
        k_buf=k_buf2,
        v_buf=v_buf2,
    )
    torch.cuda.synchronize()
    for b in range(B):
        assert torch.equal(k_buf2[b], k[b])
        assert torch.equal(v_buf2[b], v_original[b])


def test_sm80_state_update_rejects_accepted_beyond_T_single_and_fused() -> None:
    num_layers, B, T, H, HV = 2, 2, 4, 8, 8
    h0 = torch.tensor([0, 1], device="cuda", dtype=torch.int32)  # slot 1 is last pool slot
    accepted_bad = torch.tensor([1, T + 1], device="cuda", dtype=torch.int32)
    accepted_ref = torch.tensor([1, 0], device="cuda", dtype=torch.int32)

    _, k, v, state = _inputs(B, T, H, HV, seed=31)
    ref = state.permute(0, 1, 3, 2).contiguous().clone()
    linear_attention_state_update_kvbuffer(k, v, ref, torch.full((H,), 0.2, device="cuda"), h0, accepted_ref, T)

    s_single = state.permute(0, 1, 3, 2).contiguous().clone()
    before = s_single.clone()
    linear_attention_state_update_kvbuffer(k, v, s_single, torch.full((H,), 0.2, device="cuda"), h0, accepted_bad, T)
    torch.cuda.synchronize()
    assert torch.equal(s_single[1], before[1])
    assert torch.not_equal(s_single[0], before[0]).any()
    assert torch.allclose(s_single[0], ref[0])

    k_layers, v_layers, states, decays = [], [], [], []
    for layer in range(num_layers):
        _, kl, vl, st = _inputs(B, T, H, HV, seed=40 + layer)
        k_layers.append(kl)
        v_layers.append(vl)
        states.append(st.permute(0, 1, 3, 2).contiguous())
        decays.append(0.2 * torch.ones(H, device="cuda", dtype=torch.float32))
    k_fused = torch.stack(k_layers)
    v_fused = torch.stack(v_layers)
    s_fused = torch.stack(states)
    decay_fused = torch.stack(decays)
    expected = s_fused.clone()
    for layer in range(num_layers):
        linear_attention_state_update_kvbuffer(
            k_fused[layer], v_fused[layer], expected[layer], decay_fused[layer], h0, accepted_ref, T
        )
    before_fused = s_fused.clone()
    linear_attention_state_update_kvbuffer_fused(k_fused, v_fused, s_fused, decay_fused, h0, accepted_bad, T)
    torch.cuda.synchronize()
    assert torch.equal(s_fused[:, 1], before_fused[:, 1])
    assert torch.allclose(s_fused[:, 0], expected[:, 0])


@pytest.mark.parametrize("write_kv", [False, True])
@pytest.mark.parametrize("alias", ["q", "k"])
def test_sm80_verify_rejects_out_overlapping_q_or_k(write_kv: bool, alias: str) -> None:
    B, T, H, HV = 1, 2, 8, 8
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=17)
    s_cute = state.permute(0, 1, 3, 2).contiguous().clone()
    s_before = s_cute.clone()
    q_before, k_before = q.clone(), k.clone()
    out = q if alias == "q" else k
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    if write_kv:
        k_buf = torch.zeros(B, T, H, D, device="cuda", dtype=torch.float32)
        v_buf = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
        k_buf_before, v_buf_before = k_buf.clone(), v_buf.clone()
        with pytest.raises(ValueError, match="overlap q or k"):
            linear_attention_verify_kvbuffer(
                q,
                k,
                v,
                s_cute,
                out,
                decay,
                h0,
                scale,
                T,
                k_buf=k_buf,
                v_buf=v_buf,
            )
        assert torch.equal(k_buf, k_buf_before) and torch.equal(v_buf, v_buf_before)
    else:
        with pytest.raises(ValueError, match="overlap q or k"):
            linear_attention_verify_kvbuffer(q, k, v, s_cute, out, decay, h0, scale, T)
    assert torch.equal(s_cute, s_before)
    assert torch.equal(q, q_before) and torch.equal(k, k_before)


@pytest.mark.parametrize("write_kv", [False, True])
def test_sm80_verify_rejects_shifted_v_overlap(write_kv: bool) -> None:
    B, T, H, HV = 1, 2, 1, 1
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    numel = B * T * HV * D
    buf = torch.randn(numel + D, device="cuda", dtype=torch.float32)
    v = buf[:numel].view(B, T, HV, D)
    out = buf[D : D + numel].view_as(v)
    state = torch.randn(B, HV, D, D, device="cuda", dtype=torch.float32) * 0.01
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    s_cute = state.permute(0, 1, 3, 2).contiguous()
    before = s_cute.clone()
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    if write_kv:
        k_buf = torch.zeros(B, T, H, D, device="cuda", dtype=torch.float32)
        v_buf = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
        with pytest.raises(ValueError, match="overlap v"):
            linear_attention_verify_kvbuffer(q, k, v, s_cute, out, decay, h0, scale, T, k_buf=k_buf, v_buf=v_buf)
        assert torch.all(k_buf == 0) and torch.all(v_buf == 0)
    else:
        with pytest.raises(ValueError, match="overlap v"):
            linear_attention_verify_kvbuffer(q, k, v, s_cute, out, decay, h0, scale, T)
    assert torch.equal(s_cute, before)


@pytest.mark.parametrize("write_kv", [False, True])
def test_sm80_verify_accepts_exact_inplace_v(write_kv: bool) -> None:
    B, T, H, HV = 2, 3, 8, 8
    scale = D**-0.5
    decay = 0.3 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _inputs(B, T, H, HV, seed=22)
    s_ref = state.permute(0, 1, 3, 2).contiguous().clone()
    s_alias = s_ref.clone()
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    v_ref = v.clone()
    out_ref = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    if write_kv:
        k_ref = torch.zeros(B, T, H, D, device="cuda", dtype=torch.float32)
        v_ref_buf = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
        linear_attention_verify_kvbuffer(q, k, v_ref, s_ref, out_ref, decay, h0, scale, T, k_buf=k_ref, v_buf=v_ref_buf)
        k_alias = k_ref.clone()
        v_alias_buf = v_ref_buf.clone()
        out_alias = v.clone()
        linear_attention_verify_kvbuffer(
            q, k, out_alias, s_alias, out_alias, decay, h0, scale, T, k_buf=k_alias, v_buf=v_alias_buf
        )
        assert torch.equal(k_ref, k_alias) and torch.equal(v_ref_buf, v_alias_buf)
        v_alias = out_alias
    else:
        linear_attention_verify_kvbuffer(q, k, v_ref, s_ref, out_ref, decay, h0, scale, T)
        v_alias = v.clone()
        linear_attention_verify_kvbuffer(q, k, v_alias, s_alias, v_alias, decay, h0, scale, T)
    assert _rel(v_alias, out_ref) < 0.01
    assert torch.equal(s_alias, s_ref)


def test_sm80_verify_rejects_out_state_and_s_cache_aliases():
    B, T, H, HV, pool = 1, 2, 1, 1, 1
    scale = D**-0.5
    state_bytes = D * D * 4
    io_bytes = B * T * D * 4
    buf = torch.zeros(state_bytes, device="cuda", dtype=torch.uint8)
    before = buf.clone()
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, T, HV, D, device="cuda", dtype=torch.float32)

    s = buf[:state_bytes].view(torch.float32).view(pool, HV, D, D)
    out = buf[:io_bytes].view(torch.float32).view(B, T, HV, D)
    with pytest.raises(ValueError, match="out must not overlap s"):
        linear_attention_verify_kvbuffer(q, k, v, s, out, decay, h0, scale, T)

    s2 = buf[:state_bytes].view(torch.float32).view(pool, HV, D, D)
    q_alias = buf[:io_bytes].view(torch.float32).view(B, T, H, D)
    out2 = torch.empty(B, T, HV, D, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="s must not overlap q"):
        linear_attention_verify_kvbuffer(q_alias, k, v, s2, out2, decay, h0, scale, T)

    s3 = torch.zeros(pool, HV, D, D, device="cuda", dtype=torch.float32)
    v_alias = buf[:io_bytes].view(torch.float32).view(B, T, HV, D)
    v_buf = buf[:io_bytes].view(torch.float32).view(pool, T, HV, D)
    k_buf = torch.zeros(pool, T, H, D, device="cuda", dtype=torch.float32)
    out3 = torch.empty(B, T, HV, D, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="v_buf must not overlap v"):
        linear_attention_verify_kvbuffer(q, k, v_alias, s3, out3, decay, h0, scale, T, k_buf=k_buf, v_buf=v_buf)
    assert torch.equal(buf, before)


def test_sm80_state_update_rejects_state_source_aliases():
    B, T, H, HV, pool = 1, 2, 1, 1, 1
    state_bytes = D * D * 4
    k_bytes = pool * T * H * D * 4
    buf = torch.zeros(state_bytes, device="cuda", dtype=torch.uint8)
    before = buf.clone()
    s = buf[:state_bytes].view(torch.float32).view(pool, HV, D, D)
    k_buf = buf[:k_bytes].view(torch.float32).view(pool, T, H, D)
    v_buf = torch.zeros(pool, T, HV, D, device="cuda", dtype=torch.float32)
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    accepted = torch.full((B,), T, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="s must not overlap k_buf"):
        linear_attention_state_update_kvbuffer(k_buf, v_buf, s, decay, h0, accepted, T)
    assert torch.equal(buf, before)

    num_layers = 1
    state_fused_bytes = num_layers * pool * HV * D * D * 4
    v_fused_bytes = num_layers * pool * T * HV * D * 4
    buf2 = torch.zeros(state_fused_bytes, device="cuda", dtype=torch.uint8)
    s_fused = buf2[:state_fused_bytes].view(torch.float32).view(num_layers, pool, HV, D, D)
    v_fused = buf2[:v_fused_bytes].view(torch.float32).view(num_layers, pool, T, HV, D)
    k_fused = torch.zeros(num_layers, pool, T, H, D, device="cuda", dtype=torch.float32)
    decay_fused = torch.full((num_layers, H), 0.2, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="s must not overlap v_buf"):
        linear_attention_state_update_kvbuffer_fused(k_fused, v_fused, s_fused, decay_fused, h0, accepted, T)


def test_sm80_verify_rejects_identical_kv_cache_and_v_alias():
    B, T, H, HV, pool = 2, 2, 1, 1, 2
    scale = D**-0.5
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, T, HV, D, device="cuda", dtype=torch.float32)
    s = torch.zeros(pool, HV, D, D, device="cuda", dtype=torch.float32)
    out = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    h0 = torch.tensor([1, 0], device="cuda", dtype=torch.int32)

    cache = torch.ones(pool, T, HV, D, device="cuda", dtype=torch.float32)
    before = cache.clone()
    with pytest.raises(ValueError, match="k_buf must not overlap v_buf"):
        linear_attention_verify_kvbuffer(q, k, v, s, out, decay, h0, scale, T, k_buf=cache, v_buf=cache)
    assert torch.equal(cache, before) and torch.equal(out, torch.zeros_like(out))

    buf = torch.full((pool * T * HV * D,), 3.0, device="cuda", dtype=torch.float32)
    before_buf = buf.clone()
    k_view = buf.view(pool, T, HV, D)
    v_view = buf.view(pool, T, HV, D)
    with pytest.raises(ValueError, match="k_buf must not overlap v_buf"):
        linear_attention_verify_kvbuffer(q, k, v, s, out, decay, h0, scale, T, k_buf=k_view, v_buf=v_view)
    assert torch.equal(buf, before_buf)

    v_alias = torch.full((B, T, HV, D), 2.0, device="cuda", dtype=torch.float32)
    before_v = v_alias.clone()
    k_buf = torch.zeros(pool, T, H, D, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="v_buf must not overlap v"):
        linear_attention_verify_kvbuffer(q, k, v_alias, s, out, decay, h0, scale, T, k_buf=k_buf, v_buf=v_alias)
    assert torch.equal(v_alias, before_v) and torch.equal(out, torch.zeros_like(out))
    assert torch.equal(s, torch.zeros_like(s))


def test_sm80_verify_rejects_short_v_length_before_launch():
    B, T, H, HV = 1, 2, 1, 1
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, T - 1, HV, D, device="cuda", dtype=torch.float32)
    s = torch.zeros(B, HV, D, D, device="cuda", dtype=torch.float32)
    out = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    h0 = torch.arange(B, device="cuda", dtype=torch.int32)
    before_s, before_out = s.clone(), out.clone()
    with pytest.raises(ValueError, match="v must have shape"):
        linear_attention_verify_kvbuffer(q, k, v, s, out, decay, h0, D**-0.5, T)
    assert torch.equal(s, before_s) and torch.equal(out, before_out)


def test_sm80_kvbuffer_rejects_malformed_ranks() -> None:
    from cula.ops.lightning.kvbuffer_sm80 import (
        linear_attention_state_update_kvbuffer_fused_sm80,
        linear_attention_state_update_kvbuffer_sm80,
    )

    bad = torch.zeros(2, 3, 1, device="cuda")
    idx = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="rank-4"):
        linear_attention_state_update_kvbuffer_sm80(bad, bad, bad, torch.zeros(1), idx, idx, 3)
    with pytest.raises(ValueError, match="rank-5"):
        linear_attention_state_update_kvbuffer_fused_sm80(bad, bad, bad, torch.zeros(1), idx, idx, 3)


def test_sm80_verify_duplicate_offsets_first_writer_wins_and_readonly_sharing() -> None:
    B, T, H, HV, pool = 2, 2, 1, 1, 2
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=60)
    s_cute = state.permute(0, 1, 3, 2).contiguous().clone()
    h0 = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    sentinel = 123.0
    out = torch.full((B, T, HV, D), sentinel, device="cuda", dtype=torch.float32)
    k_buf = torch.full((pool, T, H, D), sentinel, device="cuda", dtype=torch.float32)
    v_buf = torch.full((pool, T, HV, D), sentinel, device="cuda", dtype=torch.float32)
    linear_attention_verify_kvbuffer(q, k, v, s_cute, out, decay, h0, scale, T, k_buf=k_buf, v_buf=v_buf)
    assert torch.equal(k_buf[0], k[0]) and torch.equal(v_buf[0], v[0])
    assert torch.all(k_buf[1] == sentinel) and torch.all(v_buf[1] == sentinel)
    ref0 = _ref_mtp(q[:1], k[:1], v[:1], state[:1], decay, scale, T)
    ref1 = _ref_mtp(q[1:], k[1:], v[1:], state[:1], decay, scale, T)
    assert _rel(out[:1], ref0) < 0.01 and _rel(out[1:], ref1) < 0.01

    out_ro = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    linear_attention_verify_kvbuffer(q, k, v, s_cute, out_ro, decay, h0, scale, T)
    assert _rel(out_ro[:1], ref0) < 0.01 and _rel(out_ro[1:], ref1) < 0.01


def test_sm80_state_update_duplicate_offsets_first_writer_wins() -> None:
    B, T, H, HV = 2, 2, 1, 2
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    _, k, v, state = _inputs(B, T, H, HV, seed=61)
    h0 = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    accepted = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    s = state.permute(0, 1, 3, 2).contiguous().clone()
    neighbor = s[1].clone()
    decay_hv = torch.exp(-decay).repeat_interleave(HV // H).view(HV, 1, 1)
    k0 = k[0, 0].repeat_interleave(HV // H, dim=0).unsqueeze(-1)
    v0 = v[0, 0].unsqueeze(-2)
    expected0 = (state[0] * decay_hv + k0 * v0).transpose(-1, -2)
    linear_attention_state_update_kvbuffer(k, v, s, decay, h0, accepted, T)
    torch.testing.assert_close(s[0], expected0, atol=1e-6, rtol=1e-5)
    assert torch.equal(s[1], neighbor)


def test_sm80_kvbuffer_graph_replay_changes_unique_offsets_to_duplicates() -> None:
    B, T, H, HV, pool = 2, 2, 1, 1, 2
    scale = D**-0.5
    decay = torch.full((H,), 0.2, device="cuda", dtype=torch.float32)
    q, k, v, state = _inputs(B, T, H, HV, seed=62)
    initial = state.permute(0, 1, 3, 2).contiguous()
    s = initial.clone()
    out = torch.zeros(B, T, HV, D, device="cuda", dtype=torch.float32)
    h0 = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    sentinel = 123.0
    k_buf = torch.full((pool, T, H, D), sentinel, device="cuda", dtype=torch.float32)
    v_buf = torch.full((pool, T, HV, D), sentinel, device="cuda", dtype=torch.float32)
    linear_attention_verify_kvbuffer(q, k, v, s, out, decay, h0, scale, T, k_buf=k_buf, v_buf=v_buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        linear_attention_verify_kvbuffer(q, k, v, s, out, decay, h0, scale, T, k_buf=k_buf, v_buf=v_buf)
    s.copy_(initial)
    out.zero_()
    k_buf.fill_(sentinel)
    v_buf.fill_(sentinel)
    h0.copy_(torch.tensor([0, 0], device="cuda", dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(k_buf[0], k[0]) and torch.equal(v_buf[0], v[0])
    assert torch.all(k_buf[1] == sentinel) and torch.all(v_buf[1] == sentinel)
    assert torch.any(out != 0)
