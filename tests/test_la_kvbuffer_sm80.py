# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention KV-buffer verify/state-update tests (SM8x GPUs)."""

from __future__ import annotations

import pytest
import torch

from cula.lightning.la_decode_mtp import linear_attention_decode_mtp
from cula.lightning.la_state_update_kvbuffer import (
    linear_attention_state_update_kvbuffer,
    linear_attention_state_update_kvbuffer_fused,
)
from cula.lightning.la_verify_kvbuffer import linear_attention_verify_kvbuffer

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
    scale = D ** -0.5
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
    scale = D ** -0.5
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
    linear_attention_state_update_kvbuffer_fused(
        k_fused, v_fused, s_fused, decay_fused, h0, accepted, T
    )
    assert torch.equal(s_fused, s_expected)
