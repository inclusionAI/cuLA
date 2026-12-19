# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention MTP decode tests (run on SM80-family GPUs)."""

from __future__ import annotations

import pytest
import torch

from cula.lightning.la_decode_mtp import linear_attention_decode_mtp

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
        q, k, v, s, inter, out,
        decay_scales=decay, s_offsets=offsets, cu_seqlens=cu,
        softmax_scale=scale, T=T, cache_intermediate_states=cache,
        disable_state_update=disable, is_varlen=False,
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
    scale = D ** -0.5
    decay = 0.3 * torch.arange(H, device="cuda", dtype=torch.float32) / H
    q, k, v, state = _inputs(B, T, H, HV)
    o_ref, s_ref, _ = _ref(q, k, v, state, decay, scale, T)
    o_got, s_got, _ = _run(q, k, v, state, decay, scale, T)
    assert _rmse_rel(o_got, o_ref) < 0.01
    assert _rmse_rel(s_got, s_ref) < 0.001


def test_sm80_mtp_cache_all_and_disable_state_update():
    B, T, H, HV = 2, 3, 8, 8
    scale = D ** -0.5
    decay = 0.2 * torch.rand(H, device="cuda", dtype=torch.float32) + 0.05
    q, k, v, state = _inputs(B, T, H, HV, seed=5)
    o_ref, _, inter_ref = _ref(q, k, v, state, decay, scale, T, cache=True)
    o_got, s_got, inter_got = _run(q, k, v, state, decay, scale, T, cache=True, disable=True)
    assert _rmse_rel(o_got, o_ref) < 0.01
    assert _rmse_rel(inter_got, inter_ref) < 0.001
    assert torch.equal(s_got, state)


def test_sm80_mtp_skip_negative_offset():
    B, T, H, HV = 3, 2, 8, 8
    scale = D ** -0.5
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
