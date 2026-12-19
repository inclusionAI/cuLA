# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 Lightning Attention single-token decode tests (run on SM80-family GPUs)."""

from __future__ import annotations

import pytest
import torch

from cula.lightning import lightning_attn_fwd
from cula.ops.lightning.decode import linear_attention_decode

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
        q, k, v, state_pool.reshape(slots * HV, D, D), out,
        softmax_scale=scale,
        stride_q=0, stride_k=0, stride_v=0, stride_s=0, stride_o=0,
        s_offsets=offsets,
        decay_scales=decay_scales,
        HEAD_DIM=D, K_SPLIT_DIM=D, V_SPLIT_DIM=D,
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
    scale = D ** -0.5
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
    scale = D ** -0.5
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
    scale = D ** -0.5
    q, k, v, state = _make_inputs(B, H)
    zero_state = torch.zeros_like(state)
    decay = 0.3 * torch.ones(H, device="cuda", dtype=torch.float32)
    o_ref, s_ref = _torch_la_decode_ref(q, k, v, zero_state, decay, scale)
    o_got, s_got = _run_decode(q, k, v, zero_state, decay, scale)
    assert ((o_got.float() - o_ref.float()).pow(2).mean().sqrt() / o_ref.float().abs().max()).item() < 0.01
    assert ((s_got - s_ref).pow(2).mean().sqrt() / s_ref.abs().max()).item() < 0.001


def test_sm80_prefill_to_decode_state_continuity() -> None:
    B, T, H, HV = 1, 70, 4, 4
    scale = D ** -0.5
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
