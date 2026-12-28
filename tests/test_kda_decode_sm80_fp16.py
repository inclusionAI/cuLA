#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for 16-bit recurrent state storage (FP16/BF16) with FP32 math.

The kernel keeps the delta-rule update in FP32 registers/SMEM and rounds the
state once when storing back to the 16-bit state tensor. Error should stay at
the state-storage rounding scale (~1e-3), well inside the bf16 output tolerance.
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.kda import kda_decode, kda_packed_decode
from tests.test_kda_decode import make_inputs

pytestmark = pytest.mark.cula_slow

K = 128
STATE_ATOL = {torch.float16: 2e-3, torch.bfloat16: 1e-2}
OUT_ATOL = 2e-2


def _run_dense(state_dtype, N=8, H=8, HV=16, K=K, V=128, state_layout="vk"):
    scale = K**-0.5
    q, k, v, a, b, A_log, dt_bias, state = make_inputs(N, H, HV, K, V)
    if state_layout == "kv":
        state = state.permute(0, 1, 3, 2).contiguous()
    indices = torch.arange(N, device="cuda", dtype=torch.int32)

    ref_state = state.clone()
    o_ref = kda_decode(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q.unsqueeze(1).contiguous(),
        k=k.unsqueeze(1).contiguous(),
        v=v.unsqueeze(1).contiguous(),
        a=a.unsqueeze(1).contiguous(),
        b=b.unsqueeze(1).contiguous(),
        initial_state_source=ref_state,
        initial_state_indices=indices,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        state_layout=state_layout,
    )

    lp_state = state.to(state_dtype).contiguous()
    o_lp = kda_decode(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q.unsqueeze(1).contiguous(),
        k=k.unsqueeze(1).contiguous(),
        v=v.unsqueeze(1).contiguous(),
        a=a.unsqueeze(1).contiguous(),
        b=b.unsqueeze(1).contiguous(),
        initial_state_source=lp_state,
        initial_state_indices=indices,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        state_layout=state_layout,
    )
    torch.cuda.synchronize()
    assert lp_state.dtype == state_dtype
    o_diff = (o_ref.float() - o_lp.float()).abs().max().item()
    s_diff = (ref_state - lp_state.float()).abs().max().item()
    assert o_diff <= OUT_ATOL, f"output max diff {o_diff}"
    assert s_diff <= STATE_ATOL[state_dtype], f"state max diff {s_diff}"
    return o_diff, s_diff


@pytest.mark.parametrize("state_dtype", [torch.float16, torch.bfloat16])
def test_dense_16bit_state(state_dtype):
    o_diff, s_diff = _run_dense(state_dtype)
    print(f"dense {state_dtype}: output_max={o_diff:.3e} state_max={s_diff:.3e}")


@pytest.mark.parametrize("state_dtype", [torch.float16, torch.bfloat16])
def test_varlen_16bit_state(state_dtype):
    N, H, HV, K, V = 8, 8, 16, 128, 128
    scale = K**-0.5
    q, k, v, a, b, A_log, dt_bias, state = make_inputs(N, H, HV, K, V)

    def run(state_t):
        s = state_t.clone()
        o = kda_decode(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q.unsqueeze(0).contiguous(),
            k=k.unsqueeze(0).contiguous(),
            v=v.unsqueeze(0).contiguous(),
            a=a.contiguous(),
            b=b.contiguous(),
            initial_state_source=s,
            initial_state_indices=torch.arange(N, device="cuda", dtype=torch.int32),
            cu_seqlens=torch.arange(N + 1, device="cuda", dtype=torch.int32),
            scale=scale,
            use_qk_l2norm_in_kernel=True,
        )
        return o, s

    o_ref, s_ref = run(state)
    o_lp, s_lp = run(state.to(state_dtype).contiguous())
    torch.cuda.synchronize()
    assert (o_ref.float() - o_lp.float()).abs().max().item() <= OUT_ATOL
    assert (s_ref - s_lp.float()).abs().max().item() <= STATE_ATOL[state_dtype]


@pytest.mark.parametrize("state_dtype", [torch.float16, torch.bfloat16])
def test_kv_layout_16bit_state(state_dtype):
    _run_dense(state_dtype, state_layout="kv")


def test_packed_dense_16bit_state():
    N, H, HV, K, V = 8, 8, 16, 128, 128
    scale = K**-0.5
    q, k, v, a, b, A_log, dt_bias, state = make_inputs(N, H, HV, K, V)
    mixed = torch.cat([q.view(N, -1), k.view(N, -1), v.view(N, -1)], dim=-1)
    indices = torch.arange(N, device="cuda", dtype=torch.int32)

    def run(state_t):
        s = state_t.clone()
        o = kda_packed_decode(
            mixed,
            a.unsqueeze(1).contiguous(),
            b.unsqueeze(1).contiguous(),
            A_log=A_log,
            dt_bias=dt_bias,
            state=s,
            state_indices=indices,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
        )
        return o, s

    o_ref, s_ref = run(state)
    o_lp, s_lp = run(state.to(torch.float16).contiguous())
    torch.cuda.synchronize()
    assert (o_ref.float() - o_lp.float()).abs().max().item() <= OUT_ATOL
    assert (s_ref - s_lp.float()).abs().max().item() <= STATE_ATOL[torch.float16]


def test_large_batch_16bit_state():
    # N >= SMALL_BATCH_THRESHOLD exercises the large-batch kernel store path.
    # V=64 makes K1 ineligible so this reaches the tiled large-batch kernel.
    N, H, HV, K, V = 1024, 1, 1, 128, 64
    scale = K**-0.5
    q, k, v, a, b, A_log, dt_bias, state = make_inputs(N, H, HV, K, V)
    indices = torch.arange(N, device="cuda", dtype=torch.int32)

    def run(state_t):
        s = state_t.clone()
        o = kda_decode(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q.unsqueeze(1).contiguous(),
            k=k.unsqueeze(1).contiguous(),
            v=v.unsqueeze(1).contiguous(),
            a=a.unsqueeze(1).contiguous(),
            b=b.unsqueeze(1).contiguous(),
            initial_state_source=s,
            initial_state_indices=indices,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
        )
        return o, s

    o_ref, s_ref = run(state)
    o_lp, s_lp = run(state.to(torch.float16).contiguous())
    torch.cuda.synchronize()
    assert (o_ref.float() - o_lp.float()).abs().max().item() <= OUT_ATOL
    assert (s_ref - s_lp.float()).abs().max().item() <= STATE_ATOL[torch.float16]
