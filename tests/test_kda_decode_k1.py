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

"""Focused checks for the SM80 register-resident K1 decode kernel: dispatch and
upper-bound pool-index guard (state/output untouched for invalid slots)."""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.kda import kda_decode
from cula.ops.kda.decode import k1 as k1_mod
from tests.test_kda_decode import make_inputs, torch_kda_decode_ref

pytestmark = pytest.mark.cula_slow

K, V = 128, 128


def test_k1_dispatch_vk_dense():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8:
        pytest.skip("K1 dispatch requires SM80-family device")
    N, H, HV = 3, 8, 16
    q, k, v, a, b, A_log, dt_bias, state = make_inputs(N, H, HV, K, V)
    before = len(k1_mod._compiled_k1)
    kda_decode(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q.unsqueeze(1).contiguous(),
        k=k.unsqueeze(1).contiguous(),
        v=v.unsqueeze(1).contiguous(),
        a=a.unsqueeze(1).contiguous(),
        b=b.unsqueeze(1).contiguous(),
        initial_state_source=state.clone(),
        initial_state_indices=torch.arange(N, device="cuda", dtype=torch.int32),
        scale=K**-0.5,
    )
    assert len(k1_mod._compiled_k1) > before, "vk dense decode did not use the K1 kernel"


def test_k1_out_of_range_pool_index_skips():
    N, H, HV = 3, 8, 16
    q, k, v, a, b, A_log, dt_bias, state0 = make_inputs(N, H, HV, K, V)
    pool_size = 2
    state_pool = torch.zeros(pool_size, HV, V, K, device="cuda", dtype=torch.float32)
    state_pool[0] = state0[0]
    state_before = state_pool.clone()
    # slot 0 valid, slot 5 >= pool_size (guard), slot -1 (pad)
    indices = torch.tensor([0, 5, -1], device="cuda", dtype=torch.int32)

    o = kda_decode(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q.unsqueeze(1).contiguous(),
        k=k.unsqueeze(1).contiguous(),
        v=v.unsqueeze(1).contiguous(),
        a=a.unsqueeze(1).contiguous(),
        b=b.unsqueeze(1).contiguous(),
        initial_state_source=state_pool,
        initial_state_indices=indices,
        scale=K**-0.5,
    )
    torch.cuda.synchronize()

    # Invalid slots leave the pool untouched and return zero output; valid slot 0 is updated.
    assert torch.equal(state_pool[1], state_before[1])
    assert not torch.equal(state_pool[0], state_before[0])
    assert torch.all(o[1] == 0) and torch.all(o[2] == 0)

    o_ref, s_ref = torch_kda_decode_ref(
        q.float(),
        k.float(),
        v.float(),
        a,
        b.float(),
        A_log,
        dt_bias,
        state_before[0:1].clone(),
        K**-0.5,
    )
    assert (o[0, 0].float() - o_ref[0]).abs().max().item() <= 3e-2
    assert (state_pool[0] - s_ref[0]).abs().max().item() <= 3e-2


def test_tiled_pad_returns_zero_output():
    N, H, HV, K, V = 3, 8, 16, 128, 64  # V=64 keeps this on the tiled kernel route
    q, k, v, a, b, A_log, dt_bias, state0 = make_inputs(N, H, HV, K, V)
    pool_size = 2
    state_pool = torch.zeros(pool_size, HV, V, K, device="cuda", dtype=torch.float32)
    state_pool[0] = state0[0]
    state_before = state_pool.clone()
    indices = torch.tensor([0, 5, -1], device="cuda", dtype=torch.int32)
    o = kda_decode(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q.unsqueeze(1).contiguous(),
        k=k.unsqueeze(1).contiguous(),
        v=v.unsqueeze(1).contiguous(),
        a=a.unsqueeze(1).contiguous(),
        b=b.unsqueeze(1).contiguous(),
        initial_state_source=state_pool,
        initial_state_indices=indices,
        scale=K**-0.5,
    )
    torch.cuda.synchronize()
    assert torch.all(o[1] == 0) and torch.all(o[2] == 0)
    assert torch.equal(state_pool[1], state_before[1])
    assert not torch.equal(state_pool[0], state_before[0])


def test_tiled_large_batch_pad_returns_zero_output():
    N, H, HV, K, V = 1024, 1, 1, 128, 64
    q, k, v, a, b, A_log, dt_bias, state0 = make_inputs(N, H, HV, K, V)
    state_pool = state0[:1].clone()
    state_before = state_pool.clone()
    indices = torch.full((N,), 5, device="cuda", dtype=torch.int32)
    o = kda_decode(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q.unsqueeze(1).contiguous(),
        k=k.unsqueeze(1).contiguous(),
        v=v.unsqueeze(1).contiguous(),
        a=a.unsqueeze(1).contiguous(),
        b=b.unsqueeze(1).contiguous(),
        initial_state_source=state_pool,
        initial_state_indices=indices,
        scale=K**-0.5,
    )
    torch.cuda.synchronize()
    assert torch.all(o == 0)
    assert torch.equal(state_pool, state_before)


def test_rejects_misaligned_state_view():
    N, H, HV, K, V = 3, 8, 16, 128, 64
    q, k, v, a, b, A_log, dt_bias, state0 = make_inputs(N, H, HV, K, V)
    flat = torch.empty(state0.numel() + 1, dtype=state0.dtype, device=state0.device)
    misaligned = flat[1:].view_as(state0)
    with pytest.raises(ValueError, match="16-byte aligned"):
        kda_decode(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q.unsqueeze(1).contiguous(),
            k=k.unsqueeze(1).contiguous(),
            v=v.unsqueeze(1).contiguous(),
            a=a.unsqueeze(1).contiguous(),
            b=b.unsqueeze(1).contiguous(),
            initial_state_source=misaligned,
            initial_state_indices=torch.arange(N, device="cuda", dtype=torch.int32),
            scale=K**-0.5,
        )
