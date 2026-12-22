# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 registry/dispatch checks for the KDA KV-buffer flush operators."""

import pytest
import torch

import cula.kda
import cula.kernels.kda as kernels_kda
from cula.kda import kda_flush_kvbuffer, kda_flush_kvbuffer_all_layers
from cula.kernels import get_kernel
from cula.ops.kda.decode import mtp_kvbuffer

FLUSH_NAMES = ("kda_flush_kvbuffer", "kda_flush_kvbuffer_all_layers")


@pytest.mark.parametrize("name", FLUSH_NAMES)
def test_sm80_flush_kvbuffer_registry_and_export(name):
    spec = get_kernel(name)
    assert "sm80" in spec.architectures
    assert spec.family == "kda" and spec.level == "operator"
    expected = getattr(mtp_kvbuffer, name)
    assert getattr(kernels_kda, name) is expected
    assert getattr(cula.kda, name) is expected


def _reference_flush(state, d_buf, k_buf, g_buf, accept_len):
    out = state.clone()
    for t in range(d_buf.shape[-3]):
        mask = (t < accept_len)[..., None, None]
        decay = torch.where(mask, g_buf[..., t, :, :], torch.ones_like(g_buf[..., t, :, :]))
        u = torch.where(mask, d_buf[..., t, :, :], torch.zeros_like(d_buf[..., t, :, :]))
        kk = torch.where(mask, k_buf[..., t, :, :], torch.zeros_like(k_buf[..., t, :, :]))
        out = out * decay[..., None, :] + u[..., :, None] * kk[..., None, :]
    return out


def _skip_unless_sm80():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8:
        pytest.skip("SM80-family CUDA device required")


def test_sm80_flush_kvbuffer_dispatch():
    _skip_unless_sm80()
    torch.manual_seed(0)
    N, T, HV, K, V = 2, 3, 2, 128, 32
    pool = 4
    indices = torch.tensor([3, 1], dtype=torch.int32, device="cuda")
    accept_len = torch.tensor([1, T], dtype=torch.int32, device="cuda")
    state = torch.randn(pool, HV, V, K, dtype=torch.float32, device="cuda")
    d_buf = torch.randn(N, T, HV, V, dtype=torch.float32, device="cuda")
    k_buf = torch.randn(N, T, HV, K, dtype=torch.float32, device="cuda")
    g_buf = torch.rand(N, T, HV, K, dtype=torch.float32, device="cuda")

    updated = kda_flush_kvbuffer(state.clone(), indices, d_buf, k_buf, g_buf, accept_len)
    expected = _reference_flush(state[indices], d_buf, k_buf, g_buf, accept_len.float())
    torch.cuda.synchronize()
    torch.testing.assert_close(updated[indices], expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(updated[[0, 2]], state[[0, 2]])


def test_sm80_flush_kvbuffer_all_layers_dispatch():
    _skip_unless_sm80()
    torch.manual_seed(0)
    L, N, T, HV, K, V = 2, 2, 3, 2, 128, 32
    pool = 4
    indices = torch.tensor([3, 1], dtype=torch.int32, device="cuda")
    accept_len = torch.tensor([1, T], dtype=torch.int32, device="cuda")
    state = torch.randn(L, pool, HV, V, K, dtype=torch.float32, device="cuda")
    d_buf = torch.randn(L, N, T, HV, V, dtype=torch.float32, device="cuda")
    k_buf = torch.randn(L, N, T, HV, K, dtype=torch.float32, device="cuda")
    g_buf = torch.rand(L, N, T, HV, K, dtype=torch.float32, device="cuda")

    updated = kda_flush_kvbuffer_all_layers(state.clone(), indices, d_buf, k_buf, g_buf, accept_len)
    expected = _reference_flush(
        state[:, indices], d_buf, k_buf, g_buf, accept_len.unsqueeze(0).expand(L, N).float()
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(updated[:, indices], expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(updated[:, [0, 2]], state[:, [0, 2]])
