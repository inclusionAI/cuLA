# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 registry and dispatch checks for fused KDA conv-MTP kernels."""

import pytest
import torch

from cula.kernels import get_kernel

KERNELS = ("kda_conv_decode_mtp_verify", "kda_conv_decode_mtp_kvbuffer")


@pytest.mark.parametrize("name", KERNELS)
def test_registry_advertises_sm80(name):
    assert "sm80" in get_kernel(name).architectures


@pytest.mark.cula_slow
def test_sm80_dispatch_smoke():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8:
        pytest.skip("SM80-family CUDA device required")
    from tests.test_kda_conv_mtp import _make_inputs, _run_cula
    from tests.test_kda_conv_mtp_kvbuffer import _run_pair

    N, T, H, HV, K, V = 2, 4, 8, 8, 128, 128
    inp = _make_inputs(N, T, H, HV, K, V, "safe", seed=0)
    verify = _run_cula(inp, N, T, H, HV, K, V, K**-0.5, -5.0, "auto")
    torch.cuda.synchronize()
    assert torch.isfinite(verify["o"]).all()

    _, out_base, out_fused, *_ = _run_pair(2, 4, 8, 8, gate="safe", seed=0)
    torch.cuda.synchronize()
    assert torch.isfinite(out_base).all()
    assert torch.isfinite(out_fused).all()
