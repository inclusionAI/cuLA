# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from cula.ops.lightning.prefill import _cuda_device, _device_capability
from cula.utils import _get_device_sm_version, get_device_sm_version


def _different_device_pair():
    if not torch.cuda.is_available():
        return None
    caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    for i in range(len(caps)):
        for j in range(i + 1, len(caps)):
            if caps[i] != caps[j]:
                return i, j, caps[i], caps[j]
    return None


def test_device_capability_caches_follow_current_device_mocked(monkeypatch):
    caps = {0: (8, 0), 1: (9, 0)}
    current = {"idx": 0}
    prop_calls: list[torch.device] = []
    cap_calls: list[torch.device] = []

    def fake_current_device() -> int:
        return current["idx"]

    def fake_get_device_properties(device):
        dev = torch.device(device)
        assert dev.type == "cuda" and dev.index is not None
        prop_calls.append(dev)
        major, minor = caps[dev.index]
        return SimpleNamespace(major=major, minor=minor)

    def fake_get_device_capability(device):
        dev = torch.device(device)
        assert dev.type == "cuda" and dev.index is not None
        cap_calls.append(dev)
        return caps[dev.index]

    monkeypatch.setattr(torch.cuda, "current_device", fake_current_device)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_get_device_properties)
    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_get_device_capability)

    _get_device_sm_version.cache_clear()
    _device_capability.cache_clear()
    try:
        current["idx"] = 0
        assert get_device_sm_version(None) == (8, 0)
        assert get_device_sm_version("cuda") == (8, 0)
        assert get_device_sm_version(torch.device("cuda")) == (8, 0)
        assert get_device_sm_version("cuda:0") == (8, 0)
        assert prop_calls == [torch.device("cuda:0")]

        assert _device_capability(_cuda_device("cuda")) == (8, 0)
        assert _device_capability(_cuda_device(torch.device("cuda"))) == (8, 0)
        assert _device_capability(_cuda_device("cuda:0")) == (8, 0)
        assert cap_calls == [torch.device("cuda:0")]

        current["idx"] = 1
        assert get_device_sm_version(None) == (9, 0)
        assert get_device_sm_version("cuda") == (9, 0)
        assert get_device_sm_version(torch.device("cuda")) == (9, 0)
        assert get_device_sm_version("cuda:0") == (8, 0)
        assert prop_calls == [torch.device("cuda:0"), torch.device("cuda:1")]

        assert _device_capability(_cuda_device("cuda")) == (9, 0)
        assert _device_capability(_cuda_device(torch.device("cuda"))) == (9, 0)
        assert _device_capability(_cuda_device("cuda:0")) == (8, 0)
        assert cap_calls == [torch.device("cuda:0"), torch.device("cuda:1")]
    finally:
        _get_device_sm_version.cache_clear()
        _device_capability.cache_clear()


_PAIR = _different_device_pair()


@pytest.mark.skipif(_PAIR is None, reason="requires two CUDA devices with different capabilities")
def test_device_capability_caches_follow_set_device():
    i, j, cap_i, cap_j = _PAIR
    old = torch.cuda.current_device()
    _get_device_sm_version.cache_clear()
    _device_capability.cache_clear()
    try:
        torch.cuda.set_device(i)
        assert get_device_sm_version() == cap_i
        assert get_device_sm_version("cuda") == cap_i
        assert get_device_sm_version(torch.device("cuda")) == cap_i
        assert _device_capability(_cuda_device(torch.device("cuda"))) == cap_i

        torch.cuda.set_device(j)
        assert get_device_sm_version() == cap_j
        assert get_device_sm_version("cuda") == cap_j
        assert get_device_sm_version(torch.device("cuda")) == cap_j
        assert get_device_sm_version(f"cuda:{i}") == cap_i
        assert _device_capability(_cuda_device(torch.device("cuda"))) == cap_j
        assert _device_capability(_cuda_device(f"cuda:{i}")) == cap_i
    finally:
        torch.cuda.set_device(old)
        _get_device_sm_version.cache_clear()
        _device_capability.cache_clear()
