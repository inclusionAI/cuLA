import pytest
import torch

from cula.utils import get_device_sm_version
from cula.ops.lightning.prefill import _cuda_device, _device_capability


def _different_device_pair():
    if not torch.cuda.is_available():
        return None
    caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    for i in range(len(caps)):
        for j in range(i + 1, len(caps)):
            if caps[i] != caps[j]:
                return i, j, caps[i], caps[j]
    return None


_PAIR = _different_device_pair()


@pytest.mark.skipif(_PAIR is None, reason="requires two CUDA devices with different capabilities")
def test_device_capability_caches_follow_set_device():
    i, j, cap_i, cap_j = _PAIR
    old = torch.cuda.current_device()
    try:
        torch.cuda.set_device(i)
        assert get_device_sm_version() == cap_i
        assert _device_capability(_cuda_device(torch.device("cuda"))) == cap_i

        torch.cuda.set_device(j)
        assert get_device_sm_version() == cap_j
        assert _device_capability(_cuda_device(torch.device("cuda"))) == cap_j
    finally:
        torch.cuda.set_device(old)
