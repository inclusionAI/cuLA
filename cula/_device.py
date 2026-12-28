# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from functools import cache

import torch


@cache
def _device_sm(device: torch.device) -> int:
    if torch.version.hip is not None:
        return 0
    major, minor = torch.cuda.get_device_capability(device)
    return 10 * major + minor


def get_device_sm(device: torch.device) -> int:
    """Return the NVIDIA SM number (e.g. 90, 100, 103), or zero on ROCm."""
    if device.index is None and device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    return _device_sm(device)
