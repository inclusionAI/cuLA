# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Architecture checks for the SM90-derived FlashKDA implementation."""

from __future__ import annotations

import torch

from cula._device import get_device_sm

_SUPPORTED_SMS = frozenset({90, 100})


def is_flashkda_supported(device: torch.device) -> bool:
    """Return whether FlashKDA is supported on *device*.

    The CuTeDSL kernels are implemented with the SM90 FlashKDA pipeline, which
    is also executable on SM100 Blackwell GPUs. SM103 is intentionally not
    enabled until it has equivalent hardware validation.
    """
    return device.type == "cuda" and get_device_sm(device) in _SUPPORTED_SMS


def assert_flashkda_supported(device: torch.device) -> None:
    """Raise unless *device* is an SM90 or SM100 CUDA device."""
    if device.type != "cuda":
        raise RuntimeError(f"FlashKDA requires a CUDA device, got {device}.")
    sm = get_device_sm(device)
    if sm not in _SUPPORTED_SMS:
        raise RuntimeError(f"FlashKDA requires an SM90 (Hopper) or SM100 (Blackwell) device, got compute capability sm_{sm}.")
