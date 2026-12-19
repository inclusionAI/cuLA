# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Architecture checks for the SM90-derived FlashKDA implementation."""

from __future__ import annotations

import torch

_SUPPORTED_COMPUTE_CAPABILITIES = frozenset({(9, 0), (10, 0)})


def is_flashkda_supported(device: torch.device) -> bool:
    """Return whether FlashKDA is supported on *device*.

    SM80 Ampere GPUs use the SM80 K1+K2 kernels. The SM90-derived CuTeDSL
    kernels run on SM90 and SM100 Blackwell GPUs. SM103 is intentionally not
    enabled until it has equivalent hardware validation.
    """
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 8 or (major, minor) in _SUPPORTED_COMPUTE_CAPABILITIES


def assert_flashkda_supported(device: torch.device) -> None:
    """Raise unless *device* is an SM80, SM90 or SM100 CUDA device."""
    if device.type != "cuda":
        raise RuntimeError(f"FlashKDA requires a CUDA device, got {device}.")
    major, minor = torch.cuda.get_device_capability(device)
    if major != 8 and (major, minor) not in _SUPPORTED_COMPUTE_CAPABILITIES:
        raise RuntimeError(
            f"FlashKDA requires an SM80 (Ampere), SM90 (Hopper) or SM100 (Blackwell) device, "
            f"got compute capability sm_{major}{minor}."
        )
