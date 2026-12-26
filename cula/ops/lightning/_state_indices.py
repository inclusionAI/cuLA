# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Capture-safe device-side state-index sanitization for packed prefill."""

from __future__ import annotations

import torch


def sanitize_state_indices(indices: torch.Tensor, pool_size: int, device: torch.device) -> torch.Tensor:
    """Map invalid/duplicate slots to -1; first occurrence of a slot wins.

    All operations use fixed shapes and stay on the device so the result can be
    recomputed inside a CUDA Graph capture/replay without host reads.
    """
    raw = indices.to(device=device)
    if raw.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"initial_state_indices must be int32 or int64, got {raw.dtype}")
    idx = raw.to(torch.int64)
    sorted_vals, order = torch.sort(idx, stable=True)
    duplicate = torch.zeros_like(sorted_vals, dtype=torch.bool)
    if idx.numel() > 1:
        dup_sorted = torch.zeros_like(sorted_vals, dtype=torch.bool)
        dup_sorted[1:] = sorted_vals[1:] == sorted_vals[:-1]
        duplicate.scatter_(0, order, dup_sorted)
    valid = (idx >= 0) & (idx < int(pool_size)) & ~duplicate
    return torch.where(valid, idx, torch.full_like(idx, -1)).to(torch.int32)


__all__ = ["sanitize_state_indices"]
