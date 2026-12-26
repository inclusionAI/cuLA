# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for adapting SM80 compiled kernels to the legacy handle contracts."""

from __future__ import annotations

import torch


def run_on_stream(stream, fn):
    """Run ``fn`` on an explicit CUstream, preserving torch's current stream."""
    if stream is None:
        return fn()
    try:
        stream_ptr = int(stream)
    except (TypeError, ValueError):
        return fn()
    current = torch.cuda.current_stream()
    if stream_ptr == current.cuda_stream:
        return fn()
    target = torch.cuda.default_stream() if stream_ptr == 0 else torch.cuda.ExternalStream(stream_ptr)
    with torch.cuda.stream(target):
        return fn()
