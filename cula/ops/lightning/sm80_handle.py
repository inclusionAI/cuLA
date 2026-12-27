# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for adapting SM80 compiled kernels to the legacy handle contracts."""

from __future__ import annotations

import torch


def run_on_stream(stream, fn, device=None):
    """Run ``fn`` on an explicit CUstream, preserving torch's current stream."""
    if stream is None:
        return fn()
    stream_device = None
    if isinstance(stream, torch.cuda.Stream):
        stream_device = stream.device
        stream_ptr = int(stream.cuda_stream)
        if device is None:
            device = stream_device
        elif torch.device(device) != stream_device:
            raise ValueError(f"stream device {stream_device} does not match tensor device {device}")
    else:
        try:
            stream_ptr = int(stream)
        except (TypeError, ValueError):
            return fn()
    with torch.cuda.device(device):
        current = torch.cuda.current_stream(device)
        if stream_ptr == current.cuda_stream:
            return fn()
        if stream_ptr == 0:
            target = torch.cuda.default_stream(device)
        else:
            target = torch.cuda.ExternalStream(stream_ptr, device=device)
        with torch.cuda.stream(target):
            return fn()
