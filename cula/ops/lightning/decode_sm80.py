# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Public Torch wrapper for the SM80 Lightning Attention single-token decode."""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.lightning._alias import _check_alignment, _validate_decode_aliases
from cula.ops.lightning.sm80.decode_kernel import (
    HEAD_DIM as _DECODE_HEAD_DIM,
)
from cula.ops.lightning.sm80.decode_kernel import (
    TARGET_ARCH,
    LightningSm80DecodeKernel,
)

DECODE_BACKEND_IDENTITY = "cula.lightning.sm80.cutedsl.decode"
_compiled_variants: dict[tuple, object] = {}


@functools.cache
def _require_sm80_environment(device: torch.device) -> None:
    if torch.device(device).type != "cuda":
        raise ValueError("SM80 Lightning decode requires CUDA tensors")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 8:
        raise RuntimeError(f"SM80 Lightning decode requires SM80-family hardware, found {capability}")


def _fake_compact(dtype, shape):
    kwargs = {"assumed_align": 16}
    if len(shape) > 1:
        kwargs["stride_order"] = tuple(range(len(shape) - 1, -1, -1))
    return make_fake_compact_tensor(dtype, shape, **kwargs)


def _compile_variant(batch: int, qk_heads: int, value_heads: int, pool_rows: int):
    schedule = LightningSm80DecodeKernel(
        batch=batch, qk_heads=qk_heads, value_heads=value_heads, pool_size=pool_rows // value_heads
    )
    q_fake = _fake_compact(cutlass.BFloat16, (batch, qk_heads, _DECODE_HEAD_DIM))
    k_fake = _fake_compact(cutlass.BFloat16, (batch, qk_heads, _DECODE_HEAD_DIM))
    v_fake = _fake_compact(cutlass.BFloat16, (batch, value_heads, _DECODE_HEAD_DIM))
    out_fake = _fake_compact(cutlass.BFloat16, (batch, value_heads, _DECODE_HEAD_DIM))
    s_fake = _fake_compact(cutlass.Float32, (pool_rows, _DECODE_HEAD_DIM, _DECODE_HEAD_DIM))
    decay_fake = _fake_compact(cutlass.Float32, (value_heads,))
    offsets_fake = _fake_compact(cutlass.Int32, (batch,))
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        schedule,
        q_fake,
        k_fake,
        v_fake,
        s_fake,
        out_fake,
        decay_fake,
        offsets_fake,
        cutlass.Float32(1.0),
        stream_fake,
    )


def _get_compiled_variant(*key):
    compiled = _compiled_variants.get(key)
    if compiled is None:
        compiled = _compile_variant(*key)
        _compiled_variants[key] = compiled
    return compiled


def linear_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    stride_q: int,
    stride_k: int,
    stride_v: int,
    stride_s: int,
    stride_o: int,
    s_offsets: torch.Tensor,
    decay_scales: torch.Tensor,
    HEAD_DIM: int,
    K_SPLIT_DIM: int,
    V_SPLIT_DIM: int,
) -> None:
    """Single-token Lightning Attention decode (SM80 family), in-place on out/s.

    ``stride_*`` arguments are accepted for interface parity with the Triton
    seg_la_d_kernel wrapper and ignored (contiguous tensors are required).
    ``s_offsets`` must hold ``0 <= slot < s.shape[0] // HV``; first occurrence
    of a duplicated slot owns the state update, later duplicates are skipped
    like invalid slots: state is untouched and their ``out`` rows are unchanged.
    """
    del stride_q, stride_k, stride_v, stride_s, stride_o
    if HEAD_DIM != _DECODE_HEAD_DIM:
        raise ValueError(f"SM80 decode requires HEAD_DIM={_DECODE_HEAD_DIM}, got {HEAD_DIM}")
    if K_SPLIT_DIM != HEAD_DIM or V_SPLIT_DIM != HEAD_DIM:
        raise NotImplementedError("SM80 decode does not support K/V splitting")
    if q.ndim != 3 or q.shape[2] != _DECODE_HEAD_DIM:
        raise ValueError(f"q must have shape (B, H, {HEAD_DIM}), got {tuple(q.shape)}")
    if k.shape != q.shape:
        raise ValueError(f"k must have the same shape as q, got k={tuple(k.shape)}, q={tuple(q.shape)}")
    batch, qk_heads, _ = q.shape
    if v.ndim != 3 or v.shape[0] != batch or v.shape[2] != _DECODE_HEAD_DIM:
        raise ValueError(f"v must have shape ({batch}, HV, {HEAD_DIM}), got {tuple(v.shape)}")
    value_heads = v.shape[1]
    if value_heads < qk_heads or value_heads % qk_heads:
        raise ValueError(f"HV ({value_heads}) must be >= H ({qk_heads}) and divisible by H")
    if out.shape != (batch, value_heads, _DECODE_HEAD_DIM):
        raise ValueError(f"out must have shape {(batch, value_heads, _DECODE_HEAD_DIM)}, got {tuple(out.shape)}")
    _validate_decode_aliases(q, k, v, s, out, decay_scales, s_offsets)
    _check_alignment(
        (
            ("q", q),
            ("k", k),
            ("v", v),
            ("s", s),
            ("out", out),
            ("decay_scales", decay_scales),
            ("s_offsets", s_offsets),
        )
    )
    if batch > 65535 or value_heads > 65535:
        raise ValueError(f"SM80 single-token decode grid limits exceeded: B={batch}, HV={value_heads} (max 65535)")
    if s.ndim != 3 or s.shape[1:] != (_DECODE_HEAD_DIM, _DECODE_HEAD_DIM):
        raise ValueError(
            f"s must have shape [pool*HV, V, K]=[*, {_DECODE_HEAD_DIM}, {_DECODE_HEAD_DIM}], got {tuple(s.shape)}"
        )
    if s.shape[0] % value_heads:
        raise ValueError(f"s.shape[0] must be divisible by HV={value_heads}, got {s.shape[0]}")
    for name, tensor, dtype in (
        ("q", q, torch.bfloat16),
        ("k", k, torch.bfloat16),
        ("v", v, torch.bfloat16),
        ("out", out, torch.bfloat16),
        ("s", s, torch.float32),
        ("decay_scales", decay_scales, torch.float32),
        ("s_offsets", s_offsets, torch.int32),
    ):
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must use {dtype}, got {tensor.dtype}")
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous CUDA tensor")
        if tensor.device != q.device:
            raise ValueError("all inputs must be on the same CUDA device")
    if decay_scales.ndim != 1 or decay_scales.shape[0] not in (qk_heads, value_heads):
        raise ValueError(f"decay_scales must have shape ({qk_heads},) or ({value_heads},)")
    if decay_scales.shape[0] != value_heads:
        raise ValueError("SM80 decode wrapper expects decay_scales already expanded to HV")
    if s_offsets.shape != (batch,):
        raise ValueError(f"s_offsets must have shape ({batch},), got {tuple(s_offsets.shape)}")
    _require_sm80_environment(q.device)
    with torch.cuda.device(q.device):
        compiled = _get_compiled_variant(batch, qk_heads, value_heads, s.shape[0])
        compiled(q, k, v, s, out, decay_scales, s_offsets, cutlass.Float32(float(softmax_scale)))


__all__ = ["DECODE_BACKEND_IDENTITY", "linear_attention_decode"]
