# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Public Torch wrapper for SM80 Lightning Attention multi-token (MTP) decode."""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.lightning._alias import _check_alignment, _check_disjoint, _check_out_v_alias, _overlaps
from cula.ops.lightning.sm80.decode_mtp import (
    HEAD_DIM as _HEAD_DIM,
)
from cula.ops.lightning.sm80.decode_mtp import (
    TARGET_ARCH,
    LightningSm80MtpDecodeKernel,
)

MTP_BACKEND_IDENTITY = "cula.lightning.sm80.cutedsl.decode_mtp"
_compiled_variants: dict[tuple, object] = {}


@functools.cache
def _require_sm80_environment(device: torch.device) -> None:
    if torch.device(device).type != "cuda":
        raise ValueError("SM80 MTP decode requires CUDA tensors")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 8:
        raise RuntimeError(f"SM80 MTP decode requires SM80-family hardware, found {capability}")


def _fake_compact(dtype, shape):
    kwargs = {"assumed_align": 16}
    if len(shape) > 1:
        kwargs["stride_order"] = tuple(range(len(shape) - 1, -1, -1))
    return make_fake_compact_tensor(dtype, shape, **kwargs)


def _compile_variant(
    batch: int,
    num_tokens: int,
    qk_heads: int,
    value_heads: int,
    pool_size: int,
    inter_shape: tuple[int, int, int],
    cache_intermediate_states: bool,
    disable_state_update: bool,
):
    schedule = LightningSm80MtpDecodeKernel(
        batch=batch,
        num_tokens=num_tokens,
        qk_heads=qk_heads,
        value_heads=value_heads,
        pool_size=pool_size,
        cache_intermediate_states=cache_intermediate_states,
        disable_state_update=disable_state_update,
    )
    q_fake = _fake_compact(cutlass.Float32, (batch, num_tokens, qk_heads, _HEAD_DIM))
    k_fake = _fake_compact(cutlass.Float32, (batch, num_tokens, qk_heads, _HEAD_DIM))
    v_fake = _fake_compact(cutlass.Float32, (batch, num_tokens, value_heads, _HEAD_DIM))
    out_fake = _fake_compact(cutlass.Float32, (batch, num_tokens, value_heads, _HEAD_DIM))
    s_fake = _fake_compact(cutlass.Float32, (pool_size, value_heads, _HEAD_DIM, _HEAD_DIM))
    inter_fake = _fake_compact(cutlass.Float32, inter_shape)
    decay_fake = _fake_compact(cutlass.Float32, (qk_heads,))
    offsets_fake = _fake_compact(cutlass.Int32, (batch,))
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        schedule,
        q_fake,
        k_fake,
        v_fake,
        s_fake,
        inter_fake,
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


def linear_attention_decode_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    intermediate_states: torch.Tensor,
    out: torch.Tensor,
    decay_scales: torch.Tensor,
    s_offsets: torch.Tensor,
    cu_seqlens: torch.Tensor,
    softmax_scale: float,
    T: int,
    cache_intermediate_states: bool,
    disable_state_update: bool,
    is_varlen: bool,
) -> None:
    """Lightning Attention multi-token decode on SM80 family GPUs.

    Slots outside ``[0, s.shape[0])`` are skipped: state and intermediate
    entries are not written, and the corresponding output rows stay unchanged.
    With state updates enabled, the first batch referencing a duplicated slot
    owns its update; later duplicates are skipped. With
    ``disable_state_update=True`` the state is read-only, so slot sharing is
    allowed for all batches.
    """
    del is_varlen  # reserved for API parity with the SM90+ wrapper
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or out.ndim != 4:
        raise ValueError("q, k, v, out must be rank-4 tensors")
    B, T_q, H, K = q.shape
    if B <= 0 or T <= 0 or H <= 0:
        raise ValueError(f"B, T, and H must be positive, got B={B}, T={T}, H={H}")
    if T_q != T:
        raise ValueError(f"q.shape[1]={T_q} doesn't match T={T}")
    if K != _HEAD_DIM:
        raise ValueError(f"SM80 MTP decode requires K={_HEAD_DIM}, got {K}")
    if k.shape != q.shape:
        raise ValueError("k must have the same shape as q")
    if v.shape[:2] != (B, T) or v.shape[3] != _HEAD_DIM:
        raise ValueError(f"v must have shape ({B},{T},HV,{_HEAD_DIM}), got {tuple(v.shape)}")
    HV = v.shape[2]
    if HV <= 0 or HV < H or HV % H:
        raise ValueError(f"HV ({HV}) must be >= H ({H}) and divisible by H")
    if out.shape != (B, T, HV, _HEAD_DIM):
        raise ValueError(f"out must have shape {(B, T, HV, _HEAD_DIM)}, got {tuple(out.shape)}")
    if _overlaps(out, q) or _overlaps(out, k):
        raise ValueError("out must not overlap q or k")
    _check_out_v_alias(out, v)
    if B > 65535 or HV > 65535:
        raise ValueError(f"SM80 MTP decode grid limits exceeded: B={B}, HV={HV} (max 65535)")
    if s.ndim != 4 or s.shape[1:] != (HV, _HEAD_DIM, _HEAD_DIM):
        raise ValueError(f"s must have shape [pool, HV, V, K]=[*, {HV}, {_HEAD_DIM}, {_HEAD_DIM}], got {tuple(s.shape)}")
    if intermediate_states.ndim != 3:
        raise ValueError("intermediate_states must be rank-3")
    if cache_intermediate_states:
        expected_rows = B * T * HV
        if intermediate_states.shape[1:] != (_HEAD_DIM, _HEAD_DIM) or intermediate_states.shape[0] < expected_rows:
            raise ValueError(
                f"intermediate_states must have shape [>= {expected_rows}, {_HEAD_DIM}, {_HEAD_DIM}] "
                f"when cache_intermediate_states is True, got {tuple(intermediate_states.shape)}"
            )
    for name, tensor, dtype in (
        ("q", q, torch.float32),
        ("k", k, torch.float32),
        ("v", v, torch.float32),
        ("s", s, torch.float32),
        ("intermediate_states", intermediate_states, torch.float32),
        ("out", out, torch.float32),
        ("decay_scales", decay_scales, torch.float32),
        ("s_offsets", s_offsets, torch.int32),
        ("cu_seqlens", cu_seqlens, torch.int32),
    ):
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must use {dtype}, got {tensor.dtype}")
        if not tensor.is_cuda or not tensor.is_contiguous() or tensor.device != q.device:
            raise ValueError(f"{name} must be a contiguous CUDA tensor on {q.device}")
    if decay_scales.ndim != 1 or decay_scales.shape[0] != H:
        raise ValueError(f"decay_scales must have shape ({H},)")
    if s_offsets.shape != (B,):
        raise ValueError(f"s_offsets must have shape ({B},), got {tuple(s_offsets.shape)}")
    _check_alignment(
        (
            ("q", q),
            ("k", k),
            ("v", v),
            ("s", s),
            ("intermediate_states", intermediate_states),
            ("out", out),
            ("decay_scales", decay_scales),
            ("s_offsets", s_offsets),
        )
    )
    if not isinstance(cache_intermediate_states, bool) or not isinstance(disable_state_update, bool):
        raise TypeError("cache_intermediate_states and disable_state_update must be boolean")
    destinations = [("out", out), ("s", s)]
    sources = [
        ("q", q),
        ("k", k),
        ("v", v),
        ("s", s),
        ("decay_scales", decay_scales),
        ("s_offsets", s_offsets),
        ("cu_seqlens", cu_seqlens),
    ]
    if cache_intermediate_states:
        destinations.append(("intermediate_states", intermediate_states))
        sources.append(("intermediate_states", intermediate_states))
    for dname, dst in destinations:
        for sname, src in sources:
            if dname == sname or (dname == "out" and sname in ("q", "k", "v")):
                continue
            _check_disjoint(dst, dname, src, sname)
    _require_sm80_environment(q.device)
    with torch.cuda.device(q.device):
        compiled = _get_compiled_variant(
            B,
            T,
            H,
            HV,
            s.shape[0],
            tuple(intermediate_states.shape),
            cache_intermediate_states,
            disable_state_update,
        )
        compiled(
            q,
            k,
            v,
            s,
            intermediate_states,
            out,
            decay_scales,
            s_offsets,
            cutlass.Float32(float(softmax_scale)),
        )


__all__ = ["MTP_BACKEND_IDENTITY", "linear_attention_decode_mtp"]
