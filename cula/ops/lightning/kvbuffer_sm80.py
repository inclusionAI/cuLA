# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Public Torch wrappers for SM80 Lightning Attention KV-buffer kernels."""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.lightning._alias import _check_alignment, _check_disjoint, _check_out_v_alias, _overlaps
from cula.ops.lightning.sm80.kvbuffer import (
    HEAD_DIM as _HEAD_DIM,
)
from cula.ops.lightning.sm80.kvbuffer import (
    TARGET_ARCH,
    LightningSm80StateUpdateKvbufferKernel,
    LightningSm80VerifyKvbufferKernel,
)

KVBUFFER_BACKEND_IDENTITY = "cula.lightning.sm80.cutedsl.kvbuffer"
_verify_cache: dict[tuple, object] = {}
_update_cache: dict[tuple, object] = {}


@functools.cache
def _require_sm80_environment(device: torch.device) -> None:
    if torch.device(device).type != "cuda":
        raise ValueError("SM80 KV-buffer kernels require CUDA tensors")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 8:
        raise RuntimeError(f"SM80 KV-buffer kernels require SM80-family hardware, found {capability}")


def _fake_compact(dtype, shape):
    kwargs = {"assumed_align": 16}
    if len(shape) > 1:
        kwargs["stride_order"] = tuple(range(len(shape) - 1, -1, -1))
    return make_fake_compact_tensor(dtype, shape, **kwargs)


def _check_common(tensors, device):
    for name, tensor, dtype in tensors:
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must use {dtype}, got {tensor.dtype}")
        if not tensor.is_cuda or not tensor.is_contiguous() or tensor.device != device:
            raise ValueError(f"{name} must be a contiguous CUDA tensor on {device}")


def _verify_compiled(batch: int, num_tokens: int, qk_heads: int, value_heads: int, pool: int, write_kv: bool):
    key = (batch, num_tokens, qk_heads, value_heads, pool, write_kv)
    compiled = _verify_cache.get(key)
    if compiled is not None:
        return compiled
    schedule = LightningSm80VerifyKvbufferKernel(
        batch=batch,
        num_tokens=num_tokens,
        qk_heads=qk_heads,
        value_heads=value_heads,
        pool_size=pool,
        write_kv=write_kv,
    )
    T, H, HV = num_tokens, qk_heads, value_heads
    pool_dim = pool if write_kv else 1
    compiled = cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        schedule,
        _fake_compact(cutlass.Float32, (pool, HV, _HEAD_DIM, _HEAD_DIM)),
        _fake_compact(cutlass.Float32, (H,)),
        _fake_compact(cutlass.Float32, (batch, T, H, _HEAD_DIM)),
        _fake_compact(cutlass.Float32, (batch, T, H, _HEAD_DIM)),
        _fake_compact(cutlass.Float32, (batch, T, HV, _HEAD_DIM)),
        _fake_compact(cutlass.Float32, (batch, T, HV, _HEAD_DIM)),
        _fake_compact(cutlass.Int32, (batch,)),
        _fake_compact(cutlass.Float32, (pool_dim, T, H, _HEAD_DIM)),
        _fake_compact(cutlass.Float32, (pool_dim, T, HV, _HEAD_DIM)),
        cutlass.Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    _verify_cache[key] = compiled
    return compiled


def linear_attention_verify_kvbuffer_sm80(
    q, k, v, s, out, decay_scales, h0_indices, softmax_scale, T, k_buf=None, v_buf=None
) -> None:
    """SM80 verify. Invalid ``h0_indices`` slots are skipped (out/cache untouched).

    ``s`` is read-only, so duplicate slots are allowed when KV writes are
    disabled. With KV writes enabled, the first batch referencing a slot owns
    the ``k_buf``/``v_buf`` write; later duplicates skip cache writes but still
    compute their output.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 tensors")
    B, T_q, H, K = q.shape
    if T_q != T:
        raise ValueError(f"q.shape[1]={T_q} doesn't match T={T}")
    if K != _HEAD_DIM:
        raise ValueError(f"SM80 verify requires K={_HEAD_DIM}, got {K}")
    HV = v.shape[2]
    if v.shape[0] != B or v.shape[1] != T or v.shape[3] != _HEAD_DIM:
        raise ValueError(f"v must have shape ({B},{T},HV,{_HEAD_DIM}), got {tuple(v.shape)}")
    V = v.shape[3]
    if V != _HEAD_DIM:
        raise ValueError(f"SM80 verify requires V={_HEAD_DIM}, got {V}")
    if B <= 0 or H <= 0 or HV <= 0 or HV < H or HV % H:
        raise ValueError(f"B and H must be positive and HV ({HV}) must be >= H ({H}) and divisible by H")
    if s.shape[0] <= 0:
        raise ValueError(f"s must have a positive state pool size, got {s.shape[0]}")
    if k.shape != q.shape:
        raise ValueError("k must have the same shape as q")
    if B > 65535 or HV > 65535:
        raise ValueError(f"SM80 verify grid limits exceeded: B={B}, HV={HV} (max 65535)")
    if s.ndim != 4 or s.shape[1:] != (HV, _HEAD_DIM, _HEAD_DIM):
        raise ValueError(f"s must have shape [pool,{HV},{_HEAD_DIM},{_HEAD_DIM}], got {tuple(s.shape)}")
    if out.shape != (B, T, HV, _HEAD_DIM):
        raise ValueError(f"out must have shape {(B, T, HV, _HEAD_DIM)}")
    if _overlaps(out, q) or _overlaps(out, k):
        raise ValueError("out must not overlap q or k")
    _check_out_v_alias(out, v)
    if decay_scales.shape != (H,):
        raise ValueError(f"decay_scales must have shape ({H},)")
    if h0_indices.shape != (B,):
        raise ValueError(f"h0_indices must have shape ({B},)")
    if (k_buf is None) != (v_buf is None):
        raise ValueError("k_buf and v_buf must both be None or both be provided")
    write_kv = k_buf is not None
    if write_kv:
        if k_buf.shape != (s.shape[0], T, H, _HEAD_DIM) or v_buf.shape != (s.shape[0], T, HV, _HEAD_DIM):
            raise ValueError("k_buf/v_buf shapes must be [pool,T,H,K] / [pool,T,HV,V]")
    kv_sources = [
        ("q", q),
        ("k", k),
        ("v", v),
        ("s", s),
        ("decay_scales", decay_scales),
        ("h0_indices", h0_indices),
    ]
    destinations = [("out", out), ("s", s)]
    if write_kv:
        kv_sources += [("k_buf", k_buf), ("v_buf", v_buf)]
        destinations += [("k_buf", k_buf), ("v_buf", v_buf)]
    for dname, dst in destinations:
        for sname, src in kv_sources:
            if dname == sname or (dname == "out" and sname in ("q", "k", "v")):
                continue
            _check_disjoint(dst, dname, src, sname)
    tensors = [
        ("q", q, torch.float32),
        ("k", k, torch.float32),
        ("v", v, torch.float32),
        ("s", s, torch.float32),
        ("out", out, torch.float32),
        ("decay_scales", decay_scales, torch.float32),
        ("h0_indices", h0_indices, torch.int32),
    ]
    if write_kv:
        tensors += [("k_buf", k_buf, torch.float32), ("v_buf", v_buf, torch.float32)]
    _check_common(tensors, q.device)
    _check_alignment((name, tensor) for name, tensor, _ in tensors)
    _require_sm80_environment(q.device)
    with torch.cuda.device(q.device):
        compiled = _verify_compiled(B, T, H, HV, s.shape[0], write_kv)
        if not write_kv:
            k_buf = torch.empty(1, T, H, _HEAD_DIM, device=q.device, dtype=torch.float32)
            v_buf = torch.empty(1, T, HV, _HEAD_DIM, device=q.device, dtype=torch.float32)
        compiled(
            s,
            decay_scales,
            q,
            k,
            v,
            out,
            h0_indices,
            k_buf,
            v_buf,
            cutlass.Float32(float(softmax_scale)),
        )


def _update_compiled(batch: int, num_tokens: int, qk_heads: int, value_heads: int, pool: int, num_layers: int, fused: bool):
    key = (batch, num_tokens, qk_heads, value_heads, pool, num_layers, fused)
    compiled = _update_cache.get(key)
    if compiled is not None:
        return compiled
    schedule = LightningSm80StateUpdateKvbufferKernel(
        batch=batch,
        num_tokens=num_tokens,
        qk_heads=qk_heads,
        value_heads=value_heads,
        pool_size=pool,
        num_layers=num_layers,
        fused=fused,
    )
    T, H, HV = num_tokens, qk_heads, value_heads
    if fused:
        k_fake = _fake_compact(cutlass.Float32, (num_layers, pool, T, H, _HEAD_DIM))
        v_fake = _fake_compact(cutlass.Float32, (num_layers, pool, T, HV, _HEAD_DIM))
        s_fake = _fake_compact(cutlass.Float32, (num_layers, pool, HV, _HEAD_DIM, _HEAD_DIM))
        decay_fake = _fake_compact(cutlass.Float32, (num_layers, H))
    else:
        k_fake = _fake_compact(cutlass.Float32, (pool, T, H, _HEAD_DIM))
        v_fake = _fake_compact(cutlass.Float32, (pool, T, HV, _HEAD_DIM))
        s_fake = _fake_compact(cutlass.Float32, (pool, HV, _HEAD_DIM, _HEAD_DIM))
        decay_fake = _fake_compact(cutlass.Float32, (H,))
    compiled = cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        schedule,
        k_fake,
        v_fake,
        s_fake,
        decay_fake,
        _fake_compact(cutlass.Int32, (batch,)),
        _fake_compact(cutlass.Int32, (batch,)),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    _update_cache[key] = compiled
    return compiled


def linear_attention_state_update_kvbuffer_sm80(k_buf, v_buf, s, decay_scales, h0_indices, accepted_len, T) -> None:
    """SM80 state update. Invalid slots, accepted lengths outside ``[0, T]``,
    and later duplicate writers of a slot are skipped; the first occurrence owns
    the update."""
    if k_buf.ndim != 4 or v_buf.ndim != 4 or s.ndim != 4 or h0_indices.ndim != 1 or accepted_len.ndim != 1:
        raise ValueError("k_buf/v_buf/s must be rank-4 and h0_indices/accepted_len rank-1")
    pool, T_k, H, K = k_buf.shape
    if T_k != T:
        raise ValueError(f"k_buf T={T_k} doesn't match T={T}")
    if K != _HEAD_DIM:
        raise ValueError(f"SM80 state update requires K={_HEAD_DIM}, got {K}")
    _, _, HV, V = v_buf.shape
    if V != _HEAD_DIM or s.shape != (pool, HV, _HEAD_DIM, _HEAD_DIM):
        raise ValueError("v_buf/s shapes mismatch")
    if pool <= 0 or T <= 0 or H <= 0 or HV <= 0 or HV < H or HV % H:
        raise ValueError(f"pool/T/H must be positive and HV ({HV}) must be >= H ({H}) and divisible by H")
    if v_buf.shape != (pool, T, HV, _HEAD_DIM):
        raise ValueError(f"v_buf must have shape {(pool, T, HV, _HEAD_DIM)}, got {tuple(v_buf.shape)}")
    if decay_scales.shape != (H,):
        raise ValueError(f"decay_scales must have shape ({H},), got {tuple(decay_scales.shape)}")
    B = h0_indices.shape[0]
    if B > 65535 or HV > 65535:
        raise ValueError(f"SM80 state-update grid limits exceeded: B={B}, HV={HV} (max 65535)")
    if accepted_len.shape != (B,):
        raise ValueError(f"accepted_len must have shape ({B},)")
    for name, src in (
        ("k_buf", k_buf),
        ("v_buf", v_buf),
        ("decay_scales", decay_scales),
        ("h0_indices", h0_indices),
        ("accepted_len", accepted_len),
    ):
        _check_disjoint(s, "s", src, name)
    update_tensors = [
        ("k_buf", k_buf, torch.float32),
        ("v_buf", v_buf, torch.float32),
        ("s", s, torch.float32),
        ("decay_scales", decay_scales, torch.float32),
        ("h0_indices", h0_indices, torch.int32),
        ("accepted_len", accepted_len, torch.int32),
    ]
    _check_common(update_tensors, s.device)
    _check_alignment((name, tensor) for name, tensor, _ in update_tensors)
    _require_sm80_environment(s.device)
    with torch.cuda.device(s.device):
        compiled = _update_compiled(B, T, H, HV, pool, 1, False)
        compiled(k_buf, v_buf, s, decay_scales, h0_indices, accepted_len)


def linear_attention_state_update_kvbuffer_fused_sm80(k_buf, v_buf, s, decay_scales, h0_indices, accepted_len, T) -> None:
    if (
        k_buf.ndim != 5
        or v_buf.ndim != 5
        or s.ndim != 5
        or decay_scales.ndim != 2
        or h0_indices.ndim != 1
        or accepted_len.ndim != 1
    ):
        raise ValueError("k_buf/v_buf/s must be rank-5, decay_scales rank-2, and indices rank-1")
    num_layers, pool, T_k, H, K = k_buf.shape
    if T_k != T:
        raise ValueError(f"k_buf T={T_k} doesn't match T={T}")
    if K != _HEAD_DIM:
        raise ValueError(f"SM80 state update requires K={_HEAD_DIM}, got {K}")
    s_shape = s.shape
    if s_shape[:3] != (num_layers, pool, v_buf.shape[3]) or s_shape[3:] != (_HEAD_DIM, _HEAD_DIM):
        raise ValueError("s shape mismatch")
    HV = s_shape[2]
    if num_layers <= 0 or pool <= 0 or T <= 0 or H <= 0 or HV <= 0 or HV < H or HV % H:
        raise ValueError(f"num_layers/pool/T/H must be positive and HV ({HV}) must be >= H ({H}) and divisible by H")
    if v_buf.shape != (num_layers, pool, T, HV, _HEAD_DIM):
        raise ValueError("v_buf shape mismatch")
    if decay_scales.shape != (num_layers, H):
        raise ValueError("decay_scales shape mismatch")
    B = h0_indices.shape[0]
    if HV > 65535 or B * num_layers > 65535:
        raise ValueError(f"SM80 fused state-update grid limits exceeded: HV={HV}, B*num_layers={B * num_layers} (max 65535)")
    if accepted_len.shape != (B,):
        raise ValueError(f"accepted_len must have shape ({B},)")
    for name, src in (
        ("k_buf", k_buf),
        ("v_buf", v_buf),
        ("decay_scales", decay_scales),
        ("h0_indices", h0_indices),
        ("accepted_len", accepted_len),
    ):
        _check_disjoint(s, "s", src, name)
    update_tensors = [
        ("k_buf", k_buf, torch.float32),
        ("v_buf", v_buf, torch.float32),
        ("s", s, torch.float32),
        ("decay_scales", decay_scales, torch.float32),
        ("h0_indices", h0_indices, torch.int32),
        ("accepted_len", accepted_len, torch.int32),
    ]
    _check_common(update_tensors, s.device)
    _check_alignment((name, tensor) for name, tensor, _ in update_tensors)
    _require_sm80_environment(s.device)
    with torch.cuda.device(s.device):
        compiled = _update_compiled(B, T, H, HV, pool, num_layers, True)
        compiled(k_buf, v_buf, s, decay_scales, h0_indices, accepted_len)


__all__ = [
    "KVBUFFER_BACKEND_IDENTITY",
    "linear_attention_verify_kvbuffer_sm80",
    "linear_attention_state_update_kvbuffer_sm80",
    "linear_attention_state_update_kvbuffer_fused_sm80",
]
