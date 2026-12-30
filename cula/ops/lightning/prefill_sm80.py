# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Public Torch wrapper for the SM80 Lightning Attention prefill kernel."""

from __future__ import annotations

import functools
import math
from importlib.metadata import version

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from packaging.specifiers import SpecifierSet

from cula.ops.lightning.sm80.prefill_kernel import (
    CHUNK_TOKENS,
    HEAD_DIM,
    SUPPORTED_CUTLASS_DSL_SPECIFIER,
    TARGET_ARCH,
    VALUE_DIM,
    LightningSm80PrefillKernel,
)

CHUNK_SIZE = CHUNK_TOKENS
FIXED_BACKEND_IDENTITY = "cula.lightning.sm80.cutedsl.prefill.fixed"
VARLEN_BACKEND_IDENTITY = "cula.lightning.sm80.cutedsl.prefill.varlen"

_compiled_variants: dict[tuple, object] = {}
_supported_cutlass_dsl_versions = SpecifierSet(SUPPORTED_CUTLASS_DSL_SPECIFIER)


def _require_chunk_size(chunk_size: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size != CHUNK_SIZE:
        raise ValueError(f"SM80 Lightning prefill requires chunk_size={CHUNK_SIZE}")


@functools.cache
def _require_sm80_environment(device: torch.device) -> None:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("SM80 Lightning prefill requires CUDA tensors")
    installed_version = version("nvidia-cutlass-dsl")
    if installed_version not in _supported_cutlass_dsl_versions:
        raise RuntimeError(
            f"SM80 Lightning prefill requires nvidia-cutlass-dsl{SUPPORTED_CUTLASS_DSL_SPECIFIER}, found {installed_version}"
        )
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 8:
        raise RuntimeError(f"SM80 Lightning prefill requires SM80-family hardware, found {capability}")


def _validate_common(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_s: torch.Tensor,
    scale: float,
    *,
    initial_state: torch.Tensor | None,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 BTHD tensors")
    if q.shape != k.shape:
        raise ValueError("q and k must have identical shapes")
    B, T, H, D = q.shape
    if v.shape[:2] != (B, T) or v.shape[-1] != D:
        raise ValueError("v must share q/k batch, sequence, and head dimension")
    HV = v.shape[2]
    if D != HEAD_DIM:
        raise ValueError(f"SM80 prefill requires head dimension {HEAD_DIM}, found {D}")
    if HV < H or HV % H:
        raise ValueError("SM80 prefill requires HV >= H and HV % H == 0")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must use torch.bfloat16")
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous CUDA tensor")
        if tensor.data_ptr() % 16 != 0:
            raise ValueError(f"{name} data pointer must be 16-byte aligned")
    if decay_s.dtype != torch.float32 or decay_s.shape not in {(H,), (HV,)}:
        raise ValueError(f"decay_s must have FP32 shape ({H},) or ({HV},)")
    if not decay_s.is_cuda or not decay_s.is_contiguous():
        raise ValueError("decay_s must be a contiguous CUDA tensor")
    if any(tensor.device != q.device for tensor in (k, v, decay_s)):
        raise ValueError("all inputs must be on the same CUDA device")
    if initial_state is not None:
        if initial_state.shape != (B, HV, VALUE_DIM, HEAD_DIM):
            raise ValueError(f"initial_state must have shape ({B},{HV},{VALUE_DIM},{HEAD_DIM})")
        if initial_state.dtype != torch.float32:
            raise ValueError("initial_state must use torch.float32")
        if not initial_state.is_cuda or not initial_state.is_contiguous() or initial_state.device != q.device:
            raise ValueError("initial_state must be contiguous on the input CUDA device")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("scale must be a finite Python number")
    if not math.isfinite(float(scale)):
        raise ValueError("scale must be finite")
    return B, T, H, HV, decay_s.numel()


def _fake_compact(dtype, shape: tuple[int, ...]):
    kwargs = {"assumed_align": 16}
    if len(shape) > 1:
        kwargs["stride_order"] = tuple(range(len(shape) - 1, -1, -1))
    return make_fake_compact_tensor(dtype, shape, **kwargs)


def _compile_variant(
    batch_size: int,
    sequence_length: int,
    qk_heads: int,
    value_heads: int,
    decay_heads: int,
    has_initial_state: bool,
    output_final_state: bool,
    is_varlen: bool,
    num_sequences: int | None,
    state_pool_size: int | None,
    generated_state_indices: bool,
):
    schedule = LightningSm80PrefillKernel(
        batch_size=batch_size,
        sequence_length=sequence_length,
        qk_heads=qk_heads,
        value_heads=value_heads,
        decay_heads=decay_heads,
        needs_initial_state=has_initial_state,
        needs_final_state=output_final_state,
        is_varlen=is_varlen,
        num_sequences=num_sequences,
        state_pool_size=state_pool_size,
        generated_state_indices=generated_state_indices,
    )
    B = batch_size
    T = sequence_length
    H = qk_heads
    HV = value_heads
    state_batches = state_pool_size if is_varlen else B
    q_fake = _fake_compact(cutlass.BFloat16, (B, T, H, HEAD_DIM))
    k_fake = _fake_compact(cutlass.BFloat16, (B, T, H, HEAD_DIM))
    v_fake = _fake_compact(cutlass.BFloat16, (B, T, HV, VALUE_DIM))
    output_fake = _fake_compact(cutlass.BFloat16, (B, T, HV, VALUE_DIM))
    decay_fake = _fake_compact(cutlass.Float32, (decay_heads,))
    state_fake = _fake_compact(cutlass.Float32, (state_batches, HV, VALUE_DIM, HEAD_DIM))
    initial_fake = state_fake if has_initial_state else decay_fake
    final_fake = state_fake if output_final_state else decay_fake
    cu_seqlens_fake = _fake_compact(cutlass.Int32, (num_sequences + 1,)) if is_varlen else decay_fake
    indices_fake = _fake_compact(cutlass.Int32, (num_sequences,)) if is_varlen else decay_fake
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        schedule,
        q_fake,
        k_fake,
        v_fake,
        decay_fake,
        initial_fake,
        final_fake,
        cu_seqlens_fake,
        indices_fake,
        cutlass.Float32(1.0),
        cutlass.Int32(T),
        output_fake,
        stream_fake,
    )


def _get_compiled_variant(*key):
    compiled = _compiled_variants.get(key)
    if compiled is None:
        compiled = _compile_variant(*key)
        _compiled_variants[key] = compiled
    return compiled


def lightning_attn_fwd(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    decay: torch.Tensor,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run fixed-length Lightning Attention on SM80 family GPUs."""

    _require_chunk_size(chunk_size)
    if not isinstance(output_final_state, bool):
        raise TypeError("output_final_state must be boolean")
    B, T, H, HV, decay_heads = _validate_common(Q, K, V, decay, scale, initial_state=initial_state)
    if T < 1:
        raise ValueError("SM80 Lightning prefill requires a positive sequence length")
    _require_sm80_environment(Q.device)
    output = torch.empty_like(V)
    final_state = (
        torch.empty((B, HV, VALUE_DIM, HEAD_DIM), dtype=torch.float32, device=Q.device) if output_final_state else None
    )
    compiled = _get_compiled_variant(
        B, T, H, HV, decay_heads, initial_state is not None, output_final_state, False, None, None, False
    )
    initial_arg = initial_state if initial_state is not None else decay
    final_arg = final_state if final_state is not None else decay
    compiled(Q, K, V, decay, initial_arg, final_arg, decay, decay, cutlass.Float32(float(scale)), cutlass.Int32(T), output)
    return output, final_state


def lightning_attn_fwd_varlen(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    decay: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float = 1.0,
    state_pool: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
    chunk_size: int = CHUNK_SIZE,
    persistent: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run packed-varlen Lightning Attention on SM80 family GPUs.

    ``persistent`` is accepted for API parity; the SM80 scheduler is always
    one CTA per (sequence, value-head, value-tile).

    Device-side guards require ``0 <= begin < end <= T`` and
    ``0 <= state_idx < state_pool.shape[0]`` before any token/state access.
    A sequence whose range overlaps any earlier sequence's declared range is
    also skipped, so malformed boundaries cannot make two CTAs write the same
    output rows. ``initial_state_indices`` must be unique across sequences
    because the state pool is updated in place; to keep that update race-free,
    a sequence whose slot was already referenced by an earlier sequence index
    is skipped. Skipped sequences have zero output rows and do not modify the
    state pool.
    """

    _require_chunk_size(chunk_size)
    if not isinstance(persistent, bool):
        raise TypeError("persistent must be boolean")
    B, T, H, HV, decay_heads = _validate_common(Q, K, V, decay, scale, initial_state=None)
    if B != 1 or T < 1:
        raise ValueError("packed SM80 prefill requires shape [1,T,H,D] with T>0")
    if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2:
        raise ValueError("cu_seqlens must have shape [N+1] with N>=1")
    if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_cuda or not cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be a contiguous CUDA int32 tensor")
    N = cu_seqlens.shape[0] - 1
    if initial_state_indices is not None:
        if initial_state_indices.shape != (N,) or initial_state_indices.dtype != torch.int32:
            raise ValueError(f"initial_state_indices must be int32 shape ({N},)")
        if not initial_state_indices.is_cuda or not initial_state_indices.is_contiguous():
            raise ValueError("initial_state_indices must be a contiguous CUDA tensor")
    if state_pool is not None:
        if state_pool.ndim != 4 or state_pool.shape[1:] != (HV, VALUE_DIM, HEAD_DIM):
            raise ValueError(f"state_pool must have shape [pool,{HV},{VALUE_DIM},{HEAD_DIM}]")
        if state_pool.shape[0] < 1 or state_pool.dtype != torch.float32:
            raise ValueError("state_pool must contain at least one FP32 slot")
        if not state_pool.is_cuda or not state_pool.is_contiguous():
            raise ValueError("state_pool must be a contiguous CUDA tensor")
        if initial_state_indices is None and state_pool.shape[0] < N:
            raise ValueError("state_pool must contain at least N slots when initial_state_indices is omitted")
    if cu_seqlens.device != Q.device:
        raise ValueError("all packed inputs must be on the same CUDA device")
    if state_pool is not None and state_pool.device != Q.device:
        raise ValueError("all packed inputs must be on the same CUDA device")
    if initial_state_indices is not None and initial_state_indices.device != Q.device:
        raise ValueError("all packed inputs must be on the same CUDA device")
    _require_sm80_environment(Q.device)
    if state_pool is None:
        state_pool = torch.zeros((N, HV, VALUE_DIM, HEAD_DIM), dtype=torch.float32, device=Q.device)
    generated_state_indices = initial_state_indices is None
    if initial_state_indices is None:
        initial_state_indices = torch.arange(N, dtype=torch.int32, device=Q.device)
    output = torch.zeros_like(V)
    compiled = _get_compiled_variant(
        1, T, H, HV, decay_heads, True, True, True, N, state_pool.shape[0], generated_state_indices
    )
    compiled(
        Q,
        K,
        V,
        decay,
        state_pool,
        state_pool,
        cu_seqlens,
        initial_state_indices,
        cutlass.Float32(float(scale)),
        cutlass.Int32(T),
        output,
    )
    return output, state_pool


def get_sm80_lightning_attn_prefill_backend_identity(*, varlen: bool = False, persistent: bool = False) -> str:
    """Return the exact SM80 implementation identity without launching it."""

    if not isinstance(varlen, bool) or not isinstance(persistent, bool):
        raise TypeError("varlen and persistent must be boolean")
    return VARLEN_BACKEND_IDENTITY if varlen else FIXED_BACKEND_IDENTITY


__all__ = [
    "FIXED_BACKEND_IDENTITY",
    "VARLEN_BACKEND_IDENTITY",
    "get_sm80_lightning_attn_prefill_backend_identity",
    "lightning_attn_fwd",
    "lightning_attn_fwd_varlen",
]
