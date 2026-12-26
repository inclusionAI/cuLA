# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Architecture dispatch for the public Lightning Attention prefill API."""

from __future__ import annotations

import functools
import importlib
import math

import cutlass
import torch

SM100_FIXED_BACKEND_IDENTITY = "cula.lightning.sm100.cutedsl.prefill.fixed"
SM100_VARLEN_NONPERSISTENT_BACKEND_IDENTITY = "cula.lightning.sm100.cutedsl.prefill.varlen.nonpersistent"
SM100_VARLEN_PERSISTENT_BACKEND_IDENTITY = "cula.lightning.sm100.cutedsl.prefill.varlen.persistent"


def _cuda_device(value: torch.Tensor | torch.device | str | int) -> torch.device:
    if isinstance(value, torch.Tensor):
        if not value.is_cuda:
            raise ValueError("Lightning Attention prefill requires CUDA tensors")
        return value.device
    device = torch.device(value)
    if device.type != "cuda":
        raise ValueError("Lightning Attention prefill requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


@functools.cache
def _device_capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def _backend_name(value: torch.Tensor | torch.device | str | int) -> str:
    device = _cuda_device(value)
    capability = _device_capability(device)
    if capability == (9, 0):
        return "sm90"
    if capability in {(10, 0), (10, 3)}:
        return "sm100"
    if capability[0] == 8:
        return "sm80"
    raise RuntimeError(
        "Lightning Attention prefill supports SM80, SM90, SM100, and SM103; "
        f"found compute capability sm_{capability[0]}{capability[1]}"
    )


_BACKEND_MODULES = {
    "sm80": "cula.ops.lightning.prefill_sm80",
    "sm90": "cula.ops.lightning.prefill_sm90",
    "sm100": "cula.ops.lightning.prefill_sm100",
}


def _backend_module(value: torch.Tensor | torch.device | str | int):
    backend = _backend_name(value)
    return backend, importlib.import_module(_BACKEND_MODULES[backend])


def _resolve_persistent(backend: str, persistent: bool | None) -> bool:
    """Resolve the architecture-specific packed scheduler policy."""

    if persistent is not None and not isinstance(persistent, bool):
        raise TypeError("persistent must be boolean or None")
    if persistent is None:
        return backend not in {"sm80", "sm90"}
    return persistent


def get_lightning_attn_prefill_backend_identity(
    device: torch.Tensor | torch.device | str | int,
    *,
    varlen: bool = False,
    persistent: bool | None = None,
) -> str:
    """Resolve the exact backend identity from a CUDA tensor or device."""

    if not isinstance(varlen, bool):
        raise TypeError("varlen must be boolean")
    backend, module = _backend_module(device)
    persistent = _resolve_persistent(backend, persistent)
    if backend == "sm80":
        return module.get_sm80_lightning_attn_prefill_backend_identity(
            varlen=varlen,
            persistent=persistent,
        )
    if backend == "sm90":
        return module.get_sm90_lightning_attn_prefill_backend_identity(
            varlen=varlen,
            persistent=persistent,
        )
    if not varlen:
        return SM100_FIXED_BACKEND_IDENTITY
    return SM100_VARLEN_PERSISTENT_BACKEND_IDENTITY if persistent else SM100_VARLEN_NONPERSISTENT_BACKEND_IDENTITY


def _validate_packed_state_args(
    V: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_pool: torch.Tensor | None,
    initial_state_indices: torch.Tensor | None,
) -> None:
    """Validate packed state-pool capacity and explicit index metadata."""

    if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2:
        raise ValueError("cu_seqlens must be a rank-1 tensor with shape [N+1], N >= 1")
    N = cu_seqlens.shape[0] - 1
    if initial_state_indices is not None:
        if not isinstance(initial_state_indices, torch.Tensor):
            raise TypeError("initial_state_indices must be a tensor")
        if tuple(initial_state_indices.shape) != (N,):
            raise ValueError(f"initial_state_indices must have shape ({N},), got {tuple(initial_state_indices.shape)}")
        if initial_state_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("initial_state_indices must be int32 or int64")
    if state_pool is not None:
        if not isinstance(state_pool, torch.Tensor) or state_pool.ndim != 4:
            raise ValueError("state_pool must be a rank-4 tensor")
        if V.ndim == 4 and tuple(state_pool.shape[1:]) != (V.shape[2], V.shape[3], V.shape[3]):
            raise ValueError(
                f"state_pool must have shape (pool_size, {V.shape[2]}, {V.shape[3]}, {V.shape[3]}), "
                f"got {tuple(state_pool.shape)}"
            )
        if state_pool.shape[0] < 1:
            raise ValueError("state_pool must contain at least one slot")
        if initial_state_indices is None and state_pool.shape[0] < N:
            raise ValueError("state_pool must contain at least N slots when initial_state_indices is omitted")


def lightning_attn_fwd(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    decay: torch.Tensor,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    use_fast_math: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dispatch fixed-length Lightning Attention by ``Q.device``."""

    backend, module = _backend_module(Q)
    kwargs = dict(
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
    )
    if use_fast_math is not None:
        if not isinstance(use_fast_math, bool):
            raise TypeError("use_fast_math must be boolean or None")
        if backend != "sm100":
            if use_fast_math:
                raise ValueError(f"{backend} Lightning prefill does not support use_fast_math=True")
        else:
            kwargs["use_fast_math"] = use_fast_math
    return module.lightning_attn_fwd(Q, K, V, decay, **kwargs)


def lightning_attn_fwd_varlen(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    decay: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float = 1.0,
    state_pool: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
    persistent: bool | None = None,
    use_fast_math: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch packed-varlen Lightning Attention by ``Q.device``.

    ``None`` selects the nonpersistent scheduler on SM90 and preserves the
    persistent scheduler default on SM100. Pass a boolean to select a scheduler
    explicitly.
    """

    _validate_packed_state_args(V, cu_seqlens, state_pool, initial_state_indices)
    backend, module = _backend_module(Q)
    persistent = _resolve_persistent(backend, persistent)
    kwargs = dict(
        scale=scale,
        state_pool=state_pool,
        initial_state_indices=initial_state_indices,
        chunk_size=chunk_size,
        persistent=persistent,
    )
    if use_fast_math is not None:
        if not isinstance(use_fast_math, bool):
            raise TypeError("use_fast_math must be boolean or None")
        if backend != "sm100":
            if use_fast_math:
                raise ValueError(f"{backend} Lightning prefill does not support use_fast_math=True")
        else:
            kwargs["use_fast_math"] = use_fast_math
    return module.lightning_attn_fwd_varlen(Q, K, V, decay, cu_seqlens, **kwargs)


class LinearAttentionChunkwiseDecayModule:
    """Torch-callable chunkwise Lightning Attention with per-head decay.

    This is the architecture-dispatched module API.  Fixed-length calls go to
    ``lightning_attn_fwd``; packed calls (``is_varlen=True`` with
    ``cu_seqlens``) go to ``lightning_attn_fwd_varlen``.  On SM80 both route
    to the existing fused prefill kernel; SM90/SM100 keep their own backends.
    """

    def __init__(
        self,
        chunk_size: int = 64,
        acc_dtype: type[cutlass.Numeric] = cutlass.Float32,
        io_dtype: type[cutlass.Numeric] = cutlass.BFloat16,
        has_initial_state: bool = False,
        output_final_state: bool = False,
        H: int = 64,
        HV: int | None = None,
        K: int = 128,
        V: int = 128,
        scale: float = 1.0,
        is_varlen: bool = False,
        persistent: bool = True,
        use_fast_math: bool | None = None,
    ):
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if chunk_size != 64:
            raise ValueError("LinearAttentionChunkwiseDecayModule requires chunk_size=64")
        if K != 128 or V != 128:
            raise ValueError(f"K and V must both be 128, got K={K}, V={V}")
        if isinstance(H, bool) or not isinstance(H, int) or H <= 0:
            raise ValueError("H must be a positive integer")
        HV = H if HV is None else HV
        if isinstance(HV, bool) or not isinstance(HV, int) or HV < H or HV % H:
            raise ValueError(f"HV ({HV}) must be >= H ({H}) and divisible by H")
        if acc_dtype is not cutlass.Float32 or io_dtype is not cutlass.BFloat16:
            raise ValueError("LinearAttentionChunkwiseDecayModule supports acc_dtype=Float32 and io_dtype=BFloat16")
        for name, value in (
            ("has_initial_state", has_initial_state),
            ("output_final_state", output_final_state),
            ("is_varlen", is_varlen),
            ("persistent", persistent),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be boolean")
        if use_fast_math is not None and not isinstance(use_fast_math, bool):
            raise TypeError("use_fast_math must be boolean or None")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
            raise ValueError("scale must be a finite Python number")

        self.chunk_size = chunk_size
        self.acc_dtype = acc_dtype
        self.io_dtype = io_dtype
        self.is_varlen = is_varlen
        self.persistent = persistent if is_varlen else False
        self.has_initial_state = True if is_varlen else has_initial_state
        self.output_final_state = True if is_varlen else output_final_state
        self.H = H
        self.HV = HV
        self.K = K
        self.V = V
        self.scale = scale
        self.use_fast_math = use_fast_math

    def __call__(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        decay: torch.Tensor,
        *,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        state_pool: torch.Tensor | None = None,
        initial_state_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if Q.ndim != 4 or K.ndim != 4 or V.ndim != 4:
            raise ValueError("Q, K and V must be rank-4 BTHD tensors")
        if K.shape != Q.shape:
            raise ValueError(f"K must have the same shape as Q, got K={tuple(K.shape)}, Q={tuple(Q.shape)}")
        B, S, H, D = Q.shape
        if H != self.H or D != self.K:
            raise ValueError(f"Q head geometry {(H, D)} does not match configured {(self.H, self.K)}")
        if V.shape != (B, S, self.HV, self.V):
            raise ValueError(f"V must have shape {(B, S, self.HV, self.V)}, got {tuple(V.shape)}")

        if self.is_varlen:
            if cu_seqlens is None:
                raise ValueError("varlen LinearAttentionChunkwiseDecayModule requires cu_seqlens")
            if B != 1:
                raise ValueError("varlen LinearAttentionChunkwiseDecayModule requires B == 1")
            if initial_state is not None:
                raise ValueError("varlen LinearAttentionChunkwiseDecayModule uses state_pool, not initial_state")
            kwargs = dict(
                scale=self.scale,
                state_pool=state_pool,
                initial_state_indices=initial_state_indices,
                chunk_size=self.chunk_size,
                persistent=self.persistent,
            )
            if self.use_fast_math is not None:
                kwargs["use_fast_math"] = self.use_fast_math
            return lightning_attn_fwd_varlen(Q, K, V, decay, cu_seqlens, **kwargs)

        if cu_seqlens is not None:
            raise ValueError("fixed LinearAttentionChunkwiseDecayModule does not accept cu_seqlens; set is_varlen=True")
        if (initial_state is not None) != self.has_initial_state:
            raise ValueError("initial_state presence must match has_initial_state")
        if state_pool is not None or initial_state_indices is not None:
            raise ValueError("fixed LinearAttentionChunkwiseDecayModule does not accept state_pool or initial_state_indices")
        kwargs = dict(
            scale=self.scale,
            initial_state=initial_state,
            output_final_state=self.output_final_state,
            chunk_size=self.chunk_size,
        )
        if self.use_fast_math is not None:
            kwargs["use_fast_math"] = self.use_fast_math
        return lightning_attn_fwd(Q, K, V, decay, **kwargs)


__all__ = [
    "LinearAttentionChunkwiseDecayModule",
    "get_lightning_attn_prefill_backend_identity",
    "lightning_attn_fwd",
    "lightning_attn_fwd_varlen",
]
