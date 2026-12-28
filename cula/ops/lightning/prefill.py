# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Architecture dispatch for the public Lightning Attention prefill API."""

from __future__ import annotations

import functools
import importlib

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


def lightning_attn_fwd(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    decay: torch.Tensor,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dispatch fixed-length Lightning Attention by ``Q.device``."""

    _, module = _backend_module(Q)
    return module.lightning_attn_fwd(
        Q,
        K,
        V,
        decay,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
    )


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch packed-varlen Lightning Attention by ``Q.device``.

    ``None`` selects the nonpersistent scheduler on SM90 and preserves the
    persistent scheduler default on SM100. Pass a boolean to select a scheduler
    explicitly.
    """

    backend, module = _backend_module(Q)
    persistent = _resolve_persistent(backend, persistent)
    return module.lightning_attn_fwd_varlen(
        Q,
        K,
        V,
        decay,
        cu_seqlens,
        scale=scale,
        state_pool=state_pool,
        initial_state_indices=initial_state_indices,
        chunk_size=chunk_size,
        persistent=persistent,
    )


__all__ = [
    "get_lightning_attn_prefill_backend_identity",
    "lightning_attn_fwd",
    "lightning_attn_fwd_varlen",
]
