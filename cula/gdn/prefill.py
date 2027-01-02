# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Public packed-varlen Gated DeltaNet (GDN v1) prefill API for Hopper SM90."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Literal

import torch
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from cula.ops import _mlir_compat
from cula.ops.gdn.sm90 import (
    CUTLASS_DSL_REQUIREMENT,
    HEAD_SIZE,
    SM90_BACKEND_ID,
    SUPPORTED_GVA_RATIOS,
    VALUE_SIZE,
    CPMode,
    NotSplittableError,
)

__all__ = [
    "CPMode",
    "NotSplittableError",
    "chunk_gated_delta_rule",
    "get_sm90_gdn_prefill_backend",
    "get_sm90_gdn_prefill_backend_identity",
    "is_sm90_gdn_prefill_available",
    "warmup_sm90_gdn",
]

_INT32_MAX = 2**31 - 1
_ALIGNMENT = 16
_DEFAULT_SCALE = HEAD_SIZE**-0.5
_DEV_CC_CACHE: dict[int, tuple[int, int]] = {}
_LAUNCH_SM90_GDN = None
_DSL_VERSION_VERIFIED = False


@dataclass(frozen=True, slots=True)
class _GDNPrefillInputs:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor | None
    beta: torch.Tensor | None
    output: torch.Tensor
    initial_state: torch.Tensor | None
    output_state: torch.Tensor | None
    initial_state_indices: torch.Tensor | None
    final_state_indices: torch.Tensor | None
    cu_seqlens: torch.Tensor
    total_tokens: int
    num_sequences: int
    num_q_heads: int
    num_v_heads: int
    output_final_state: bool
    scale: float
    strided_inputs: bool
    cp_mode: CPMode | None
    dev_idx: int = -1
    validated: bool = False


def _cached_device_cc(dev_idx: int) -> tuple[int, int]:
    cc = _DEV_CC_CACHE.get(dev_idx)
    if cc is None:
        props = torch.cuda.get_device_properties(dev_idx)
        cc = (props.major, props.minor)
        _DEV_CC_CACHE[dev_idx] = cc
    return cc


def _get_launch_sm90_gdn():
    global _LAUNCH_SM90_GDN
    if _LAUNCH_SM90_GDN is None:
        from cula.ops.gdn.sm90.prefill import launch_sm90_gdn_prefill

        _LAUNCH_SM90_GDN = launch_sm90_gdn_prefill
    return _LAUNCH_SM90_GDN


@functools.cache
def _installed_cutlass_dsl_version() -> str | None:
    """Version of the CuTeDSL that is actually imported."""

    return _mlir_compat.cutlass_dsl_version()


@functools.cache
def _cutlass_dsl_specifier() -> SpecifierSet:
    return Requirement(CUTLASS_DSL_REQUIREMENT).specifier


@functools.cache
def _supported_cutlass_dsl_version() -> str | None:
    """Return the installed nvidia-cutlass-dsl version iff it is supported."""

    version = _installed_cutlass_dsl_version()
    if version is None:
        return None
    try:
        parsed = Version(version)
    except InvalidVersion:
        return None
    if not _cutlass_dsl_specifier().contains(parsed, prereleases=False):
        return None
    return version


_DEFAULT_GET_LAUNCH = _get_launch_sm90_gdn
_DEFAULT_INSTALLED_DSL = _installed_cutlass_dsl_version
_DEFAULT_SUPPORTED_DSL = _supported_cutlass_dsl_version


def get_sm90_gdn_prefill_backend() -> str:
    """Return the SM90a GDN prefill backend."""

    return "dsl"


def get_sm90_gdn_prefill_backend_identity() -> str:
    """Return the stable SM90a CuTe DSL implementation identity."""

    return SM90_BACKEND_ID


def is_sm90_gdn_prefill_available(
    device: torch.device | int | str | None = None,
) -> bool:
    """Return whether the SM90a GDN prefill backend is available."""

    if device is not None and not isinstance(device, int):
        device = torch.device(device)
        if device.type != "cuda":
            return False
    if not torch.cuda.is_available():
        return False
    if device is None:
        device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    if (properties.major, properties.minor) != (9, 0):
        return False
    return _supported_cutlass_dsl_version() is not None


def _check_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    ndim: int,
    dtypes: tuple[torch.dtype, ...],
    allow_strided_3d: bool = False,
    require_tma_align: bool = True,
) -> bool:
    """Validate tensor metadata. Returns True if tensor is non-contiguous strided."""
    if type(tensor) is not torch.Tensor and not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device or not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor on {device}")
    if tensor.ndim != ndim:
        raise ValueError(
            f"{name} must be rank {ndim}, got shape {tuple(tensor.shape)}",
        )
    if tensor.dtype not in dtypes:
        expected = dtypes[0] if len(dtypes) == 1 else dtypes
        raise TypeError(f"{name} must have dtype {expected}, got {tensor.dtype}")
    if require_tma_align and (tensor.data_ptr() & (_ALIGNMENT - 1)):
        raise ValueError(
            f"{name} data pointer must be {_ALIGNMENT}-byte aligned",
        )
    if tensor.is_contiguous():
        return False
    if allow_strided_3d and ndim == 3:
        s0, s1, s2 = tensor.stride()
        elem_bytes = tensor.element_size()
        if s2 != 1:
            raise ValueError(
                f"{name} last dimension must be contiguous (stride[-1] == 1), got strides {tensor.stride()}",
            )
        if s0 < 0 or s1 < 0:
            raise ValueError(
                f"{name} must have non-negative strides, got {tensor.stride()}",
            )
        if (s0 * elem_bytes) % _ALIGNMENT or (s1 * elem_bytes) % _ALIGNMENT:
            raise ValueError(
                f"{name} row/head strides must be {_ALIGNMENT}-byte aligned, got strides {tensor.stride()}",
            )
        return True
    raise ValueError(f"{name} must be contiguous")


def _storage_interval(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    if tensor.numel() == 0:
        return start, start
    if tensor.is_contiguous():
        return start, start + tensor.numel() * tensor.element_size()
    span = sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride())) + 1
    return start, start + span * tensor.element_size()


def _overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    left_start, left_end = _storage_interval(left)
    right_start, right_end = _storage_interval(right)
    return left_start < right_end and right_start < left_end


def _validate_device_contents(
    cu_seqlens: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor | None,
    *,
    total_tokens: int,
    initial_state: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    final_state_indices: torch.Tensor | None = None,
) -> None:
    """Synchronously validate value preconditions for diagnostics only."""

    offsets = tuple(int(value) for value in cu_seqlens.detach().cpu().tolist())
    if offsets[0] != 0:
        raise ValueError(f"cu_seqlens[0] must be 0, got {offsets[0]}")
    if offsets[-1] != total_tokens:
        raise ValueError(
            f"cu_seqlens[-1] must equal total_tokens={total_tokens}, got {offsets[-1]}",
        )
    if offsets[-1] > _INT32_MAX:
        raise ValueError(f"packed token count must not exceed {_INT32_MAX}")
    if any(end <= start for start, end in zip(offsets, offsets[1:])):
        raise ValueError("zero-length or decreasing sequences are unsupported")
    if g is not None and (not bool(torch.isfinite(g).all()) or not bool((g <= 0).all())):
        raise ValueError("g must contain finite non-positive log decays (g <= 0)")
    if beta is not None and not bool(torch.isfinite(beta).all()):
        raise ValueError("beta must contain finite values")

    init_slots: list[int] = []
    if initial_state is not None and initial_state_indices is not None:
        pool_size = initial_state.shape[0]
        init_slots = [int(v) for v in initial_state_indices.detach().cpu().tolist()]
        for slot in init_slots:
            if slot < -1 or slot >= pool_size:
                raise ValueError(
                    f"initial_state_indices entry {slot} out of range [-1, {pool_size})",
                )
    if output_state is not None and final_state_indices is not None:
        pool_size = output_state.shape[0]
        final_slots = [int(v) for v in final_state_indices.detach().cpu().tolist()]
        writers: dict[int, int] = {}
        for j, slot in enumerate(final_slots):
            if slot < -1 or slot >= pool_size:
                raise ValueError(
                    f"final_state_indices entry {slot} out of range [-1, {pool_size})",
                )
            if slot >= 0:
                if slot in writers:
                    raise ValueError(
                        f"duplicate non-negative final_state_indices entry {slot} would race",
                    )
                writers[slot] = j
        if initial_state is not None and _overlaps(initial_state, output_state):
            for i, slot in enumerate(init_slots):
                if slot >= 0 and writers.get(slot, i) != i:
                    raise ValueError(
                        f"cross-sequence state slot conflict: sequence {i} reads slot {slot} "
                        f"written by sequence {writers[slot]} in the same pool",
                    )


def _prepare_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    g: torch.Tensor | None,
    beta: torch.Tensor | None,
    scale: float | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    output: torch.Tensor | None,
    output_state: torch.Tensor | None,
    initial_state_indices: torch.Tensor | None,
    final_state_indices: torch.Tensor | None,
    use_intracard_cp: bool | Literal["auto"] | CPMode | None,
    state_checkpoints: torch.Tensor | None,
    checkpoint_cu_starts: torch.Tensor | None,
    checkpoint_every_n_tokens: int,
    validate_inputs: bool,
) -> _GDNPrefillInputs:
    if use_qk_l2norm_in_kernel:
        raise NotImplementedError("use_qk_l2norm_in_kernel=True is not supported by SM90 GDN prefill")
    if state_checkpoints is not None or checkpoint_cu_starts is not None or checkpoint_every_n_tokens != 0:
        raise NotImplementedError("intermediate state checkpoints are not supported by SM90 GDN prefill")
    if not isinstance(q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    if cu_seqlens is None:
        raise ValueError("cu_seqlens is required for packed-varlen GDN prefill")

    if use_intracard_cp == "auto" or use_intracard_cp is None:
        cp_mode = CPMode.AUTO
    elif use_intracard_cp is False:
        cp_mode = CPMode.OFF
    else:
        cp_mode = CPMode.parse(use_intracard_cp)

    dev_idx = q.get_device() if type(q) is torch.Tensor and q.is_cuda else -1
    if (
        dev_idx >= 0
        and type(k) is torch.Tensor
        and type(v) is torch.Tensor
        and type(cu_seqlens) is torch.Tensor
        and k.get_device() == dev_idx
        and v.get_device() == dev_idx
        and cu_seqlens.get_device() == dev_idx
        and q.ndim == 3
        and k.ndim == 3
        and v.ndim == 3
        and cu_seqlens.ndim == 1
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and v.dtype is torch.bfloat16
        and (cu_seqlens.dtype is torch.int64 or cu_seqlens.dtype is torch.int32)
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and cu_seqlens.is_contiguous()
        and not ((q.data_ptr() | k.data_ptr() | v.data_ptr() | cu_seqlens.data_ptr()) & (_ALIGNMENT - 1))
    ):
        strided = False
    else:
        device = q.device
        strided = _check_tensor("q", q, device=device, ndim=3, dtypes=(torch.bfloat16,), allow_strided_3d=True)
        strided = _check_tensor("k", k, device=device, ndim=3, dtypes=(torch.bfloat16,), allow_strided_3d=True) or strided
        strided = _check_tensor("v", v, device=device, ndim=3, dtypes=(torch.bfloat16,), allow_strided_3d=True) or strided
        _check_tensor("cu_seqlens", cu_seqlens, device=device, ndim=1, dtypes=(torch.int32, torch.int64))
        dev_idx = q.get_device()

    q_shape = q.shape
    total_tokens, num_q_heads, key_size = q_shape
    if not 1 <= total_tokens <= _INT32_MAX:
        raise ValueError(f"total_tokens must be in [1,{_INT32_MAX}]")
    if key_size != HEAD_SIZE:
        raise ValueError(f"q key dimension must be {HEAD_SIZE}")
    if k.shape != q_shape:
        raise ValueError(f"k must have shape {tuple(q_shape)}, got {tuple(k.shape)}")
    v_shape = v.shape
    num_v_heads = v_shape[1]
    if v_shape[0] != total_tokens or v_shape[2] != VALUE_SIZE:
        raise ValueError(f"v must have shape {(total_tokens, num_v_heads, VALUE_SIZE)}, got {tuple(v_shape)}")
    if num_q_heads <= 0 or num_v_heads <= 0:
        raise ValueError("head counts must be positive")
    if num_v_heads < num_q_heads:
        raise NotImplementedError("GQA is not supported by the SM90a GDN prefill backend")
    if num_v_heads % num_q_heads:
        raise ValueError("GVA requires Hv to be an integer multiple of Hq")
    gva_ratio = num_v_heads // num_q_heads
    if gva_ratio not in SUPPORTED_GVA_RATIOS:
        raise NotImplementedError(
            f"GDN SM90a prefill requires Hv // Hq in {SUPPORTED_GVA_RATIOS}, got {gva_ratio}",
        )

    gate_shape = (total_tokens, num_v_heads)
    if g is not None:
        if (
            type(g) is not torch.Tensor
            or g.get_device() != dev_idx
            or g.ndim != 2
            or g.dtype is not torch.float32
            or not g.is_contiguous()
        ):
            _check_tensor("g", g, device=q.device, ndim=2, dtypes=(torch.float32,), require_tma_align=False)
        if g.shape != gate_shape:
            raise ValueError(f"g must have shape {gate_shape}, got {tuple(g.shape)}")

    if beta is not None:
        if (
            type(beta) is not torch.Tensor
            or beta.get_device() != dev_idx
            or beta.ndim != 2
            or beta.dtype is not torch.float32
            or not beta.is_contiguous()
        ):
            _check_tensor("beta", beta, device=q.device, ndim=2, dtypes=(torch.float32,), require_tma_align=False)
        if beta.shape != gate_shape:
            raise ValueError(f"beta must have shape {gate_shape}, got {tuple(beta.shape)}")

    cu_len = cu_seqlens.numel()
    if cu_len < 2:
        raise ValueError("cu_seqlens must contain at least [0,total_tokens]")
    num_sequences = cu_len - 1

    if type(output_final_state) is not bool:
        raise TypeError("output_final_state must be a bool")
    if type(validate_inputs) is not bool:
        raise TypeError("validate_inputs must be a bool")

    if initial_state_indices is not None:
        if initial_state is None:
            raise ValueError("initial_state_indices requires initial_state")
        if (
            type(initial_state_indices) is not torch.Tensor
            or initial_state_indices.get_device() != dev_idx
            or initial_state_indices.ndim != 1
            or (initial_state_indices.dtype is not torch.int32 and initial_state_indices.dtype is not torch.int64)
            or not initial_state_indices.is_contiguous()
            or (initial_state_indices.data_ptr() & (_ALIGNMENT - 1))
        ):
            _check_tensor(
                "initial_state_indices",
                initial_state_indices,
                device=q.device,
                ndim=1,
                dtypes=(torch.int32, torch.int64),
            )
        if initial_state_indices.numel() != num_sequences:
            raise ValueError(
                f"initial_state_indices must have length {num_sequences}, got {initial_state_indices.numel()}",
            )

    if final_state_indices is not None:
        if not output_final_state:
            raise ValueError("final_state_indices requires output_final_state=True")
        if output_state is None:
            raise ValueError("final_state_indices requires a pre-allocated output_state pool")
        if (
            type(final_state_indices) is not torch.Tensor
            or final_state_indices.get_device() != dev_idx
            or final_state_indices.ndim != 1
            or (final_state_indices.dtype is not torch.int32 and final_state_indices.dtype is not torch.int64)
            or not final_state_indices.is_contiguous()
            or (final_state_indices.data_ptr() & (_ALIGNMENT - 1))
        ):
            _check_tensor(
                "final_state_indices",
                final_state_indices,
                device=q.device,
                ndim=1,
                dtypes=(torch.int32, torch.int64),
            )
        if final_state_indices.numel() != num_sequences:
            raise ValueError(
                f"final_state_indices must have length {num_sequences}, got {final_state_indices.numel()}",
            )

    state_shape = (num_sequences, num_v_heads, VALUE_SIZE, HEAD_SIZE)
    if initial_state is not None:
        if (
            type(initial_state) is not torch.Tensor
            or initial_state.get_device() != dev_idx
            or initial_state.ndim != 4
            or initial_state.dtype is not torch.float32
            or not initial_state.is_contiguous()
            or (initial_state.data_ptr() & (_ALIGNMENT - 1))
        ):
            _check_tensor(
                "initial_state",
                initial_state,
                device=q.device,
                ndim=4,
                dtypes=(torch.float32,),
            )
        if initial_state_indices is None:
            if initial_state.shape != state_shape:
                raise ValueError(
                    f"initial_state must have public [N,Hv,V,K] shape {state_shape}, got {tuple(initial_state.shape)}",
                )
        else:
            if initial_state.shape[0] < 1 or initial_state.shape[1:] != state_shape[1:]:
                raise ValueError(
                    f"paged initial_state must have shape [Pool, {num_v_heads}, {VALUE_SIZE}, {HEAD_SIZE}], "
                    f"got {tuple(initial_state.shape)}",
                )

    output_was_provided = output is not None
    output_state_was_provided = output_state is not None
    output_shape = (total_tokens, num_v_heads, VALUE_SIZE)
    if output is None:
        output = q.new_empty(output_shape)
    else:
        if (
            type(output) is not torch.Tensor
            or output.get_device() != dev_idx
            or output.ndim != 3
            or output.dtype is not torch.bfloat16
            or not output.is_contiguous()
            or (output.data_ptr() & (_ALIGNMENT - 1))
        ):
            _check_tensor("output", output, device=q.device, ndim=3, dtypes=(torch.bfloat16,))
        if output.shape != output_shape:
            raise ValueError(f"output must have shape {output_shape}, got {tuple(output.shape)}")

    if output_state is not None and not output_final_state:
        raise ValueError("output_state requires output_final_state=True")
    if output_final_state and output_state is None:
        output_state = (
            g.new_empty(state_shape)
            if g is not None and g.dtype is torch.float32
            else q.new_empty(state_shape, dtype=torch.float32)
        )
    elif output_state is not None:
        if (
            type(output_state) is not torch.Tensor
            or output_state.get_device() != dev_idx
            or output_state.ndim != 4
            or output_state.dtype is not torch.float32
            or not output_state.is_contiguous()
            or (output_state.data_ptr() & (_ALIGNMENT - 1))
        ):
            _check_tensor("output_state", output_state, device=q.device, ndim=4, dtypes=(torch.float32,))
        if final_state_indices is None:
            if output_state.shape != state_shape:
                raise ValueError(
                    f"output_state must have public [N,Hv,V,K] shape {state_shape}, got {tuple(output_state.shape)}",
                )
        else:
            if output_state.shape[0] < 1 or output_state.shape[1:] != state_shape[1:]:
                raise ValueError(
                    f"paged output_state must have shape [Pool, {num_v_heads}, {VALUE_SIZE}, {HEAD_SIZE}], "
                    f"got {tuple(output_state.shape)}",
                )

    if validate_inputs:
        _validate_device_contents(
            cu_seqlens,
            g,
            beta,
            total_tokens=total_tokens,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            output_state=output_state,
            final_state_indices=final_state_indices,
        )

    if output_was_provided or output_state_was_provided:
        read_only_pairs: list[tuple[str, torch.Tensor]] = [
            ("q", q),
            ("k", k),
            ("v", v),
            ("cu_seqlens", cu_seqlens),
        ]
        if g is not None:
            read_only_pairs.append(("g", g))
        if beta is not None:
            read_only_pairs.append(("beta", beta))
        if initial_state_indices is not None:
            read_only_pairs.append(("initial_state_indices", initial_state_indices))
        if final_state_indices is not None:
            read_only_pairs.append(("final_state_indices", final_state_indices))
        if output_was_provided:
            o_s, o_e = _storage_interval(output)
            for other_name, other in read_only_pairs:
                r_s, r_e = _storage_interval(other)
                if o_s < r_e and r_s < o_e:
                    raise ValueError(f"output must not overlap read-only tensor {other_name}")
            if initial_state is not None:
                r_s, r_e = _storage_interval(initial_state)
                if o_s < r_e and r_s < o_e:
                    raise ValueError("output must not overlap read-only tensor initial_state")
        if output_state is not None and output_state_was_provided:
            allow_inplace_state = (
                initial_state is not None
                and initial_state_indices is not None
                and final_state_indices is not None
                and output_state.data_ptr() == initial_state.data_ptr()
                and tuple(output_state.shape) == tuple(initial_state.shape)
            )
            os_s, os_e = _storage_interval(output_state)
            for other_name, other in read_only_pairs:
                r_s, r_e = _storage_interval(other)
                if os_s < r_e and r_s < os_e:
                    raise ValueError(f"output_state must not overlap read-only tensor {other_name}")
            if initial_state is not None and not allow_inplace_state:
                r_s, r_e = _storage_interval(initial_state)
                if os_s < r_e and r_s < os_e:
                    raise ValueError("output_state must not overlap read-only tensor initial_state")
            if _overlaps(output, output_state):
                raise ValueError("output and output_state must not overlap")

    if scale is None:
        scale_value = _DEFAULT_SCALE
    else:
        scale_value = float(scale)
        if not math.isfinite(scale_value):
            raise ValueError(f"scale must be finite, got {scale_value}")

    return _GDNPrefillInputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        output=output,
        initial_state=initial_state,
        output_state=output_state,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        cu_seqlens=cu_seqlens,
        total_tokens=total_tokens,
        num_sequences=num_sequences,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        output_final_state=output_final_state,
        scale=scale_value,
        strided_inputs=strided,
        cp_mode=cp_mode,
        dev_idx=dev_idx,
        validated=True,
    )


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    output: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
    final_state_indices: torch.Tensor | None = None,
    use_intracard_cp: bool | Literal["auto"] | CPMode | None = "auto",
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    validate_inputs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run packed MHA/GVA Gated DeltaNet (GDN v1) forward prefill on Hopper SM90.

    Uses log-space scalar decay ``g <= 0`` (matching FLA ``chunk_gated_delta_rule``)
    and scalar update gate ``beta`` with per-value-head shape ``[total_tokens, Hv]``.
    Supports arbitrary ``Hq >= 1`` with ``Hv // Hq in (1, 2, 3, 4)`` (including
    Qwen3.5/3.8/4 3:1 GVA ``Hq=16, Hv=48``), arbitrary ``N >= 1``, ``int32`` or
    ``int64`` ``cu_seqlens``, non-contiguous 3D token-major views, zero-copy paged
    state pools (``-1`` sentinel), CUDA Graph capture/replay, and intracard split-
    sequence context parallelism (``use_intracard_cp``).
    """

    inputs = _prepare_inputs(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        output=output,
        output_state=output_state,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        use_intracard_cp=use_intracard_cp,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        validate_inputs=validate_inputs,
    )
    global _DSL_VERSION_VERIFIED
    dev_idx = inputs.dev_idx
    cc = _DEV_CC_CACHE.get(dev_idx)
    if cc is None:
        cc = _cached_device_cc(dev_idx)
    if cc != (9, 0):
        raise RuntimeError(
            f"GDN SM90 requires compute capability 9.0, got {cc[0]}.{cc[1]}",
        )
    if not (
        _DSL_VERSION_VERIFIED
        and _supported_cutlass_dsl_version is _DEFAULT_SUPPORTED_DSL
        and _installed_cutlass_dsl_version is _DEFAULT_INSTALLED_DSL
    ):
        if _supported_cutlass_dsl_version() is None:
            installed = _installed_cutlass_dsl_version()
            raise RuntimeError(
                f"GDN SM90 requires {CUTLASS_DSL_REQUIREMENT}; "
                f"installed: {installed if installed is not None else 'not installed'}",
            )
        if (
            _supported_cutlass_dsl_version is _DEFAULT_SUPPORTED_DSL
            and _installed_cutlass_dsl_version is _DEFAULT_INSTALLED_DSL
        ):
            _DSL_VERSION_VERIFIED = True

    if _get_launch_sm90_gdn is _DEFAULT_GET_LAUNCH and _LAUNCH_SM90_GDN is not None:
        launch = _LAUNCH_SM90_GDN
    else:
        launch = _get_launch_sm90_gdn()
    launch(inputs)
    if output_final_state:
        assert inputs.output_state is not None
        return inputs.output, inputs.output_state
    return inputs.output


def warmup_sm90_gdn(
    *,
    num_q_heads: int = 16,
    num_v_heads: int = 48,
    has_g: bool = True,
    has_beta: bool = True,
    has_initial_state: bool = True,
    output_final_state: bool = True,
    paged_state: bool = False,
    cu_seqlens_dtype: torch.dtype = torch.int32,
    initial_state_indices_dtype: torch.dtype | None = None,
    final_state_indices_dtype: torch.dtype | None = None,
    strided_inputs: bool = False,
    include_large_batch: bool = False,
    max_tokens: int = 4096,
    device: torch.device | int | str | None = None,
) -> int:
    """Pre-compile standard GDN SM90a routes and pre-size the eager workspace."""

    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = torch.device(device)

    from cula.ops.gdn.sm90.prefill import _compiled, preallocate_workspace

    before = len(_compiled)
    route_shapes: list[tuple[int, int]] = [(1, 32), (1, 128), (2, 128), (3, 192)]
    if include_large_batch:
        route_shapes.append((33, 66))

    with torch.cuda.device(dev):
        if max_tokens > 0:
            preallocate_workspace(
                dev,
                max_tokens=max_tokens,
                num_v_heads=num_v_heads,
                max_sequences=64 if include_large_batch else 32,
            )
        for n_seq, total_t in route_shapes:
            if strided_inputs:
                fused_q = torch.zeros(total_t, num_q_heads * 2, HEAD_SIZE, dtype=torch.bfloat16, device=dev)
                q = fused_q[:, :num_q_heads, :]
                k = fused_q[:, num_q_heads:, :]
            else:
                q = torch.zeros(total_t, num_q_heads, HEAD_SIZE, dtype=torch.bfloat16, device=dev)
                k = torch.zeros_like(q)
            v = torch.zeros(total_t, num_v_heads, VALUE_SIZE, dtype=torch.bfloat16, device=dev)
            g = torch.zeros(total_t, num_v_heads, dtype=torch.float32, device=dev) if has_g else None
            beta = torch.zeros(total_t, num_v_heads, dtype=torch.float32, device=dev) if has_beta else None
            offsets = [0]
            base_len = total_t // n_seq
            for idx in range(n_seq - 1):
                offsets.append((idx + 1) * base_len)
            offsets.append(total_t)
            cu = torch.tensor(offsets, dtype=cu_seqlens_dtype, device=dev)
            if paged_state:
                pool = torch.zeros(n_seq + 1, num_v_heads, VALUE_SIZE, HEAD_SIZE, dtype=torch.float32, device=dev)
                init_dtype = cu_seqlens_dtype if initial_state_indices_dtype is None else initial_state_indices_dtype
                final_dtype = cu_seqlens_dtype if final_state_indices_dtype is None else final_state_indices_dtype
                init_idx = torch.arange(n_seq, dtype=init_dtype, device=dev) if has_initial_state else None
                final_idx = torch.arange(n_seq, dtype=final_dtype, device=dev) if output_final_state else None
                chunk_gated_delta_rule(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    initial_state=pool if has_initial_state else None,
                    output_final_state=output_final_state,
                    output_state=pool if output_final_state else None,
                    initial_state_indices=init_idx,
                    final_state_indices=final_idx,
                    cu_seqlens=cu,
                    use_intracard_cp=False,
                )
            else:
                init_s = (
                    torch.zeros(n_seq, num_v_heads, VALUE_SIZE, HEAD_SIZE, dtype=torch.float32, device=dev)
                    if has_initial_state
                    else None
                )
                chunk_gated_delta_rule(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    initial_state=init_s,
                    output_final_state=output_final_state,
                    cu_seqlens=cu,
                    use_intracard_cp=False,
                )
        torch.cuda.synchronize(dev)
    return len(_compiled) - before
