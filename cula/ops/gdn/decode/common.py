# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared metadata-only host helpers for SM90 GDN decode kernels.

All hot-path helpers are strictly metadata-only (zero D2H sync, zero `.item()`,
zero per-call dummy allocations) and CUDA Graph capture safe.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T as _dsl_T
from cutlass.cutlass_dsl import dsl_user_op

SUPPORTED_K_DIMS = (64, 128)
WCONV = 4

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_is_stream_capturing = getattr(torch._C, "_cuda_isCurrentStreamCapturing", None)

_stream_cache: dict[int, cuda.CUstream] = {}
_num_sms_cache: dict[int, int] = {}
_default_indices_cache: dict[tuple[int, int], torch.Tensor] = {}
_qk_arrival_counter_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
_zero_tensor_cache: dict[tuple[tuple[int, ...], int, torch.dtype], torch.Tensor] = {}
_zero_1d_cache: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
_dummy_tensor_cache: dict[tuple[tuple[int, ...], int, torch.dtype], torch.Tensor] = {}
_const_int32_cache: dict[tuple[int, int, int], torch.Tensor] = {}


def _dev_index(device: torch.device) -> int:
    idx = device.index
    return 0 if idx is None else idx


def _capturing() -> bool:
    if _is_stream_capturing is not None:
        return _is_stream_capturing()
    return torch.cuda.is_current_stream_capturing()


def _current_raw_stream(dev_idx: int, device: torch.device) -> int:
    if _get_raw_stream is not None:
        return _get_raw_stream(dev_idx)
    return int(torch.cuda.current_stream(device=device).cuda_stream)


def smem_allocator():
    """Return SmemAllocator without deprecation warnings across CuTeDSL 4.6-4.8."""
    if hasattr(cutlass, "memory") and hasattr(cutlass.memory, "SmemAllocator"):
        return cutlass.memory.SmemAllocator()
    return cutlass.utils.SmemAllocator()


@dsl_user_op
def mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """Hopper SM90 TF32 Tensor Core MMA: D[16,8] = A[16,8] @ B[8,8]^T + C[16,8] in FP32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([_dsl_T.f32(), _dsl_T.f32(), _dsl_T.f32(), _dsl_T.f32()]),
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            a2.ir_value(loc=loc, ip=ip),
            a3.ir_value(loc=loc, ip=ip),
            b0.ir_value(loc=loc, ip=ip),
            b1.ir_value(loc=loc, ip=ip),
            c0.ir_value(loc=loc, ip=ip),
            c1.ir_value(loc=loc, ip=ip),
            c2.ir_value(loc=loc, ip=ip),
            c3.ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b32 fa0, fa1, fa2, fa3, fb0, fb1;\n"
        "  cvt.rna.tf32.f32 fa0, $4;\n"
        "  cvt.rna.tf32.f32 fa1, $5;\n"
        "  cvt.rna.tf32.f32 fa2, $6;\n"
        "  cvt.rna.tf32.f32 fa3, $7;\n"
        "  cvt.rna.tf32.f32 fb0, $8;\n"
        "  cvt.rna.tf32.f32 fb1, $9;\n"
        "  mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "    {$0, $1, $2, $3}, {fa0, fa1, fa2, fa3}, {fb0, fb1}, {$10, $11, $12, $13};\n"
        "}",
        "=f,=f,=f,=f,f,f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(_dsl_T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(_dsl_T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(_dsl_T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(_dsl_T.f32(), res, [3], loc=loc, ip=ip)),
    )


def get_num_sms(device: torch.device) -> int:
    """Return cached SM count for a CUDA device without repeated driver queries."""
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    sms = _num_sms_cache.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _num_sms_cache[idx] = sms
    return sms


def get_cached_stream(device: torch.device) -> cuda.CUstream:
    """Return a cached cuda.bindings CUstream for the active PyTorch CUDA stream."""
    dev_idx = device.index
    stream_id = (
        _get_raw_stream(0 if dev_idx is None else dev_idx)
        if _get_raw_stream is not None
        else int(torch.cuda.current_stream(device=device).cuda_stream)
    )
    stream = _stream_cache.get(stream_id)
    if stream is None:
        stream = cuda.CUstream(stream_id)
        _stream_cache[stream_id] = stream
    return stream


def get_default_indices(n: int, device: torch.device) -> torch.Tensor:
    """Return cached contiguous int32 indices ``[0, 1, ..., n-1]`` (graph-safe)."""
    key = (n, _dev_index(device))
    idx = _default_indices_cache.get(key)
    if idx is not None:
        return idx
    if _capturing():
        return torch.arange(n, dtype=torch.int32, device=device)
    idx = torch.arange(n, dtype=torch.int32, device=device)
    _default_indices_cache[key] = idx
    return idx


def get_const_int32_vector(n: int, value: int, device: torch.device) -> torch.Tensor:
    """Return a cached int32 vector filled with ``value`` (graph-safe)."""
    key = (n, value, _dev_index(device))
    vec = _const_int32_cache.get(key)
    if vec is not None:
        return vec
    if _capturing():
        return torch.full((n,), value, dtype=torch.int32, device=device)
    vec = torch.full((n,), value, dtype=torch.int32, device=device)
    _const_int32_cache[key] = vec
    return vec


def get_qk_arrival_counters(device: torch.device, n: int, h: int) -> torch.Tensor:
    """Return stream-isolated arrival counters reset in-kernel (CUDA Graph safe)."""
    if _capturing():
        return torch.zeros(n * h, dtype=torch.int32, device=device)
    dev_idx = _dev_index(device)
    stream_id = _current_raw_stream(dev_idx, device)
    key = (dev_idx, stream_id, n, h)
    counters = _qk_arrival_counter_cache.get(key)
    if counters is None:
        counters = torch.zeros(n * h, dtype=torch.int32, device=device)
        _qk_arrival_counter_cache[key] = counters
    return counters


def get_zero_tensor(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return a cached zero-filled read-only placeholder tensor (zero hot-path allocs)."""
    key = (shape, _dev_index(device), dtype)
    tensor = _zero_tensor_cache.get(key)
    if tensor is not None:
        return tensor
    if _capturing():
        return torch.zeros(shape, dtype=dtype, device=device)
    tensor = torch.zeros(shape, dtype=dtype, device=device)
    _zero_tensor_cache[key] = tensor
    return tensor


def get_zero_1d(length: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return a cached zero-filled 1D placeholder tensor."""
    key = (length, _dev_index(device), dtype)
    tensor = _zero_1d_cache.get(key)
    if tensor is not None:
        return tensor
    if _capturing():
        return torch.zeros((length,), dtype=dtype, device=device)
    tensor = torch.zeros((length,), dtype=dtype, device=device)
    _zero_1d_cache[key] = tensor
    return tensor


def get_dummy_tensor(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return a cached uninitialized dummy placeholder tensor (never dereferenced)."""
    key = (shape, _dev_index(device), dtype)
    tensor = _dummy_tensor_cache.get(key)
    if tensor is not None:
        return tensor
    if _capturing():
        return torch.empty(shape, dtype=dtype, device=device)
    tensor = torch.empty(shape, dtype=dtype, device=device)
    _dummy_tensor_cache[key] = tensor
    return tensor


def dl_compact_dyn0(tensor: torch.Tensor, *, assumed_align: int = 16):
    """Wrap tensor with mode-0 compact dynamic shape so one cubin serves all N/pool."""
    return from_dlpack(tensor, assumed_align=assumed_align).mark_compact_shape_dynamic(
        mode=0,
        stride_order=tensor.dim_order(),
    )


def dl_static(tensor: torch.Tensor, *, assumed_align: int = 16):
    """Wrap tensor with static shape/stride."""
    return from_dlpack(tensor, assumed_align=assumed_align)


def dl_dyn_leading(tensor: torch.Tensor, *, leading_dim: int, assumed_align: int = 16):
    """Wrap tensor with dynamic strides while keeping ``leading_dim`` unit-stride."""
    return from_dlpack(tensor, assumed_align=assumed_align).mark_layout_dynamic(leading_dim=leading_dim)


def dl_dyn_1d(tensor: torch.Tensor, *, assumed_align: int = 4):
    """Wrap 1D index/counter tensor with dynamic length (4B-aligned for arbitrary int32 slices)."""
    return from_dlpack(tensor, assumed_align=assumed_align).mark_layout_dynamic()


def canonicalize_state_layout(state_layout: str | None) -> str:
    if state_layout is None or state_layout == "vk":
        return "vk"
    if state_layout == "kv":
        return "kv"
    layout = str(state_layout).strip().lower()
    if layout not in ("vk", "kv"):
        raise ValueError(f"state_layout must be 'vk' or 'kv', got {state_layout!r}")
    return layout


def validate_cuda_tensor(tensor: torch.Tensor, name: str) -> None:
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor, got device={tensor.device}")


def prepare_output_tensor(
    ref: torch.Tensor,
    out: torch.Tensor | None,
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if out is None:
        return torch.empty(shape, device=ref.device, dtype=dtype)
    if out.shape != shape:
        raise ValueError(f"out shape must be {shape}, got {tuple(out.shape)}")
    if out.device != ref.device:
        raise ValueError(f"out device {out.device} must match input device {ref.device}")
    if out.dtype is not dtype:
        raise ValueError(f"out dtype must be {dtype}, got {out.dtype}")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    return out


def normalize_state_source(
    state: torch.Tensor,
    *,
    hv: int,
    k: int,
    v: int,
    device: torch.device,
    state_layout: str = "vk",
    allow_kv: bool = False,
) -> tuple[torch.Tensor, int]:
    """Validate paged state pool ``[pool_size, HV, V, K]`` (vk) or ``[pool_size, HV, K, V]`` (kv)."""
    if state_layout == "vk":
        layout = "vk"
    else:
        layout = canonicalize_state_layout(state_layout)
        if layout == "kv" and not allow_kv:
            raise NotImplementedError(f"Only state_layout='vk' [pool_size, HV, V, K] is supported here, got {layout!r}")
    s = state.shape
    if len(s) != 4:
        raise ValueError(f"state must be 4D, got shape {tuple(s)}")
    if state.device != device:
        raise ValueError(f"state device {state.device} must match input device {device}")
    dt = state.dtype
    if dt is not torch.float32 and dt is not torch.bfloat16 and dt is not torch.float16:
        raise TypeError(f"state dtype must be float32/bfloat16/float16, got {dt}")
    if layout == "vk":
        if s[1] != hv or s[2] != v or s[3] != k:
            raise ValueError(f"state trailing shape for layout='vk' must be {(hv, v, k)}, got {tuple(s[1:])}")
    else:
        if s[1] != hv or s[2] != k or s[3] != v:
            raise ValueError(f"state trailing shape for layout='kv' must be {(hv, k, v)}, got {tuple(s[1:])}")
    if not state.is_contiguous():
        raise ValueError("state must be contiguous because it is updated in place")
    if state.data_ptr() % 16 != 0:
        raise ValueError("state data pointer must be 16-byte aligned")
    return state, s[0]


def normalize_state_indices(
    indices: torch.Tensor | None,
    *,
    n: int,
    pool_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize state_indices to contiguous int32 ``[N]`` without D2H sync."""
    if indices is None:
        if pool_size < n:
            raise ValueError(f"state pool_size={pool_size} < batch size N={n} when state_indices is None")
        return get_default_indices(n, device)
    s = indices.shape
    if len(s) != 1 or s[0] != n:
        raise ValueError(f"state_indices must have shape ({n},), got {tuple(s)}")
    if indices.device != device:
        raise ValueError(f"state_indices device {indices.device} must match {device}")
    if indices.dtype is not torch.int32:
        indices = indices.to(dtype=torch.int32)
    return indices if indices.is_contiguous() else indices.contiguous()


def normalize_head_vector(tensor: torch.Tensor, *, hv: int, name: str, device: torch.device) -> torch.Tensor:
    """Normalize per-head 1D fp32 parameter ``[HV]``."""
    if tensor.device != device:
        raise ValueError(f"{name} device {tensor.device} must match {device}")
    if tensor.ndim == 1 and tensor.shape[0] == hv and tensor.dtype is torch.float32 and tensor.is_contiguous():
        return tensor
    if tensor.numel() != hv:
        raise ValueError(f"{name} must have HV={hv} elements, got shape {tuple(tensor.shape)}")
    out = tensor.reshape(hv)
    if out.dtype is not torch.float32:
        out = out.to(dtype=torch.float32)
    return out if out.is_contiguous() else out.contiguous()


def normalize_scalar_gate_tensor(
    tensor: torch.Tensor,
    *,
    n: int,
    t: int,
    hv: int,
    name: str,
    device: torch.device,
) -> torch.Tensor:
    """Normalize scalar per-(n, t, hv) gate tensor to contiguous fp32/bf16 ``[N, T, HV]``."""
    if tensor.device != device:
        raise ValueError(f"{name} device {tensor.device} must match {device}")
    s = tensor.shape
    ndim = len(s)
    dt = tensor.dtype
    if ndim == 3 and s[0] == n and s[1] == t and s[2] == hv:
        if (dt is torch.float32 or dt is torch.bfloat16) and tensor.is_contiguous() and (tensor.data_ptr() % 16 == 0):
            return tensor
    elif ndim == 2 and t == 1 and s[0] == n and s[1] == hv:
        tensor = tensor.unsqueeze(1)
    elif ndim == 4 and s[0] == n and s[1] == t and s[2] == hv and s[3] == 1:
        tensor = tensor.squeeze(-1)
    else:
        raise ValueError(f"{name} must have shape {(n, t, hv)} (or {(n, hv)} when T=1), got {tuple(s)}")
    if dt is torch.float16:
        tensor = tensor.to(dtype=torch.float32)
    elif dt is not torch.float32 and dt is not torch.bfloat16:
        raise TypeError(f"{name} dtype must be float32/bfloat16/float16, got {dt}")
    if not tensor.is_contiguous() or tensor.data_ptr() % 16 != 0:
        tensor = tensor.contiguous().clone() if tensor.is_contiguous() else tensor.contiguous()
    return tensor


def validate_head_geometry(h: int, hv: int, k: int, v: int) -> None:
    """Validate GDN head geometry including non-power-of-two 3:1 GVA (e.g. Hv=48/24/12/6)."""
    if h <= 0 or hv <= 0 or (hv % h != 0):
        raise ValueError(f"Invalid H={h}, HV={hv}: must be positive and HV divisible by H")
    if k != 128 and k != 64:
        raise ValueError(f"Unsupported head_k_dim K={k}; supported: {SUPPORTED_K_DIMS}")
    if v <= 0 or (v & 7) != 0:
        raise ValueError(f"head_v_dim V={v} must be a positive multiple of 8")
