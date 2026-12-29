# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Host launch adapter for the Hopper SM90a GDN prefill backend.

Executes the two-stage Hopper SM90a WY pipeline:
  1. Optional device-side ``GDNChunkMetaKernel`` (``N > 1`` only) for zero-host-sync
     packed variable-length chunk descriptors compatible with CUDA Graph capture.
  2. ``GDNK1Kernel`` producing L2-resident WY chunk workspaces
     (``A_qk``, ``W``, ``U_0``, and ``g_factors``).
  3. Recurrent K2, co-scheduled or split State/Output, or intracard
     split-sequence context parallelism (``use_intracard_cp``) reusing Stage 1
     workspaces.
"""

from __future__ import annotations

import contextlib
import functools
import math
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from cula.utils import get_device_sm_count

from . import (
    CHUNK_SIZE,
    HEAD_SIZE,
    MAX_SEQUENCES,
    SM90_BACKEND_ID,
    SUPPORTED_GVA_RATIOS,
    VALUE_SIZE,
    CPMode,
)
from .cp_driver import clear_cp_caches, plan_intracard_cp, run_intracard_cp
from .gdn_k1_kernel import GDNChunkMetaKernel, GDNK1Kernel
from .gdn_k2_kernel import GDNCPPass1Kernel, GDNK2Kernel, GDNOutputKernel, GDNStateKernel, GDNStateOutputKernel

if TYPE_CHECKING:
    from cula.gdn.prefill import _GDNPrefillInputs

_compiled: dict[tuple, object] = {}
_compiled_k1: dict[tuple, object] = {}
_compiled_k2: dict[tuple, object] = {}
_compiled_k2_state: dict[tuple, object] = {}
_compiled_cp_pass1: dict[tuple, object] = {}
_compiled_state_output: dict[tuple, object] = {}
_compiled_k3_out: dict[tuple, object] = {}
_compiled_meta: dict[tuple, object] = {}
_SPLIT_OUTPUT_MAX_H_BYTES = 384 * 1024 * 1024

_WS_CACHE_LOCK = threading.Lock()
_STREAM_LOCKS_GUARD = threading.Lock()
_STREAM_LOCKS: dict[tuple[int, int], threading.Lock] = {}
_WS_SLABS: dict[tuple[int, int], torch.Tensor] = {}
_K1_COUNTER_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_Workspace = tuple[
    tuple[torch.Tensor, ...],
    torch.Tensor | None,  # BF16 chunk states for split output
    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    torch.Tensor | None,  # FP32 continuation states for staggered K2
    torch.Tensor | None,  # Int32 role, completion, ticket and ready counters
]
_WS_VIEWS: dict[tuple[int, int, int, int, int, bool, bool, int, int, int], tuple[torch.Tensor, _Workspace]] = {}
_LAUNCH_PLAN_CACHE: dict[tuple, _LaunchPlan] = {}
_DUMMY_I32: dict[int, torch.Tensor] = {}
_DUMMY_F32_2D: dict[int, torch.Tensor] = {}
_SM_COUNT_CACHE: dict[int, int] = {}
_CUDA_DEVICES: dict[int, torch.device] = {}
_CU_STREAM_CACHE: dict[int, cuda.CUstream] = {}
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_GET_CUDA_DEV = getattr(torch._C, "_cuda_getDevice", None)

_ROUTE_WY = 0
_ROUTE_PACKED_PERSIST = 1
_ROUTE_STAGGERED = 2
_ROUTE_STATE_OUTPUT = 3
_ROUTE_SPLIT = 4
_ROUTE_CP = 5


@dataclass(frozen=True, slots=True)
class _LaunchPlan:
    slab: torch.Tensor
    lock: threading.Lock
    route: int
    single_seq: bool
    total_chunks: int
    sm_count: int
    control_clear_words: int
    ws_aqk: torch.Tensor
    ws_w: torch.Tensor
    ws_u0: torch.Tensor
    ws_g_factors: torch.Tensor
    ws_h: torch.Tensor | None
    seq_chunk_offsets: torch.Tensor
    chunk_starts: torch.Tensor
    chunk_valid_lens: torch.Tensor
    k1_counter: torch.Tensor
    cont_state: torch.Tensor | None
    control: torch.Tensor | None
    packed_control: torch.Tensor | None
    dummy_f32_2d: torch.Tensor | None
    cu_stream: cuda.CUstream | None
    meta_fn: object | None
    k1_fn: object
    stage2_fn: object | None
    stage3_fn: object | None
    cp_plan: object | None
    impl_tag: str
    cp_parts: int
    fold_scale: bool = False
    k1_clear_stage2_control: bool = False
    inline_meta: bool = False


def _should_fold_scale(scale: float) -> bool:
    return math.isfinite(scale) and 1e-4 <= abs(scale) <= 1e4


def _cuda_device(dev_idx: int) -> torch.device:
    dev = _CUDA_DEVICES.get(dev_idx)
    if dev is None:
        dev = torch.device("cuda", dev_idx)
        _CUDA_DEVICES[dev_idx] = dev
    return dev


def _stream_submission_lock(dev_idx: int, stream_ptr: int) -> threading.Lock:
    key = (dev_idx, stream_ptr)
    lock = _STREAM_LOCKS.get(key)
    if lock is not None:
        return lock
    with _STREAM_LOCKS_GUARD:
        lock = _STREAM_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STREAM_LOCKS[key] = lock
        return lock


def _get_dummy_i32(
    device: torch.device,
    *,
    dev_idx: int | None = None,
    is_capturing: bool | None = None,
) -> torch.Tensor:
    if is_capturing is None:
        is_capturing = torch.cuda.is_current_stream_capturing()
    if is_capturing:
        return torch.empty(1, dtype=torch.int32, device=device)
    idx = dev_idx if dev_idx is not None else (device.index if device.index is not None else torch.cuda.current_device())
    buf = _DUMMY_I32.get(idx)
    if buf is None:
        buf = torch.zeros((1,), dtype=torch.int32, device=device)
        _DUMMY_I32[idx] = buf
    return buf


def _get_k1_counter(
    device: torch.device,
    stream_ptr: int,
    *,
    dev_idx: int | None = None,
) -> torch.Tensor:
    """Return the per-(device, stream) zero-initialized self-resetting K1 tile counter."""
    idx = dev_idx if dev_idx is not None else (device.index if device.index is not None else torch.cuda.current_device())
    key = (idx, stream_ptr)
    buf = _K1_COUNTER_CACHE.get(key)
    if buf is not None:
        return buf
    with _WS_CACHE_LOCK:
        buf = _K1_COUNTER_CACHE.get(key)
        if buf is None:
            buf = torch.zeros((1,), dtype=torch.int32, device=device)
            _K1_COUNTER_CACHE[key] = buf
        return buf


def _get_dummy_f32_2d(
    device: torch.device,
    *,
    dev_idx: int | None = None,
    is_capturing: bool | None = None,
) -> torch.Tensor:
    if is_capturing is None:
        is_capturing = torch.cuda.is_current_stream_capturing()
    if is_capturing:
        return torch.empty((1, 1), dtype=torch.float32, device=device)
    idx = dev_idx if dev_idx is not None else (device.index if device.index is not None else torch.cuda.current_device())
    buf = _DUMMY_F32_2D.get(idx)
    if buf is None:
        buf = torch.zeros((1, 1), dtype=torch.float32, device=device)
        _DUMMY_F32_2D[idx] = buf
    return buf


@dataclass(frozen=True)
class GDNExecutionInfo:
    """Metadata receipt for one product GDN prefill launch."""

    backend_id: str
    total_tokens: int
    num_sequences: int
    num_q_heads: int
    num_v_heads: int
    has_initial_state: bool
    store_final_state: bool
    sequence_policy: str
    compile_cache_entries: int
    fallback: bool
    impl: str = "k1k2_wy"
    cp_partitions: int = 1


def _sm_count_cached(device: torch.device | int) -> int:
    index = device if isinstance(device, int) else (device.index if device.index is not None else torch.cuda.current_device())
    cached = _SM_COUNT_CACHE.get(index)
    if cached is not None:
        return cached
    count = get_device_sm_count(device)
    _SM_COUNT_CACHE[index] = count
    return count


def _cu_stream_cached(stream_ptr: int) -> cuda.CUstream:
    cached = _CU_STREAM_CACHE.get(stream_ptr)
    if cached is not None:
        return cached
    s = cuda.CUstream(stream_ptr)
    _CU_STREAM_CACHE[stream_ptr] = s
    return s


def _dynamic_mode0(tensor: torch.Tensor):
    return from_dlpack(tensor, assumed_align=16).mark_compact_shape_dynamic(
        mode=0,
        stride_order=tensor.dim_order(),
    )


def _dynamic_i32_1d(tensor: torch.Tensor):
    return from_dlpack(tensor, assumed_align=4).mark_compact_shape_dynamic(
        mode=0,
        stride_order=tensor.dim_order(),
    )


def _dynamic_2d(tensor: torch.Tensor):
    return from_dlpack(tensor, assumed_align=4).mark_layout_dynamic(leading_dim=1)


def _dynamic_3d(tensor: torch.Tensor, *, strided: bool):
    cute_t = from_dlpack(tensor, assumed_align=16)
    if strided:
        return cute_t.mark_layout_dynamic(leading_dim=2)
    return cute_t.mark_compact_shape_dynamic(
        mode=0,
        stride_order=tensor.dim_order(),
    )


def _resolve_support(inputs: _GDNPrefillInputs) -> None:
    if inputs.num_q_heads <= 0 or inputs.num_v_heads <= 0:
        raise ValueError(
            f"GDN SM90a prefill requires positive head counts, got Hq={inputs.num_q_heads}, Hv={inputs.num_v_heads}",
        )
    if inputs.num_v_heads % inputs.num_q_heads != 0:
        raise ValueError(
            f"GDN SM90a prefill requires Hv divisible by Hq, got Hq={inputs.num_q_heads}, Hv={inputs.num_v_heads}",
        )
    gva_ratio = inputs.num_v_heads // inputs.num_q_heads
    if gva_ratio not in SUPPORTED_GVA_RATIOS:
        raise NotImplementedError(
            f"GDN SM90a prefill requires Hv // Hq in {SUPPORTED_GVA_RATIOS}, got {gva_ratio}",
        )


def _align128(n_bytes: int) -> int:
    return (n_bytes + 127) & ~127


def _max_packed_chunks(total_tokens: int, num_sequences: int) -> int:
    """Tight zero-host-sync upper bound on sum_i ceil(L_i / CHUNK_SIZE) for L_i >= 1."""
    if num_sequences == 1:
        return (total_tokens + CHUNK_SIZE - 1) // CHUNK_SIZE
    return (total_tokens - num_sequences) // CHUNK_SIZE + num_sequences


def _packed_counter_offset(num_sequences: int) -> int:
    """Return the 16-byte-aligned int32 offset of the packed_persist counter in seq_chunk_offsets."""
    return ((num_sequences + 2 + MAX_SEQUENCES + 3) // 4) * 4


def _slice_workspace_with_slab(
    device: torch.device,
    stream_ptr: int,
    total_chunks: int,
    num_v_heads: int,
    num_sequences: int,
    *,
    need_meta: bool,
    need_h: bool = False,
    cont_slots: int = 0,
    meta_extra_words: int = 0,
    control_words: int = 0,
    dev_idx: int | None = None,
    is_capturing: bool | None = None,
) -> tuple[torch.Tensor, _Workspace]:
    """Return the backing slab and 128-byte aligned WY workspace views."""
    is_cap = torch.cuda.is_current_stream_capturing() if is_capturing is None else is_capturing
    if not is_cap:
        if dev_idx is None:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        slab_key = (dev_idx, stream_ptr)
        vkey = (
            dev_idx,
            stream_ptr,
            total_chunks,
            num_v_heads,
            num_sequences,
            need_meta,
            need_h,
            cont_slots,
            meta_extra_words,
            control_words,
        )
        # Fast lock-free read: dict.get is atomic under the GIL, per-stream
        # submissions are serialized by _stream_submission_lock, and checking
        # identity against the live slab object prevents ABA across growth or
        # concurrent clear_workspace().
        slab = _WS_SLABS.get(slab_key)
        cached_v = _WS_VIEWS.get(vkey)
        if slab is not None and cached_v is not None and cached_v[0] is slab:
            return slab, cached_v[1]

    n_tok = total_chunks * num_v_heads * CHUNK_SIZE * CHUNK_SIZE
    n_key = total_chunks * num_v_heads * CHUNK_SIZE * HEAD_SIZE
    n_gf = total_chunks * num_v_heads * 2 * CHUNK_SIZE

    specs: list[tuple[tuple[int, ...], torch.dtype, int]] = [
        ((total_chunks, num_v_heads, CHUNK_SIZE, CHUNK_SIZE), torch.bfloat16, n_tok * 2),
        ((total_chunks, num_v_heads, CHUNK_SIZE, HEAD_SIZE), torch.bfloat16, n_key * 2),
        ((total_chunks, num_v_heads, CHUNK_SIZE, VALUE_SIZE), torch.bfloat16, n_key * 2),
        ((total_chunks, num_v_heads, 2, CHUNK_SIZE), torch.float32, n_gf * 4),
    ]
    if need_h:
        n_h = total_chunks * num_v_heads * VALUE_SIZE * HEAD_SIZE
        specs.append(((total_chunks, num_v_heads, VALUE_SIZE, HEAD_SIZE), torch.bfloat16, n_h * 2))
    if cont_slots > 0:
        n_cont = cont_slots * VALUE_SIZE * HEAD_SIZE
        specs.append(((cont_slots, VALUE_SIZE, HEAD_SIZE), torch.float32, n_cont * 4))
    if need_meta:
        # Prefix offsets [0..N], common count [N+1], rank_to_seq[32],
        # plus a 16-byte aligned tail zeroed by GDNChunkMetaKernel for counters/ready arrays.
        meta_words = _packed_counter_offset(num_sequences) + 4 + ((meta_extra_words + 3) & ~3)
        specs.extend(
            [
                ((meta_words,), torch.int32, meta_words * 4),
                ((total_chunks,), torch.int32, total_chunks * 4),
                ((total_chunks,), torch.int32, total_chunks * 4),
            ]
        )

    if control_words:
        control_bytes = _align128(control_words * 4)
        specs.append(((control_bytes // 4,), torch.int32, control_bytes))

    offsets: list[int] = []
    cursor = 0
    for _, _, n_bytes in specs:
        offsets.append(cursor)
        cursor += _align128(n_bytes)

    if is_cap:
        slab = torch.empty(cursor, dtype=torch.uint8, device=device)
    else:
        with _WS_CACHE_LOCK:
            slab = _WS_SLABS.get(slab_key)
            if slab is None or slab.numel() < cursor:
                for stale_key in [k for k in _WS_VIEWS if k[0] == dev_idx and k[1] == stream_ptr]:
                    del _WS_VIEWS[stale_key]
                for stale_key in [k for k in _LAUNCH_PLAN_CACHE if k[0] == dev_idx and k[1] == stream_ptr]:
                    del _LAUNCH_PLAN_CACHE[stale_key]
                _WS_SLABS.pop(slab_key, None)
                slab = torch.empty(cursor, dtype=torch.uint8, device=device)
                _WS_SLABS[slab_key] = slab

    views = [slab[off : off + n_bytes].view(dtype).view(shape) for (shape, dtype, n_bytes), off in zip(specs, offsets)]
    ws = tuple(views[:4])
    idx = 4
    ws_h = views[idx] if need_h else None
    idx += int(need_h)
    cont_state = views[idx] if cont_slots > 0 else None
    idx += int(cont_slots > 0)
    meta = (views[idx], views[idx + 1], views[idx + 2]) if need_meta else None
    control = views[-1] if control_words else None
    workspace = (ws, ws_h, meta, cont_state, control)
    if not is_cap:
        with _WS_CACHE_LOCK:
            if _WS_SLABS.get(slab_key) is slab:
                if len(_WS_VIEWS) >= 4096:
                    _WS_VIEWS.clear()
                _WS_VIEWS[vkey] = (slab, workspace)
    return slab, workspace


def _slice_workspace(
    device: torch.device,
    stream_ptr: int,
    total_chunks: int,
    num_v_heads: int,
    num_sequences: int,
    *,
    need_meta: bool,
    need_h: bool = False,
    cont_slots: int = 0,
    meta_extra_words: int = 0,
    control_words: int = 0,
    dev_idx: int | None = None,
    is_capturing: bool | None = None,
) -> _Workspace:
    """Return 128-byte aligned WY workspace views from a single per-stream slab."""
    return _slice_workspace_with_slab(
        device,
        stream_ptr,
        total_chunks,
        num_v_heads,
        num_sequences,
        need_meta=need_meta,
        need_h=need_h,
        cont_slots=cont_slots,
        meta_extra_words=meta_extra_words,
        control_words=control_words,
        dev_idx=dev_idx,
        is_capturing=is_capturing,
    )[1]


def preallocate_workspace(
    device: torch.device,
    max_tokens: int,
    num_v_heads: int,
    max_sequences: int = 32,
) -> int:
    """Pre-size the current stream's eager workspace slab outside CUDA Graph capture."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    max_chunks = _max_packed_chunks(max_tokens, min(max_sequences, max_tokens))
    sm_count = _sm_count_cached(dev_idx)
    with _stream_submission_lock(dev_idx, stream_ptr):
        _slice_workspace(
            device,
            stream_ptr,
            max_chunks,
            num_v_heads,
            max_sequences,
            need_meta=True,
            need_h=True,
            cont_slots=2 * sm_count,
            meta_extra_words=2 * sm_count,
            control_words=4 + max(2, max_sequences) * num_v_heads,
        )
        with _WS_CACHE_LOCK:
            slab = _WS_SLABS.get((dev_idx, stream_ptr))
            return int(slab.numel()) if slab is not None else 0


def clear_workspace() -> None:
    """Drop eager workspace and CP caches without affecting captured graphs."""
    with _WS_CACHE_LOCK:
        _WS_SLABS.clear()
        _WS_VIEWS.clear()
        _LAUNCH_PLAN_CACHE.clear()
        _K1_COUNTER_CACHE.clear()
    clear_cp_caches()


def _compile_meta(
    cu_seqlens: torch.Tensor,
    seq_chunk_offsets: torch.Tensor,
    chunk_starts: torch.Tensor,
    chunk_valid_lens: torch.Tensor,
    num_sequences: int,
    max_chunks: int,
    *,
    dev_idx: int | None = None,
):
    idx = dev_idx if dev_idx is not None else cu_seqlens.get_device()
    key = ("meta", idx, cu_seqlens.dtype)
    fn = _compiled_meta.get(key)
    if fn is not None:
        return fn
    fn = cute.compile(
        GDNChunkMetaKernel(),
        _dynamic_mode0(cu_seqlens),
        _dynamic_mode0(seq_chunk_offsets),
        _dynamic_mode0(chunk_starts),
        _dynamic_mode0(chunk_valid_lens),
        cutlass.Int32(num_sequences),
        cutlass.Int32(max_chunks),
        stream=make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    _compiled_meta[key] = fn
    _compiled[key] = fn
    return fn


def _compile_k1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_starts: torch.Tensor,
    chunk_valid_lens: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    total_tokens: int,
    total_chunks: int,
    num_q_heads: int,
    num_v_heads: int,
    scale: float,
    seq_chunk_offsets: torch.Tensor,
    k1_counter: torch.Tensor,
    num_sequences: int,
    sm_count: int,
    cu_seqlens: torch.Tensor,
    *,
    single_sequence: bool,
    strided_inputs: bool,
    has_g: bool,
    has_beta: bool,
    fold_scale: bool = False,
    clear_stage2_control: bool = False,
    inline_meta: bool = False,
    dev_idx: int | None = None,
):
    idx = dev_idx if dev_idx is not None else q.get_device()
    key = (
        "k1",
        idx,
        num_q_heads,
        num_v_heads,
        single_sequence,
        strided_inputs,
        has_g,
        has_beta,
        fold_scale,
        clear_stage2_control,
        inline_meta,
        cu_seqlens.dtype if inline_meta else None,
    )
    fn = _compiled_k1.get(key)
    if fn is not None:
        return fn
    ws_aqk, ws_w, ws_u0, ws_g_factors = ws
    fn = cute.compile(
        GDNK1Kernel(
            gva_ratio=num_v_heads // num_q_heads,
            single_sequence=single_sequence,
            strided_inputs=strided_inputs,
            has_g=has_g,
            has_beta=has_beta,
            fold_scale=fold_scale,
            clear_stage2_control=clear_stage2_control,
            inline_meta=inline_meta,
        ),
        _dynamic_3d(q, strided=strided_inputs),
        _dynamic_3d(k, strided=strided_inputs),
        _dynamic_3d(v, strided=strided_inputs),
        _dynamic_2d(g),
        _dynamic_2d(beta),
        _dynamic_mode0(chunk_starts),
        _dynamic_mode0(chunk_valid_lens),
        _dynamic_mode0(ws_aqk),
        _dynamic_mode0(ws_w),
        _dynamic_mode0(ws_u0),
        _dynamic_mode0(ws_g_factors),
        cutlass.Int32(total_tokens),
        cutlass.Int32(total_chunks),
        cutlass.Int32(num_q_heads),
        cutlass.Int32(num_v_heads),
        cutlass.Float32(scale),
        _dynamic_mode0(seq_chunk_offsets),
        _dynamic_i32_1d(k1_counter),
        cutlass.Int32(num_sequences),
        cutlass.Int32(sm_count),
        _dynamic_mode0(cu_seqlens),
        stream=make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    _compiled_k1[key] = fn
    _compiled[key] = fn
    return fn


def _compile_k2(
    q: torch.Tensor,
    k: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    cu_seqlens: torch.Tensor,
    seq_chunk_offsets: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    initial_state: torch.Tensor,
    output: torch.Tensor,
    final_state: torch.Tensor,
    num_sequences: int,
    num_q_heads: int,
    num_v_heads: int,
    total_tokens: int,
    total_chunks: int,
    scale: float,
    *,
    has_initial_state: bool,
    store_final_state: bool,
    use_v64: bool,
    single_sequence: bool,
    use_lpt32: bool,
    use_init_idx: bool,
    use_final_idx: bool,
    strided_inputs: bool,
    transition_only: bool = False,
    cont_state: torch.Tensor | None = None,
    ready_control: torch.Tensor | None = None,
    num_segments: int = 1,
    segment_sm_count: int = 0,
    packed_control: torch.Tensor | None = None,
    cp_states_p1: torch.Tensor | None = None,
    cp_m_mid: torch.Tensor | None = None,
    fold_scale: bool = False,
    use_env_stream: bool = True,
    stream: cuda.CUstream | None = None,
    dev_idx: int | None = None,
):
    eff_lpt32 = use_lpt32 and not single_sequence
    segment_mode = cont_state is not None
    packed_persist = packed_control is not None
    inline_cp_scan = cp_states_p1 is not None
    idx = dev_idx if dev_idx is not None else q.get_device()
    key = (
        "k2",
        idx,
        num_q_heads,
        num_v_heads,
        has_initial_state,
        store_final_state,
        use_v64,
        single_sequence,
        eff_lpt32,
        use_init_idx,
        use_final_idx,
        cu_seqlens.dtype,
        initial_state_indices.dtype if use_init_idx else None,
        final_state_indices.dtype if use_final_idx else None,
        strided_inputs,
        transition_only,
        segment_mode,
        num_segments,
        segment_sm_count,
        packed_persist,
        fold_scale,
        use_env_stream,
        inline_cp_scan,
    )
    fn = _compiled_k2.get(key)
    if fn is not None:
        return fn
    ws_aqk, ws_w, ws_u0, ws_g_factors = ws
    kernel = GDNK2Kernel(
        has_initial_state=has_initial_state,
        store_final_state=store_final_state,
        value_tile=64 if use_v64 else 128,
        single_state_owner=use_v64,
        single_sequence=single_sequence,
        length_ranked_sequence_order=eff_lpt32,
        use_initial_state_indices=use_init_idx,
        use_final_state_indices=use_final_idx,
        strided_inputs=strided_inputs,
        transition_only=transition_only,
        segment_mode=segment_mode,
        num_segments=num_segments,
        segment_sm_count=segment_sm_count,
        packed_persist=packed_persist,
        inline_cp_scan=inline_cp_scan,
        fold_scale=fold_scale,
    )
    extra = ()
    if cont_state is not None:
        assert ready_control is not None
        extra = (_dynamic_mode0(cont_state), _dynamic_mode0(ready_control), cutlass.Int32(segment_sm_count))
    elif packed_control is not None:
        extra = (_dynamic_mode0(output), _dynamic_mode0(packed_control), cutlass.Int32(_sm_count_cached(idx)))
    elif inline_cp_scan:
        assert cp_m_mid is not None
        extra = (
            _dynamic_mode0(cp_states_p1),
            _dynamic_mode0(cp_m_mid),
            cutlass.Int32(num_sequences * num_v_heads * (2 if use_v64 else 1)),
        )
    compile_stream = make_fake_stream(use_tvm_ffi_env_stream=True) if use_env_stream else stream
    assert compile_stream is not None
    fn = cute.compile(
        kernel.launch_segment if (segment_mode or packed_persist or inline_cp_scan) else kernel,
        _dynamic_3d(q, strided=strided_inputs),
        _dynamic_3d(k, strided=strided_inputs),
        _dynamic_mode0(ws_aqk),
        _dynamic_mode0(ws_w),
        _dynamic_mode0(ws_u0),
        _dynamic_mode0(ws_g_factors),
        _dynamic_mode0(cu_seqlens),
        _dynamic_mode0(seq_chunk_offsets),
        _dynamic_mode0(initial_state_indices),
        _dynamic_mode0(final_state_indices),
        _dynamic_mode0(initial_state),
        _dynamic_mode0(output),
        _dynamic_mode0(final_state),
        cutlass.Int32(num_sequences),
        cutlass.Int32(num_q_heads),
        cutlass.Int32(num_v_heads),
        cutlass.Int32(total_tokens),
        cutlass.Int32(total_chunks),
        cutlass.Float32(scale),
        *extra,
        stream=compile_stream,
        options="--enable-tvm-ffi",
    )
    _compiled_k2[key] = fn
    _compiled[key] = fn
    return fn


def _compile_k2_state(
    k: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    ws_h: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_chunk_offsets: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    initial_state: torch.Tensor,
    final_state: torch.Tensor,
    num_sequences: int,
    num_q_heads: int,
    num_v_heads: int,
    total_tokens: int,
    total_chunks: int,
    inv_scale: float = 1.0,
    *,
    has_initial_state: bool,
    store_final_state: bool,
    use_v64: bool,
    single_sequence: bool,
    use_lpt32: bool,
    use_init_idx: bool,
    use_final_idx: bool,
    strided_inputs: bool,
    save_chunk_outputs: bool = True,
    fold_scale: bool = False,
    use_env_stream: bool = True,
    stream: cuda.CUstream | None = None,
    dev_idx: int | None = None,
):
    eff_lpt32 = use_lpt32 and not single_sequence
    idx = dev_idx if dev_idx is not None else k.get_device()
    key = (
        "k2_state",
        idx,
        num_q_heads,
        num_v_heads,
        has_initial_state,
        store_final_state,
        use_v64,
        single_sequence,
        eff_lpt32,
        use_init_idx,
        use_final_idx,
        cu_seqlens.dtype,
        initial_state_indices.dtype if use_init_idx else None,
        final_state_indices.dtype if use_final_idx else None,
        strided_inputs,
        save_chunk_outputs,
        fold_scale,
        use_env_stream,
    )
    fn = _compiled_k2_state.get(key)
    if fn is not None:
        return fn
    _, ws_w, ws_u0, ws_g_factors = ws
    compile_stream = make_fake_stream(use_tvm_ffi_env_stream=True) if use_env_stream else stream
    assert compile_stream is not None
    fn = cute.compile(
        GDNStateKernel(
            has_initial_state=has_initial_state,
            store_final_state=store_final_state,
            value_tile=64 if use_v64 else 128,
            single_state_owner=use_v64,
            single_sequence=single_sequence,
            length_ranked_sequence_order=eff_lpt32,
            use_initial_state_indices=use_init_idx,
            use_final_state_indices=use_final_idx,
            strided_inputs=strided_inputs,
            save_chunk_outputs=save_chunk_outputs,
            fold_scale=fold_scale,
        ),
        _dynamic_3d(k, strided=strided_inputs),
        _dynamic_mode0(ws_w),
        _dynamic_mode0(ws_u0),
        _dynamic_mode0(ws_g_factors),
        _dynamic_mode0(ws_h),
        _dynamic_mode0(cu_seqlens),
        _dynamic_mode0(seq_chunk_offsets),
        _dynamic_mode0(initial_state_indices),
        _dynamic_mode0(final_state_indices),
        _dynamic_mode0(initial_state),
        _dynamic_mode0(final_state),
        cutlass.Int32(num_sequences),
        cutlass.Int32(num_q_heads),
        cutlass.Int32(num_v_heads),
        cutlass.Int32(total_tokens),
        cutlass.Int32(total_chunks),
        cutlass.Float32(inv_scale),
        stream=compile_stream,
        options="--enable-tvm-ffi",
    )
    _compiled_k2_state[key] = fn
    _compiled[key] = fn
    return fn


_COMPILE_K2_EXPLICIT_STREAM = functools.partial(_compile_k2, use_env_stream=False)
_COMPILE_K2_STATE_EXPLICIT_STREAM = functools.partial(_compile_k2_state, use_env_stream=False)


def _compile_cp_pass1(
    q: torch.Tensor,
    k: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    cu_p1: torch.Tensor,
    so_p1: torch.Tensor,
    initial_state_indices: torch.Tensor,
    initial_state: torch.Tensor,
    output: torch.Tensor,
    states_p1: torch.Tensor,
    m_mid: torch.Tensor,
    num_partitions: int,
    num_q_heads: int,
    num_v_heads: int,
    total_tokens: int,
    total_chunks: int,
    scale: float,
    *,
    split0_direct: bool,
    mid_v64: bool,
    has_initial_state: bool,
    use_init_idx: bool,
    strided_inputs: bool,
    fold_scale: bool = False,
    stream: cuda.CUstream | None = None,
    dev_idx: int | None = None,
    use_env_stream: bool = False,
):
    idx = dev_idx if dev_idx is not None else q.get_device()
    key = (
        "cp_p1",
        idx,
        num_q_heads,
        num_v_heads,
        split0_direct,
        mid_v64,
        has_initial_state,
        use_init_idx,
        initial_state_indices.dtype if use_init_idx else None,
        strided_inputs,
        fold_scale,
        use_env_stream,
    )
    fn = _compiled_cp_pass1.get(key)
    if fn is not None:
        return fn
    ws_aqk, ws_w, ws_u0, ws_g_factors = ws
    compile_stream = make_fake_stream(use_tvm_ffi_env_stream=True) if use_env_stream else stream
    assert compile_stream is not None
    fn = cute.compile(
        GDNCPPass1Kernel(
            split0_direct=split0_direct,
            mid_v64=mid_v64,
            has_initial_state=has_initial_state,
            use_initial_state_indices=use_init_idx,
            strided_inputs=strided_inputs,
            fold_scale=fold_scale,
        ),
        _dynamic_3d(q, strided=strided_inputs),
        _dynamic_3d(k, strided=strided_inputs),
        _dynamic_mode0(ws_aqk),
        _dynamic_mode0(ws_w),
        _dynamic_mode0(ws_u0),
        _dynamic_mode0(ws_g_factors),
        _dynamic_mode0(cu_p1),
        _dynamic_mode0(so_p1),
        _dynamic_mode0(initial_state_indices),
        _dynamic_mode0(initial_state),
        _dynamic_mode0(output),
        _dynamic_mode0(states_p1),
        _dynamic_mode0(m_mid),
        cutlass.Int32(num_partitions),
        cutlass.Int32(num_q_heads),
        cutlass.Int32(num_v_heads),
        cutlass.Int32(total_tokens),
        cutlass.Int32(total_chunks),
        cutlass.Float32(scale),
        stream=compile_stream,
        options="--enable-tvm-ffi",
    )
    _compiled_cp_pass1[key] = fn
    _compiled[key] = fn
    return fn


def _compile_state_output(
    inputs: _GDNPrefillInputs,
    ws: tuple[torch.Tensor, ...],
    ws_h: torch.Tensor,
    seq_chunk_offsets: torch.Tensor,
    chunk_starts: torch.Tensor,
    chunk_valid_lens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    initial_state: torch.Tensor,
    final_state: torch.Tensor,
    control: torch.Tensor,
    total_chunks: int,
    sm_count: int,
    use_v64: bool,
    *,
    fold_scale: bool = False,
    dev_idx: int | None = None,
):
    single = inputs.num_sequences == 1
    eff_lpt32 = not single and inputs.num_sequences <= MAX_SEQUENCES
    use_init_idx = inputs.initial_state_indices is not None
    use_final_idx = inputs.final_state_indices is not None
    idx = dev_idx if dev_idx is not None else inputs.q.get_device()
    key = (
        "state_output",
        idx,
        inputs.num_q_heads,
        inputs.num_v_heads,
        inputs.initial_state is not None,
        inputs.output_final_state,
        use_v64,
        single,
        eff_lpt32,
        use_init_idx,
        use_final_idx,
        inputs.cu_seqlens.dtype,
        inputs.initial_state_indices.dtype if use_init_idx else None,
        inputs.final_state_indices.dtype if use_final_idx else None,
        inputs.strided_inputs,
        fold_scale,
    )
    fn = _compiled_state_output.get(key)
    if fn is not None:
        return fn
    ws_aqk, ws_w, ws_u0, ws_g_factors = ws
    k2_scale = (1.0 / inputs.scale) if fold_scale else inputs.scale
    fn = cute.compile(
        GDNStateOutputKernel(
            gva_ratio=inputs.num_v_heads // inputs.num_q_heads,
            has_initial_state=inputs.initial_state is not None,
            store_final_state=inputs.output_final_state,
            value_tile=64 if use_v64 else 128,
            single_state_owner=use_v64,
            single_sequence=single,
            length_ranked_sequence_order=eff_lpt32,
            use_initial_state_indices=use_init_idx,
            use_final_state_indices=use_final_idx,
            strided_inputs=inputs.strided_inputs,
            fold_scale=fold_scale,
        ),
        _dynamic_3d(inputs.q, strided=inputs.strided_inputs),
        _dynamic_3d(inputs.k, strided=inputs.strided_inputs),
        _dynamic_mode0(ws_w),
        _dynamic_mode0(ws_u0),
        _dynamic_mode0(ws_g_factors),
        _dynamic_mode0(ws_h),
        _dynamic_mode0(ws_aqk),
        _dynamic_mode0(inputs.cu_seqlens),
        _dynamic_mode0(seq_chunk_offsets),
        _dynamic_mode0(chunk_starts),
        _dynamic_mode0(chunk_valid_lens),
        _dynamic_mode0(initial_state_indices),
        _dynamic_mode0(final_state_indices),
        _dynamic_mode0(initial_state),
        _dynamic_mode0(final_state),
        _dynamic_mode0(inputs.output),
        _dynamic_mode0(control),
        cutlass.Int32(inputs.num_sequences),
        cutlass.Int32(inputs.num_q_heads),
        cutlass.Int32(inputs.num_v_heads),
        cutlass.Int32(inputs.total_tokens),
        cutlass.Int32(total_chunks),
        cutlass.Int32(sm_count),
        cutlass.Float32(k2_scale),
        stream=make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    _compiled_state_output[key] = fn
    _compiled[key] = fn
    return fn


def _compile_k3_output(
    q: torch.Tensor,
    ws_h: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    chunk_starts: torch.Tensor,
    chunk_valid_lens: torch.Tensor,
    output: torch.Tensor,
    total_tokens: int,
    total_chunks: int,
    num_q_heads: int,
    num_v_heads: int,
    sm_count: int,
    scale: float,
    *,
    single_sequence: bool,
    strided_inputs: bool,
    fold_scale: bool = False,
    stream: cuda.CUstream | None = None,
    dev_idx: int | None = None,
):
    use_env_stream = stream is None
    idx = dev_idx if dev_idx is not None else q.get_device()
    key = ("k3_out", idx, num_q_heads, num_v_heads, single_sequence, strided_inputs, fold_scale, use_env_stream)
    fn = _compiled_k3_out.get(key)
    if fn is not None:
        return fn
    ws_aqk, _, ws_u0, ws_g_factors = ws
    compile_stream = make_fake_stream(use_tvm_ffi_env_stream=True) if use_env_stream else stream
    fn = cute.compile(
        GDNOutputKernel(
            gva_ratio=num_v_heads // num_q_heads,
            single_sequence=single_sequence,
            strided_inputs=strided_inputs,
            fold_scale=fold_scale,
        ),
        _dynamic_3d(q, strided=strided_inputs),
        _dynamic_mode0(ws_h),
        _dynamic_mode0(ws_aqk),
        _dynamic_mode0(ws_u0),
        _dynamic_mode0(ws_g_factors),
        _dynamic_mode0(chunk_starts),
        _dynamic_mode0(chunk_valid_lens),
        _dynamic_mode0(output),
        cutlass.Int32(total_tokens),
        cutlass.Int32(total_chunks),
        cutlass.Int32(num_q_heads),
        cutlass.Int32(num_v_heads),
        cutlass.Int32(sm_count),
        cutlass.Float32(scale),
        stream=compile_stream,
        options="--enable-tvm-ffi",
    )
    _compiled_k3_out[key] = fn
    _compiled[key] = fn
    return fn


@lru_cache(maxsize=256)
def _stagger_plan(
    n: int,
    hv: int,
    tokens: int,
    sm: int,
    value_tiles: int = 1,
    min_chunks: int | None = None,
) -> tuple[int, int] | None:
    """Choose (segments per tail chain, tail rounds) via exact tail-wave DAG DP.

    For any ``jobs > sm`` with ``jobs % sm != 0``, ``prefix_waves * sm`` chains
    run unsplit and only the final ``tail_jobs`` (``sm < tail_jobs < 2 * sm``)
    chains are split into ``d`` segments so checkpoint state stays bounded in L2.
    """
    jobs = n * hv * value_tiles
    if jobs <= sm or jobs % sm == 0:
        return None
    if min_chunks is None:
        min_chunks = 32 if value_tiles > 1 else 6
    chunks = (tokens - 1) // (CHUNK_SIZE * n) + 1
    if chunks < min_chunks:
        return None

    prefix_waves = (jobs - 1) // sm - 1
    tail_jobs = jobs - prefix_waves * sm  # sm < tail_jobs < 2 * sm
    denom = 8
    ckpt_half_q = 3  # 0.75 chunks per full checkpoint boundary (~3.0 us V128)
    base_score = 2 * chunks * denom
    best_score = base_score - denom  # require >= 1.0 chunk (~4 us) net gain
    best_plan: tuple[int, int] | None = None

    for d in range(2, 9):
        if chunks < d * 2:
            continue
        rounds = (tail_jobs * d + sm - 1) // sm
        lengths = [(i + 1) * chunks // d - i * chunks // d for i in range(d)]
        total_tail = tail_jobs * d
        dp = [0] * total_tail
        for t in range(total_tail):
            part = t // tail_jobs
            cost = lengths[part] * denom
            if part > 0:
                cost += ckpt_half_q
            if part < d - 1:
                cost += ckpt_half_q
            p1 = dp[t - sm] if t >= sm else 0
            p2 = dp[t - tail_jobs] if t >= tail_jobs else 0
            dp[t] = (p1 if p1 >= p2 else p2) + cost
        score = max(dp)
        if score < best_score or (
            score == best_score and best_plan is not None and (rounds, d) < (best_plan[1], best_plan[0])
        ):
            best_score = score
            best_plan = (d, rounds)

    return best_plan


def _select_v64_k2(inputs: _GDNPrefillInputs, sm_count: int) -> bool:
    """Use V64 single-State-WG on N == 1 when doubling CTAs stays within 1 SM wave."""
    return inputs.num_sequences == 1 and inputs.num_v_heads * 2 <= sm_count and inputs.total_tokens > CHUNK_SIZE


def _select_split_output(inputs: _GDNPrefillInputs, total_chunks: int, sm_count: int) -> bool:
    """Split state recurrence from chunk-parallel output when K2 underfills SMs."""
    if inputs.num_sequences * inputs.num_v_heads >= sm_count:
        return False
    if inputs.num_v_heads * 2 <= sm_count:
        return inputs.total_tokens >= 1024
    h_bytes = total_chunks * inputs.num_v_heads * VALUE_SIZE * HEAD_SIZE * 2
    return inputs.total_tokens >= 2048 and h_bytes <= _SPLIT_OUTPUT_MAX_H_BYTES


_DEFAULT_STAGGER_PLAN = _stagger_plan
_DEFAULT_SELECT_SPLIT_OUTPUT = _select_split_output
_DEFAULT_SELECT_V64_K2 = _select_v64_k2
_DEFAULT_PLAN_INTRACARD_CP = plan_intracard_cp


def _execute_plan(
    inputs: _GDNPrefillInputs,
    plan: _LaunchPlan,
    initial_state: torch.Tensor,
    final_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
) -> None:
    if plan.meta_fn is not None:
        plan.meta_fn(
            inputs.cu_seqlens,
            plan.seq_chunk_offsets,
            plan.chunk_starts,
            plan.chunk_valid_lens,
            inputs.num_sequences,
            plan.total_chunks,
        )

    route = plan.route
    fold_scale = plan.fold_scale
    k2_scale = (1.0 / inputs.scale) if fold_scale else inputs.scale
    if plan.control_clear_words > 0:
        assert plan.control is not None and plan.cu_stream is not None
        (err,) = cuda.cuMemsetD32Async(plan.control.data_ptr(), 0, plan.control_clear_words, plan.cu_stream)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32Async failed: {err}")

    g_arg = inputs.g if inputs.g is not None else plan.dummy_f32_2d
    beta_arg = inputs.beta if inputs.beta is not None else plan.dummy_f32_2d
    k1_seq_chunk_offsets = plan.control if plan.k1_clear_stage2_control else plan.seq_chunk_offsets
    assert k1_seq_chunk_offsets is not None
    k1_cu_seqlens = inputs.cu_seqlens if plan.inline_meta else plan.chunk_starts
    plan.k1_fn(
        inputs.q,
        inputs.k,
        inputs.v,
        g_arg,
        beta_arg,
        plan.chunk_starts,
        plan.chunk_valid_lens,
        plan.ws_aqk,
        plan.ws_w,
        plan.ws_u0,
        plan.ws_g_factors,
        inputs.total_tokens,
        plan.total_chunks,
        inputs.num_q_heads,
        inputs.num_v_heads,
        inputs.scale,
        k1_seq_chunk_offsets,
        plan.k1_counter,
        inputs.num_sequences,
        plan.sm_count,
        k1_cu_seqlens,
    )

    if route == _ROUTE_WY:
        plan.stage2_fn(
            inputs.q,
            inputs.k,
            plan.ws_aqk,
            plan.ws_w,
            plan.ws_u0,
            plan.ws_g_factors,
            inputs.cu_seqlens,
            plan.seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            inputs.output,
            final_state,
            inputs.num_sequences,
            inputs.num_q_heads,
            inputs.num_v_heads,
            inputs.total_tokens,
            plan.total_chunks,
            k2_scale,
        )
    elif route == _ROUTE_PACKED_PERSIST:
        plan.stage2_fn(
            inputs.q,
            inputs.k,
            plan.ws_aqk,
            plan.ws_w,
            plan.ws_u0,
            plan.ws_g_factors,
            inputs.cu_seqlens,
            plan.seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            inputs.output,
            final_state,
            inputs.num_sequences,
            inputs.num_q_heads,
            inputs.num_v_heads,
            inputs.total_tokens,
            plan.total_chunks,
            k2_scale,
            inputs.output,
            plan.packed_control,
            plan.sm_count,
        )
    elif route == _ROUTE_STAGGERED:
        plan.stage2_fn(
            inputs.q,
            inputs.k,
            plan.ws_aqk,
            plan.ws_w,
            plan.ws_u0,
            plan.ws_g_factors,
            inputs.cu_seqlens,
            plan.seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            inputs.output,
            final_state,
            inputs.num_sequences,
            inputs.num_q_heads,
            inputs.num_v_heads,
            inputs.total_tokens,
            plan.total_chunks,
            k2_scale,
            plan.cont_state,
            plan.control,
            plan.sm_count,
        )
    elif route == _ROUTE_STATE_OUTPUT:
        assert plan.control is not None
        plan.stage2_fn(
            inputs.q,
            inputs.k,
            plan.ws_w,
            plan.ws_u0,
            plan.ws_g_factors,
            plan.ws_h,
            plan.ws_aqk,
            inputs.cu_seqlens,
            plan.seq_chunk_offsets,
            plan.chunk_starts,
            plan.chunk_valid_lens,
            initial_state_indices,
            final_state_indices,
            initial_state,
            final_state,
            inputs.output,
            plan.control,
            inputs.num_sequences,
            inputs.num_q_heads,
            inputs.num_v_heads,
            inputs.total_tokens,
            plan.total_chunks,
            plan.sm_count,
            k2_scale,
        )
    elif route == _ROUTE_SPLIT:
        plan.stage2_fn(
            inputs.k,
            plan.ws_w,
            plan.ws_u0,
            plan.ws_g_factors,
            plan.ws_h,
            inputs.cu_seqlens,
            plan.seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            final_state,
            inputs.num_sequences,
            inputs.num_q_heads,
            inputs.num_v_heads,
            inputs.total_tokens,
            plan.total_chunks,
            k2_scale,
        )
        plan.stage3_fn(
            inputs.q,
            plan.ws_h,
            plan.ws_aqk,
            plan.ws_u0,
            plan.ws_g_factors,
            plan.chunk_starts,
            plan.chunk_valid_lens,
            inputs.output,
            inputs.total_tokens,
            plan.total_chunks,
            inputs.num_q_heads,
            inputs.num_v_heads,
            plan.sm_count,
            k2_scale,
        )
    else:
        assert plan.cp_plan is not None
        run_intracard_cp(
            q=inputs.q,
            k=inputs.k,
            ws=(plan.ws_aqk, plan.ws_w, plan.ws_u0, plan.ws_g_factors),
            ws_h=plan.ws_h,
            output=inputs.output,
            initial_state=inputs.initial_state,
            output_state=inputs.output_state,
            initial_state_indices=inputs.initial_state_indices,
            final_state_indices=inputs.final_state_indices,
            num_q_heads=inputs.num_q_heads,
            num_v_heads=inputs.num_v_heads,
            total_tokens=inputs.total_tokens,
            scale=inputs.scale,
            fold_scale=fold_scale,
            strided_inputs=inputs.strided_inputs,
            plan=plan.cp_plan,
            sm_count=plan.sm_count,
            compile_k2_fn=_COMPILE_K2_EXPLICIT_STREAM,
            compile_k2_env_fn=_compile_k2,
            compile_k2_state_fn=_COMPILE_K2_STATE_EXPLICIT_STREAM,
            compile_k3_out_fn=_compile_k3_output,
            compile_cp_pass1_fn=_compile_cp_pass1,
            is_capturing=False,
        )


def launch_sm90_gdn_prefill(
    inputs: _GDNPrefillInputs,
    *,
    return_debug: bool = False,
) -> GDNExecutionInfo | None:
    """Launch the Hopper SM90a two-stage WY GDN prefill backend."""

    if not inputs.validated:
        _resolve_support(inputs)

    dev_idx = inputs.dev_idx if inputs.dev_idx >= 0 else inputs.q.get_device()
    initial_state = inputs.initial_state if inputs.initial_state is not None else inputs.output
    final_state = inputs.output_state if inputs.output_state is not None else inputs.output
    initial_state_indices = inputs.initial_state_indices if inputs.initial_state_indices is not None else inputs.cu_seqlens
    final_state_indices = inputs.final_state_indices if inputs.final_state_indices is not None else inputs.cu_seqlens

    prev_dev = _GET_CUDA_DEV() if _GET_CUDA_DEV is not None else torch.cuda.current_device()
    switched_dev = prev_dev != dev_idx
    if switched_dev:
        torch.cuda.set_device(dev_idx)
    try:
        stream_ptr = (
            _GET_RAW_STREAM(dev_idx)
            if _GET_RAW_STREAM is not None
            else torch.cuda.current_stream(_cuda_device(dev_idx)).cuda_stream
        )
        is_capturing = torch.cuda.is_current_stream_capturing()
        cp_mode = inputs.cp_mode if inputs.cp_mode is not None else CPMode.AUTO
        fold_scale = _should_fold_scale(inputs.scale)
        use_plan_cache = (
            not is_capturing
            and _stagger_plan is _DEFAULT_STAGGER_PLAN
            and _select_split_output is _DEFAULT_SELECT_SPLIT_OUTPUT
            and _select_v64_k2 is _DEFAULT_SELECT_V64_K2
            and plan_intracard_cp is _DEFAULT_PLAN_INTRACARD_CP
        )

        if use_plan_cache:
            init_idx_t = inputs.initial_state_indices
            final_idx_t = inputs.final_state_indices
            slab_key = (dev_idx, stream_ptr)
            plan_key = (
                dev_idx,
                stream_ptr,
                inputs.total_tokens,
                inputs.num_sequences,
                inputs.num_q_heads,
                inputs.num_v_heads,
                inputs.g is not None,
                inputs.beta is not None,
                inputs.initial_state is not None,
                inputs.output_final_state,
                init_idx_t is not None,
                final_idx_t is not None,
                inputs.cu_seqlens.dtype,
                init_idx_t.dtype if init_idx_t is not None else None,
                final_idx_t.dtype if final_idx_t is not None else None,
                inputs.strided_inputs,
                cp_mode,
                fold_scale,
            )
            cached_plan = _LAUNCH_PLAN_CACHE.get(plan_key)
            if cached_plan is not None:
                with cached_plan.lock:
                    if _WS_SLABS.get(slab_key) is cached_plan.slab:
                        _execute_plan(
                            inputs,
                            cached_plan,
                            initial_state,
                            final_state,
                            initial_state_indices,
                            final_state_indices,
                        )
                        if not return_debug:
                            return None
                        return GDNExecutionInfo(
                            backend_id=SM90_BACKEND_ID,
                            total_tokens=inputs.total_tokens,
                            num_sequences=inputs.num_sequences,
                            num_q_heads=inputs.num_q_heads,
                            num_v_heads=inputs.num_v_heads,
                            has_initial_state=inputs.initial_state is not None,
                            store_final_state=inputs.output_final_state,
                            sequence_policy="single_seq"
                            if cached_plan.single_seq
                            else ("stable_lpt32" if inputs.num_sequences <= MAX_SEQUENCES else "linear_cta"),
                            compile_cache_entries=len(_compiled),
                            fallback=False,
                            impl=cached_plan.impl_tag,
                            cp_partitions=cached_plan.cp_parts,
                        )

        device = _cuda_device(dev_idx)
        sm_count = _sm_count_cached(dev_idx)
        single_seq = inputs.num_sequences == 1
        total_chunks = _max_packed_chunks(inputs.total_tokens, inputs.num_sequences)

        if cp_mode is CPMode.OFF or (
            cp_mode is CPMode.AUTO and (not single_seq or inputs.num_v_heads * 4 > sm_count or inputs.total_tokens < 4096)
        ):
            cp_plan = None
        else:
            cp_plan = plan_intracard_cp(
                total_tokens=inputs.total_tokens,
                num_sequences=inputs.num_sequences,
                num_q_heads=inputs.num_q_heads,
                num_v_heads=inputs.num_v_heads,
                sm_count=sm_count,
                mode=cp_mode,
                is_capturing=is_capturing,
            )

        use_split_output = (cp_plan is None) and _select_split_output(inputs, total_chunks, sm_count)
        n, hv, tokens = inputs.num_sequences, inputs.num_v_heads, inputs.total_tokens
        use_v64 = _select_v64_k2(inputs, sm_count)
        stagger = None
        if cp_plan is None and n * hv < sm_count:
            v64_min_chunks = 16 if 2 * n * hv <= 96 else 32
            candidate = _stagger_plan(n, hv, tokens, sm_count, 2, v64_min_chunks)
            if candidate is not None:
                segments, rounds = candidate
                # Persistent staggered eliminates launch gaps up to 5/3 waves.
                if not use_split_output or rounds * 2 <= segments * 3 or (tokens >= 4096 and rounds * 3 <= segments * 5):
                    stagger = candidate
                    use_v64 = True
                    use_split_output = False

        need_h = use_split_output
        if cp_plan is None and not need_h and stagger is None:
            stagger = _stagger_plan(n, hv, tokens, sm_count, 1)
        value_tiles = 2 if use_v64 else 1
        state_ctas = inputs.num_sequences * inputs.num_v_heads * value_tiles
        use_state_output = (
            cp_plan is None and use_split_output and stagger is None and state_ctas <= sm_count and state_ctas <= 56
        )
        packed_persist = (
            cp_plan is None
            and not use_split_output
            and stagger is None
            and not use_v64
            and 1 < n <= MAX_SEQUENCES
            and state_ctas > sm_count
        )
        tail_jobs = 0
        cont_slots = 0
        if stagger is not None:
            prefix_waves = (state_ctas - 1) // sm_count - 1
            tail_jobs = state_ctas - prefix_waves * sm_count
            cont_slots = (tail_jobs + value_tiles - 1) // value_tiles

        meta_extra_words = 0
        if use_state_output:
            if single_seq:
                control_words = 3 + state_ctas
            else:
                meta_extra_words = 3 + state_ctas
                control_words = 0
        elif stagger is not None:
            if single_seq:
                control_words = 4 + tail_jobs
            else:
                meta_extra_words = tail_jobs
                control_words = 0
        else:
            control_words = 0
        # k1_counter is disjoint from stage_control, so K1 CTA 0 can always clear Stage 2 control words.
        k1_clear_stage2_control = single_seq and (control_words > 0)
        inline_meta = (1 < inputs.num_sequences <= MAX_SEQUENCES) and (cp_plan is None) and (not need_h)
        k1_dedicated_counter = (
            (inputs.num_v_heads // inputs.num_q_heads > 1)
            and (total_chunks * inputs.num_q_heads > sm_count * 3)
            and ((single_seq and total_chunks * inputs.num_q_heads >= 512) or inline_meta)
        )
        meta_clears_control = not single_seq
        memset_control_words = 0 if (k1_clear_stage2_control or meta_clears_control) else control_words
        memset_k1_counter = is_capturing and k1_dedicated_counter
        lock = None if is_capturing else _stream_submission_lock(dev_idx, stream_ptr)
        submission_lock = contextlib.nullcontext() if lock is None else lock
        with submission_lock:
            slab, (ws, ws_h, meta, cont_state, control) = _slice_workspace_with_slab(
                device,
                stream_ptr,
                total_chunks,
                inputs.num_v_heads,
                inputs.num_sequences,
                need_meta=not single_seq,
                need_h=need_h,
                cont_slots=cont_slots,
                meta_extra_words=meta_extra_words,
                control_words=control_words,
                dev_idx=dev_idx,
                is_capturing=is_capturing,
            )
            ws_aqk, ws_w, ws_u0, ws_g_factors = ws
            cu_stream = _cu_stream_cached(stream_ptr) if (memset_control_words > 0 or memset_k1_counter) else None

            if single_seq:
                dummy_i32 = _get_dummy_i32(device, dev_idx=dev_idx, is_capturing=is_capturing)
                chunk_starts = dummy_i32
                chunk_valid_lens = dummy_i32
                seq_chunk_offsets = dummy_i32
                meta_fn = None
                if k1_dedicated_counter:
                    if is_capturing:
                        k1_counter = torch.empty((1,), dtype=torch.int32, device=device)
                    else:
                        k1_counter = _get_k1_counter(device, stream_ptr, dev_idx=dev_idx)
                else:
                    k1_counter = dummy_i32
                stage_control = control[:control_words] if control is not None else None
            else:
                assert meta is not None
                seq_chunk_offsets, chunk_starts, chunk_valid_lens = meta
                counter_off = _packed_counter_offset(inputs.num_sequences)
                if k1_dedicated_counter:
                    if is_capturing:
                        k1_counter = torch.empty((1,), dtype=torch.int32, device=device)
                    else:
                        k1_counter = _get_k1_counter(device, stream_ptr, dev_idx=dev_idx)
                elif inline_meta:
                    k1_counter = _get_dummy_i32(device, dev_idx=dev_idx, is_capturing=is_capturing)
                else:
                    k1_counter = seq_chunk_offsets[counter_off + 1 : counter_off + 2]
                if stagger is not None:
                    stage_control = seq_chunk_offsets[counter_off : counter_off + 4 + tail_jobs]
                elif use_state_output:
                    stage_control = seq_chunk_offsets[counter_off + 4 : counter_off + 4 + 3 + state_ctas]
                else:
                    stage_control = control
                if not inline_meta:
                    meta_fn = _compile_meta(
                        inputs.cu_seqlens,
                        seq_chunk_offsets,
                        chunk_starts,
                        chunk_valid_lens,
                        inputs.num_sequences,
                        total_chunks,
                        dev_idx=dev_idx,
                    )
                    meta_fn(
                        inputs.cu_seqlens,
                        seq_chunk_offsets,
                        chunk_starts,
                        chunk_valid_lens,
                        inputs.num_sequences,
                        total_chunks,
                    )
                else:
                    meta_fn = None

            if memset_control_words > 0:
                assert control is not None and cu_stream is not None
                # Zero before K1 so K1 -> Stage 2 stay back-to-back with L2 hot and
                # CUDA Graph capture records a single cudaGraphAddMemsetNode.
                (err,) = cuda.cuMemsetD32Async(control.data_ptr(), 0, memset_control_words, cu_stream)
                if err != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cuMemsetD32Async failed: {err}")

            if memset_k1_counter:
                assert cu_stream is not None
                # Keep captured graphs self-contained without referencing the shared eager counter cache.
                (err,) = cuda.cuMemsetD32Async(k1_counter.data_ptr(), 0, 1, cu_stream)
                if err != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cuMemsetD32Async failed for k1_counter: {err}")

            has_g = inputs.g is not None
            has_beta = inputs.beta is not None
            dummy_f32_2d = (
                None if (has_g and has_beta) else _get_dummy_f32_2d(device, dev_idx=dev_idx, is_capturing=is_capturing)
            )
            g_arg = inputs.g if has_g else dummy_f32_2d
            beta_arg = inputs.beta if has_beta else dummy_f32_2d
            assert g_arg is not None and beta_arg is not None

            k2_scale = (1.0 / inputs.scale) if fold_scale else inputs.scale
            k1_seq_chunk_offsets = stage_control if k1_clear_stage2_control else seq_chunk_offsets
            assert k1_seq_chunk_offsets is not None
            k1_cu_seqlens = inputs.cu_seqlens if inline_meta else chunk_starts
            k1_fn = _compile_k1(
                inputs.q,
                inputs.k,
                inputs.v,
                g_arg,
                beta_arg,
                chunk_starts,
                chunk_valid_lens,
                ws,
                inputs.total_tokens,
                total_chunks,
                inputs.num_q_heads,
                inputs.num_v_heads,
                inputs.scale,
                k1_seq_chunk_offsets,
                k1_counter,
                inputs.num_sequences,
                sm_count,
                k1_cu_seqlens,
                single_sequence=single_seq,
                strided_inputs=inputs.strided_inputs,
                has_g=has_g,
                has_beta=has_beta,
                fold_scale=fold_scale,
                clear_stage2_control=k1_clear_stage2_control,
                inline_meta=inline_meta,
                dev_idx=dev_idx,
            )
            k1_fn(
                inputs.q,
                inputs.k,
                inputs.v,
                g_arg,
                beta_arg,
                chunk_starts,
                chunk_valid_lens,
                ws_aqk,
                ws_w,
                ws_u0,
                ws_g_factors,
                inputs.total_tokens,
                total_chunks,
                inputs.num_q_heads,
                inputs.num_v_heads,
                inputs.scale,
                k1_seq_chunk_offsets,
                k1_counter,
                inputs.num_sequences,
                sm_count,
                k1_cu_seqlens,
            )

            stage2_fn = None
            stage3_fn = None
            packed_control = None
            if cp_plan is not None:
                run_intracard_cp(
                    q=inputs.q,
                    k=inputs.k,
                    ws=ws,
                    ws_h=ws_h,
                    output=inputs.output,
                    initial_state=inputs.initial_state,
                    output_state=inputs.output_state,
                    initial_state_indices=inputs.initial_state_indices,
                    final_state_indices=inputs.final_state_indices,
                    num_q_heads=inputs.num_q_heads,
                    num_v_heads=inputs.num_v_heads,
                    total_tokens=inputs.total_tokens,
                    scale=inputs.scale,
                    fold_scale=fold_scale,
                    strided_inputs=inputs.strided_inputs,
                    plan=cp_plan,
                    sm_count=sm_count,
                    compile_k2_fn=_COMPILE_K2_EXPLICIT_STREAM,
                    compile_k2_env_fn=_compile_k2,
                    compile_k2_state_fn=_COMPILE_K2_STATE_EXPLICIT_STREAM,
                    compile_k3_out_fn=_compile_k3_output,
                    compile_cp_pass1_fn=_compile_cp_pass1,
                    is_capturing=is_capturing,
                )
                route = _ROUTE_CP
                impl_tag = "intracard_cp"
                cp_parts = cp_plan.num_partitions
            elif use_state_output:
                assert ws_h is not None and stage_control is not None
                state_output_fn = _compile_state_output(
                    inputs,
                    ws,
                    ws_h,
                    seq_chunk_offsets,
                    chunk_starts,
                    chunk_valid_lens,
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    final_state,
                    stage_control,
                    total_chunks,
                    sm_count,
                    use_v64,
                    fold_scale=fold_scale,
                    dev_idx=dev_idx,
                )
                state_output_fn(
                    inputs.q,
                    inputs.k,
                    ws_w,
                    ws_u0,
                    ws_g_factors,
                    ws_h,
                    ws_aqk,
                    inputs.cu_seqlens,
                    seq_chunk_offsets,
                    chunk_starts,
                    chunk_valid_lens,
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    final_state,
                    inputs.output,
                    stage_control,
                    inputs.num_sequences,
                    inputs.num_q_heads,
                    inputs.num_v_heads,
                    inputs.total_tokens,
                    total_chunks,
                    sm_count,
                    k2_scale,
                )
                stage2_fn = state_output_fn
                route = _ROUTE_STATE_OUTPUT
                impl_tag = "k1k2_state_output"
                cp_parts = 1
            elif use_split_output:
                assert ws_h is not None
                use_lpt32 = (not single_seq) and (inputs.num_sequences <= MAX_SEQUENCES)
                k2_state_fn = _compile_k2_state(
                    inputs.k,
                    ws,
                    ws_h,
                    inputs.cu_seqlens,
                    seq_chunk_offsets,
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    final_state,
                    inputs.num_sequences,
                    inputs.num_q_heads,
                    inputs.num_v_heads,
                    inputs.total_tokens,
                    total_chunks,
                    k2_scale,
                    has_initial_state=inputs.initial_state is not None,
                    store_final_state=inputs.output_final_state,
                    use_v64=use_v64,
                    single_sequence=single_seq,
                    use_lpt32=use_lpt32,
                    use_init_idx=inputs.initial_state_indices is not None,
                    use_final_idx=inputs.final_state_indices is not None,
                    strided_inputs=inputs.strided_inputs,
                    fold_scale=fold_scale,
                    dev_idx=dev_idx,
                )
                k2_state_fn(
                    inputs.k,
                    ws_w,
                    ws_u0,
                    ws_g_factors,
                    ws_h,
                    inputs.cu_seqlens,
                    seq_chunk_offsets,
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    final_state,
                    inputs.num_sequences,
                    inputs.num_q_heads,
                    inputs.num_v_heads,
                    inputs.total_tokens,
                    total_chunks,
                    k2_scale,
                )
                k3_fn = _compile_k3_output(
                    inputs.q,
                    ws_h,
                    ws,
                    chunk_starts,
                    chunk_valid_lens,
                    inputs.output,
                    inputs.total_tokens,
                    total_chunks,
                    inputs.num_q_heads,
                    inputs.num_v_heads,
                    sm_count,
                    k2_scale,
                    single_sequence=single_seq,
                    strided_inputs=inputs.strided_inputs,
                    fold_scale=fold_scale,
                    dev_idx=dev_idx,
                )
                k3_fn(
                    inputs.q,
                    ws_h,
                    ws_aqk,
                    ws_u0,
                    ws_g_factors,
                    chunk_starts,
                    chunk_valid_lens,
                    inputs.output,
                    inputs.total_tokens,
                    total_chunks,
                    inputs.num_q_heads,
                    inputs.num_v_heads,
                    sm_count,
                    k2_scale,
                )
                stage2_fn = k2_state_fn
                stage3_fn = k3_fn
                route = _ROUTE_SPLIT
                impl_tag = "k1k2k3_split"
                cp_parts = 1
            else:
                use_lpt32 = (not single_seq) and (inputs.num_sequences <= MAX_SEQUENCES)
                segments = stagger[0] if stagger is not None else 1
                if packed_persist:
                    counter_off = _packed_counter_offset(inputs.num_sequences)
                    packed_control = seq_chunk_offsets[counter_off : counter_off + 4]
                k2_fn = _compile_k2(
                    inputs.q,
                    inputs.k,
                    ws,
                    inputs.cu_seqlens,
                    seq_chunk_offsets,
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    inputs.output,
                    final_state,
                    inputs.num_sequences,
                    inputs.num_q_heads,
                    inputs.num_v_heads,
                    inputs.total_tokens,
                    total_chunks,
                    k2_scale,
                    has_initial_state=inputs.initial_state is not None,
                    store_final_state=inputs.output_final_state,
                    use_v64=use_v64,
                    single_sequence=single_seq,
                    use_lpt32=use_lpt32,
                    use_init_idx=inputs.initial_state_indices is not None,
                    use_final_idx=inputs.final_state_indices is not None,
                    strided_inputs=inputs.strided_inputs,
                    transition_only=False,
                    cont_state=cont_state,
                    ready_control=stage_control if cont_state is not None else None,
                    packed_control=packed_control,
                    num_segments=segments,
                    segment_sm_count=sm_count if stagger is not None else 0,
                    fold_scale=fold_scale,
                    dev_idx=dev_idx,
                )
                k2_args = (
                    inputs.q,
                    inputs.k,
                    ws_aqk,
                    ws_w,
                    ws_u0,
                    ws_g_factors,
                    inputs.cu_seqlens,
                    seq_chunk_offsets,
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    inputs.output,
                    final_state,
                    inputs.num_sequences,
                    inputs.num_q_heads,
                    inputs.num_v_heads,
                    inputs.total_tokens,
                    total_chunks,
                    k2_scale,
                )
                if packed_persist:
                    assert packed_control is not None
                    # GDNChunkMetaKernel zeros seq_chunk_offsets[counter_off] on this stream.
                    k2_fn(*k2_args, inputs.output, packed_control, sm_count)
                    route = _ROUTE_PACKED_PERSIST
                    impl_tag = "k1k2_packed_persistent"
                elif cont_state is None:
                    k2_fn(*k2_args)
                    route = _ROUTE_WY
                    impl_tag = "k1k2_wy"
                else:
                    assert stage_control is not None
                    k2_fn(*k2_args, cont_state, stage_control, sm_count)
                    route = _ROUTE_STAGGERED
                    impl_tag = "k1k2_staggered"
                stage2_fn = k2_fn
                cp_parts = 1

            if use_plan_cache and lock is not None:
                plan = _LaunchPlan(
                    slab=slab,
                    lock=lock,
                    route=route,
                    single_seq=single_seq,
                    total_chunks=total_chunks,
                    sm_count=sm_count,
                    control_clear_words=memset_control_words,
                    ws_aqk=ws_aqk,
                    ws_w=ws_w,
                    ws_u0=ws_u0,
                    ws_g_factors=ws_g_factors,
                    ws_h=ws_h,
                    seq_chunk_offsets=seq_chunk_offsets,
                    chunk_starts=chunk_starts,
                    chunk_valid_lens=chunk_valid_lens,
                    k1_counter=k1_counter,
                    cont_state=cont_state,
                    control=stage_control,
                    packed_control=packed_control,
                    dummy_f32_2d=dummy_f32_2d,
                    cu_stream=cu_stream,
                    meta_fn=meta_fn,
                    k1_fn=k1_fn,
                    stage2_fn=stage2_fn,
                    stage3_fn=stage3_fn,
                    cp_plan=cp_plan,
                    impl_tag=impl_tag,
                    cp_parts=cp_parts,
                    fold_scale=fold_scale,
                    k1_clear_stage2_control=k1_clear_stage2_control,
                    inline_meta=inline_meta,
                )
                with _WS_CACHE_LOCK:
                    if _WS_SLABS.get(slab_key) is slab:
                        if len(_LAUNCH_PLAN_CACHE) >= 4096:
                            _LAUNCH_PLAN_CACHE.clear()
                        _LAUNCH_PLAN_CACHE[plan_key] = plan
    finally:
        if switched_dev:
            torch.cuda.set_device(prev_dev)

    if not return_debug:
        return None
    return GDNExecutionInfo(
        backend_id=SM90_BACKEND_ID,
        total_tokens=inputs.total_tokens,
        num_sequences=inputs.num_sequences,
        num_q_heads=inputs.num_q_heads,
        num_v_heads=inputs.num_v_heads,
        has_initial_state=inputs.initial_state is not None,
        store_final_state=inputs.output_final_state,
        sequence_policy="single_seq"
        if single_seq
        else ("stable_lpt32" if inputs.num_sequences <= MAX_SEQUENCES else "linear_cta"),
        compile_cache_entries=len(_compiled),
        fallback=False,
        impl=impl_tag,
        cp_partitions=cp_parts,
    )
