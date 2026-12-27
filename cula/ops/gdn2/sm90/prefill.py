# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Host launch adapter for the Hopper SM90a GDN2 prefill backend.

Executes the two-stage Hopper SM90a pipeline:
  1. Optional device-side ``GDN2ChunkMetaKernel`` (``N > 1`` only) for zero-host-sync
     packed variable-length chunk descriptors compatible with CUDA Graph capture.
  2. ``GDN2K1Kernel`` producing L2-resident factorized chunk workspaces.
  3. ``GDN2K2Kernel`` recurrent propagation, or intracard split-sequence context
     parallelism (``use_intracard_cp``) reusing Stage 1 workspaces.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from cula.utils import get_device_sm_count

from . import (
    CHUNK_SIZE,
    HEAD_SIZE,
    MAX_SEQUENCES,
    SM90_BACKEND_ID,
    SUPPORTED_GVA_RATIOS,
    CPMode,
)
from .cp_driver import clear_cp_caches, plan_intracard_cp, run_intracard_cp
from .gdn2_k1_kernel import GDN2ChunkMetaKernel, GDN2K1Kernel
from .gdn2_k2_kernel import GDN2K2Kernel

if TYPE_CHECKING:
    from cula.gdn2.prefill import _GDN2Inputs

# Compile caches (separate dicts so callers/tests can inspect total cached kernels).
_compiled: dict[tuple, object] = {}
_compiled_k1: dict[tuple, object] = {}
_compiled_k2: dict[tuple, object] = {}
_compiled_meta: dict[tuple, object] = {}

# Per-(device, stream) single-slab workspace pool (monotonically growing outside graph capture).
_WS_CACHE_LOCK = threading.Lock()
_STREAM_LOCKS_GUARD = threading.Lock()
_STREAM_LOCKS: dict[tuple[int, int], threading.Lock] = {}
_WS_SLABS: dict[tuple[int, int], torch.Tensor] = {}
_WS_VIEWS: dict[
    tuple[int, int, int, int, int, bool],
    tuple[int, tuple[torch.Tensor, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None],
] = {}
_DUMMY_I32: dict[int, torch.Tensor] = {}
_DEV_KEY_CACHE: dict[int, tuple[int, tuple[int, int]]] = {}
_SM_COUNT_CACHE: dict[int, int] = {}
_CU_STREAM_CACHE: dict[int, cuda.CUstream] = {}
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_GET_CUDA_DEV = getattr(torch._C, "_cuda_getDevice", None)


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


def _get_dummy_i32(device: torch.device) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(1, dtype=torch.int32, device=device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _DUMMY_I32.get(idx)
    if buf is None:
        buf = torch.zeros((1,), dtype=torch.int32, device=device)
        _DUMMY_I32[idx] = buf
    return buf


@dataclass(frozen=True)
class GDN2ExecutionInfo:
    """Metadata receipt for one product GDN2 launch."""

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
    impl: str = "k1k2"
    cp_partitions: int = 1


def _device_key(device: torch.device) -> tuple[int, tuple[int, int]]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEV_KEY_CACHE.get(index)
    if cached is not None:
        return cached
    properties = torch.cuda.get_device_properties(index)
    key = (index, (properties.major, properties.minor))
    _DEV_KEY_CACHE[index] = key
    return key


def _sm_count_cached(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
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


def _dynamic_3d(tensor: torch.Tensor, *, strided: bool):
    cute_t = from_dlpack(tensor, assumed_align=16)
    if strided:
        return cute_t.mark_layout_dynamic(leading_dim=2)
    return cute_t.mark_compact_shape_dynamic(
        mode=0,
        stride_order=tensor.dim_order(),
    )


def _resolve_support(inputs: _GDN2Inputs) -> None:
    if inputs.num_q_heads <= 0 or inputs.num_v_heads <= 0:
        raise ValueError(
            f"GDN2 SM90a prefill requires positive head counts, got Hq={inputs.num_q_heads}, Hv={inputs.num_v_heads}",
        )
    if inputs.num_v_heads % inputs.num_q_heads != 0:
        raise ValueError(
            f"GDN2 SM90a prefill requires Hv divisible by Hq, got Hq={inputs.num_q_heads}, Hv={inputs.num_v_heads}",
        )
    gva_ratio = inputs.num_v_heads // inputs.num_q_heads
    if gva_ratio not in SUPPORTED_GVA_RATIOS:
        raise NotImplementedError(
            f"GDN2 SM90a prefill requires Hv // Hq in {SUPPORTED_GVA_RATIOS}, got {gva_ratio}",
        )


def _align128(n_bytes: int) -> int:
    return (n_bytes + 127) & ~127


def _max_packed_chunks(total_tokens: int, num_sequences: int) -> int:
    """Tight zero-host-sync upper bound on sum_i ceil(L_i / CHUNK_SIZE) for L_i >= 1."""
    if num_sequences == 1:
        return (total_tokens + CHUNK_SIZE - 1) // CHUNK_SIZE
    return (total_tokens - num_sequences) // CHUNK_SIZE + num_sequences


def _slice_workspace(
    device: torch.device,
    stream_ptr: int,
    total_chunks: int,
    num_q_heads: int,
    num_sequences: int,
    *,
    need_meta: bool,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Return 128-byte aligned workspace views from a single per-stream slab.

    Capture allocates from the graph pool so eager growth, reuse and cache
    clearing cannot invalidate addresses recorded by the graph.
    """
    is_cap = torch.cuda.is_current_stream_capturing()
    if not is_cap:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        slab_key = (dev_idx, stream_ptr)
        vkey = (dev_idx, stream_ptr, total_chunks, num_q_heads, num_sequences if need_meta else 0, need_meta)
        with _WS_CACHE_LOCK:
            slab = _WS_SLABS.get(slab_key)
            cached_v = _WS_VIEWS.get(vkey)
            if slab is not None and cached_v is not None and cached_v[0] == slab.data_ptr():
                return cached_v[1], cached_v[2]
    n_qbar = total_chunks * num_q_heads * CHUNK_SIZE * HEAD_SIZE
    n_tok = total_chunks * num_q_heads * CHUNK_SIZE * CHUNK_SIZE
    n_gsd = total_chunks * num_q_heads * HEAD_SIZE * 4
    n_gam = total_chunks * num_q_heads * HEAD_SIZE

    specs: list[tuple[tuple[int, ...], torch.dtype, int]] = [
        ((total_chunks, num_q_heads, CHUNK_SIZE, HEAD_SIZE), torch.bfloat16, n_qbar * 2),
        ((total_chunks, num_q_heads, CHUNK_SIZE, HEAD_SIZE), torch.bfloat16, n_qbar * 2),
        ((total_chunks, num_q_heads, HEAD_SIZE, CHUNK_SIZE), torch.bfloat16, n_qbar * 2),
        ((total_chunks, num_q_heads, CHUNK_SIZE, CHUNK_SIZE), torch.bfloat16, n_tok * 2),
        ((total_chunks, num_q_heads, CHUNK_SIZE, CHUNK_SIZE), torch.bfloat16, n_tok * 2),
        ((total_chunks, num_q_heads, 4, HEAD_SIZE), torch.float32, n_gsd * 4),
        ((total_chunks, num_q_heads, HEAD_SIZE), torch.float32, n_gam * 4),
    ]
    if need_meta:
        specs.extend(
            [
                ((num_sequences + 1,), torch.int32, (num_sequences + 1) * 4),
                ((total_chunks,), torch.int32, total_chunks * 4),
                ((total_chunks,), torch.int32, total_chunks * 4),
            ]
        )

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
                _WS_SLABS.pop(slab_key, None)
                slab = torch.empty(cursor, dtype=torch.uint8, device=device)
                _WS_SLABS[slab_key] = slab

    views = [slab[off : off + n_bytes].view(dtype).view(shape) for (shape, dtype, n_bytes), off in zip(specs, offsets)]
    ws = tuple(views[:7])
    meta = (views[7], views[8], views[9]) if need_meta else None
    if not is_cap:
        with _WS_CACHE_LOCK:
            if _WS_SLABS.get(slab_key) is slab:
                if len(_WS_VIEWS) >= 4096:
                    _WS_VIEWS.clear()
                _WS_VIEWS[vkey] = (slab.data_ptr(), ws, meta)
    return ws, meta


def preallocate_workspace(
    device: torch.device,
    max_tokens: int,
    num_q_heads: int,
    max_sequences: int = 32,
) -> int:
    """Pre-size the current stream's eager workspace slab outside CUDA Graph capture."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    max_chunks = _max_packed_chunks(max_tokens, min(max_sequences, max_tokens))
    with _stream_submission_lock(dev_idx, stream_ptr):
        _slice_workspace(
            device,
            stream_ptr,
            max_chunks,
            num_q_heads,
            max_sequences,
            need_meta=True,
        )
        with _WS_CACHE_LOCK:
            slab = _WS_SLABS.get((dev_idx, stream_ptr))
            return int(slab.numel()) if slab is not None else 0


def clear_workspace() -> None:
    """Drop eager workspace and CP caches without affecting captured graphs."""
    with _WS_CACHE_LOCK:
        _WS_SLABS.clear()
        _WS_VIEWS.clear()
    clear_cp_caches()


def _compile_meta(
    cu_seqlens: torch.Tensor,
    seq_chunk_offsets: torch.Tensor,
    chunk_starts: torch.Tensor,
    chunk_valid_lens: torch.Tensor,
    num_sequences: int,
    max_chunks: int,
    stream: cuda.CUstream,
):
    key = ("meta", _device_key(cu_seqlens.device), cu_seqlens.dtype)
    fn = _compiled_meta.get(key)
    if fn is not None:
        return fn
    fn = cute.compile(
        GDN2ChunkMetaKernel(),
        _dynamic_mode0(cu_seqlens),
        _dynamic_mode0(seq_chunk_offsets),
        _dynamic_mode0(chunk_starts),
        _dynamic_mode0(chunk_valid_lens),
        cutlass.Int32(num_sequences),
        cutlass.Int32(max_chunks),
        stream=stream,
        options="--enable-tvm-ffi",
    )
    _compiled_meta[key] = fn
    _compiled[key] = fn
    return fn


def _compile_k1(
    q: torch.Tensor,
    k: torch.Tensor,
    b: torch.Tensor,
    g: torch.Tensor,
    chunk_starts: torch.Tensor,
    chunk_valid_lens: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    total_tokens: int,
    total_chunks: int,
    num_q_heads: int,
    scale: float,
    *,
    single_sequence: bool,
    strided_inputs: bool,
    stream: cuda.CUstream,
):
    key = ("k1", _device_key(q.device), num_q_heads, single_sequence, strided_inputs)
    fn = _compiled_k1.get(key)
    if fn is not None:
        return fn
    ws_q_bar, ws_erase_bar, ws_key_tail, ws_aqk, ws_akk, ws_gs_delta, ws_gamma_end = ws
    fn = cute.compile(
        GDN2K1Kernel(single_sequence=single_sequence, strided_inputs=strided_inputs),
        _dynamic_3d(q, strided=strided_inputs),
        _dynamic_3d(k, strided=strided_inputs),
        _dynamic_3d(b, strided=strided_inputs),
        _dynamic_3d(g, strided=strided_inputs),
        _dynamic_mode0(chunk_starts),
        _dynamic_mode0(chunk_valid_lens),
        _dynamic_mode0(ws_q_bar),
        _dynamic_mode0(ws_erase_bar),
        _dynamic_mode0(ws_key_tail),
        _dynamic_mode0(ws_aqk),
        _dynamic_mode0(ws_akk),
        _dynamic_mode0(ws_gs_delta),
        _dynamic_mode0(ws_gamma_end),
        cutlass.Int32(total_tokens),
        cutlass.Int32(total_chunks),
        cutlass.Int32(num_q_heads),
        cutlass.Float32(scale),
        stream=stream,
        options="--enable-tvm-ffi",
    )
    _compiled_k1[key] = fn
    _compiled[key] = fn
    return fn


def _compile_k2(
    v: torch.Tensor,
    w: torch.Tensor,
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
    stream: cuda.CUstream,
):
    eff_lpt32 = use_lpt32 and not single_sequence
    key = (
        "k2",
        _device_key(v.device),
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
    )
    fn = _compiled_k2.get(key)
    if fn is not None:
        return fn
    ws_q_bar, ws_erase_bar, ws_key_tail, ws_aqk, ws_akk, ws_gs_delta, ws_gamma_end = ws
    fn = cute.compile(
        GDN2K2Kernel(
            has_initial_state=has_initial_state,
            store_final_state=store_final_state,
            value_tile=64 if use_v64 else 128,
            single_state_owner=use_v64,
            single_sequence=single_sequence,
            length_ranked_sequence_order=eff_lpt32,
            use_initial_state_indices=use_init_idx,
            use_final_state_indices=use_final_idx,
            strided_inputs=strided_inputs,
        ),
        _dynamic_3d(v, strided=strided_inputs),
        _dynamic_3d(w, strided=strided_inputs),
        _dynamic_mode0(ws_q_bar),
        _dynamic_mode0(ws_erase_bar),
        _dynamic_mode0(ws_key_tail),
        _dynamic_mode0(ws_aqk),
        _dynamic_mode0(ws_akk),
        _dynamic_mode0(ws_gs_delta),
        _dynamic_mode0(ws_gamma_end),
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
        stream=stream,
        options="--enable-tvm-ffi",
    )
    _compiled_k2[key] = fn
    _compiled[key] = fn
    return fn


def _select_v64_k2(inputs: _GDN2Inputs, sm_count: int) -> bool:
    """Use V64 single-State-WG on N == 1 when doubling CTAs stays within 1 SM wave.

    Keeping N > 1 uniformly on V128 avoids compile-cache splits across dynamic
    batch sizes in continuous-batching serving.
    """
    return inputs.num_sequences == 1 and inputs.num_v_heads * 2 <= sm_count and inputs.total_tokens > CHUNK_SIZE


def launch_sm90_gdn2(
    inputs: _GDN2Inputs,
    *,
    return_debug: bool = False,
) -> GDN2ExecutionInfo | None:
    """Launch the Hopper SM90a two-stage GDN2 prefill backend."""

    if (
        inputs.num_q_heads <= 0
        or inputs.num_v_heads <= 0
        or inputs.num_v_heads % inputs.num_q_heads
        or (inputs.num_v_heads // inputs.num_q_heads) not in SUPPORTED_GVA_RATIOS
    ):
        _resolve_support(inputs)

    device = inputs.q.device
    initial_state = inputs.initial_state if inputs.initial_state is not None else inputs.output
    final_state = inputs.output_state if inputs.output_state is not None else inputs.output
    initial_state_indices = inputs.initial_state_indices if inputs.initial_state_indices is not None else inputs.cu_seqlens
    final_state_indices = inputs.final_state_indices if inputs.final_state_indices is not None else inputs.cu_seqlens

    # Two-stage K1 + K2 pipeline (with optional intracard context parallelism)
    sm_count = _sm_count_cached(device)
    single_seq = inputs.num_sequences == 1
    total_chunks = _max_packed_chunks(inputs.total_tokens, inputs.num_sequences)

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    prev_dev = _GET_CUDA_DEV() if _GET_CUDA_DEV is not None else torch.cuda.current_device()
    switched_dev = prev_dev != dev_idx
    if switched_dev:
        torch.cuda.set_device(dev_idx)
    try:
        stream_ptr = _GET_RAW_STREAM(dev_idx) if _GET_RAW_STREAM is not None else torch.cuda.current_stream(device).cuda_stream
        stream = _cu_stream_cached(stream_ptr)
        is_capturing = torch.cuda.is_current_stream_capturing()
        cp_mode = inputs.cp_mode if inputs.cp_mode is not None else CPMode.AUTO
        if cp_mode is CPMode.OFF or (
            cp_mode is CPMode.AUTO and (not single_seq or inputs.total_tokens < 4096 or inputs.num_v_heads * 8 > sm_count)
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

        submission_lock = contextlib.nullcontext() if is_capturing else _stream_submission_lock(dev_idx, stream_ptr)
        with submission_lock:
            ws, meta = _slice_workspace(
                device,
                stream_ptr,
                total_chunks,
                inputs.num_q_heads,
                inputs.num_sequences,
                need_meta=not single_seq,
            )
            ws_q_bar, ws_erase_bar, ws_key_tail, ws_aqk, ws_akk, ws_gs_delta, ws_gamma_end = ws

            if single_seq:
                # Zero metadata kernel overhead on N == 1! Pass a fixed int32 dummy
                # tensor so K1's ABI stays invariant across int32 and int64 cu_seqlens.
                dummy_i32 = _get_dummy_i32(device)
                chunk_starts = dummy_i32
                chunk_valid_lens = dummy_i32
                seq_chunk_offsets = dummy_i32
            else:
                assert meta is not None
                seq_chunk_offsets, chunk_starts, chunk_valid_lens = meta
                meta_fn = _compile_meta(
                    inputs.cu_seqlens,
                    seq_chunk_offsets,
                    chunk_starts,
                    chunk_valid_lens,
                    inputs.num_sequences,
                    total_chunks,
                    stream,
                )
                meta_fn(
                    inputs.cu_seqlens,
                    seq_chunk_offsets,
                    chunk_starts,
                    chunk_valid_lens,
                    inputs.num_sequences,
                    total_chunks,
                    stream,
                )

            # Stage 1: K1 runs once for both serial K2 and intracard split-sequence CP.
            k1_fn = _compile_k1(
                inputs.q,
                inputs.k,
                inputs.b,
                inputs.g,
                chunk_starts,
                chunk_valid_lens,
                ws,
                inputs.total_tokens,
                total_chunks,
                inputs.num_q_heads,
                inputs.scale,
                single_sequence=single_seq,
                strided_inputs=inputs.strided_inputs,
                stream=stream,
            )
            k1_fn(
                inputs.q,
                inputs.k,
                inputs.b,
                inputs.g,
                chunk_starts,
                chunk_valid_lens,
                ws_q_bar,
                ws_erase_bar,
                ws_key_tail,
                ws_aqk,
                ws_akk,
                ws_gs_delta,
                ws_gamma_end,
                inputs.total_tokens,
                total_chunks,
                inputs.num_q_heads,
                inputs.scale,
                stream,
            )

            # Stage 2: either intracard split-sequence CP or standard serial K2
            if cp_plan is not None:
                run_intracard_cp(
                    v=inputs.v,
                    w=inputs.w,
                    ws=ws,
                    output=inputs.output,
                    initial_state=inputs.initial_state,
                    output_state=inputs.output_state,
                    initial_state_indices=inputs.initial_state_indices,
                    final_state_indices=inputs.final_state_indices,
                    num_q_heads=inputs.num_q_heads,
                    num_v_heads=inputs.num_v_heads,
                    total_tokens=inputs.total_tokens,
                    scale=inputs.scale,
                    strided_inputs=inputs.strided_inputs,
                    plan=cp_plan,
                    sm_count=sm_count,
                    compile_k2_fn=_compile_k2,
                )
                impl_tag = "intracard_cp"
                cp_parts = cp_plan.num_partitions
            else:
                use_v64 = _select_v64_k2(inputs, sm_count)
                use_lpt32 = (not single_seq) and (inputs.num_sequences <= MAX_SEQUENCES)
                k2_fn = _compile_k2(
                    inputs.v,
                    inputs.w,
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
                    inputs.scale,
                    has_initial_state=inputs.initial_state is not None,
                    store_final_state=inputs.output_final_state,
                    use_v64=use_v64,
                    single_sequence=single_seq,
                    use_lpt32=use_lpt32,
                    use_init_idx=inputs.initial_state_indices is not None,
                    use_final_idx=inputs.final_state_indices is not None,
                    strided_inputs=inputs.strided_inputs,
                    stream=stream,
                )
                k2_fn(
                    inputs.v,
                    inputs.w,
                    ws_q_bar,
                    ws_erase_bar,
                    ws_key_tail,
                    ws_aqk,
                    ws_akk,
                    ws_gs_delta,
                    ws_gamma_end,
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
                    inputs.scale,
                    stream,
                )
                impl_tag = "k1k2"
                cp_parts = 1
    finally:
        if switched_dev:
            torch.cuda.set_device(prev_dev)

    if not return_debug:
        return None
    return GDN2ExecutionInfo(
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
