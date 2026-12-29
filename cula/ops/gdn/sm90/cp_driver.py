# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Intracard split-sequence context parallelism for Hopper SM90a GDN prefill.

Exploits the linearity of the GDN recurrence in state space ``[V, K]``:
    ``S_end(S_0) = S_0 @ M_seg + S_loc(0)``
where ``M_seg`` (``[Hv, 128, 128]`` FP32) is computed by running the pure-WGMMA
K2 kernel in ``transition_only=True`` mode with ``initial_state = I_K``, reusing
the same Stage 1 WY workspaces produced by a single chunk-parallel K1 pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import warp as warp_nvgpu
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from . import CHUNK_SIZE, HEAD_SIZE, VALUE_SIZE, CPMode, NotSplittableError

_SMEM_ALLOCATOR = getattr(cutlass, "memory", cutlass.utils).SmemAllocator
_SCAN_K_TILE = 64
_SCAN_C_STRIDE = HEAD_SIZE + 4  # 132 FP32 (528 B, 16-byte aligned, 0 conflicts on sA).
_SCAN_M_STRIDE = HEAD_SIZE + 8  # 136 FP32 (544 B, 16-byte aligned, 0 conflicts on sB & cp.async.128).
_SCAN_VEC = HEAD_SIZE // 32  # Four contiguous FP32 columns per lane.

_AUTO_MIN_TOKENS_LOW_HEAD = 8192
_AUTO_MIN_TOKENS_MID_HEAD = 8192
_SPLIT0_MIN_CHUNKS = 128
_SPLIT0_MIN_CHUNKS_PER_SPLIT = 16
_SPLIT0_C0_WEIGHT = 1.11
_CP_CACHE_LIMIT = 16
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_AUX_STREAMS: dict[tuple[int, int], torch.cuda.Stream] = {}
_CU_STREAMS: dict[int, cuda.CUstream] = {}
_EVENT_CACHE: dict[tuple[int, int], tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = {}
_KERNEL_CACHE: dict[tuple, tuple] = {}
_META_CACHE: dict[tuple, _CPMeta] = {}
_SCRATCH_CACHE: dict[
    tuple[int, int, int, int, bool], tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]
] = {}
_COMPILED_SCAN: dict[tuple, object] = {}


def _scan_config(num_v_heads: int, sm_count: int) -> tuple[int, int, int]:
    """Return ``(v_tile, n_warps_m, n_warps_n)`` for the TF32 MMA prefix scan."""
    if num_v_heads * (VALUE_SIZE // 16) <= sm_count:
        return (16, 1, 8)
    return (32, 2, 8)


@cute.jit
def _scan_vec(row: cute.Tensor, lane: cutlass.Int32) -> cute.Tensor:
    # All scan rows are 16-byte aligned, K-contiguous and 128 FP32 elements wide.
    return cute.make_tensor((row.iterator + lane * _SCAN_VEC).align(16), cute.make_layout(_SCAN_VEC))


@cute.jit
def _prefetch_scan_m(
    atom: cute.CopyAtom,
    m_mid: cute.Tensor,
    s_m: cute.Tensor,
    step: cutlass.Int32,
    hv: cutlass.Int32,
    k_base: cutlass.Int32,
    buf: cutlass.Int32,
    warp_id: cutlass.Int32,
    lane: cutlass.Int32,
    n_warps: cutlass.Constexpr[int],
) -> None:
    # Cover one 64x128 FP32 strip via 128-bit async copies.
    for i in cutlass.range_constexpr(_SCAN_K_TILE // n_warps):
        local_row = warp_id + cutlass.Int32(i * n_warps)
        src = _scan_vec(m_mid[step, hv, k_base + local_row, None], lane)
        dst = _scan_vec(s_m[buf, local_row, None], lane)
        cute.copy(atom, src, dst)
    cute.arch.cp_async_commit_group()


class GDNCPPrefixScanKernel:
    """TF32 MMA affine scan with 3-stage 64x128 transition-strip ring.

    Each CTA owns a ``v_tile x 128`` slice (16 or 32 rows, exact divisor of
    ``VALUE_SIZE``) and multiplies ``C[step] @ M[step] + states_p1[step + 1]``
    using ``SM80 TF32`` ``m16n8k8`` warp MMA across two 64-K strips while
    double-buffering ``s_c`` (row stride ``132``) and triple-buffering ``s_m``
    (row stride ``136``, ``m_stages = 3`` when ``stages >= 2``).
    """

    def __init__(
        self,
        has_init: bool,
        use_init_idx: bool,
        v_tile: int = 16,
        n_warps_m: int = 1,
        n_warps_n: int = 8,
        stages: int = 2,
    ) -> None:
        self.has_init = has_init
        self.use_init_idx = use_init_idx
        self.v_tile = v_tile
        self.v_tiles = VALUE_SIZE // v_tile
        self.n_warps_m = n_warps_m
        self.n_warps_n = n_warps_n
        self.warps = n_warps_m * n_warps_n
        self.threads = self.warps * 32
        self.stages = stages
        self.c_stages = min(stages, 2)
        self.m_stages = 3 if stages >= 2 else (2 if stages > 0 else 0)

    @cute.jit
    def __call__(
        self,
        states_p1: cute.Tensor,
        m_mid: cute.Tensor,
        initial_state: cute.Tensor,
        initial_state_indices: cute.Tensor,
        carries_all: cute.Tensor,
        n_mid: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        # P=2 only copies the initial state and first carry. Keep the struct
        # fields nonempty even when the specialization eliminates all SMEM use.
        c_elems = max(1, self.c_stages * self.v_tile * _SCAN_C_STRIDE)
        m_elems = max(1, self.m_stages * _SCAN_K_TILE * _SCAN_M_STRIDE)

        @cute.struct
        class SharedStorage:
            c_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, c_elems], 128]
            m_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, m_elems], 128]

        self.shared_storage = SharedStorage
        self.kernel(
            states_p1,
            m_mid,
            initial_state,
            initial_state_indices,
            carries_all,
            n_mid,
            num_v_heads,
        ).launch(
            grid=(num_v_heads * cutlass.Int32(self.v_tiles), 1, 1),
            block=(self.threads, 1, 1),
            smem=SharedStorage.size_in_bytes() if self.c_stages else 0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        states_p1: cute.Tensor,
        m_mid: cute.Tensor,
        initial_state: cute.Tensor,
        initial_state_indices: cute.Tensor,
        carries_all: cute.Tensor,
        n_mid: cutlass.Int32,
        num_v_heads: cutlass.Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()

        v_tiles = cutlass.Int32(self.v_tiles)
        hv = cta_id // v_tiles
        v_tile_idx = cta_id - hv * v_tiles
        v_tile_base = v_tile_idx * cutlass.Int32(self.v_tile)

        warp_id = tid // cutlass.Int32(32)
        lane = tid - warp_id * cutlass.Int32(32)

        if cutlass.const_expr(self.c_stages > 0):
            allocator = _SMEM_ALLOCATOR()
            storage = allocator.allocate(self.shared_storage)
            s_c = storage.c_buf.get_tensor(
                cute.make_layout(
                    (self.c_stages, self.v_tile, HEAD_SIZE),
                    stride=(self.v_tile * _SCAN_C_STRIDE, _SCAN_C_STRIDE, 1),
                )
            )
            s_m = storage.m_buf.get_tensor(
                cute.make_layout(
                    (self.m_stages, _SCAN_K_TILE, HEAD_SIZE),
                    stride=(_SCAN_K_TILE * _SCAN_M_STRIDE, _SCAN_M_STRIDE, 1),
                )
            )

            m_copy = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
                cutlass.Float32,
                num_bits_per_copy=128,
            )
            # Prefetch strip (0, 0) into buf=0 (and (0, 64) into buf=1 for 3-stage ring)
            # before the initial-state and carry copies.
            if n_mid > cutlass.Int32(0):
                _prefetch_scan_m(
                    m_copy,
                    m_mid,
                    s_m,
                    cutlass.Int32(0),
                    hv,
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    warp_id,
                    lane,
                    self.warps,
                )
                if cutlass.const_expr(self.m_stages == 3):
                    _prefetch_scan_m(
                        m_copy,
                        m_mid,
                        s_m,
                        cutlass.Int32(0),
                        hv,
                        cutlass.Int32(_SCAN_K_TILE),
                        cutlass.Int32(1),
                        warp_id,
                        lane,
                        self.warps,
                    )

        g_copy128 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float32,
            num_bits_per_copy=128,
        )

        if cutlass.const_expr(self.has_init):
            slot0 = cutlass.Int32(0)
            valid0 = cutlass.Boolean(True)
            if cutlass.const_expr(self.use_init_idx):
                slot0 = cutlass.Int32(initial_state_indices[cutlass.Int32(0)])
                valid0 = slot0 >= cutlass.Int32(0)
            if cutlass.const_expr(self.v_tile // self.warps == 2):
                v4_0 = cute.make_rmem_tensor((4,), cutlass.Float32)
                v4_1 = cute.make_rmem_tensor((4,), cutlass.Float32)
                gv0 = v_tile_base + warp_id
                gv1 = gv0 + cutlass.Int32(self.warps)
                if valid0:
                    cute.copy(g_copy128, _scan_vec(initial_state[slot0, hv, gv0, None], lane), v4_0)
                    cute.copy(g_copy128, _scan_vec(initial_state[slot0, hv, gv1, None], lane), v4_1)
                else:
                    v4_0.fill(0.0)
                    v4_1.fill(0.0)
                cute.copy(g_copy128, v4_0, _scan_vec(carries_all[0, hv, gv0, None], lane))
                cute.copy(g_copy128, v4_1, _scan_vec(carries_all[0, hv, gv1, None], lane))
            else:
                v4 = cute.make_rmem_tensor((4,), cutlass.Float32)
                for i in cutlass.range_constexpr(self.v_tile // self.warps):
                    gv = v_tile_base + warp_id + cutlass.Int32(i * self.warps)
                    if valid0:
                        cute.copy(g_copy128, _scan_vec(initial_state[slot0, hv, gv, None], lane), v4)
                    else:
                        v4.fill(0.0)
                    cute.copy(g_copy128, v4, _scan_vec(carries_all[0, hv, gv, None], lane))

        # Without an initial state P2 uses [-1, 0, ...] as its slot map.
        dst_offset = cutlass.Int32(1) if self.has_init else cutlass.Int32(0)
        if cutlass.const_expr(self.v_tile // self.warps == 2):
            v4_0 = cute.make_rmem_tensor((4,), cutlass.Float32)
            v4_1 = cute.make_rmem_tensor((4,), cutlass.Float32)
            lv0 = warp_id
            lv1 = warp_id + cutlass.Int32(self.warps)
            gv0 = v_tile_base + lv0
            gv1 = v_tile_base + lv1
            cute.copy(g_copy128, _scan_vec(states_p1[0, hv, gv0, None], lane), v4_0)
            cute.copy(g_copy128, _scan_vec(states_p1[0, hv, gv1, None], lane), v4_1)
            cute.copy(g_copy128, v4_0, _scan_vec(carries_all[dst_offset, hv, gv0, None], lane))
            cute.copy(g_copy128, v4_1, _scan_vec(carries_all[dst_offset, hv, gv1, None], lane))
            if cutlass.const_expr(self.c_stages > 0):
                cute.copy(g_copy128, v4_0, _scan_vec(s_c[0, lv0, None], lane))
                cute.copy(g_copy128, v4_1, _scan_vec(s_c[0, lv1, None], lane))
        else:
            v4 = cute.make_rmem_tensor((4,), cutlass.Float32)
            for i in cutlass.range_constexpr(self.v_tile // self.warps):
                lv = warp_id + cutlass.Int32(i * self.warps)
                gv = v_tile_base + lv
                cute.copy(g_copy128, _scan_vec(states_p1[0, hv, gv, None], lane), v4)
                cute.copy(g_copy128, v4, _scan_vec(carries_all[dst_offset, hv, gv, None], lane))
                if cutlass.const_expr(self.c_stages > 0):
                    cute.copy(g_copy128, v4, _scan_vec(s_c[0, lv, None], lane))

        if cutlass.const_expr(self.c_stages > 0):
            mma_op = warp_nvgpu.MmaTF32Op((16, 8, 8))
            tiled_mma = cute.make_tiled_mma(
                mma_op,
                atom_layout_mnk=(self.n_warps_m, self.n_warps_n, 1),
            )
            thr_mma = tiled_mma.get_slice(tid)
            c64 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Float32,
                num_bits_per_copy=64,
            )
            g_c0 = cute.local_tile(
                carries_all[0, hv, None, None],
                (self.v_tile, HEAD_SIZE),
                (v_tile_idx, 0),
            )
            acc = thr_mma.make_fragment_C(thr_mma.partition_C(g_c0))
            ls_frag = thr_mma.make_fragment_C(thr_mma.partition_C(g_c0))

            for step in cutlass.range(n_mid, unroll=1):
                c_stage = cutlass.Int32(0)
                if cutlass.const_expr(self.c_stages > 1):
                    c_stage = step & cutlass.Int32(1)
                next_step = step + cutlass.Int32(1)

                # Load local state before strip 0 so global latency overlaps both strips.
                g_ls = cute.local_tile(
                    states_p1[next_step, hv, None, None],
                    (self.v_tile, HEAD_SIZE),
                    (v_tile_idx, 0),
                )
                cute.copy(c64, thr_mma.partition_C(g_ls), ls_frag)

                acc.fill(0.0)
                for strip in cutlass.range_constexpr(HEAD_SIZE // _SCAN_K_TILE):
                    if cutlass.const_expr(self.m_stages == 3):
                        buf = (step * cutlass.Int32(2) + cutlass.Int32(strip)) % cutlass.Int32(3)
                        wbuf = (next_step * cutlass.Int32(2) + cutlass.Int32(strip)) % cutlass.Int32(3)
                        if cutlass.const_expr(strip == 0):
                            cute.arch.cp_async_wait_group(1)
                            cute.arch.sync_threads()
                            if next_step < n_mid:
                                _prefetch_scan_m(
                                    m_copy,
                                    m_mid,
                                    s_m,
                                    next_step,
                                    hv,
                                    cutlass.Int32(0),
                                    wbuf,
                                    warp_id,
                                    lane,
                                    self.warps,
                                )
                        else:
                            if next_step < n_mid:
                                cute.arch.cp_async_wait_group(1)
                            else:
                                cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                            if next_step < n_mid:
                                _prefetch_scan_m(
                                    m_copy,
                                    m_mid,
                                    s_m,
                                    next_step,
                                    hv,
                                    cutlass.Int32(_SCAN_K_TILE),
                                    wbuf,
                                    warp_id,
                                    lane,
                                    self.warps,
                                )
                    else:
                        buf = cutlass.Int32(strip)
                        nbuf = cutlass.Int32(1 - strip)
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                        if cutlass.const_expr(strip == 0):
                            _prefetch_scan_m(
                                m_copy,
                                m_mid,
                                s_m,
                                step,
                                hv,
                                cutlass.Int32(_SCAN_K_TILE),
                                nbuf,
                                warp_id,
                                lane,
                                self.warps,
                            )

                    sA = cute.local_tile(s_c[c_stage, None, None], (self.v_tile, _SCAN_K_TILE), (0, strip))
                    sB = cute.make_tensor(
                        s_m[buf, None, None].iterator,
                        cute.make_layout((HEAD_SIZE, _SCAN_K_TILE), stride=(1, _SCAN_M_STRIDE)),
                    )
                    tCsA = thr_mma.partition_A(sA)
                    tCsB = thr_mma.partition_B(sB)
                    tCrA = thr_mma.make_fragment_A(tCsA)
                    tCrB = thr_mma.make_fragment_B(tCsB)
                    n_kb = _SCAN_K_TILE // 8
                    cute.recast_tensor(tCrA[None, None, 0], cutlass.Float32).store(tCsA[None, None, 0].load())
                    cute.recast_tensor(tCrB[None, None, 0], cutlass.Float32).store(tCsB[None, None, 0].load())
                    for kb in cutlass.range_constexpr(n_kb):
                        if cutlass.const_expr(kb + 1 < n_kb):
                            cute.recast_tensor(tCrA[None, None, kb + 1], cutlass.Float32).store(
                                tCsA[None, None, kb + 1].load()
                            )
                            cute.recast_tensor(tCrB[None, None, kb + 1], cutlass.Float32).store(
                                tCsB[None, None, kb + 1].load()
                            )
                        cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)

                acc.store(acc.load() + ls_frag.load())
                g_out = cute.local_tile(
                    carries_all[dst_offset + next_step, hv, None, None],
                    (self.v_tile, HEAD_SIZE),
                    (v_tile_idx, 0),
                )
                cute.copy(c64, acc, thr_mma.partition_C(g_out))
                if cutlass.const_expr(self.c_stages > 1):
                    if next_step < n_mid:
                        cute.copy(
                            c64,
                            acc,
                            thr_mma.partition_C(s_c[cutlass.Int32(1) - c_stage, None, None]),
                        )


def _dyn_mode0(tensor: torch.Tensor):
    return from_dlpack(tensor, assumed_align=16).mark_compact_shape_dynamic(
        mode=0,
        stride_order=tensor.dim_order(),
    )


def _compile_prefix_scan(
    states_p1: torch.Tensor,
    m_mid: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    carries_all: torch.Tensor,
    n_mid: int,
    num_v_heads: int,
    *,
    has_init: bool,
    use_init_idx: bool,
    v_tile: int = 16,
    n_warps_m: int = 1,
    n_warps_n: int = 8,
    stream: cuda.CUstream | None = None,
    use_env_stream: bool = False,
):
    dev_idx = states_p1.device.index if states_p1.device.index is not None else torch.cuda.current_device()
    stages = min(n_mid, 2)
    key = (
        "cp_scan",
        dev_idx,
        num_v_heads,
        has_init,
        use_init_idx,
        v_tile,
        n_warps_m,
        n_warps_n,
        stages,
        initial_state_indices.dtype if use_init_idx else None,
        use_env_stream,
    )
    fn = _COMPILED_SCAN.get(key)
    if fn is not None:
        return fn
    compile_stream = make_fake_stream(use_tvm_ffi_env_stream=True) if use_env_stream else stream
    assert compile_stream is not None
    scan = GDNCPPrefixScanKernel(
        has_init=has_init,
        use_init_idx=use_init_idx,
        v_tile=v_tile,
        n_warps_m=n_warps_m,
        n_warps_n=n_warps_n,
        stages=stages,
    )
    fn = cute.compile(
        scan,
        _dyn_mode0(states_p1),
        _dyn_mode0(m_mid),
        _dyn_mode0(initial_state),
        _dyn_mode0(initial_state_indices),
        _dyn_mode0(carries_all),
        cutlass.Int32(n_mid),
        cutlass.Int32(num_v_heads),
        stream=compile_stream,
        options="--enable-tvm-ffi",
    )
    _COMPILED_SCAN[key] = fn
    return fn


def clear_cp_caches() -> None:
    """Release eager CP tensors and auxiliary stream references."""
    _build_cp_plan.cache_clear()
    _EVENT_CACHE.clear()
    _KERNEL_CACHE.clear()
    _META_CACHE.clear()
    _SCRATCH_CACHE.clear()
    _AUX_STREAMS.clear()
    _CU_STREAMS.clear()


def _cu_stream(stream_ptr: int) -> cuda.CUstream:
    cached = _CU_STREAMS.get(stream_ptr)
    if cached is not None:
        return cached
    s = cuda.CUstream(stream_ptr)
    _CU_STREAMS[stream_ptr] = s
    return s


def _get_cp_scratch(
    device: torch.device,
    p: int,
    num_v_heads: int,
    stream_key: tuple[int, int] | None,
    *,
    need_eye: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Allocate scan storage and optional transition seed once per stream and shape."""
    alloc_eye = need_eye and p > 2
    key = (*stream_key, p, num_v_heads, alloc_eye) if stream_key is not None else None
    if key is not None:
        cached = _SCRATCH_CACHE.get(key)
        if cached is not None:
            return cached
    shape = (num_v_heads, VALUE_SIZE, HEAD_SIZE)
    states_p1 = torch.empty((p - 1, *shape), dtype=torch.float32, device=device)
    carries_all = torch.empty((p, *shape), dtype=torch.float32, device=device)
    m_mid = eye = None
    if p > 2:
        m_mid = torch.empty((p - 2, *shape), dtype=torch.float32, device=device)
        if alloc_eye:
            identity = torch.eye(HEAD_SIZE, dtype=torch.float32, device=device)
            eye = identity.expand(p - 2, *shape).contiguous()
    out = (states_p1, m_mid, carries_all, eye)
    if key is not None:
        _cache_put(_SCRATCH_CACHE, key, out)
    return out


def _cache_put(cache: dict, key: tuple, value: object) -> None:
    if len(cache) >= _CP_CACHE_LIMIT and key not in cache:
        cache.clear()
    cache[key] = value


@dataclass(frozen=True)
class IntracardCPPlan:
    """Resolved Split-T context-parallel execution plan."""

    num_partitions: int
    total_chunks: int
    seg_chunks: tuple[int, ...]
    bounds: tuple[int, ...]
    split0_direct: bool = False


def plan_intracard_cp(
    *,
    total_tokens: int,
    num_sequences: int,
    num_q_heads: int,
    num_v_heads: int,
    sm_count: int,
    mode: CPMode,
    is_capturing: bool,
) -> IntracardCPPlan | None:
    """Resolve whether to execute intracard split-sequence context parallelism."""
    if mode is CPMode.OFF:
        return None

    total_chunks = (total_tokens + CHUNK_SIZE - 1) // CHUNK_SIZE
    p_plus = sm_count // max(2 * num_v_heads, 1) + 1
    can_split0_mixed = total_chunks >= _SPLIT0_MIN_CHUNKS and p_plus >= 5 and 2 * (p_plus - 1) * num_v_heads <= sm_count

    if mode is CPMode.FORCE:
        if num_sequences != 1:
            raise NotSplittableError(
                f"GDN intracard CP requires num_sequences == 1, got {num_sequences}",
            )
        if total_chunks < 2:
            raise NotSplittableError(
                f"GDN intracard CP requires at least 2 chunks (> {CHUNK_SIZE} tokens), got {total_tokens} tokens",
            )
        if can_split0_mixed:
            num_partitions = min(p_plus, total_chunks // _SPLIT0_MIN_CHUNKS_PER_SPLIT)
            split0_direct = num_partitions >= 5
        else:
            target_p = max(2, min(8, (sm_count // max(2 * num_v_heads, 1) + 3) // 2))
            num_partitions = min(total_chunks, target_p)
            split0_direct = False
    else:
        if is_capturing or num_sequences != 1:
            return None
        if total_chunks < 8:
            return None
        low_head = num_v_heads * 8 <= sm_count and total_tokens >= _AUTO_MIN_TOKENS_LOW_HEAD
        mid_head = num_v_heads * 4 <= sm_count and total_tokens >= _AUTO_MIN_TOKENS_MID_HEAD
        h20_tp8 = (sm_count, num_q_heads, num_v_heads) == (78, 2, 6)
        tp8_4k = h20_tp8 and total_tokens == 4096
        if not (low_head or mid_head or tp8_4k):
            return None
        if can_split0_mixed:
            # Split 0 runs fused K2 V64 in Pass 1 alongside V128 Pass 1A/1B on
            # splits 1..P-2, keeping both Pass 1 and Pass 2 at 2*(P-1)*Hv CTAs.
            num_partitions = min(p_plus, total_chunks // _SPLIT0_MIN_CHUNKS_PER_SPLIT)
            split0_direct = num_partitions >= 5
        else:
            # With both passes at V64, keep (2 * P - 3) * 2 * Hv <= sm_count.
            wave_p = max(2, (sm_count // max(2 * num_v_heads, 1) + 3) // 2)
            target_p = min(8, wave_p)
            num_partitions = min(total_chunks // 2, target_p)
            split0_direct = False
        if num_partitions < 2:
            return None

    # Resolve mode and capture eligibility before sharing immutable bounds.
    return _build_cp_plan(total_tokens, total_chunks, num_partitions, split0_direct)


@lru_cache(maxsize=_CP_CACHE_LIMIT)
def _build_cp_plan(
    total_tokens: int,
    total_chunks: int,
    num_partitions: int,
    split0_direct: bool = False,
) -> IntracardCPPlan:
    if split0_direct:
        raw_c0 = round(total_chunks * _SPLIT0_C0_WEIGHT / (num_partitions - 1 + _SPLIT0_C0_WEIGHT))
        c0 = max(1, min(total_chunks - (num_partitions - 1), raw_c0))
        base_c, rem_c = divmod(total_chunks - c0, num_partitions - 1)
        seg_chunks = [0, c0]
        tail_start = (num_partitions - 1) - rem_c
        for i in range(num_partitions - 1):
            seg_chunks.append(seg_chunks[-1] + base_c + (1 if i >= tail_start else 0))
    else:
        base_c, rem_c = divmod(total_chunks, num_partitions)
        if num_partitions == 3 and rem_c == 1 and base_c >= 2:
            seg_chunks = [0, base_c + 1, 2 * base_c + 2, total_chunks]
        else:
            seg_chunks = [0]
            for i in range(num_partitions):
                seg_chunks.append(seg_chunks[-1] + base_c + (1 if i < rem_c else 0))
    bounds = [min(total_tokens, sc * CHUNK_SIZE) for sc in seg_chunks]
    bounds[-1] = total_tokens
    return IntracardCPPlan(
        num_partitions=num_partitions,
        total_chunks=total_chunks,
        seg_chunks=tuple(seg_chunks),
        bounds=tuple(bounds),
        split0_direct=split0_direct,
    )


def _get_aux_stream(device: torch.device, slot: int = 0) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, slot)
    stream = _AUX_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _AUX_STREAMS[key] = stream
    return stream


@dataclass(frozen=True, slots=True)
class _CPMeta:
    cu_all: torch.Tensor
    so_all: torch.Tensor
    cu_p1: torch.Tensor
    cu_mid: torch.Tensor | None
    so_mid: torch.Tensor | None
    init_idx: torch.Tensor
    init_slot: torch.Tensor
    no_init_idx: torch.Tensor
    final_idx: torch.Tensor
    final_slot: torch.Tensor


def _get_plan_meta(
    device: torch.device,
    plan: IntracardCPPlan,
    stream_key: tuple[int, int] | None,
    init_dtype: torch.dtype | None,
    final_dtype: torch.dtype | None,
) -> _CPMeta:
    p = plan.num_partitions
    key = (*stream_key, plan.bounds[-1], p, plan.split0_direct, init_dtype, final_dtype) if stream_key is not None else None
    if key is not None:
        cached = _META_CACHE.get(key)
        if cached is not None:
            return cached

    if plan.split0_direct:
        c0 = plan.seg_chunks[1]
        base, rem = divmod(plan.total_chunks - c0, p - 1)
        j = torch.arange(p + 1, dtype=torch.int32, device=device)
        m = (j - 1).clamp_min(0)
        m_rem = (m - (p - 1 - rem)).clamp_min(0)
        chunks = (j > 0).to(torch.int32) * (c0 + m * base + m_rem)
    else:
        base, rem = divmod(plan.total_chunks, p)
        i = torch.arange(p + 1, dtype=torch.int32, device=device)
        if p == 3 and rem == 1 and base >= 2:
            chunks = i * base + (i == 1).to(torch.int32) + (i == 2).to(torch.int32) * 2 + (i == 3).to(torch.int32)
        else:
            chunks = i * base + i.clamp_max(rem)
    tokens = (chunks.to(torch.int64) * CHUNK_SIZE).clamp_max_(plan.bounds[-1]).to(torch.int32)
    # Absolute offsets let Pass 1A, Pass 1B and split0-direct Pass 2 reuse the
    # original tensor descriptors. Clone shifted views for 16-byte FFI alignment.
    cu_mid = tokens[1:].clone() if p > 2 else None
    so_mid = chunks[1:p].clone() if p > 2 else None
    init_idx = torch.full((p - 1,), -1, dtype=init_dtype or torch.int32, device=device)
    n_p2 = p - 1 if plan.split0_direct else p
    final_idx = torch.full((n_p2,), -1, dtype=final_dtype or torch.int32, device=device)
    init_slot, final_slot = init_idx[:1], final_idx[-1:]
    if init_dtype is None:
        init_slot.zero_()
    if final_dtype is None:
        final_slot.zero_()
    meta = _CPMeta(
        tokens,
        chunks[:p],
        tokens[:p],
        cu_mid,
        so_mid,
        init_idx,
        init_slot,
        torch.arange(-1, p - 1, dtype=torch.int32, device=device),
        final_idx,
        final_slot,
    )
    if key is not None:
        _cache_put(_META_CACHE, key, meta)
    return meta


def _get_events(stream_key: tuple[int, int]) -> tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]:
    # prefill.py serializes submissions to each caller stream. Each wait is
    # enqueued before the same event can be recorded for the following call.
    events = _EVENT_CACHE.get(stream_key)
    if events is None:
        events = (torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event())
        _cache_put(_EVENT_CACHE, stream_key, events)
    return events


def run_intracard_cp(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    ws_h: torch.Tensor | None = None,
    output: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_state: torch.Tensor | None,
    initial_state_indices: torch.Tensor | None,
    final_state_indices: torch.Tensor | None,
    num_q_heads: int,
    num_v_heads: int,
    total_tokens: int,
    scale: float,
    strided_inputs: bool,
    plan: IntracardCPPlan,
    sm_count: int,
    compile_k2_fn,
    compile_k2_state_fn,
    compile_k3_out_fn=None,
    compile_cp_pass1_fn=None,
    compile_k2_env_fn=None,
    is_capturing: bool | None = None,
    fold_scale: bool = False,
) -> None:
    """Run Pass 1 (fused single-launch when eligible, else multi-stream), carry scan, and Pass 2.

    The legacy compile_k3_out_fn keyword is accepted for caller compatibility.
    """
    p = plan.num_partitions
    tc = plan.total_chunks
    n_p1, n_mid = p - 1, p - 2
    split0_direct = plan.split0_direct

    if split0_direct:
        v64_p1 = False
        v64_mid = False
        v64_p2 = True
    else:
        v64_p1 = n_p1 * num_v_heads * 2 <= sm_count
        v64_mid = n_mid * num_v_heads * 2 <= sm_count
        v64_p2 = p * num_v_heads * 2 <= sm_count
        if (sm_count, num_q_heads, num_v_heads) == (78, 2, 6):
            # Fit both concurrent Pass 1 grids in one H20 wave. V128 halves CTA count.
            if p == 5:
                v64_mid = False
            elif p == 6:
                v64_p1 = False
            elif p >= 7:
                v64_p1 = v64_mid = v64_p2 = False

    mid_v64 = v64_p1 and v64_mid
    mid_vtiles = 2 if mid_v64 else 1
    if split0_direct:
        total_p1_ctas = (2 + 2 * n_mid * mid_vtiles) * num_v_heads
    else:
        total_p1_ctas = (n_p1 + n_mid) * num_v_heads * mid_vtiles
    use_fused_p1 = compile_cp_pass1_fn is not None and p >= 3 and v64_p1 == v64_mid and total_p1_ctas <= sm_count
    use_env_stream = use_fused_p1 and compile_k2_env_fn is not None
    inline_cp_scan = use_fused_p1 and (p == 3) and (not split0_direct) and v64_p2

    device = q.device
    capturing = torch.cuda.is_current_stream_capturing() if is_capturing is None else is_capturing
    if use_env_stream:
        dev_idx = q.get_device()
        main_s = None
        main_ptr = _GET_RAW_STREAM(dev_idx) if _GET_RAW_STREAM is not None else torch.cuda.current_stream(device).cuda_stream
        main_cu = None
    else:
        main_s = torch.cuda.current_stream(device)
        dev_idx, main_ptr = main_s.device.index, main_s.cuda_stream
        main_cu = _cu_stream(main_ptr)
    stream_key = None if capturing else (dev_idx, main_ptr)

    init_dtype = initial_state_indices.dtype if initial_state_indices is not None else None
    final_dtype = final_state_indices.dtype if final_state_indices is not None else None
    meta = _get_plan_meta(device, plan, stream_key, init_dtype, final_dtype)
    states_p1, m_mid, carries_all, eye = _get_cp_scratch(
        device,
        p,
        num_v_heads,
        stream_key,
        need_eye=not use_fused_p1,
    )
    _, ws_w, ws_u0, ws_g_factors = ws
    # Pass 1A never publishes H. Its tensor argument can reuse W as a placeholder.
    ws_h_p1 = ws_h if ws_h is not None else ws_w

    # The other slots stay -1. Refresh caller-owned values on every invocation
    # (and every graph replay), including when the caller reuses an index tensor.
    if initial_state_indices is not None:
        meta.init_slot.copy_(initial_state_indices)
    if final_state_indices is not None:
        meta.final_slot.copy_(final_state_indices)

    has_init = initial_state is not None
    store_final = output_state is not None
    cu = meta.cu_all
    k2_scale = (1.0 / scale) if fold_scale else scale

    if use_fused_p1:
        use_init_idx_p1 = has_init and (initial_state_indices is not None)
        cp_p1_args = (
            meta.cu_p1,
            meta.so_all,
            meta.init_idx if use_init_idx_p1 else cu,
            initial_state if has_init else output,
            output,
            states_p1,
            m_mid,
            p,
            num_q_heads,
            num_v_heads,
            total_tokens,
            tc,
            k2_scale,
        )
        if split0_direct:
            scan_args = (
                states_p1,
                m_mid,
                states_p1,
                cu,
                carries_all,
                n_mid,
                num_v_heads,
            )
            p2_args = (
                meta.cu_mid,
                meta.so_mid,
                cu,
                meta.final_idx if store_final else cu,
                carries_all,
                output,
                output_state if store_final else output,
                n_p1,
                num_q_heads,
                num_v_heads,
                total_tokens,
                tc,
                k2_scale,
            )
        elif inline_cp_scan:
            scan_args = None
            p2_grid_x = p * num_v_heads * 2
            p2_args = (
                cu,
                meta.so_all,
                meta.init_idx if use_init_idx_p1 else cu,
                meta.final_idx if store_final else cu,
                initial_state if has_init else output,
                output,
                output_state if store_final else output,
                p,
                num_q_heads,
                num_v_heads,
                total_tokens,
                tc,
                k2_scale,
                states_p1,
                m_mid,
                p2_grid_x,
            )
        else:
            scan_args = (
                states_p1,
                m_mid,
                initial_state if has_init else states_p1,
                initial_state_indices if initial_state_indices is not None else cu,
                carries_all,
                n_mid,
                num_v_heads,
            )
            p2_args = (
                cu,
                meta.so_all,
                cu if has_init else meta.no_init_idx,
                meta.final_idx if store_final else cu,
                carries_all,
                output,
                output_state if store_final else output,
                p,
                num_q_heads,
                num_v_heads,
                total_tokens,
                tc,
                k2_scale,
            )
        k2_compile_fn = compile_k2_env_fn if use_env_stream else compile_k2_fn
        kernel_key = (
            dev_idx,
            num_q_heads,
            num_v_heads,
            p,
            sm_count,
            v64_p1,
            v64_mid,
            v64_p2,
            split0_direct,
            ws_h is None,
            strided_inputs,
            has_init,
            store_final,
            init_dtype,
            final_dtype,
            k2_compile_fn,
            compile_k2_state_fn,
            compile_cp_pass1_fn,
            use_env_stream,
            fold_scale,
            inline_cp_scan,
        )
        kernels = _KERNEL_CACHE.get(kernel_key)
        if kernels is None:
            if use_env_stream:
                cp_p1 = compile_cp_pass1_fn(
                    q,
                    k,
                    ws,
                    *cp_p1_args,
                    split0_direct=split0_direct,
                    mid_v64=mid_v64,
                    has_initial_state=has_init,
                    use_init_idx=use_init_idx_p1,
                    strided_inputs=strided_inputs,
                    fold_scale=fold_scale,
                    stream=None,
                    use_env_stream=True,
                )
                if inline_cp_scan:
                    scan_fn = None
                    k2_p2 = compile_k2_env_fn(
                        q,
                        k,
                        ws,
                        *p2_args[:-3],
                        has_initial_state=has_init,
                        store_final_state=store_final,
                        use_v64=v64_p2,
                        use_init_idx=use_init_idx_p1,
                        use_final_idx=store_final,
                        transition_only=False,
                        single_sequence=False,
                        use_lpt32=False,
                        strided_inputs=strided_inputs,
                        fold_scale=fold_scale,
                        cp_states_p1=states_p1,
                        cp_m_mid=m_mid,
                        use_env_stream=True,
                    )
                else:
                    scan_v_tile, scan_wm, scan_wn = _scan_config(num_v_heads, sm_count)
                    scan_fn = _compile_prefix_scan(
                        *scan_args,
                        has_init=False if split0_direct else has_init,
                        use_init_idx=False if split0_direct else (initial_state_indices is not None),
                        v_tile=scan_v_tile,
                        n_warps_m=scan_wm,
                        n_warps_n=scan_wn,
                        stream=None,
                        use_env_stream=True,
                    )
                    k2_p2 = compile_k2_env_fn(
                        q,
                        k,
                        ws,
                        *p2_args,
                        has_initial_state=True,
                        store_final_state=store_final,
                        use_v64=v64_p2,
                        use_init_idx=False if split0_direct else (not has_init),
                        use_final_idx=store_final,
                        transition_only=False,
                        single_sequence=False,
                        use_lpt32=False,
                        strided_inputs=strided_inputs,
                        fold_scale=fold_scale,
                        use_env_stream=True,
                    )
            else:
                cp_p1 = compile_cp_pass1_fn(
                    q,
                    k,
                    ws,
                    *cp_p1_args,
                    split0_direct=split0_direct,
                    mid_v64=mid_v64,
                    has_initial_state=has_init,
                    use_init_idx=use_init_idx_p1,
                    strided_inputs=strided_inputs,
                    fold_scale=fold_scale,
                    stream=main_cu,
                )
                if inline_cp_scan:
                    scan_fn = None
                    k2_p2 = compile_k2_fn(
                        q,
                        k,
                        ws,
                        *p2_args[:-3],
                        has_initial_state=has_init,
                        store_final_state=store_final,
                        use_v64=v64_p2,
                        use_init_idx=use_init_idx_p1,
                        use_final_idx=store_final,
                        transition_only=False,
                        single_sequence=False,
                        use_lpt32=False,
                        strided_inputs=strided_inputs,
                        fold_scale=fold_scale,
                        cp_states_p1=states_p1,
                        cp_m_mid=m_mid,
                        stream=main_cu,
                    )
                else:
                    scan_v_tile, scan_wm, scan_wn = _scan_config(num_v_heads, sm_count)
                    scan_fn = _compile_prefix_scan(
                        *scan_args,
                        has_init=False if split0_direct else has_init,
                        use_init_idx=False if split0_direct else (initial_state_indices is not None),
                        v_tile=scan_v_tile,
                        n_warps_m=scan_wm,
                        n_warps_n=scan_wn,
                        stream=main_cu,
                    )
                    k2_p2 = compile_k2_fn(
                        q,
                        k,
                        ws,
                        *p2_args,
                        has_initial_state=True,
                        store_final_state=store_final,
                        use_v64=v64_p2,
                        use_init_idx=False if split0_direct else (not has_init),
                        use_final_idx=store_final,
                        transition_only=False,
                        single_sequence=False,
                        use_lpt32=False,
                        strided_inputs=strided_inputs,
                        fold_scale=fold_scale,
                        stream=main_cu,
                    )
            kernels = (cp_p1, scan_fn, k2_p2)
            _cache_put(_KERNEL_CACHE, kernel_key, kernels)
        cp_p1, scan_fn, k2_p2 = kernels
        if use_env_stream:
            cp_p1(q, k, *ws, *cp_p1_args)
            if scan_fn is not None:
                scan_fn(*scan_args)
            k2_p2(q, k, *ws, *p2_args)
        else:
            cp_p1(q, k, *ws, *cp_p1_args, main_cu)
            if scan_fn is not None:
                scan_fn(*scan_args, main_cu)
            k2_p2(q, k, *ws, *p2_args, main_cu)
        return

    aux_s1 = _get_aux_stream(device, 0) if n_mid and not capturing else main_s
    aux_ptr1 = aux_s1.cuda_stream if aux_s1 is not main_s else main_ptr
    aux_cu1 = _cu_stream(aux_ptr1) if aux_ptr1 != main_ptr else main_cu
    if split0_direct:
        aux_s2 = _get_aux_stream(device, 1) if n_mid and not capturing else main_s
        aux_ptr2 = aux_s2.cuda_stream if aux_s2 is not main_s else main_ptr
        aux_cu2 = _cu_stream(aux_ptr2) if aux_ptr2 != main_ptr else main_cu
    else:
        aux_s2, aux_ptr2, aux_cu2 = aux_s1, aux_ptr1, aux_cu1

    # Keep runtime tensors out of the kernel cache.
    if split0_direct:
        use_init_idx_s0 = has_init and (initial_state_indices is not None)
        s0_args = (
            meta.cu_p1,
            meta.so_all,
            meta.init_idx if use_init_idx_s0 else cu,
            cu,
            initial_state if has_init else output,
            output,
            states_p1,
            1,
            num_q_heads,
            num_v_heads,
            total_tokens,
            tc,
            k2_scale,
        )
        p1_args = (
            meta.cu_mid,
            meta.so_mid,
            cu,
            cu,
            output,
            states_p1[1:],
            n_mid,
            num_q_heads,
            num_v_heads,
            total_tokens,
            tc,
            k2_scale,
        )
        mid_args = (
            meta.cu_mid,
            meta.so_mid,
            cu,
            cu,
            eye,
            output,
            m_mid,
            n_mid,
            num_q_heads,
            num_v_heads,
            total_tokens,
            tc,
            k2_scale,
        )
        # Split 0 already folded initial_state into states_p1[0].
        scan_args = (
            states_p1,
            m_mid,
            states_p1,
            cu,
            carries_all,
            n_mid,
            num_v_heads,
        )
        p2_args = (
            meta.cu_mid,
            meta.so_mid,
            cu,
            meta.final_idx if store_final else cu,
            carries_all,
            output,
            output_state if store_final else output,
            n_p1,
            num_q_heads,
            num_v_heads,
            total_tokens,
            tc,
            k2_scale,
        )
    else:
        p1_args = (
            meta.cu_p1,
            meta.so_all,
            meta.init_idx if has_init else cu,
            cu,
            initial_state if has_init else output,
            states_p1,
            n_p1,
            num_q_heads,
            num_v_heads,
            total_tokens,
            tc,
            k2_scale,
        )
        if n_mid:
            mid_args = (
                meta.cu_mid,
                meta.so_mid,
                cu,
                cu,
                eye,
                output,
                m_mid,
                n_mid,
                num_q_heads,
                num_v_heads,
                total_tokens,
                tc,
                k2_scale,
            )
        scan_args = (
            states_p1,
            m_mid if n_mid else states_p1,
            initial_state if has_init else states_p1,
            initial_state_indices if initial_state_indices is not None else cu,
            carries_all,
            n_mid,
            num_v_heads,
        )
        # Without a caller state, slot 0 holds the first carry and the
        # [-1, 0, ..., P-2] map seeds partition 0 with zero.
        p2_args = (
            cu,
            meta.so_all,
            cu if has_init else meta.no_init_idx,
            meta.final_idx if store_final else cu,
            carries_all,
            output,
            output_state if store_final else output,
            p,
            num_q_heads,
            num_v_heads,
            total_tokens,
            tc,
            k2_scale,
        )

    kernel_key = (
        dev_idx,
        num_q_heads,
        num_v_heads,
        p,
        sm_count,
        v64_p1,
        v64_mid,
        v64_p2,
        split0_direct,
        ws_h is None,
        strided_inputs,
        has_init,
        store_final,
        init_dtype,
        final_dtype,
        compile_k2_fn,
        compile_k2_state_fn,
        None,
        fold_scale,
    )
    kernels = _KERNEL_CACHE.get(kernel_key)
    if kernels is None:
        common = dict(single_sequence=False, use_lpt32=False, strided_inputs=strided_inputs, fold_scale=fold_scale)
        scan_v_tile, scan_wm, scan_wn = _scan_config(num_v_heads, sm_count)
        if split0_direct:
            k2_s0 = compile_k2_fn(
                q,
                k,
                ws,
                *s0_args,
                has_initial_state=has_init,
                store_final_state=True,
                use_v64=True,
                use_init_idx=use_init_idx_s0,
                use_final_idx=False,
                transition_only=False,
                stream=main_cu,
                **common,
            )
            k2_p1 = compile_k2_state_fn(
                k,
                ws,
                ws_h_p1,
                *p1_args,
                has_initial_state=False,
                store_final_state=True,
                use_v64=v64_p1,
                use_init_idx=False,
                use_final_idx=False,
                save_chunk_outputs=False,
                stream=aux_cu1,
                **common,
            )
            k2_mid = compile_k2_fn(
                q,
                k,
                ws,
                *mid_args,
                has_initial_state=True,
                store_final_state=True,
                use_v64=v64_mid,
                use_init_idx=False,
                use_final_idx=False,
                transition_only=True,
                stream=aux_cu2,
                **common,
            )
            scan_fn = _compile_prefix_scan(
                *scan_args,
                has_init=False,
                use_init_idx=False,
                v_tile=scan_v_tile,
                n_warps_m=scan_wm,
                n_warps_n=scan_wn,
                stream=main_cu,
            )
            k2_p2 = compile_k2_fn(
                q,
                k,
                ws,
                *p2_args,
                has_initial_state=True,
                store_final_state=store_final,
                use_v64=v64_p2,
                use_init_idx=False,
                use_final_idx=store_final,
                transition_only=False,
                stream=main_cu,
                **common,
            )
        else:
            k2_s0 = None
            k2_p1 = compile_k2_state_fn(
                k,
                ws,
                ws_h_p1,
                *p1_args,
                has_initial_state=has_init,
                store_final_state=True,
                use_v64=v64_p1,
                use_init_idx=has_init,
                use_final_idx=False,
                save_chunk_outputs=False,
                stream=main_cu,
                **common,
            )
            k2_mid = None
            if n_mid:
                k2_mid = compile_k2_fn(
                    q,
                    k,
                    ws,
                    *mid_args,
                    has_initial_state=True,
                    store_final_state=True,
                    use_v64=v64_mid,
                    use_init_idx=False,
                    use_final_idx=False,
                    transition_only=True,
                    stream=aux_cu1,
                    **common,
                )
            scan_fn = _compile_prefix_scan(
                *scan_args,
                has_init=has_init,
                use_init_idx=initial_state_indices is not None,
                v_tile=scan_v_tile,
                n_warps_m=scan_wm,
                n_warps_n=scan_wn,
                stream=main_cu,
            )
            k2_p2 = compile_k2_fn(
                q,
                k,
                ws,
                *p2_args,
                has_initial_state=True,
                store_final_state=store_final,
                use_v64=v64_p2,
                use_init_idx=not has_init,
                use_final_idx=store_final,
                transition_only=False,
                stream=main_cu,
                **common,
            )
        kernels = (k2_s0, k2_p1, k2_mid, scan_fn, k2_p2)
        _cache_put(_KERNEL_CACHE, kernel_key, kernels)
    k2_s0, k2_p1, k2_mid, scan_fn, k2_p2 = kernels

    if split0_direct:
        concurrent = n_mid > 0 and aux_ptr1 != main_ptr and aux_ptr2 != main_ptr
        if concurrent:
            ready, done1, done2 = _get_events(stream_key)
            k.record_stream(aux_s1)
            k.record_stream(aux_s2)
            ready.record(main_s)
            ready.wait(aux_s1)
            ready.wait(aux_s2)

        k2_s0(q, k, *ws, *s0_args, main_cu)
        launched_aux1 = False
        launched_aux2 = False
        try:
            k2_p1(k, ws_w, ws_u0, ws_g_factors, ws_h_p1, *p1_args, aux_cu1)
            launched_aux1 = True
            k2_mid(q, k, *ws, *mid_args, aux_cu2)
            launched_aux2 = True
        finally:
            if concurrent:
                if launched_aux1:
                    done1.record(aux_s1)
                    done1.wait(main_s)
                if launched_aux2:
                    done2.record(aux_s2)
                    done2.wait(main_s)
    else:
        # All CP scratch, metadata and WY storage live in per-stream caches and
        # synchronize back onto main_s via done1. Only caller-owned k needs
        # record_stream on aux_s1.
        concurrent = n_mid > 0 and aux_ptr1 != main_ptr
        if concurrent:
            ready, done1, _ = _get_events(stream_key)
            k.record_stream(aux_s1)
            ready.record(main_s)
            ready.wait(aux_s1)

        k2_p1(k, ws_w, ws_u0, ws_g_factors, ws_h_p1, *p1_args, main_cu)
        if n_mid:
            # TVM FFI receives the explicit CUstream. No PyTorch stream switch
            # is needed. Under graph capture both passes use the caller stream.
            try:
                k2_mid(q, k, *ws, *mid_args, aux_cu1)
            finally:
                if concurrent:
                    done1.record(aux_s1)
                    done1.wait(main_s)

    scan_fn(*scan_args, main_cu)
    k2_p2(q, k, *ws, *p2_args, main_cu)
